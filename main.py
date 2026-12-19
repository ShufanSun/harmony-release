"""
main.py — HARMONY end-to-end pipeline (v2).

Runs the full chain from a reference photo to a rendered 3D room:

  Step 1  — floorplan
              VLM scene analysis → VGGT depth + camera alignment
              → wall mesh (walls.obj) → textures → base render (render_final.png)

  Step 2  — segment_wall_objects   LocateAnything→SAM2 segmentation of wall objects
  Step 3  — inpaint_wall_objects   Qwen image-edit completion of each segment
  Step 4  — rectify_windows        Perspective-correct window/door inpaints
  Step 5  — object_generation  Window planes + generated reconstructions
  Step 6  — wall_mounted_placement  Place wall-object GLBs, composite render

  Step 7  — segment_furniture      LocateAnything→SAM2 segmentation of furniture
  Step 8  — inpaint_furniture      Qwen image-edit cleanup of furniture crops
  Step 9  — furniture_placement_analysis  VLM size/position/orientation analysis
  Step 10 — furniture_object_generation   the 3D generator furniture GLBs
  Step 11 — furniture_placement    Place furniture GLBs, composite render

  Step 12 — detect_missing_decorations  VLM finds unplaced decoration items
  Step 13 — segment_decorations    LocateAnything→SAM2 segmentation
  Step 14 — inpaint_decorations    Qwen image-edit cleanup
  Step 15 — decoration_object_generation  Hunyuan3D → decoration GLBs
  Step 16 — place_decorations      Place decoration GLBs, final composite

  Step 17 — lighting               VLM lighting estimate → lightings/

CLI:
    python main.py --image data/indoor_images/office8.avif
    python main.py --image <path> --output outputs/<dir>
    python main.py --image <path> --rerun-dir outputs/<dir>
    python main.py --image <path> --stages floorplan furniture_placement
    python main.py --image <path> --skip lighting
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import traceback
from datetime import datetime
from pathlib import Path

from floorplan.pipeline import run_pipeline
import object_placement._vlm_instrument  # noqa: F401  (no-op unless SCENEWEAVE_VLM_LOG set)

# ── Stage registry ────────────────────────────────────────────────────────────

ALL_STAGES: list[str] = [
    "floorplan",
    "geometry_refine",
    "segment_scene",
    "layout_fit",
    "room_scale",
    "gen_empty_room",
    "texture_from_reference",
    "outdoor_backdrop",
    "segment_wall_objects",
    "inpaint_wall_objects",
    "rectify_windows",
    "object_generation",
    "wall_mounted_materials",
    "wall_mounted_placement",
    "segment_furniture",
    "inpaint_furniture",
    "furniture_placement_analysis",
    "furniture_object_generation",
    "furniture_placement",
    "furniture_materials",
    # Furniture-level completeness check, BEFORE decorations: a desk the detector
    # missed takes its globe, jug and bottles with it (no support → dropped), and
    # finding it only at the end means redoing decorations, ceiling and lighting.
    "check_missing_furniture",
    "detect_missing_decorations",
    "segment_decorations",
    "inpaint_decorations",
    "decoration_object_generation",
    "place_decorations",
    "decoration_materials",
    # Ceiling fixtures composite LAST (hung from the ceiling, drawn on top of the
    # furniture+decoration render) — must run AFTER place_decorations so the
    # ceiling base render includes decorations and the latest furniture, not a
    # stale pre-decoration composite.
    "segment_ceiling_objects",
    "inpaint_ceiling_objects",
    "ceiling_object_generation",
    "ceiling_materials",
    "ceiling_placement",
    "lighting",
    "assemble_scene",
    # Whole-scene completeness audit, LAST — after every domain has had its
    # turn.  The per-stage `_recover_missed` hooks catch what a single
    # domain's detector dropped while that domain can still act on it (a
    # window recovered during the wall stage still becomes a light source).
    # This one is the backstop for everything that survived all of them, and
    # it looks at ANY type — furniture, wall-mounted and decoration alike.
    # Without it the pipeline has no step that compares the finished scene
    # against the photograph and asks what is simply absent: elegant shipped
    # without the foreground table that carried the room's main lamp, and
    # pexels_2343465 without the pedestal table between its two armchairs.
    "check_missing",
]

# ── CLI ───────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="HARMONY full pipeline — reference photo → 3D scene.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--image", required=True,
                   help="Reference indoor photo path.")
    p.add_argument("--output", default=None,
                   help="Output directory (default: outputs/<timestamp>/).")
    p.add_argument("--rerun-dir", default=None,
                   help="Existing output directory to resume from. "
                        "Mutually exclusive with --output.")
    p.add_argument("--stages", nargs="+", default=None, choices=ALL_STAGES,
                   metavar="STAGE",
                   help="Explicit list of stages to run (default: all).")
    p.add_argument("--skip", nargs="+", default=[], choices=ALL_STAGES,
                   metavar="STAGE",
                   help="Stages to skip.")
    p.add_argument("--locate-anything", action="store_true",
                   help="Deprecated no-op: LocateAnything→SAM2 (cross-env: "
                        "eagle-embodied + lang-sam) is now the only segmentation "
                        "backend for the wall/furniture/decoration stages. Kept for "
                        "backward-compatible command lines.")
    p.add_argument("--no-vlm", action="store_true",
                   help="Disable VLM post-checks in placement stages.")
    p.add_argument("--base-render", default=None,
                   help="Override background canvas for furniture compositing.")
    p.add_argument("--gemini-model", default="gemini-2.5-flash-image",
                   help="Gemini model for empty-room generation "
                        "(default: gemini-2.5-flash-image).")
    p.add_argument("--animate", action="store_true",
                   help="Save furniture/placement_animation.gif showing every "
                        "placement optimization step (scale/move/silhouette/depth).")
    p.add_argument("--animate-width", type=int, default=960,
                   help="Width of the placement animation GIF (default 960).")
    p.add_argument("--animate-frame-ms", type=int, default=1000,
                   help="Per-frame duration in ms for the animation (default 1000).")
    return p.parse_args()


args = _parse_args()
ref_image       = args.image
no_vlm          = args.no_vlm
# Segmentation backend: LocateAnything→SAM2 is now the only path. The
# wall/furniture/decoration segment stages always use
# object_placement.segmentation_la_sam2 (cross-env eagle-embodied + lang-sam);
# the legacy Grounded-SAM (GroundingDINO + SAM) fallback has been removed.
# --locate-anything / SCENEWEAVE_SEG_BACKEND are kept as deprecated no-ops.
print("[main] segmentation backend: LocateAnything→SAM2")
base_render     = args.base_render
gemini_model    = args.gemini_model
animate           = args.animate
animate_width     = args.animate_width
animate_frame_ms  = args.animate_frame_ms

stages = (list(args.stages) if args.stages
          else [s for s in ALL_STAGES if s not in set(args.skip)])

# ── Output directory ──────────────────────────────────────────────────────────

if args.rerun_dir:
    output_dir = Path(args.rerun_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"HARMONY — RERUN  image={ref_image}  dir={output_dir}")
elif args.output:
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"HARMONY — image={ref_image}  dir={output_dir}")
else:
    output_dir = Path("outputs") / datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"HARMONY — image={ref_image}  dir={output_dir}")

# VLM answers are cached per run (object_placement/_vlm_cache.py): a rerun or a
# resumed stage gets the answers it already paid for instead of asking again.
os.environ.setdefault("SCENEWEAVE_VLM_CACHE_DIR", str(output_dir.resolve() / "vlm_cache"))
import object_placement._vlm_cache  # noqa: F401,E402

# Store a canonical copy of the reference image inside the output dir so
# --rerun-dir is self-contained without needing --image again.
_src = Path(ref_image)
_dest = output_dir / (output_dir.name + _src.suffix)
if not _dest.exists() and _src.exists():
    shutil.copy2(_src, _dest)

# ── Stage runner ──────────────────────────────────────────────────────────────

results: dict = {}


def _banner(name: str) -> None:
    width = 70
    print("\n" + "═" * width)
    print(f"  {name.upper()}")
    print("═" * width)


# Outcome of every stage this run: name → "ok" | "failed" | "skipped:<why>".
# Previously _run_stage returned True/False and all 29 call sites DISCARDED it,
# so a failed stage printed a traceback and the pipeline carried on regardless
# — then printed "PIPELINE COMPLETE" at the end either way.  Four of the five
# July scenes finished with failed stages and every one of them reported
# success; living_room004 lost its whole decoration chain (segment → inpaint →
# object_gen → place → materials, five consecutive failures, each caused by the
# one before) and still reported complete.  Record what actually happened.
stage_outcomes: "dict[str, str]" = {}

# What each stage needs before it can do anything.  Paths are relative to
# output_dir; a stage whose input is missing is SKIPPED with the reason instead
# of being run so it can fail on the same missing file — that is what turned
# one real failure in living_room004 into a five-failure cascade.
STAGE_REQUIRES: "dict[str, list[str]]" = {
    "inpaint_wall_objects":        ["wall_mounted/segment_results.json"],
    "rectify_windows":             ["wall_mounted/segment_results.json"],
    "object_generation":     ["wall_mounted/segment_results.json"],
    "wall_mounted_materials":      ["wall_mounted/objects"],
    "wall_mounted_placement":      ["wall_mounted/objects"],
    "inpaint_furniture":           ["furniture/segment_results.json"],
    "furniture_placement_analysis": ["furniture/segment_results.json"],
    "furniture_object_generation": ["furniture/segment_results.json"],
    "furniture_placement":         ["furniture/objects"],
    "furniture_materials":         ["furniture/objects"],
    "segment_decorations":         ["decorations/decoration_analysis.json"],
    "inpaint_decorations":         ["decorations/segment_results.json"],
    "decoration_object_generation": ["decorations/segment_results.json"],
    "place_decorations":           ["decorations/objects",
                                    "furniture/furniture_placements.json"],
    "decoration_materials":        ["decorations/objects"],
    "inpaint_ceiling_objects":     ["ceiling/segment_results.json"],
    "ceiling_object_generation":   ["ceiling/segment_results.json"],
    "ceiling_materials":           ["ceiling/objects"],
    "ceiling_placement":           ["ceiling/objects"],
}


_OUTDOOR_SKIP = {
    "geometry_refine",                       # fits wall/ceiling planes from depth
    "segment_wall_objects", "inpaint_wall_objects", "rectify_windows",
    "object_generation", "wall_mounted_materials", "wall_mounted_placement",
    "segment_ceiling_objects", "inpaint_ceiling_objects",
    "ceiling_object_generation", "ceiling_materials", "ceiling_placement",
}


def _outdoor() -> bool:
    from scene_mode import is_outdoor
    return is_outdoor(output_dir, ref_image)


def _run_stage(name: str, fn) -> bool:
    """Run one stage. Returns True on success, False on skip/failure."""
    if name not in stages:
        print(f"[pipeline] Skipping '{name}'")
        stage_outcomes[name] = "skipped:not-requested"
        return False
    if name in _OUTDOOR_SKIP and _outdoor():
        # outdoor mode: ground plane only — no walls to hang things on, no ceiling
        print(f"[pipeline] outdoor scene — skipping '{name}' (no walls / ceiling)")
        stage_outcomes[name] = "skipped:outdoor"
        return False
    missing = [r for r in STAGE_REQUIRES.get(name, [])
               if not (output_dir / r).exists()]
    if missing:
        # Its producer failed or never ran.  Running anyway just reproduces the
        # same FileNotFoundError one stage later and buries the real cause.
        print(f"[pipeline] SKIPPING '{name}' — missing required input(s): "
              f"{', '.join(missing)}")
        stage_outcomes[name] = f"skipped:missing {missing[0]}"
        return False
    _banner(name)
    os.environ["SCENEWEAVE_STAGE"] = name
    _t_stage = datetime.now()
    try:
        fn()
        if os.environ.get("SCENEWEAVE_VLM_LOG"):
            print(f"[stage-time] {name}: {(datetime.now()-_t_stage).total_seconds():.1f}s")
        stage_outcomes[name] = "ok"
        return True
    except Exception as exc:
        print(f"[pipeline] Stage '{name}' FAILED: {exc}")
        traceback.print_exc()
        stage_outcomes[name] = f"failed:{type(exc).__name__}: {exc}"
        return False


# ─────────────────────────────────────────────────────────────────────────────
# Step 1 — Floorplan
#   VLM scene analysis → VGGT depth + camera alignment
#   → wall mesh (walls.obj) → per-wall textures → base render
# ─────────────────────────────────────────────────────────────────────────────


def _inpaint_needed(domain: str, run_inpaint):
    """Inpaint only the segments whose crop is not good enough as it is."""
    from object_placement import direct_crop
    need = direct_crop.prepare(output_dir, domain)
    if need is None:
        return run_inpaint(output_dir=output_dir)
    if need:
        return run_inpaint(output_dir=output_dir, indices=need)
    return output_dir / domain / "inpainted"


def _verify_crops(domain: str, run_inpaint, regenerate) -> None:
    from object_placement import direct_crop
    direct_crop.verify(output_dir, domain,
                       lambda idxs: run_inpaint(output_dir=output_dir, indices=idxs),
                       regenerate)

def _stage_floorplan() -> None:
    results.update(run_pipeline(
        image_path=ref_image,
        output_dir=str(output_dir),
    ))


# the real input photo, for modules that need it (decorations, chair count)
os.environ.setdefault("SCENEWEAVE_REF_IMAGE", str(Path(ref_image).resolve()))
# scene_mode.is_outdoor() finds the scene folder from here (outdoor mode is gated on it)
os.environ.setdefault("SCENEWEAVE_OUTPUT_DIR", str(Path(output_dir).resolve()))
if "floorplan" in stages:
    _outdoor()          # decide indoor / outdoor once, cached in scene_mode.json
_run_stage("floorplan", _stage_floorplan)


# ─────────────────────────────────────────────────────────────────────────────
# Step 1b — Depth-guided geometry refinement
#   Uses VGGT metric depth to extend each wall to its true measured extent
#   (under-constrained left/right walls otherwise stay length=0) and re-origins
#   the box so the camera is inside.  strip_openings=False keeps detected
#   windows/doors for the wall-mounted stages downstream.
# ─────────────────────────────────────────────────────────────────────────────

def _stage_geometry_refine() -> None:
    from floorplan.geometry_refine import refine_geometry
    try:
        rep = refine_geometry(str(output_dir), dry_run=False, use_depth=True,
                              strip_openings=False)
        results["geometry_refine"] = rep.get("actions")
        print(f"[geometry_refine] actions: {rep.get('actions')}")
        if rep.get("box_old") and rep.get("box_new_thresh"):
            print(f"[geometry_refine] box {rep['box_old']} → {rep['box_new_thresh']}")
    except Exception as exc:
        print(f"[geometry_refine] skipped — {type(exc).__name__}: {exc}")


_run_stage("geometry_refine", _stage_geometry_refine)

# Unified scene segmentation: detect every object once, group by hierarchy
# level (wall-mounted / furniture / decoration / ceiling) and write all four
# contracts here; the per-domain segment stages below then reuse them.
def _unified_seg() -> bool:
    from object_placement.segmentation_la_sam2 import unified_enabled
    return unified_enabled() and (output_dir / "scene_segmentation" /
                                  "scene_boxes.json").exists()


def _stage_segment_scene() -> None:
    from object_placement.segmentation_la_sam2 import run_scene, unified_enabled
    if not unified_enabled():
        print("[segment_scene] SCENEWEAVE_UNIFIED_SEG=0 — per-stage segmentation")
        return
    results["scene_segmentation_dir"] = str(run_scene(output_dir=output_dir,
                                                      image_path=ref_image,
                                                      no_verify=no_vlm))


_run_stage("segment_scene", _stage_segment_scene)


def _stage_layout_fit() -> None:
    """Fit camera + room width to the photo's wall regions (VGGT normals), with the
    segmented objects masked out — the camera candidates are only judged coarsely
    upstream.  floorplan/layout_fit.py; SCENEWEAVE_LAYOUT_FIT=0 turns it off."""
    if __import__("scene_mode").is_outdoor():
        print("[layout_fit] outdoor scene — no walls to fit"); return
    cp = output_dir / "camera_vggt.json"
    if cp.exists() and "_layout_fit" in json.loads(cp.read_text()):
        print("[layout_fit] already fitted — skipping"); return
    from floorplan.layout_fit import fit
    r = fit(output_dir)
    if r:
        results["layout_fit"] = r


_run_stage("layout_fit", _stage_layout_fit)


# Metric room scale (on 3D-FRONT rooms the shape can be right while the scale is
# off 0.56-1.73x, with cameras sitting outside the box).  Fuses the VLM's real heights of
# floor-standing furniture with the camera height, scales room + camera, and keeps the
# camera inside the room.  Runs once per room, before the empty-room render and the
# texture bake, so every later stage sees the corrected room.
def _stage_room_scale() -> None:
    if os.environ.get("SCENEWEAVE_ROOM_SCALE", "1") == "0":
        print("[room_scale] SCENEWEAVE_ROOM_SCALE=0 — off"); return
    cp = output_dir / "camera_vggt.json"
    if not cp.exists():
        print("[room_scale] no camera_vggt.json — skipping"); return
    if "_room_scale_applied" in json.loads(cp.read_text()):
        print("[room_scale] already applied to this room — skipping"); return
    from floorplan import scale_fusion as SF
    import numpy as np
    try:
        est = SF.estimate(output_dir, ref_image)
    except Exception as exc:
        print(f"[room_scale] estimate failed ({exc}) — scale 1, camera-inside only")
        est = {"scale": 1.0, "votes": []}
    SF.apply(output_dir, est["scale"])
    total = float(est["scale"])
    # VGGT cross-check: re-measure every piece in the scaled room.  The VLM heights
    # are fixed, so a correct scale leaves nothing to correct (residual ~1); a
    # residual means the VGGT geometry disagrees with the scale just applied (e.g.
    # a bad floor reference can read x1.3 more on re-measure).  One correction step, then
    # the disagreement is recorded and flagged.
    if os.environ.get("SCENEWEAVE_SCALE_CROSSCHECK", "1") != "0" and est.get("votes"):
        checks = []
        for _it in range(2):
            try:
                chk = SF.estimate(output_dir, ref_image, verbose=False)
            except Exception as exc:
                print(f"[room_scale] cross-check failed ({exc})"); break
            r = float(chk.get("raw_scale", 1.0))
            objs = [v for n_, v, _w in chk.get("votes", []) if str(n_).startswith("obj:")]
            spread = (float(np.exp(np.std(np.log(objs)))) if len(objs) >= 2 else None)
            checks.append({"residual": round(r, 4), "object_votes": len(objs),
                           "vote_spread": None if spread is None else round(spread, 3)})
            print(f"[room_scale] VGGT cross-check: residual x{r:.3f} over {len(objs)} piece(s)"
                  + ("" if spread is None else f", spread x{spread:.2f}"))
            if abs(np.log(r)) <= np.log(1.10) or _it == 1:
                if abs(np.log(r)) > np.log(1.10):
                    print("[room_scale] WARNING: VGGT geometry and the VLM heights still disagree "
                          f"(x{r:.2f}) — room scale is uncertain")
                break
            SF.apply(output_dir, r)
            total *= r
            print(f"[room_scale] corrected by x{r:.3f} -> total x{total:.3f}")
        est["cross_check"] = checks
        est["scale_total"] = round(total, 4)
    for name in ("camera_vggt.json", "camera.json"):
        q = output_dir / name
        if q.exists():
            c = json.loads(q.read_text()); c["_room_scale_applied"] = total
            q.write_text(json.dumps(c, indent=2))
    (output_dir / "room_scale.json").write_text(json.dumps(est, indent=2, default=float))
    results["room_scale"] = est["scale"]


_run_stage("room_scale", _stage_room_scale)


# ─────────────────────────────────────────────────────────────────────────────
# Step 2 — Generate empty-room reference image
#   Uses render_final.png (geometry) + reference photo (texture/colour) →
#   calls Gemini/Qwen to remove all furniture → empty_room_ref.png
# ─────────────────────────────────────────────────────────────────────────────

def _stage_gen_empty_room() -> None:
    import os
    # If a background is already present in the scene folder (e.g. a GPT/clean
    # empty room copied in, or a previously-generated one), use it as-is and
    # skip regeneration. Deleting empty_room_ref.png forces a fresh generation.
    erp = output_dir / "empty_room_ref.png"
    if erp.exists():
        print(f"[gen_empty_room] empty_room_ref.png already present → "
              f"skipping generation, using existing background ({erp})")
        results["empty_room_ref"] = str(erp)
        return
    from floorplan.gen_empty_room_ref import process_scene
    backend = os.environ.get("SCENEWEAVE_IMG_EDIT", "qwen").lower()
    api_key = os.environ.get("GEMINI_API_KEY") if backend == "gemini" else None
    ok = process_scene(
        scene_dir=output_dir,
        backend=backend,
        model=gemini_model,
        api_key=api_key,
        skip_existing=False,
        ref_path=ref_image,      # pass directly so file discovery can't fail
    )
    if ok:
        results["empty_room_ref"] = str(output_dir / "empty_room_ref.png")


_run_stage("gen_empty_room", _stage_gen_empty_room)

# ─────────────────────────────────────────────────────────────────────────────
# Step 3 — Bake exact wall/floor textures from the empty-room reference
#   Uses empty_room_ref.png as the background for texture backprojection
# ─────────────────────────────────────────────────────────────────────────────

def _stage_texture_from_reference() -> None:
    from floorplan.texture_from_reference import run as run_ref_tex
    bg = results.get("empty_room_ref") or str(output_dir / "empty_room_ref.png")
    if not Path(bg).exists():
        print(f"[texture_from_reference] empty_room_ref.png not found — skipping")
        return
    r = run_ref_tex(output_dir=output_dir, bg_image_path=bg)
    results["ref_texture_metadata"] = r.get("metadata_path")
    results["ref_texture_render"]   = r.get("render_path")


_run_stage("texture_from_reference", _stage_texture_from_reference)


# Outdoor only: every building becomes a facade at its measured depth, textured from
# the photo (indoor scenes skip this stage entirely).
def _stage_outdoor_backdrop() -> None:
    if not _outdoor():
        print("[outdoor_backdrop] indoor scene — nothing to do"); return
    from object_placement.outdoor_backdrop import run as _bd
    _bd(output_dir, ref_image)


_run_stage("outdoor_backdrop", _stage_outdoor_backdrop)

# ─────────────────────────────────────────────────────────────────────────────
# Steps 4–8 — Wall-mounted objects
# ─────────────────────────────────────────────────────────────────────────────

def _recover_missed(domain: str) -> None:
    """Per-stage safety net: ask the VLM for anything THIS domain's detector
    missed, and re-segment so the recovered objects join the contract.

    Scoped to one domain and run immediately after that domain's segmentation,
    because WHEN a miss is caught decides whether it can still matter.  A
    window recovered here becomes a light source for the lighting stage; the
    same window recovered by a global pass at the end arrives after lighting
    has already run with no sources and shipped a black render — which is
    exactly what happened to living_room8 and pexels_12881062.

    Off by default: set SCENEWEAVE_RECOVER_MISSED=1 (or =wall,furniture) to
    enable.  Never fatal — a failed recovery leaves the stage's own result.
    """
    flag = os.environ.get("SCENEWEAVE_RECOVER_MISSED", "")
    if not flag or flag == "0":
        return
    if flag not in ("1", "all") and domain not in {
            d.strip() for d in flag.split(",")}:
        return
    try:
        from object_placement import vlm_box_recovery as _vbr
        from object_placement.segmentation_la_sam2 import run_sam2_only
        if _vbr.recover(output_dir, ref_image, domain=domain) is not None:
            run_sam2_only(output_dir, domain)
    except Exception as exc:
        print(f"[recover:{domain}] skipped: {exc}")




def _stage_segment_wall_objects() -> None:
    if _unified_seg():
        print("[segment_wall_objects] using unified scene segmentation")
        results["wall_mounted_dir"] = str(output_dir / "wall_mounted")
        _recover_missed("wall")
        return
    from object_placement.segmentation_la_sam2 import run as run_seg
    results["wall_mounted_dir"] = str(run_seg(output_dir=output_dir,
                                              image_path=ref_image, domain="wall",
                                              no_verify=no_vlm))
    _recover_missed("wall")


_run_stage("segment_wall_objects", _stage_segment_wall_objects)


def _stage_inpaint_wall_objects() -> None:
    from object_placement.wall_mounted.inpaint_wall_objects_keep_glass import run as run_inpaint
    results["wall_mounted_inpainted_dir"] = str(_inpaint_needed("wall_mounted", run_inpaint))


_run_stage("inpaint_wall_objects", _stage_inpaint_wall_objects)


def _stage_rectify_windows() -> None:
    from object_placement.wall_mounted.rectify_windows import run as run_rectify
    run_rectify(output_dir=output_dir)


_run_stage("rectify_windows", _stage_rectify_windows)


def _stage_object_generation() -> None:
    from object_placement.wall_mounted.object_generation import run as run_object_gen
    results["wall_mounted_objects_dir"] = str(
        run_object_gen(wall_mounted_dir=output_dir / "wall_mounted")
    )
    from object_placement.wall_mounted.inpaint_wall_objects_keep_glass import run as run_inpaint
    _verify_crops("wall_mounted", run_inpaint, lambda segs: run_object_gen(
        wall_mounted_dir=output_dir / "wall_mounted",
        types=sorted({s.get("type", "other") for s in segs})))


_run_stage("object_generation", _stage_object_generation)


def _stage_wall_mounted_materials() -> None:
    # VLM-estimated PBR materials (category / roughness / metallic / IOR) written
    # onto each wall-object GLB, so the assembled scene shades them correctly
    # (matte fabric curtains, metallic sconces, glass/painted frames).
    from object_placement.wall_mounted.material_properties import run as run_mat
    results["wall_mounted_materials"] = run_mat(output_dir=output_dir)


_run_stage("wall_mounted_materials", _stage_wall_mounted_materials)


def _stage_wall_mounted_placement() -> None:
    from object_placement.wall_mounted.placements.place_objects import (
        run_corner_based as run_place,
    )
    # Composite wall objects over the REFERENCE-textured render so the walls show
    # the real textures (render_ref_texture.png), not the plain floorplan textures
    # that render_room would draw from walls_metadata.json.  This textured base
    # then propagates to the furniture/ceiling composites (which chain off
    # render_objects_placed.png).  Falls back to whatever --base-render gives, or
    # the default plain render if the ref texture isn't present.
    _ref_tex = output_dir / "render_ref_texture.png"
    _wall_base = base_render or (str(_ref_tex) if _ref_tex.exists() else None)
    run_place(output_dir=output_dir, image_path=Path(ref_image),
              use_vlm=not no_vlm, proj_tex_image_path=_wall_base)
    results["wall_mounted_placements_dir"] = str(
        output_dir / "wall_mounted" / "placements"
    )


_run_stage("wall_mounted_placement", _stage_wall_mounted_placement)

# ─────────────────────────────────────────────────────────────────────────────
# Steps 7–11 — Furniture
# ─────────────────────────────────────────────────────────────────────────────

def _stage_segment_furniture() -> None:
    if _unified_seg():
        print("[segment_furniture] using unified scene segmentation")
        results["furniture_dir"] = str(output_dir / "furniture")
        _recover_missed("furniture")
        return
    from object_placement.segmentation_la_sam2 import run as run_seg
    results["furniture_dir"] = str(run_seg(output_dir=output_dir,
                                           image_path=ref_image, domain="furniture",
                                           no_verify=no_vlm))

    _recover_missed("furniture")


_run_stage("segment_furniture", _stage_segment_furniture)


def _stage_inpaint_furniture() -> None:
    from object_placement.furniture.inpaint_furniture import run as run_inpaint
    results["furniture_inpainted_dir"] = str(_inpaint_needed("furniture", run_inpaint))


_run_stage("inpaint_furniture", _stage_inpaint_furniture)


def _stage_furniture_placement_analysis() -> None:
    from object_placement.furniture.object_placement import run as run_analysis
    results["furniture_placement_analysis"] = str(run_analysis(output_dir=output_dir))


_run_stage("furniture_placement_analysis", _stage_furniture_placement_analysis)


def _stage_furniture_object_generation() -> None:
    from object_placement.furniture.object_generation import run as run_object_gen
    results["furniture_objects_dir"] = str(
        run_object_gen(furniture_dir=output_dir / "furniture")
    )
    from object_placement.furniture.inpaint_furniture import run as run_inpaint
    _verify_crops("furniture", run_inpaint, lambda segs: run_object_gen(
        furniture_dir=output_dir / "furniture", indices=[s["index"] for s in segs]))


_run_stage("furniture_object_generation", _stage_furniture_object_generation)


def _stage_furniture_placement() -> None:
    from object_placement.furniture.place_furniture_vggt import run as run_place
    results["furniture_placements_dir"] = str(
        run_place(output_dir=output_dir, use_vlm=not no_vlm,
                  base_image_path=base_render,
                  animate=animate, animate_gif_width=animate_width,
                  animate_frame_ms=animate_frame_ms)
    )


_run_stage("furniture_placement", _stage_furniture_placement)


def _stage_furniture_materials() -> None:
    # POST-placement finishing pass (placement-first is easier to debug): VLM
    # materials (category / roughness / metallic / IOR / transmission) written
    # onto each furniture GLB + physical props (weight / thickness / elasticity)
    # to a sidecar, THEN scene_with_furniture.glb is cheaply re-baked from the
    # saved placement JSON so the assembled scene shades correctly (matte fabric
    # sofas, glossy metal legs, transmissive glass tables).  No placement
    # re-compute — just re-reads the materialled object GLBs + transforms.
    from object_placement.furniture.material_properties import run as run_fmat
    results["furniture_materials"] = run_fmat(output_dir=output_dir,
                                              rebake_scene=True)


_run_stage("furniture_materials", _stage_furniture_materials)


_MISSING_FURN_PROMPT = """\
Image 1 is a real room photo ({w} x {h} pixels). Image 2 is a render of the 3D scene
built from it so far (its camera may differ a little): room shell, wall objects and
FURNITURE only. Small objects on tables (books, bottles, vases, plates, lamps on
tables) are NOT placed yet: ignore them.

The furniture placed in the render, by id:
{placed}

Go through Image 1 and list EVERY piece of furniture you can see in it, one entry
per physical piece (two desks side by side are two entries): tables, desks,
counters, cabinets, floor-standing shelves and bookcases, chairs, stools, sofas,
beds, benches, large plants in floor pots, floor lamps, rugs, appliances.
Do NOT list wall-mounted things (shelves fixed to the wall, boards, pictures,
mirrors, curtains) or ceiling lights: they are handled elsewhere.
For each, give "matches": the id of the placed item above that IS this piece, or
null if no placed item is this piece. Each id can match at most one entry. Match
by what the piece is and where it stands, not by its exact look.

Respond with ONLY a JSON object:
{{"furniture": [{{"type": "short name", "box_px": [x1, y1, x2, y2],
"matches": 3 or null, "description": "colour, material, where it is"}}]}}
with box_px a tight box around the piece in Image 1 pixels."""


def _stage_check_missing_furniture() -> None:
    """Compare the furniture render with the photo; furniture that is absent (or
    under-counted) goes back into scene segmentation as a hint (hinted boxes survive
    the classifier) and the furniture stages run again, reusing every mesh already
    on disk.  Up to SCENEWEAVE_FURN_MISSING_ROUNDS rounds (default 2; 0 = off)."""
    rounds = int(os.environ.get("SCENEWEAVE_FURN_MISSING_ROUNDS", "2"))
    if rounds <= 0 or no_vlm:
        print("[check_missing_furniture] off"); return
    import base64 as _b64, io as _io, re as _re
    from PIL import Image as _Im
    from object_placement.vlm_backend import vlm_post

    def _enc(im):
        im = im.copy(); im.thumbnail((1280, 1280)); b = _io.BytesIO(); im.save(b, "PNG")
        return _b64.b64encode(b.getvalue()).decode()

    fdir = output_dir / "furniture"
    rep_p = fdir / "missing_furniture_report.json"
    hints = []                                   # accumulated over rounds
    for rnd in range(1, rounds + 1):
        render_p = fdir / "render_furniture_placed.png"
        if not render_p.exists():
            print("[check_missing_furniture] no furniture render — skipping"); return
        photo = _Im.open(ref_image).convert("RGB")
        render = _Im.open(render_p).convert("RGB")
        try:
            pl = json.loads((fdir / "furniture_placements.json").read_text())
        except Exception:
            pl = []
        _pl = [e for e in pl if isinstance(e, dict)]
        placed = "\n".join(f"  {i}: {str(e.get('type') or e.get('name') or '?').replace('_', ' ')}"
                            for i, e in enumerate(_pl)) or "  (none)"
        w, h = photo.size
        payload = {"model": "qwen3", "max_tokens": 1200, "messages": [{"role": "user", "content": [
            {"type": "text", "text": _MISSING_FURN_PROMPT.format(w=w, h=h, placed=placed)},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_enc(photo)}"}},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_enc(render)}"}}]}]}
        try:
            r = vlm_post(payload, timeout=300); r.raise_for_status()
            raw = r.json()["choices"][0]["message"]["content"]
            raw = _re.sub(r"<think>[\s\S]*?</think>", "", raw)
            m = _re.search(r"\{[\s\S]*\}", raw)
            listed = (json.loads(m.group()) if m else {}).get("furniture") or []
            used, found = set(), []
            for it in listed:
                if not isinstance(it, dict):
                    continue
                mt = it.get("matches")
                if isinstance(mt, str) and mt.strip().isdigit():
                    mt = int(mt)
                if isinstance(mt, int) and 0 <= mt < len(_pl) and mt not in used:
                    used.add(mt); continue
                found.append(it)                 # no placed item is this piece
            print(f"[check_missing_furniture] photo has {len(listed)} furniture piece(s), "
                  f"{len(used)} matched to placed items")
        except Exception as exc:
            print(f"[check_missing_furniture] VLM check failed ({exc}) — continuing"); return
        new = []
        for it in found:
            if not isinstance(it, dict) or not str(it.get("type", "")).strip():
                continue
            bx = it.get("box_px")
            if not (isinstance(bx, list) and len(bx) == 4):
                bx = None
            else:
                bx = [int(max(0, bx[0])), int(max(0, bx[1])), int(min(w, bx[2])), int(min(h, bx[3]))]
                if bx[2] - bx[0] < 8 or bx[3] - bx[1] < 8:
                    bx = None
            new.append({"type": str(it["type"]).lower().strip(), "domain": "furniture",
                        "box_px": bx, "description": str(it.get("description", ""))})
        rep_p.write_text(json.dumps({"round": rnd, "placed": placed, "missing": new}, indent=2))
        if not new:
            print(f"[check_missing_furniture] round {rnd}: nothing missing"); return
        print(f"[check_missing_furniture] round {rnd}: {len(new)} missing — "
              + "; ".join(f"{m_['type']} {m_['box_px']}" for m_ in new))
        if rnd == rounds and hints:
            print("[check_missing_furniture] still missing after the last round — "
                  "left for the end-of-run check"); return
        hints += new
        hint_p = fdir / "missing_furniture_hints.json"
        prev = os.environ.get("SCENEWEAVE_MISSING_HINTS", "")
        merged = list(hints)
        if prev and Path(prev).exists() and Path(prev) != hint_p:
            try:
                merged += json.loads(Path(prev).read_text()).get("missing") or []
            except Exception:
                pass
        hint_p.write_text(json.dumps({"missing": merged}, indent=2))
        os.environ["SCENEWEAVE_MISSING_HINTS"] = str(hint_p)
        print(f"[check_missing_furniture] re-segmenting with {len(merged)} hint(s), then "
              f"re-running the furniture stages")
        for nm, fn in (("segment_scene", _stage_segment_scene),
                       ("segment_furniture", _stage_segment_furniture),
                       ("inpaint_furniture", _stage_inpaint_furniture),
                       ("furniture_placement_analysis", _stage_furniture_placement_analysis),
                       ("furniture_object_generation", _stage_furniture_object_generation),
                       ("furniture_placement", _stage_furniture_placement),
                       ("furniture_materials", _stage_furniture_materials)):
            _banner(f"{nm} (missing-furniture round {rnd})")
            os.environ["SCENEWEAVE_STAGE"] = nm
            try:
                fn()
            except Exception as exc:
                print(f"[check_missing_furniture] {nm} failed ({exc}) — stopping recovery")
                return


_run_stage("check_missing_furniture", _stage_check_missing_furniture)

# ─────────────────────────────────────────────────────────────────────────────
# Steps 12–16 — Decorations
# ─────────────────────────────────────────────────────────────────────────────

def _stage_detect_missing_decorations() -> None:
    if _unified_seg():
        # decorations were found and tied to their furniture by segment_scene
        print("[detect_missing_decorations] unified segmentation — decorations "
              "already segmented with their supports; skipping")
        return
    from object_placement.decorations.detect_missing_decorations import run as run_detect
    results["decorations_detected"] = str(
        run_detect(output_dir=output_dir, image_path=ref_image)
    )


_run_stage("detect_missing_decorations", _stage_detect_missing_decorations)


def _stage_segment_decorations() -> None:
    if _unified_seg():
        print("[segment_decorations] using unified scene segmentation")
        results["decorations_dir"] = str(output_dir / "decorations")
        return
    from object_placement.segmentation_la_sam2 import run as run_seg
    results["decorations_dir"] = str(run_seg(output_dir=output_dir,
                                             image_path=ref_image, domain="decoration",
                                             no_verify=no_vlm))
    _recover_missed("decoration")


_run_stage("segment_decorations", _stage_segment_decorations)


def _stage_inpaint_decorations() -> None:
    from object_placement.decorations.inpaint_decorations import run as run_inpaint
    results["decorations_inpainted_dir"] = str(_inpaint_needed("decorations", run_inpaint))


_run_stage("inpaint_decorations", _stage_inpaint_decorations)


def _stage_decoration_object_generation() -> None:
    from object_placement.decorations.generate_decoration_3d import run as run_3d
    results["decoration_objects_dir"] = str(
        run_3d(output_dir=output_dir)
    )
    from object_placement.decorations.inpaint_decorations import run as run_inpaint
    _verify_crops("decorations", run_inpaint, lambda segs: run_3d(
        output_dir=output_dir, indices=[s["seg_index"] for s in segs]))


_run_stage("decoration_object_generation", _stage_decoration_object_generation)


def _stage_place_decorations() -> None:
    from object_placement.decorations.place_decorations import run as run_place
    results["decoration_placements_dir"] = str(
        run_place(output_dir=output_dir, use_vlm=not no_vlm)
    )


_run_stage("place_decorations", _stage_place_decorations)


def _stage_decoration_materials() -> None:
    # POST-placement finishing pass (mirrors furniture_materials): VLM materials
    # written onto each decoration GLB (matte fabric pillows, paper books,
    # ceramic bowl, glass lantern), then scene_with_decoration.glb is re-baked
    # from the saved decoration placement JSON — no re-placement.
    from object_placement.decorations.material_properties import run as run_dmat
    results["decoration_materials"] = run_dmat(output_dir=output_dir,
                                               rebake_scene=True)


_run_stage("decoration_materials", _stage_decoration_materials)

# ─────────────────────────────────────────────────────────────────────────────
# Ceiling fixtures — pendant lights / chandeliers / ceiling fans
#   Mirrors the wall-mounted path (segment → inpaint → reconstruct → place) but
#   anchors each fixture to the ceiling plane and composites over the furnished
#   render.  Runs LAST (after furniture + decorations) so the ceiling base render
#   includes decorations and the pendant hangs over the fully-placed scene.
# ─────────────────────────────────────────────────────────────────────────────

def _stage_segment_ceiling_objects() -> None:
    if _unified_seg():
        print("[segment_ceiling_objects] using unified scene segmentation")
        results["ceiling_dir"] = str(output_dir / "ceiling" / "segmented")
        return
    from object_placement.ceiling.segment_ceiling_objects import run as run_seg
    results["ceiling_dir"] = str(run_seg(output_dir=output_dir, image_path=ref_image))


_run_stage("segment_ceiling_objects", _stage_segment_ceiling_objects)


def _stage_inpaint_ceiling_objects() -> None:
    from object_placement.ceiling.inpaint_ceiling_objects import run as run_inpaint
    results["ceiling_inpainted_dir"] = str(_inpaint_needed("ceiling", run_inpaint))


_run_stage("inpaint_ceiling_objects", _stage_inpaint_ceiling_objects)


def _stage_ceiling_object_generation() -> None:
    # Reuse the wall-mounted Hunyuan3D generator — it is generic over the
    # folder it's pointed at (reads segment_results.json + inpainted/ → objects/).
    from object_placement.wall_mounted.object_generation import run as run_object_gen
    results["ceiling_objects_dir"] = str(
        run_object_gen(wall_mounted_dir=output_dir / "ceiling")
    )
    from object_placement.ceiling.inpaint_ceiling_objects import run as run_inpaint
    _verify_crops("ceiling", run_inpaint, lambda segs: run_object_gen(
        wall_mounted_dir=output_dir / "ceiling",
        types=sorted({s.get("type", "other") for s in segs})))


_run_stage("ceiling_object_generation", _stage_ceiling_object_generation)


def _stage_ceiling_materials() -> None:
    # VLM materials onto each ceiling fixture GLB (glossy metal track light,
    # glass diffuser) BEFORE placement, so the ceiling composite shades it
    # correctly.  Texture is already baked from the inpaint; this adds the PBR
    # factors (metallic/roughness/IOR/transmission).
    from object_placement.ceiling.material_properties import run as run_cmat
    results["ceiling_materials"] = run_cmat(output_dir=output_dir)


_run_stage("ceiling_materials", _stage_ceiling_materials)


def _stage_ceiling_placement() -> None:
    from object_placement.ceiling.place_ceiling_objects import run as run_place
    results["ceiling_placements_dir"] = str(
        run_place(output_dir=output_dir, image_path=ref_image,
                  use_vlm=not no_vlm, base_image_path=base_render)
    )


_run_stage("ceiling_placement", _stage_ceiling_placement)

# ─────────────────────────────────────────────────────────────────────────────
# Step 17 — Lighting
# ─────────────────────────────────────────────────────────────────────────────

def _stage_lighting() -> None:
    from lighting_module.pipeline import run as run_lighting
    results["lightings_dir"] = str(
        run_lighting(output_dir=output_dir, image_path=ref_image)
    )
    # The Cycles render is part of the lighting phase: bake the carpet (2D
    # overlay → floor quad) so the rug appears in the path-traced scene, then
    # render with Blender.  Skipped gracefully if Blender isn't available.
    try:
        import subprocess as _sp, sys as _sys
        _sp.run([_sys.executable, "lighting_module/bake_carpet.py", "--scene",
                 str(output_dir)], check=False)
    except Exception as _e:
        print(f"[lighting] carpet bake skipped: {_e}")
    try:
        from lighting_module import render_blender
        out_png = render_blender.render(output_dir)
        results["render_blender"] = str(out_png)
        print(f"[lighting] Blender Cycles render → {out_png}")
    except Exception as _e:
        print(f"[lighting] Blender render skipped: {_e}")


_run_stage("lighting", _stage_lighting)

# ─────────────────────────────────────────────────────────────────────────────
# Final — assemble the whole scene into one textured GLB
#   Merges the textured room shell (walls/floor/ceiling) with every placed
#   object scene (furniture / ceiling / wall-mounted) into scene_full.glb.
# ─────────────────────────────────────────────────────────────────────────────

def _stage_assemble_scene() -> None:
    from object_placement.assemble_scene_glb import run as run_assemble
    results["scene_full_glb"] = str(run_assemble(output_dir=output_dir))


_run_stage("assemble_scene", _stage_assemble_scene)


# ─────────────────────────────────────────────────────────────────────────────
# Final — whole-scene completeness audit (all object types)
# ─────────────────────────────────────────────────────────────────────────────

def _stage_check_missing() -> None:
    """Compare the finished scene against the reference and recover anything
    still absent, of any type.

    Report-only by default (SCENEWEAVE_CHECK_MISSING=report): it lists what is
    missing and writes missing_report.json, without generating meshes.  Set
    SCENEWEAVE_CHECK_MISSING=recover to go on and segment/generate/place them,
    which needs the Hunyuan server.
    """
    mode = os.environ.get("SCENEWEAVE_CHECK_MISSING", "report").lower()
    if mode in ("0", "off", "skip"):
        print("[check_missing] disabled (SCENEWEAVE_CHECK_MISSING=off)")
        return
    from object_placement.missing_items import place_missing_items as _pmi
    from PIL import Image as _Im

    # Use the module's own resolver so this agrees with what the recovery path
    # would load — falling back to --image would diverge on a --rerun-dir.
    try:
        ref = _pmi._resolve_ref_photo(output_dir, _pmi._load_camera(output_dir))
    except Exception as _re:
        print(f"[check_missing] could not resolve reference ({_re}) — "
              f"using {ref_image}")
        ref = Path(ref_image)
    render = None
    for cand in ("lightings/render_blender.png",
                 "decorations/placements/render_decorations_placed.png",
                 "furniture/render_furniture_placed.png"):
        if (output_dir / cand).exists():
            render = output_dir / cand
            break
    if render is None:
        print("[check_missing] no scene render to compare against — skipping")
        return
    print(f"[check_missing] comparing {Path(ref).name} against {render.name}")
    found = _pmi._vlm_detect_missing(_Im.open(ref).convert("RGB"),
                                     _Im.open(render).convert("RGB"),
                                     _pmi._placed_categories(output_dir))
    report = {"render": str(render), "missing": found}
    (output_dir / "missing_report.json").write_text(
        __import__("json").dumps(report, indent=2))
    if not found:
        print("[check_missing] nothing missing — scene matches the reference")
        return
    print(f"[check_missing] ⚠ {len(found)} object(s) in the photo are absent "
          f"from the scene:")
    for m in found:
        print(f"    {m['type']:<18} ({m.get('domain')}) "
              f"box={m.get('box_px')} conf={m.get('confidence', 0):.2f} "
              f"— {m.get('description', '')[:70]}")
    results["missing_report"] = str(output_dir / "missing_report.json")
    if mode == "recover":
        print("[check_missing] recovering …")
        _pmi.run(output_dir=output_dir, missing_types=None)


_run_stage("check_missing", _stage_check_missing)

# ─────────────────────────────────────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────────────────────────────────────

_ok      = [n for n, v in stage_outcomes.items() if v == "ok"]
_failed  = [(n, v) for n, v in stage_outcomes.items() if v.startswith("failed")]
_skipped = [(n, v) for n, v in stage_outcomes.items()
            if v.startswith("skipped") and v != "skipped:not-requested"]

print("\n" + "═" * 70)
if _failed or _skipped:
    # NOT "COMPLETE": reaching the last stage is not the same as succeeding.
    # Without this a batch of scenes reports success while stages fail inside,
    # and the only trace is a line buried in a per-scene log.
    print(f"  PIPELINE FINISHED WITH PROBLEMS — "
          f"{len(_ok)} ok, {len(_failed)} failed, {len(_skipped)} skipped")
else:
    print("  PIPELINE COMPLETE")
print("═" * 70)
print(f"  output_dir : {output_dir}")
for _n, _v in _failed:
    print(f"  ✗ FAILED  {_n}: {_v.split(':', 1)[1][:110]}")
for _n, _v in _skipped:
    print(f"  ⊘ SKIPPED {_n}: {_v.split(':', 1)[1][:110]}")
for k, v in results.items():
    if k != "analysis":
        print(f"  {k}: {v}")
try:
    (output_dir / "stage_outcomes.json").write_text(
        __import__("json").dumps(stage_outcomes, indent=2))
except Exception:
    pass
if _failed:
    # Non-zero exit so a batch driver can tell a broken scene from a good one.
    # Set SCENEWEAVE_TOLERATE_STAGE_FAILURE=1 to keep the old always-zero exit.
    if os.environ.get("SCENEWEAVE_TOLERATE_STAGE_FAILURE") != "1":
        raise SystemExit(1)
