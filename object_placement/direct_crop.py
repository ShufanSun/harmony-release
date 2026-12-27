"""Give Hunyuan3D the masked crop directly; inpaint only when the crop needs it.

Qwen image-edit inpainting costs ~2.5 min per object, and for an object the
photo shows whole it buys nothing: a fully visible armchair can come back
from Qwen essentially unchanged.  It matters when the object is incomplete in
the photo: e.g. a sofa cut by the side table in front of it and by the
image edge, so its crop alone would give Hunyuan half a sofa.

So, per segment:
  * prepare(): before a domain's inpaint stage, ONE VLM call sees every crop of
    the domain on a numbered sheet and says which objects are shown whole (not
    cut by the frame, not partly hidden by something in front, no holes).
    Those get their crop copied in as the "inpainted" image
    (seg["inpaint_source"] = "crop"); the rest are inpainted as before.  Every
    downstream reader of inpaint_file keeps working unchanged.
  * verify(): after the domain's generation stage, ONE VLM call sees each crop
    beside a render of the mesh Hunyuan made from it; a missing mesh or a
    rejected one is inpainted for real and regenerated.

A geometric "does the outline touch a neighbour" test was tried first and does
not work: a decoration always touches the furniture it stands on (scored 1.0)
while the sofa cut by the side table scored 0.07; touching is not hiding.

SCENEWEAVE_DIRECT_CROP selects the mode:
  0   (default) inpaint everything: the original pipeline.
  1   the VLM decides per object as described above; a failed VLM call means
      the affected objects are inpainted.
  all every object is generated from its segmentation crop first (no whole-object
      check); a mesh Hunyuan cannot make (404) or one the crop|mesh VLM check
      rejects is inpainted with the prompt weighted up and regenerated.  For test
      runs while the image-edit API is unavailable.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from object_placement.object_traits import any_trait


def _always_inpaint(typ: str) -> bool:
    """Inpainting does more than completion for wall openings and framed art/mirrors
    (perspective-rectified planes built from the inpaint, glass kept see-through) and
    floor coverings (quads).  None of them goes through Hunyuan."""
    return any_trait(typ, "wall_opening", "framed_art", "floor_covering")


_DOMAINS = ("wall_mounted", "furniture", "decorations", "ceiling")


def mode() -> str:
    return os.environ.get("SCENEWEAVE_DIRECT_CROP", "0").strip().lower()


def enabled() -> bool:
    return mode() != "0"


def _idx(seg):
    return int(seg["seg_index"] if "seg_index" in seg else seg["index"])


def _sheet(tiles, cols=4, size=320):
    """Numbered contact sheet: tiles = [(n, [PIL, ...])]; each entry one cell."""
    from PIL import ImageDraw, ImageFont
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 30)
    except Exception:
        font = ImageFont.load_default()
    per = max(len(ims) for _, ims in tiles)
    cw = size * per + 8 * (per - 1)
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * (cw + 16), rows * (size + 16)), "white")
    for k, (n, ims) in enumerate(tiles):
        x0, y0 = (k % cols) * (cw + 16), (k // cols) * (size + 16)
        for j, im in enumerate(ims):
            im = im.convert("RGB"); im.thumbnail((size, size))
            sheet.paste(im, (x0 + j * (size + 8), y0))
        d = ImageDraw.Draw(sheet)
        d.rectangle([x0, y0, x0 + 44, y0 + 38], fill=(255, 220, 0))
        d.text((x0 + 6, y0 + 2), str(n), fill="black", font=font)
    return sheet


def _vlm_list(prompt, img, tag):
    import base64, io, re
    try:
        from object_placement.vlm_backend import vlm_post
        buf = io.BytesIO(); img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode()
        r = vlm_post({"model": "qwen3", "max_tokens": 2500, "messages": [{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}]}]},
            timeout=600)
        r.raise_for_status()
        raw = re.sub(r"<think>[\s\S]*?</think>", "", r.json()["choices"][0]["message"]["content"])
        m = re.search(r"\[[\s\S]*\]", raw)
        return {int(e["i"]): e for e in json.loads(m.group())} if m else None
    except Exception as e:
        print(f"[direct_crop] {tag}: VLM call failed ({type(e).__name__}: {e}) — inpainting instead")
        return None


_WHOLE = """Each numbered cell is one object cut out of a room photo (grey = removed background),
followed by the same object's location in the full photo.  The cut-out will be turned
directly into a 3D model, so it must show the WHOLE object.
For EACH number answer whether the cut-out shows the object complete: false if part of it
is cut off by the photo's edge, hidden behind something in front of it (a gap, a missing
leg/arm/corner, a hole where another object was), or blurred beyond recognition.  Parts of
the object simply facing away from the camera do not count.
Respond with ONLY a JSON array: [{"i": 0, "whole": true}, {"i": 1, "whole": false, "why": "..."}]"""

_MESH = """Each numbered cell shows an object cut out of a room photo (left) and the 3D model
generated from it (right).  For EACH number: is the model a usable, complete 3D version of
that object (right kind of object, plausible shape and proportions, not a flat slab, not a
fragment, no floor plate or background attached)?
Respond with ONLY a JSON array: [{"i": 0, "ok": true}, {"i": 1, "ok": false, "why": "..."}]"""


def _location(run_dir: Path, seg_dir: Path, seg: dict):
    """The full photo, with this object's mask outlined, small."""
    photo = next(iter(sorted(run_dir.glob("*.png"))), None)
    for cand in (run_dir / f"{run_dir.name}.png",):
        if cand.exists():
            photo = cand
    if photo is None or not seg.get("mask_file"):
        return None
    try:
        im = Image.open(photo).convert("RGB")
        m = np.asarray(Image.open(seg_dir / seg["mask_file"]).convert("RGBA"))
        m = m[..., 3] > 127 if (m[..., 3] < 255).any() else m[..., :3].max(-1) > 0
        if m.shape[:2] != (im.height, im.width):
            return im
        a = np.asarray(im).astype(np.float32)
        a[~m] *= 0.35
        return Image.fromarray(a.astype(np.uint8))
    except Exception:
        return None


def prepare(run_dir: str | Path, domain: str) -> list[int] | None:
    """Copy clean crops in as inpaint images. Returns the indices still to
    inpaint, or None when the switch is off (inpaint everything)."""
    if not enabled():
        return None
    run_dir = Path(run_dir)
    ddir = run_dir / domain
    res_p = ddir / "segment_results.json"
    data = json.load(open(res_p))
    inp = ddir / "inpainted"
    inp.mkdir(parents=True, exist_ok=True)
    need, cand = [], []
    for seg in data.get("segments", []):
        i = _idx(seg)
        typ = str(seg.get("type") or seg.get("phrase") or "object")
        if seg.get("inpaint_source") == "inpaint" or (
                seg.get("inpaint_file") and (inp / seg["inpaint_file"]).exists()
                and seg.get("inpaint_source") != "crop"):
            continue                                    # already inpainted for real
        canvas = seg.get("canvas_file")
        if mode() == "all":
            # Reuse a real inpaint already on disk (made before inpainting was
            # switched off) rather than the crop; drop a mesh that was built from
            # the crop so it is regenerated from the inpaint.
            # match number AND name: a re-segmented scene renumbers its objects (e.g. a
            # toilet became #9 and picked up inpaint_09_potted_plant.png)
            _slug = "".join(c if c.isalnum() else "_" for c in typ).strip("_")
            real = [p for p in sorted(inp.glob(f"inpaint_{i:02d}_*.png"))
                    if p.stem[len(f"inpaint_{i:02d}_"):].lower() in (_slug.lower(), typ.lower().replace(" ", "_"))]
            if real:
                if seg.get("inpaint_file") != real[0].name:
                    for g in (seg.get("glb_file"),):
                        for base in (ddir, run_dir):
                            if g and (base / g).exists():
                                (base / g).rename((base / g).with_suffix(".from_crop.glb"))
                                print(f"   [direct_crop] {i:02d} {typ}: mesh was from the crop — rebuilding from the inpaint")
                    seg.pop("glb_file", None)
                seg["inpaint_file"] = real[0].name
                seg["inpaint_source"] = "inpaint"
                seg["inpaint_reused"] = True      # verify() checks its mesh against the photo crop
                print(f"   [direct_crop] {i:02d} {typ}: reusing existing inpaint {real[0].name}")
                continue
            if canvas and (ddir / "segmented" / canvas).exists():
                name = f"crop_{i:02d}_{''.join(c if c.isalnum() else '_' for c in typ)}.png"
                shutil.copy(ddir / "segmented" / canvas, inp / name)
                seg["inpaint_file"] = name
                seg["inpaint_source"] = "crop"
                print(f"   [direct_crop] {i:02d} {typ}: crop straight to Hunyuan (no inpainting)")
            else:
                print(f"   [direct_crop] {i:02d} {typ}: no crop image — left out")
            continue
        if (not canvas or not (ddir / "segmented" / canvas).exists() or seg.get("sam_failed")
                or _always_inpaint(typ)
                or float(seg.get("coverage", 1.0) or 1.0) < 0.002):
            need.append(i); continue
        cand.append(seg)
    verdict = {}
    if cand:
        tiles = []
        for seg in cand:
            ims = [Image.open(ddir / "segmented" / seg["canvas_file"])]
            loc = _location(run_dir, ddir / "segmented", seg)
            if loc is not None:
                ims.append(loc)
            tiles.append((_idx(seg), ims))
        sheet = _sheet(tiles, cols=3)
        sheet.save(ddir / "direct_crop_whole_sheet.png")
        verdict = _vlm_list(_WHOLE, sheet, f"{domain} whole-object check") or {}
    for seg in cand:
        i = _idx(seg)
        typ = str(seg.get("type") or seg.get("phrase") or "object")
        v = verdict.get(i)
        if not v or not v.get("whole"):
            why = (v or {}).get("why", "no verdict")
            print(f"   [direct_crop] {i:02d} {typ}: not whole in the photo ({why}) → inpaint")
            need.append(i); continue
        name = f"crop_{i:02d}_{''.join(c if c.isalnum() else '_' for c in typ)}.png"
        shutil.copy(ddir / "segmented" / seg["canvas_file"], inp / name)
        seg["inpaint_file"] = name
        seg["inpaint_source"] = "crop"
        print(f"   [direct_crop] {i:02d} {typ}: whole in the photo → crop straight to Hunyuan")
    json.dump(data, open(res_p, "w"), indent=2)
    print(f"[direct_crop:{domain}] {len(data.get('segments', [])) - len(need)} from the crop, "
          f"{len(need)} to inpaint")
    return need


def _glb_for(run_dir: Path, domain: str, seg: dict) -> Path | None:
    g = seg.get("glb_file")
    if not g:
        return None
    for base in (run_dir / domain, run_dir):
        if (base / g).exists():
            return base / g
    return None


def verify(run_dir: str | Path, domain: str, run_inpaint, regenerate) -> None:
    """Check every crop-built mesh; inpaint + regenerate the failures.

    run_inpaint(indices) inpaints those segments for real; regenerate(segs)
    rebuilds the meshes of those segments (their old GLB already removed).
    """
    if mode() not in ("1", "all"):
        return                      # "0": nothing was built from crops
    if os.environ.get("SCENEWEAVE_PROXY_MESH") == "1":
        return                      # coarse stand-ins: judging them against the photo is moot
    from object_placement.furniture.object_generation import _render_glb_preview
    run_dir = Path(run_dir)
    ddir = run_dir / domain
    res_p = ddir / "segment_results.json"
    data = json.load(open(res_p))
    bad, tiles, built = [], [], []
    for seg in data.get("segments", []):
        # crop-built meshes, and meshes from a REUSED old inpaint (an old edit can be
        # garbage: the living room's side cabinet inpaint was a grey diagonal strip and
        # its mesh a featureless white cube)
        reused = bool(seg.get("inpaint_reused"))
        if seg.get("inpaint_source") != "crop" and not reused:
            continue
        i = _idx(seg)
        typ = str(seg.get("type") or seg.get("phrase") or "object")
        glb = _glb_for(run_dir, domain, seg)
        prev = _render_glb_preview(glb) if glb is not None else None
        if prev is None:
            print(f"   [direct_crop] {i:02d} {typ}: no mesh from the crop → inpaint")
            bad.append(seg); continue
        prev.save(glb.with_suffix(".crop_preview.png"))
        _ref = ddir / "inpainted" / seg["inpaint_file"]
        if reused:   # judge against the photo crop, not against the old edit
            _cv = seg.get("canvas_file")
            if _cv and (ddir / "segmented" / _cv).exists():
                _ref = ddir / "segmented" / _cv
        tiles.append((i, [Image.open(_ref), prev]))
        built.append((seg, glb))
    if tiles:
        sheet = _sheet(tiles, cols=3)
        sheet.save(ddir / "direct_crop_mesh_sheet.png")
        verdict = _vlm_list(_MESH, sheet, f"{domain} mesh check")
        for seg, glb in built:
            i = _idx(seg)
            typ = str(seg.get("type") or seg.get("phrase") or "object")
            v = (verdict or {}).get(i)
            if verdict is None or not v or v.get("ok", True):
                # no verdict → keep the mesh (it exists and Hunyuan accepted the crop)
                print(f"   [direct_crop] {i:02d} {typ}: {'reused-inpaint' if seg.get('inpaint_reused') else 'crop'} mesh kept")
                continue
            print(f"   [direct_crop] {i:02d} {typ}: crop mesh rejected "
                  f"({str(v.get('why', ''))[:120]}) → inpaint")
            glb.rename(glb.with_suffix(".crop_rejected.glb"))
            bad.append(seg)
    if not bad:
        return
    idxs = [_idx(s) for s in bad]
    for seg in bad:                         # make the real inpaint run, not reuse
        (ddir / "inpainted" / seg["inpaint_file"]).unlink(missing_ok=True)
        seg.pop("inpaint_file", None); seg.pop("glb_file", None)
        seg["inpaint_source"] = "inpaint"
        if mode() == "all":
            # no-inpaint mode: only a failed crop is inpainted, prompt weighted up
            seg["inpaint_text_driven"] = True
    json.dump(data, open(res_p, "w"), indent=2)
    run_inpaint(idxs)
    data = json.load(open(res_p))
    regenerate([s for s in data["segments"] if _idx(s) in idxs])


def mark_text_driven(domain_dir, idx: int) -> None:
    """Hunyuan could not mesh this crop (empty volume → 404).  Even in no-inpaint
    mode that object is then inpainted, with the text prompt weighted up
    (cfg >= 7 / text-reconstruct), so the edit rebuilds a complete object instead
    of copying the blurry or fragmented crop.  The caller runs the inpaint."""
    ddir = Path(domain_dir)
    p = ddir / "segment_results.json"
    data = json.load(open(p))
    for seg in data.get("segments", []):
        if _idx(seg) == int(idx):
            seg["inpaint_text_driven"] = True
            seg["inpaint_source"] = "inpaint"
            f = seg.get("inpaint_file")
            if f and f.startswith("crop_"):
                (ddir / "inpainted" / f).unlink(missing_ok=True)
                seg.pop("inpaint_file", None)
    json.dump(data, open(p, "w"), indent=2)
    print(f"  [direct_crop] unmeshable crop — inpainting idx={idx} with the prompt weighted up")
