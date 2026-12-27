"""VLM check of candidate cameras (refined, VGGT box-fit, Stage 1): do the walls land where the photo shows them?

Stage 2 refines the Stage-1 VLM camera geometrically (VGGT Manhattan box →
mesh-corner pins).  When the VGGT anchors are wrong that refinement can turn
a well-framed camera into a badly wrong one, and no later stage looks at the
camera again: every object is then placed and sized through it.

Stage 1 already described what is on each wall (camera.json wall_context,
e.g. left = "double vanity with two mirrors", back = "curtain over a window,
dark console below").  For each candidate camera (refined, Stage 1) this
renders the room shell with every surface in its own flat colour, blends it
over the photo and writes the surface's name on its region.  The VLM then
checks, wall by wall, whether the photo content under each label matches that
wall's description — a camera that is yawed onto the wrong corner puts the
"left" label on the back wall's curtain, a too-low ceiling puts "ceiling" over
the walls, and so on.

If the VLM clearly prefers the Stage-1 camera, camera_vggt.json is replaced by
it and marked ``_floor_first_vlm_fallback`` so the ceiling refine (Stage 2.5)
does not re-solve the ceiling from the rejected anchors.

SCENEWEAVE_CAMERA_VLM_CHECK=0 disables it.
"""
from __future__ import annotations
import math

import base64
import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

_MARGIN = 2          # score gap (0-10) needed to overrule the refinement

_PALETTE = {          # flat colours of the labelled surface map
    "left":    (230, 50, 50),
    "back":    (40, 190, 60),
    "right":   (50, 110, 240),
    "front":   (240, 220, 40),
    "floor":   (240, 140, 20),
    "ceiling": (190, 70, 220),
}


def _fwd(cam: dict) -> np.ndarray:
    v = np.asarray(cam["look_at_m"], float) - np.asarray(cam["position_m"], float)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else v


def cameras_differ(a: dict, b: dict) -> bool:
    ang = float(np.degrees(np.arccos(np.clip(_fwd(a) @ _fwd(b), -1.0, 1.0))))
    dpos = float(np.linalg.norm(np.asarray(a["position_m"], float)
                                - np.asarray(b["position_m"], float)))
    dfov = abs(float(a.get("hfov_deg", 70)) - float(b.get("hfov_deg", 70)))
    return ang > 3.0 or dpos > 0.15 or dfov > 2.0


def _font(size: int):
    for f in ("DejaVuSans-Bold.ttf", "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except Exception:  # noqa: BLE001
            pass
    try:
        return ImageFont.load_default(size=size)
    except Exception:  # noqa: BLE001
        return ImageFont.load_default()


def _label_textures(tmp: Path) -> Path:
    """A texture dir whose walls_metadata.json gives every surface a flat colour."""
    tmp.mkdir(parents=True, exist_ok=True)
    meta = {}
    for o, rgb in _PALETTE.items():
        p = tmp / f"lbl_{o}.png"
        Image.new("RGB", (16, 16), rgb).save(p)
        meta[o] = {"texture_path": str(p), "tile_size_m": 1.0}
    (tmp / "walls_metadata.json").write_text(json.dumps(meta))
    return tmp


def _labelled_overlay(photo: Image.Image, seg_render: Path, out_path: Path) -> list[str]:
    """Blend the surface map over the photo, outline regions, write their names.
    Returns the surfaces visible (>1.5% of the frame)."""
    seg = np.asarray(Image.open(seg_render).convert("RGB").resize(photo.size), np.float32)
    names = list(_PALETTE)
    pal = np.array([_PALETTE[n] for n in names], np.float32)
    # classify by chroma so render shading does not matter
    segn = seg / (seg.sum(-1, keepdims=True) + 1e-6)
    paln = pal / pal.sum(-1, keepdims=True)
    d = ((segn[:, :, None, :] - paln[None, None]) ** 2).sum(-1)
    cls = d.argmin(-1)
    dark = seg.max(-1) < 45                       # background / outside the room
    cls[dark] = -1
    colour = np.zeros_like(seg)
    for i in range(len(names)):
        colour[cls == i] = pal[i]
    colour[dark] = (0, 0, 0)
    ph = np.asarray(photo, np.float32)
    blend = np.where(dark[..., None], ph * 0.35, ph * 0.55 + colour * 0.45)
    edge = np.zeros(cls.shape, bool)
    edge[:-1] |= cls[:-1] != cls[1:]
    edge[:, :-1] |= cls[:, :-1] != cls[:, 1:]
    edge = edge | np.roll(edge, 1, 0) | np.roll(edge, 1, 1)
    blend[edge] = (255, 255, 255)
    img = Image.fromarray(blend.clip(0, 255).astype(np.uint8))
    dr = ImageDraw.Draw(img)
    font = _font(max(18, photo.size[0] // 28))
    visible = []
    H, W = cls.shape
    for i, n in enumerate(names):
        ys, xs = np.nonzero(cls == i)
        if len(xs) < 0.015 * H * W:
            continue
        visible.append(n)
        x, y = int(np.median(xs)), int(np.median(ys))
        txt = n.upper()
        bb = dr.textbbox((x, y), txt, font=font, anchor="mm")
        dr.rectangle([bb[0] - 6, bb[1] - 4, bb[2] + 6, bb[3] + 4], fill=(0, 0, 0))
        dr.text((x, y), txt, fill=tuple(int(c) for c in pal[i]), font=font, anchor="mm")
    if dark.mean() > 0.015:
        visible.append("outside-room (black)")
    img.save(out_path)
    return visible


def _b64(p: Path) -> str:
    return base64.b64encode(p.read_bytes()).decode("ascii")


def _b64_small(p: Path) -> str:
    """The photo / overlay, long side capped at SCENEWEAVE_CAMCHECK_MAX_PX (default 768).

    The check only reads which coloured label sits on which part of the photo and
    whether the white edge lines follow its corners, and its answer carries no pixel
    coordinates that are used, so full resolution (1296x968 and up, ~1.6k image tokens
    each, 4-5 images a round) buys nothing.  0 sends the files unchanged."""
    import io, os
    cap = int(os.environ.get("SCENEWEAVE_CAMCHECK_MAX_PX", "768") or 0)
    im = Image.open(p)
    if cap <= 0 or max(im.size) <= cap:
        return _b64(p)
    im = im.convert("RGB")
    s = cap / max(im.size)
    im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    buf = io.BytesIO(); im.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _wall_descriptions(cam: dict) -> str:
    lines = []
    for o, w in (cam.get("wall_context") or {}).items():
        s = (w or {}).get("surface", "")
        if s:
            lines.append(f"- {o.upper()} wall: {s}")
    return "\n".join(lines) or "- (no per-wall descriptions available)"


_PROMPT = """You are checking the CAMERA of a 3D reconstruction of the room in Image 1 (the real photo).

The reconstruction is a box room. Images {img_list} show the photo with the reconstructed room's surfaces,
as seen from {n} candidate cameras ({cand_list}), painted over it in flat colours and labelled:
LEFT wall = red, BACK wall = green, RIGHT wall = blue, FRONT wall = yellow, FLOOR = orange, CEILING = purple;
darkened areas = outside the reconstructed room (a sign of a wrong camera). White lines are the room's edges.

What is on each wall in the real room (from an earlier analysis of the photo):
{walls}

For each candidate, check every labelled surface: does the photo content under that label belong to that surface?
(e.g. the objects described for the LEFT wall should be under the red LEFT region; the photo's floor under FLOOR;
the photo's ceiling under CEILING; the room edges should follow the photo's wall corners and floor/ceiling lines.)

Answer with raw JSON only, one entry per candidate:
{{{json_keys},
 "better": {better_opts},
 "reason": "<one sentence>"}}
where each candidate entry is {{"left": true|false|null, "back": true|false|null, "right": true|false|null, "floor": true|false|null, "ceiling": true|false|null, "edges": true|false, "wrong": {{"<label>": "<what the photo really shows under it>"}}, "score": <0-10, 10 = every label and edge sits on the right part of the photo>}}.
"edges" = do the white room-edge lines follow the photo's real wall corners and wall/floor and wall/ceiling lines?
Furniture standing against a wall must be INSIDE the room: a wall/floor line may pass BEHIND it but must not cut
through it (e.g. a side wall's floor line running through a bathtub or a sofa means the room is too narrow), and a
wall/floor line must not run across open floor the photo shows in front of the wall. If edges is false, add
"edges": "<which line is off and how, e.g. right floor line cuts through the bathtub>" to "wrong".
Use null for a surface that is not labelled in that image. In "wrong", list ONLY the labels you marked false, and say
what the photo shows under each one, using one of: "left wall", "back wall", "right wall", "floor", "ceiling",
"furniture", "outside the room" (e.g. {{"back": "left wall"}} if the BACK label covers the photo's left wall;
{{"ceiling": "back wall"}} if the photo shows no ceiling where CEILING is painted)."""


def _ask(photo: Path, overlays: list[Path], walls: str) -> dict | None:
    from object_placement.vlm_backend import vlm_post
    letters = [chr(ord("A") + i) for i in range(len(overlays))]
    content = [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_b64_small(p)}"}}
               for p in [photo] + list(overlays)]
    text = _PROMPT.format(
        img_list=", ".join(str(i + 2) for i in range(len(overlays))),
        n=len(overlays),
        cand_list=", ".join(f"{L} = Image {i + 2}" for i, L in enumerate(letters)),
        walls=walls,
        json_keys=", ".join(f'"{L}": {{...}}' for L in letters),
        better_opts=" | ".join(f'"{L}"' for L in letters) + ' | "same"')
    content.append({"type": "text", "text": text})
    payload = {"model": "qwen3", "max_tokens": 1000,
               "messages": [{"role": "user", "content": content}]}
    try:
        r = vlm_post(payload, timeout=180)
        r.raise_for_status()
        raw = r.json()["choices"][0]["message"]["content"]
        raw = re.sub(r"<think>[\s\S]*?</think>", "", raw, flags=re.I).strip()
        m = re.search(r"\{[\s\S]*\}", raw)
        return json.loads(m.group(0)) if m else None
    except Exception as e:  # noqa: BLE001
        print(f"[cam_check] VLM call failed ({e}) — keeping the refined camera")
        return None


_BOXFIT_MAX_RMS = 12.0     # px at the photo's resolution


def _mesh_for(cam: dict, mesh: Path, d: Path) -> Path:
    """The wall mesh as this candidate sees it: a box-fit camera comes with its own
    back-wall width (and possibly a raised ceiling), so render it on a scaled copy."""
    bfm = cam.get("_boxfit") or cam.get("_blend") or {}
    w, h = bfm.get("room_width_m"), bfm.get("room_height_m") or cam.get("_room_height_m")
    if not w and not h:
        return mesh
    import shutil
    from floorplan.vggt_estimates.boxfit_camera import apply_room_width, apply_room_height
    d.mkdir(parents=True, exist_ok=True)
    for f in mesh.parent.glob("*.mtl"):
        shutil.copy(f, d / f.name)
    shutil.copy(mesh, d / "walls.obj")
    if w:
        apply_room_width(d, float(w), verbose=False)
    if h:
        apply_room_height(d, float(h), verbose=False)
    return d / "walls.obj"


def _dims(cam: dict, lo, hi) -> tuple[float, float]:
    """(room width, room height) this candidate renders with."""
    bfm = cam.get("_boxfit") or cam.get("_blend") or {}
    w = bfm.get("room_width_m") or float(hi[0] - lo[0])
    h = bfm.get("room_height_m") or cam.get("_room_height_m") or float(hi[1] - lo[1])
    return float(w), float(h)


def _blend(a: dict, b: dict, t: float, mesh: Path) -> dict:
    """A camera + room between candidates a (t=0) and b (t=1).

    Used when the VLM says the best camera's side floor lines are off and a rival errs
    the other way (e.g. Stage 1's 3.2 m room at 70° had 'too-shallow side
    floor lines', the box fit's 1.76 m room at 44° 'cuts through the vanity and the
    bathtub, too narrow').  The true room is in between, and neither camera nor any
    single-complaint fix of either reaches it.  Everything is interpolated together:
    room width, room height, FOV, camera height/depth, view direction; the lateral
    position is interpolated as a fraction of the room width (walls.obj is scaled from
    its x-min, so that fraction is what the two cameras share)."""
    from floorplan.vggt_estimates.boxfit_camera import _mesh_bounds
    lo, hi = _mesh_bounds(mesh)
    x0 = float(lo[0])
    (wa, ha), (wb, hb) = _dims(a, lo, hi), _dims(b, lo, hi)
    w, h = wa + t * (wb - wa), ha + t * (hb - ha)
    pa, pb = np.asarray(a["position_m"], float), np.asarray(b["position_m"], float)
    fx = (pa[0] - x0) / wa + t * ((pb[0] - x0) / wb - (pa[0] - x0) / wa)
    pos = pa + t * (pb - pa)
    pos[0] = x0 + fx * w
    f = _fwd(a) + t * (_fwd(b) - _fwd(a)); f /= np.linalg.norm(f)
    fov = float(a.get("hfov_deg", 70)) + t * (float(b.get("hfov_deg", 70)) - float(a.get("hfov_deg", 70)))
    c = {k: v for k, v in a.items() if not k.startswith("_")}
    c.update(position_m=[round(float(v), 4) for v in pos],
             look_at_m=[round(float(v), 4) for v in pos + 3.0 * f],
             hfov_deg=round(fov, 3),
             vfov_deg=round(math.degrees(2 * math.atan(math.tan(math.radians(fov) / 2)
                                                       * float(a.get("height_px") or 1) / float(a.get("width_px") or 1))), 3))
    c["_blend"] = {"room_width_m": round(w, 3), "room_height_m": round(h, 3), "t": t}
    return c


def _wrong_labels(entry: dict) -> dict:
    """{label: what the photo shows} for every visible label the VLM marked false."""
    wrong = {}
    given = entry.get("wrong") if isinstance(entry.get("wrong"), dict) else {}
    for k in ("left", "back", "right", "floor", "ceiling"):
        if entry.get(k) is False:
            v = str(given.get(k, "")).lower()
            wrong[k] = v.replace(" wall", "").replace("outside the room", "outside").strip()
    if entry.get("edges") is False:
        wrong["edges"] = str(given.get("edges", "edges off")).lower()
    return wrong


def _variants(tag: str, cam: dict, wrong: dict, out: Path, cam1: dict) -> list[tuple[str, dict]]:
    """New cameras that address the VLM's complaints about candidate `cam`."""
    from floorplan.vggt_estimates import boxfit_camera as B
    bfm = cam.get("_boxfit")
    res = []
    if not bfm:
        # not a box-fit camera: the only fix is to raise a ceiling the photo does not show
        if wrong.get("ceiling") and wrong["ceiling"] not in ("ceiling",):
            lo, hi = B._mesh_bounds(out / "walls.obj")
            W, H = int(cam.get("width_px", 1024)), int(cam.get("height_px", 1024))
            # a blended camera renders with _blend's room width and height (_mesh_for,
            # _dims and the final apply read _blend first), so its raised ceiling must go
            # there: setting only _room_height_m rendered exactly like the camera it came
            # from (every *_ceilup of a blend was pixel-identical)
            w_now, h_now = _dims(cam, lo, hi)
            hc = B.ceiling_out_of_view_height(cam, lo, hi, w_now, W, H)
            if hc > h_now + 0.05:
                c2 = json.loads(json.dumps(cam))
                if c2.get("_blend"):
                    c2["_blend"]["room_height_m"] = round(hc, 3)
                c2["_room_height_m"] = round(hc, 3)
                res.append((tag + "_ceilup", c2))
        return res
    mode = bfm.get("fov_mode", "auto")
    _un = [tuple(u) for u in bfm.get("unseen") or []]
    nb = B.relabelled_back(bfm, wrong)
    if nb is not None:
        r = B.boxfit_camera(out / "vggt", out, cam1, force_back=nb, fov_mode=mode, unseen=_un)
        if r is not None:
            res.append((f"boxfit_back{nb[0]}{nb[1]}", r[0]))
    if wrong.get("ceiling") and wrong["ceiling"] != "ceiling" and \
            not (bfm.get("observed") or {}).get(str(_vidx(bfm)), [True, True])[1]:
        lo, hi = B._mesh_bounds(out / "walls.obj")
        W, H = int(cam.get("width_px", 1024)), int(cam.get("height_px", 1024))
        hc = B.ceiling_out_of_view_height(cam, lo, hi, float(bfm["room_width_m"]), W, H)
        if hc > (bfm.get("room_height_m") or float(hi[1] - lo[1])) + 0.05:
            c2 = json.loads(json.dumps(cam))
            c2["_boxfit"]["room_height_m"] = round(hc, 3)
            res.append((tag + "_ceilup", c2))
    # BACK right but a side label on the photo's back wall: that side "wall" is not a wall
    # (furniture side) -> refit ignoring it; the back-wall width then comes from Stage 1
    if nb is None and "back" not in wrong:
        drop = [tuple(bfm["walls"][k]) for k in ("left", "right") if wrong.get(k) == "back"]
        if drop:
            un = [tuple(u) for u in bfm.get("unseen") or []] + drop
            r = B.boxfit_camera(out / "vggt", out, cam1, force_back=tuple(bfm["walls"]["back"]),
                                fov_mode=mode, unseen=un)
            if r is not None:
                res.append((tag + "_nosides", r[0]))
                return res
    # (no FOV variants: with the vanishing points held, a different FOV renders the same
    #  image, so the VLM cannot judge it; re-unprojecting VGGT's depth shows its own FOV is
    #  the most box-shaped one, so VGGT's FOV is kept)
    return res


def _vidx(bfm: dict) -> int:
    walls = bfm.get("walls") or {}
    used = {walls.get("back", [None])[0], walls.get("left", [None])[0]}
    return [i for i in range(3) if i not in used][0] if len(used) == 2 else 1


def _render_overlays(cands, out: Path, chk: Path, photo, tex, mesh, rnd: int):
    from floorplan.wall_line.render_room import render_room
    ovs = []
    for tag, cam in cands:
        cp = chk / f"_cam_{tag}.json"
        cp.write_text(json.dumps(cam, indent=2))
        rp = chk / f"labels_{tag}.png"
        render_room(mesh_path=str(_mesh_for(cam, mesh, chk / f"_mesh_{tag}")), camera_json_path=str(cp),
                    out_path=str(rp), texture_dir=str(tex), bg_color=(0, 0, 0),
                    ambient=1.0, light_intensity=1.0)
        ovs.append(chk / f"overlay_r{rnd}_{tag}.png")
        vis = _labelled_overlay(photo, rp, ovs[-1])
        print(f"[cam_check] round {rnd} {tag}: visible surfaces {vis}")
    return ovs


def check_camera(out: str | Path, image_path: str | Path) -> str:
    """Pick, and then realign, the camera whose walls land on the right parts of the photo.

    Round 1 candidates, in order: the box-fit camera (VGGT's frame; position + back-wall
    width fitted to all observed corners/lines; first when it fits tightly), the same
    with the FOV refit when VGGT's and Stage 1's FOV disagree, the Stage-2 refined
    camera (unless Stage 2 fell back), Stage 1.  The VLM marks every painted label
    right/wrong and says what the photo really shows under the wrong ones.

    Then, until every visible label of the current best camera is right, new cameras
    are built from its complaints — walls re-named (the BACK label sitting on the
    photo's left wall -> refit with the other wall as BACK), the FOV refit, the ceiling
    raised out of view when VGGT never saw one — and compared against it.  This ends
    when the labels all match or no new distinct camera can be built (there is no
    round budget; the set of distinct cameras is finite).
    A rival replaces the current best only with a clearly higher score (_MARGIN; 1
    between two box-fit variants of the same VGGT frame)."""
    if os.environ.get("SCENEWEAVE_CAMERA_VLM_CHECK", "1") == "0":
        return "refined"
    from scene_mode import is_outdoor
    if is_outdoor(out, image_path):
        # outdoors there are no room walls to label: keep VGGT's ground-aligned camera
        print("[cam_check] outdoor scene — wall-label check skipped, VGGT camera kept")
        return "refined"
    out = Path(out)
    p1, p2 = out / "camera.json", out / "camera_vggt.json"
    if not (p1.exists() and p2.exists()):
        return "refined"
    cam1, cam2 = json.loads(p1.read_text()), json.loads(p2.read_text())
    from floorplan.vggt_estimates.boxfit_camera import boxfit_camera

    cands: list[tuple[str, dict]] = []
    bf = bf_free = None
    try:
        r = boxfit_camera(out / "vggt", out, cam1)
        bf = r[0] if r is not None else None
    except Exception as e:  # noqa: BLE001
        print(f"[cam_check] box-fit camera failed ({e})")
    bf_tight = bf is not None and float(bf["_boxfit"]["rms_px"]) <= _BOXFIT_MAX_RMS
    if bf_tight:
        cands.append(("boxfit", bf))
    if not cam2.get("_floor_first_vlm_fallback") and all(cameras_differ(cam2, c) for _, c in cands):
        cands.append(("refined", cam2))
    if bf is not None and not bf_tight and all(cameras_differ(bf, c) for _, c in cands):
        cands.append(("boxfit", bf))
    if all(cameras_differ(cam1, c) for _, c in cands):
        cands.append(("stage1", cam1))

    chosen = cands[0]
    if len(cands) >= 2:
        from floorplan.vggt_estimates.align_to_walls import _find_wall_mesh
        chk = out / "camera_check"
        tex = _label_textures(chk / "_label_tex")
        mesh = _find_wall_mesh(out)
        photo = Image.open(image_path).convert("RGB")
        walls = _wall_descriptions(cam1)
        seen = [c for _, c in cands]
        rounds, best, rnd, queue = [], None, 0, []
        judged = {}          # tag -> (camera, complaints) for every camera the VLM has seen
        shown = {}           # overlay pixel hash -> tag: what the VLM has already been shown
        while True:
            rnd += 1
            ovs = _render_overlays(cands, out, chk, photo, tex, mesh, rnd)
            # A variant can render exactly like a camera already judged (e.g. the ceiling
            # raised when no ceiling is in view): asking about the same picture again
            # costs a full call and tells nothing new (two rounds could be the
            # same request).  Drop such candidates; the incumbent (A) always stays.
            hs = [hashlib.md5(Image.open(o).convert("RGB").tobytes()).hexdigest() for o in ovs]
            keep = [0]
            for i in range(1, len(cands)):
                twin = shown.get(hs[i]) or next((cands[j][0] for j in keep if hs[j] == hs[i]), None)
                if twin:
                    print(f"[cam_check] round {rnd} {cands[i][0]}: renders the same as {twin} — not re-asked")
                else:
                    keep.append(i)
            if len(keep) < len(cands):
                cands, ovs, hs = [cands[i] for i in keep], [ovs[i] for i in keep], [hs[i] for i in keep]
            if len(cands) == 1:
                if best is None:
                    best = cands[0]
                if queue:
                    cands, queue = [cands[0]] + queue[:3], queue[3:]
                    rnd -= 1
                    continue
                print(f"[cam_check] no new camera renders differently — keeping {best[0]}")
                break
            for h, (t, _) in zip(hs, cands):
                shown.setdefault(h, t)
            ans = _ask(Path(image_path), ovs, walls)
            letters = [chr(ord("A") + i) for i in range(len(cands))]
            scores = {}
            for L, (tag, _) in zip(letters, cands):
                try:
                    scores[tag] = float(((ans or {}).get(L) or {}).get("score", float("nan")))
                except (TypeError, ValueError):
                    scores[tag] = float("nan")
            rounds.append({"round": rnd, "candidates": dict(zip(letters, [c[0] for c in cands])), "answer": ans})
            (chk / "verdict.json").write_text(json.dumps(rounds, indent=2))
            print(f"[cam_check] round {rnd} VLM wall-label scores {scores} better={(ans or {}).get('better')!r} — "
                  f"{str((ans or {}).get('reason', ''))[:200]}")
            win = cands[0]
            if ans and np.isfinite(scores.get(win[0], np.nan)):
                better = (ans or {}).get("better")
                for i, c in sorted(enumerate(cands[1:], 1), key=lambda ic: -scores.get(ic[1][0], -1)):
                    gap = scores.get(c[0], -1) - scores[win[0]]
                    # a fix of the current best (same camera, only its complaint addressed, e.g.
                    # the ceiling raised) wins as soon as the VLM rates it higher
                    is_fix = c[0].startswith(win[0] + "_") and not cameras_differ(c[1], win[1])
                    if is_fix:
                        need_ok = gap > 0 or (gap == 0 and better == letters[i])
                    else:
                        both_bf = "_boxfit" in c[1] and "_boxfit" in win[1]
                        is_blend = "_blend" in c[1] or "_blend" in win[1]
                        need_ok = gap >= (1 if (both_bf or is_blend) else _MARGIN)
                    if need_ok:
                        win = c
                    break
            best = win
            if not ans:
                break
            wrong_by = {t: _wrong_labels(ans.get(L) or {}) for L, (t, _) in zip(letters, cands)}
            for t, c in cands:
                judged[t] = (c, wrong_by[t])
            if not wrong_by[best[0]]:
                print(f"[cam_check] every visible label and edge of {best[0]} matches the photo")
                break
            print(f"[cam_check] {best[0]}: what the VLM says is wrong: {wrong_by[best[0]]}")
            # fixes for every candidate's complaints (a rival may be one fix away from best)
            new = []
            for t, c in cands:
                if not wrong_by[t]:
                    continue
                for t2, c2 in _variants(t, c, wrong_by[t], out, cam1):
                    _h = lambda x: (x.get("_boxfit") or {}).get("room_height_m") or x.get("_room_height_m")
                    if all(cameras_differ(c2, o) or _h(c2) != _h(o) for o in seen):
                        new.append((t2, c2)); seen.append(c2)
            # side floor lines / room extent wrong on the best and a rival: try the
            # cameras in between (bisection over rounds; dedup by cameras_differ ends it)
            _geo = lambda w: bool(w) and any(k in w for k in ("edges", "floor", "left", "right"))
            if _geo(wrong_by[best[0]]):
                for t, (c, w) in judged.items():
                    # any camera judged so far that also misses the room's extent: the
                    # box fit ('too narrow') from round 1 against Stage 1 ('too-shallow
                    # side floor lines') from round 2
                    if t == best[0] or not cameras_differ(c, best[1]):
                        continue
                    if not (_geo(w) or "_boxfit" in c):
                        continue
                    c2 = _blend(best[1], c, 0.5, mesh)
                    if all(cameras_differ(c2, o) for o in seen):
                        new.append((f"blend_{len(seen)}", c2)); seen.append(c2)
                        print(f"[cam_check] + blend of {best[0]} and {t}: width "
                              f"{c2['_blend']['room_width_m']} m, hfov {c2['hfov_deg']}°")
            queue += new
            if not queue:
                print(f"[cam_check] ⚠ no new camera addresses {wrong_by[best[0]]} — keeping {best[0]} "
                      f"(the closest match found)")
                break
            cands, queue = [best] + queue[:3], queue[3:]     # at most 4 images per VLM call
        chosen = best
    else:
        print(f"[cam_check] only one distinct camera ({cands[0][0]}) — nothing to compare")

    tag, cam = chosen
    if tag == "refined" and not cam.get("_room_height_m"):
        print("[cam_check] keeping the refined camera")
        return tag
    from floorplan.vggt_estimates.boxfit_camera import apply_room_width, apply_room_height
    if "_boxfit" in cam or "_blend" in cam:
        apply_room_width(out, float((cam.get("_boxfit") or cam["_blend"])["room_width_m"]))
    _hc = (cam.get("_boxfit") or cam.get("_blend") or {}).get("room_height_m") or cam.get("_room_height_m")
    if _hc:
        apply_room_height(out, float(_hc))
    new = dict(cam)
    for k, v in cam2.items():          # keep the VGGT metadata for diagnostics
        if k.startswith("_") and k not in new:
            new[k] = v
    new["_floor_first_vlm_fallback"] = True     # Stage 2.5 must not re-solve the ceiling
    new["_camera_vlm_check"] = {"chosen": tag}
    (out / "camera_check").mkdir(exist_ok=True)
    (out / "camera_check" / "camera_vggt_before_check.json").write_text(json.dumps(cam2, indent=2))
    p2.write_text(json.dumps(new, indent=2))
    try:
        from floorplan.vggt_estimates.align_to_walls import _find_wall_mesh
        from floorplan.wall_line.render_room import render_room
        render_room(mesh_path=str(_find_wall_mesh(out)), camera_json_path=str(p2),
                    out_path=str(out / "render_vggt.png"), texture_dir=None,
                    bg_color=(40, 40, 40))
    except Exception as e:  # noqa: BLE001
        print(f"[cam_check] re-render failed ({e})")
    print(f"[cam_check] ⚠ using the {tag} camera")
    return tag
