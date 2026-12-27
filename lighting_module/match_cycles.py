"""Closed-loop lighting match on the FINAL Blender Cycles render.

Why: the VLM refine loop grades a 2D "lights-only" preview (glow halos pasted on
the base composite), not the Cycles render the user sees, and the old exposure
match is a single whole-image mean-luminance step with a 25 % tolerance.  So the
final render came out washed out / mis-balanced while the loop said "matches".

Here we measure the Cycles render against the photo on the room SHELL (walls,
floor, ceiling: pixels outside every object mask, so object-colour differences
don't bias it) and correct, until matched:
  * exposure (EV) from the shell's median luminance ratio,
  * white balance from the per-channel ratio (applied to every light colour and
    the world fill),
  * light balance: a 3x3 grid of shell luminance ratios; each lit source's power
    is scaled by its own cell's residual (a window side too bright, a lamp corner
    too dark), when two or more sources are lit.
Iterates at low samples; each reversal halves the step; stops when all three are
inside tolerance or the steps vanish.  Writes the result into lights.json
("exposure_ev" and the edited colours / intensities) so the final render uses it.
SCENEWEAVE_LIGHT_MATCH=0 turns it off.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

_LUM = np.array([0.2126, 0.7152, 0.0722])


def _shell_mask(out: Path, W: int, H: int) -> np.ndarray:
    m = np.zeros((H, W), bool)
    for sub in ("furniture/segmented", "decorations/segmented", "wall_mounted/segmented",
                "ceiling/segmented"):
        d = out / sub
        if d.is_dir():
            for p in d.glob("*_mask.png"):
                try:
                    m |= np.array(Image.open(p).convert("L").resize((W, H), Image.NEAREST)) > 0
                except Exception:
                    pass
    return ~m


def _project(cam: dict, W: int, H: int, w) -> tuple[float, float] | None:
    p0 = np.array(cam["position_m"], float)
    f = np.array(cam["look_at_m"], float) - p0; f /= np.linalg.norm(f)
    r = np.cross(f, [0.0, 1.0, 0.0]); r /= np.linalg.norm(r); u = np.cross(r, f)
    fx = W / (2.0 * np.tan(np.radians(float(cam["hfov_deg"])) / 2.0))
    v = np.asarray(w, float) - p0; z = float(v @ f)
    if z <= 0.05:
        return None
    return W / 2.0 + fx * float(v @ r) / z, H / 2.0 - fx * float(v @ u) / z


# weakest channel of a light colour relative to its strongest: ~1900 K candlelight is
# about (1, 0.55, 0.2) and no plausible room light is more saturated than that
_MIN_TINT = np.array([0.45, 0.45, 0.2])


def _measure(ref: np.ndarray, ren: np.ndarray, shell: np.ndarray):
    """global luminance ratio, per-channel balance (normalised), 3x3 grid ratios."""
    ok = shell & (ref.max(2) < 0.98) & (ren.max(2) < 0.995)     # drop blown-out pixels
    if ok.sum() < 2000:
        ok = shell
    lr, lo = ref @ _LUM, ren @ _LUM
    g = float(np.median(lo[ok]) / max(np.median(lr[ok]), 1e-4))
    ch = np.array([np.median(ren[..., k][ok]) / max(np.median(ref[..., k][ok]), 1e-4) for k in range(3)])
    ch = ch / ch.mean()
    H, W = ok.shape
    grid = np.full((3, 3), np.nan)
    for i in range(3):
        for j in range(3):
            c = ok[i * H // 3:(i + 1) * H // 3, j * W // 3:(j + 1) * W // 3]
            if c.sum() > 300:
                a = lo[i * H // 3:(i + 1) * H // 3, j * W // 3:(j + 1) * W // 3][c]
                b = lr[i * H // 3:(i + 1) * H // 3, j * W // 3:(j + 1) * W // 3][c]
                grid[i, j] = float(np.median(a) / max(np.median(b), 1e-4)) / g
    return g, ch, grid


def run(out_dir: str | Path, image_path: str | Path, sources: list[dict] | None = None) -> None:
    if os.environ.get("SCENEWEAVE_LIGHT_MATCH", "1") == "0":
        return
    from . import render_blender, light_sources
    out = Path(out_dir); ldir = out / "lightings"; lj = ldir / "lights.json"
    if not lj.exists():
        return
    if sources is None:
        sources = light_sources.collect(out)
    cam = None
    for c in (out / "camera_vggt.json", out / "camera.json"):
        if c.exists():
            cam = json.loads(c.read_text()); break
    L = json.loads(lj.read_text())
    ev = float(L.get("exposure_ev", 0.0)); wb = np.ones(3); step = 1.0
    prev = {}
    samples = int(os.environ.get("SCENEWEAVE_LIGHT_MATCH_SAMPLES", "48"))
    os.environ["SCENEWEAVE_NO_EXPOSURE_MATCH"] = "1"
    try:
        k = 0
        while True:
            dst = ldir / f"render_match_{k}.png"
            render_blender.render(out, sources, dst, samples=samples, exposure=ev)
            ren = np.asarray(Image.open(dst).convert("RGB"), float) / 255.0
            H, W = ren.shape[:2]
            ref = np.asarray(Image.open(image_path).convert("RGB").resize((W, H)), float) / 255.0
            shell = _shell_mask(out, W, H)
            g, ch, grid = _measure(ref, ren, shell)
            gs = float(np.nanstd(np.log(grid))) if np.isfinite(grid).any() else 0.0
            print(f"[light_match] iter {k}: luminance render/photo {g:.2f}  "
                  f"RGB balance {np.round(ch, 3).tolist()}  grid spread {gs:.2f}  (EV {ev:+.2f}, step {step:g})")
            # the grid residual also holds texture/geometry differences the lights can't
            # fix (a pale floor vs dark wood): it only gates "done" while it still improves
            grid_ok = gs < 0.12 or (prev.get("gs") is not None and prev["gs"] - gs < 0.01)
            prev["gs"] = gs
            col_ok = np.abs(np.log(ch)).max() < 0.03 or bool(prev.get("wb_frozen"))
            done = abs(np.log(g)) < 0.05 and col_ok and grid_ok
            if done:
                print("[light_match] matched"); break
            if step < 1 / 16:
                print("[light_match] steps vanished — as close as it gets"); break
            # reversal damping on the global axis
            sg = np.sign(np.log(g))
            if prev.get("g") is not None and sg and sg != prev["g"]:
                step *= 0.5
            prev["g"] = sg
            # secant on EV: the filmic tone curve responds less than 1:1, so learn the slope
            lg = float(np.log2(g))
            slope = 1.0
            if prev.get("ev") is not None and abs(ev - prev["ev"]) > 1e-3:
                slope = float(np.clip((lg - prev["lg"]) / (ev - prev["ev"]), 0.2, 1.5))
            prev["ev"], prev["lg"] = ev, lg
            ev -= step * lg / slope
            # White balance corrects only what a light's colour can: when the shell's own
            # colour differs (flat test walls, a wrong texture) tinting cannot match it and
            # each pass compounded the tint (e.g. 193 iterations, gains
            # [25.1, 0.05, 0.94], every light near pure red).  Light tints stay within a
            # real lamp's range, and once the balance stops improving the tint is frozen.
            cres = float(np.abs(np.log(ch)).max())
            if prev.get("cres") is not None and cres > prev["cres"] - 0.002:
                prev["wb_frozen"] = True
            prev["cres"] = cres
            if prev.get("wb_frozen"):
                gain = np.ones(3)
            else:
                gain = (1.0 / ch) ** (1.6 * step)
                nwb = wb * gain
                nwb = nwb / nwb.max()
                nwb = np.maximum(nwb, _MIN_TINT)
                gain = nwb / (wb / wb.max())
            wb = wb * gain
            for coll in (L.get("point_lights", []), L.get("windows", [])):
                for e in coll:
                    if e.get("color"):
                        c = np.array(e["color"], float) * gain
                        c = np.maximum(c / max(c.max(), 1e-6), _MIN_TINT)
                        e["color"] = c.round(4).tolist()
            if L.get("ambient", {}).get("color"):
                c = np.array(L["ambient"]["color"], float) * gain
                c = np.maximum(c / max(c.max(), 1e-6), _MIN_TINT)
                L["ambient"]["color"] = c.round(4).tolist()
            # per-light balance from the grid
            lit = []
            for s in sources:
                sid = f"{s.get('source')}_{s.get('kind')}_{int(s.get('index', 0)):02d}"
                coll = L.get("windows" if s.get("kind") == "window" else "point_lights", [])
                e = next((x for x in coll if x.get("id") == sid), None)
                if e and (e.get("daylight_on", True) if s.get("kind") == "window" else e.get("on", True)) \
                        and float(e.get("intensity") or 0) > 0 and cam and s.get("position_m"):
                    lit.append((s, e))
            if len(lit) >= 2 and gs >= 0.12:
                for s, e in lit:
                    q = _project(cam, W, H, s["position_m"])
                    if q is None:
                        continue
                    i = int(np.clip(q[1] * 3 // H, 0, 2)); j = int(np.clip(q[0] * 3 // W, 0, 2))
                    r = grid[i, j]
                    if np.isfinite(r):
                        m = float(np.clip(r ** (-0.6 * step), 0.7, 1.4))
                        e["intensity"] = round(float(e["intensity"]) * m, 4)
                        print(f"   {e['id']}: cell ({i},{j}) residual {r:.2f} → intensity ×{m:.2f}")
            L["exposure_ev"] = round(ev, 4)
            lj.write_text(json.dumps(L, indent=2))
            k += 1
    finally:
        os.environ.pop("SCENEWEAVE_NO_EXPOSURE_MATCH", None)
    L["exposure_ev"] = round(ev, 4)
    lj.write_text(json.dumps(L, indent=2))
    print(f"[light_match] final EV {ev:+.2f}, white balance gains {np.round(wb, 3).tolist()}")
