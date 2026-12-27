# HARMONY

### Hierarchical Agentic Reasoning for MONocular Image-to-Scene Synthesis

Reconstruct and render a complete, editable 3D room from a single reference
photo — room shell, furniture, wall-mounted objects and decorations as separate
meshes — using VGGT depth/camera estimation, VLM scene reasoning, image-edit
inpainting and Hunyuan3D object generation.

<p align="center">
  <a href="https://arxiv.org/abs/2609.26793">
    <img alt="arXiv" height="28" src="https://img.shields.io/badge/arXiv-2609.26793-b31b1b?logo=arxiv&logoColor=white"></a>
  <a href="https://cwchenwang.github.io/harmony/">
    <img alt="Project Website" height="28" src="https://img.shields.io/badge/Project-Website-1f8a70?logo=googlechrome&logoColor=white"></a>
  <a href="https://cwchenwang.github.io/harmony/static/videos/overview_intro.mp4">
    <img alt="Overview Video" height="28" src="https://img.shields.io/badge/Overview-Video-ff0000?logo=youtube&logoColor=white"></a>
  <a href="https://huggingface.co/datasets/ShufanSun/harmony">
    <img alt="HARMONY300 dataset" height="28" src="https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-HARMONY300-ffbd45"></a>
  <a href="LICENSE">
    <img alt="License: MIT" height="28" src="https://img.shields.io/badge/License-MIT-3da639"></a>
</p>

The HARMONY300 benchmark's scoring code ships here in [`evaluation/`](evaluation/) — see [Evaluation](#evaluation).


<p align="center"><img src="assets/pipeline.jpg" width="100%" alt="HARMONY pipeline: 3D room layout, object preprocessing, and hierarchical placement through wall-mounted, furniture and ceiling, decorations and lighting"></p>

<p align="center"><em>VGGT depth/camera + Manhattan estimation recover the room shell; each object is segmented, completed by inpainting and lifted to 3D; placement then proceeds hierarchically — <strong>1.</strong>&nbsp;wall-mounted &rarr; <strong>2.</strong>&nbsp;furniture &amp; ceiling &rarr; <strong>3.</strong>&nbsp;decorations &rarr; <strong>4.</strong>&nbsp;lighting — producing the final <code>scene_full.glb</code>.</em></p>

---

## Installation

### 1. Clone and fetch the vendored repos

Three upstream repos are expected as sibling directories. Each has a
`PLACE_MODEL_HERE.md` telling you what to clone and which checkpoints to fetch:

```bash
git clone <this-repo> harmony && cd harmony
# then, per the instructions in each placeholder directory:
#   vggt/                      — depth & camera estimation (imported off sys.path)
#   Grounded-Segment-Anything/ — grounding (imported off sys.path)
#   Hunyuan3D-2/               — 3D-generation server
```

### 2. Conda environments

| Environment | Used for |
|---|---|
| `scenegen` | Main pipeline — `main.py` and every stage module |
| `vllm-env` | Both servers: Qwen3-VL (8080) and Qwen image-edit (8000) |
| `hunyuan3d` | Hunyuan3D server (8081) — needed for the object-generation stages |
| `eagle-embodied` | LocateAnything grounding (segmentation stage 1) |
| `lang-sam` | SAM2 masks (segmentation stage 2) |

Activate `scenegen` only when running `main.py` — the segmentation stages
self-activate `eagle-embodied` / `lang-sam` via subprocess, and the servers run
in `vllm-env` / `hunyuan3d` in their own terminals.

Only `vllm-env` has an exported spec (`environment_yml/vllm-env.yml`);
`requirements.txt` lists the pip packages `scenegen` needs (Python 3.10;
install the CUDA torch/torchvision wheels matching your driver first).
`eagle-embodied`, `lang-sam` and `hunyuan3d` have no exported spec — see
MODELS_AND_PATHS.md for the rest and for the first-run checklist.

---

### 3. Models & checkpoints

**[MODELS_AND_PATHS.md](MODELS_AND_PATHS.md)** lists every vendored model,
conda env and path placeholder this copy of the repo expects you to fill in,
and ends with a first-run checklist. Work through it before your first run.

### 4. Configuration

Copy `.env.example` to `.env` and fill in whichever keys your chosen backends
need (next section). Nothing sources `.env` automatically — export it yourself
in each shell that runs the pipeline or a server:

```bash
set -a; source .env; set +a
```

---

## Backends — pick local or hosted

Three roles are pluggable: the **VLM**, the **image-edit** model and the
**3D generator**. Each can run locally on your own GPU or against a hosted API,
and they are chosen independently — the request/response shapes are identical,
so no code changes are needed either way.

| Role | Local | Hosted | Selected by |
|---|---|---|---|
| VLM (scene reasoning, verification) | Qwen3-VL on :8080 | any OpenAI-compatible API | `SCENEWEAVE_VLM_BACKEND=qwen` \| `gpt` |
| Image edit (inpainting) | QwenImageEdit on :8000 | Gemini image API | `SCENEWEAVE_IMG_EDIT=qwen` \| `gemini` |
| 3D generation | Hunyuan3D on :8081 | — | `HUNYUAN_SERVER` |

### VLM — local Qwen, or a GPT API

You need **one** of these two, not both.

**Option A — local Qwen server** (no API key, no per-call cost, needs a GPU):

```bash
conda activate vllm-env
CUDA_VISIBLE_DEVICES=1 vllm serve \
  Qwen/Qwen3-VL-30B-A3B-Instruct-FP8 \
  --port 8080 \
  --max-model-len 40000 \
  --enforce-eager \
  --served-model-name qwen3 \
  --generation-config vllm \
  --enable-auto-tool-choice \
  --tool-call-parser hermes \
  --gpu-memory-utilization 0.9
```

```bash
export SCENEWEAVE_VLM_BACKEND=qwen      # the default
export VLM_API_URL=http://localhost:8080/v1/chat/completions   # if not on :8080
```

**Option B — a hosted GPT API** (no GPU needed for this role):

```bash
export SCENEWEAVE_VLM_BACKEND=gpt
export OPENAI_API_KEY=sk-...
export SCENEWEAVE_VLM_MODEL=gpt-5.5                            # optional
export SCENEWEAVE_VLM_URL=https://api.openai.com/v1/chat/completions   # optional
```

Any OpenAI-compatible `chat/completions` endpoint works — set
`SCENEWEAVE_VLM_URL` and `SCENEWEAVE_VLM_MODEL` to point elsewhere. If the key
is missing the pipeline says so and falls back to the local Qwen endpoint
rather than failing mid-run.

> Reasoning models (gpt-5.x, o-series) are detected by model id: they reject an
> explicit `temperature`/`top_p`, and their `max_tokens` budget covers hidden
> reasoning as well as the answer, so both are adjusted automatically.

### Image edit — local Qwen, or Gemini

```bash
conda activate vllm-env
CUDA_VISIBLE_DEVICES=2 python -m uvicorn Qwen.img_server:app --host 0.0.0.0 --port 8000
```

or `export SCENEWEAVE_IMG_EDIT=gemini` with `GEMINI_API_KEY`.

### 3D generation — Hunyuan3D

Hunyuan3D is the only backend for all four object-generation stages. On a
Hunyuan3D 404 — the known can't-mesh-this signature, typically a glass or
transparent object deadlocking marching cubes — the pipeline re-inpaints that
one object as an opaque material and retries once before giving up on it.

Windows, doors and framed art are never 3D-generated: they become flat textured
plane meshes via `object_placement/wall_mounted/generate_window_plane.py`.

---

```bash
conda activate hunyuan3d
# full Hunyuan3D-2 shape model (default; finer shapes)
python scripts/hunyuan_server.py --host 0.0.0.0 --port 8081 --enable_tex
# or the small, much faster turbo model (then also: export SCENEWEAVE_HUNYUAN_STEPS=5)
python scripts/hunyuan_server.py --port 8081 --enable_tex \
    --model_path tencent/Hunyuan3D-2mini --subfolder hunyuan3d-dit-v2-mini-turbo
```

`scripts/hunyuan_server.py` serves the same API as Hunyuan3D-2's own
`api_server.py` (which always loads the turbo model) but lets you choose the model.

Needed only for the four object-generation stages; you can skip those while
iterating (see `--skip` below) and the rest of the pipeline still runs.

### Full environment variable reference

Copy `.env.example` for the complete list.

| Variable | Default | Purpose |
|---|---|---|
| `SCENEWEAVE_VLM_BACKEND` | `qwen` | `qwen` → local :8080; `gpt` → hosted OpenAI-compatible API |
| `OPENAI_API_KEY` | — | Key for the `gpt` backend (`NVIDIA_API_KEY` / `SCENEWEAVE_GPT55_KEY` also accepted) |
| `SCENEWEAVE_VLM_MODEL` | `gpt-5.5` | Model id for the `gpt` backend |
| `SCENEWEAVE_VLM_URL` | api.openai.com | Endpoint for the `gpt` backend |
| `VLM_API_URL` | `http://localhost:8080/v1/chat/completions` | Local Qwen chat endpoint |
| `SCENEWEAVE_IMG_EDIT` | `qwen` | `qwen` → local :8000; `gemini` → Google image API |
| `GEMINI_API_KEY` | — | Google `AIza…` key for the Gemini endpoint |
| `SCENEWEAVE_GEMINI_MODEL` | `gemini-2.5-flash-image` | Gemini image-edit model id |
| `SCENEWEAVE_QWEN_IMG_EDIT_URL` | `http://localhost:8000/generate` | Local image-edit endpoint |
| `HUNYUAN_SERVER` | `http://localhost:8081` | Hunyuan3D server address |
| `SCENEWEAVE_HUNYUAN_STEPS` | `30` | Shape-diffusion steps per mesh (full model: 30; turbo model: 5; `0` = server default) |
| `SCENEWEAVE_HUNYUAN_OCTREE` | `256` | Marching-cubes grid resolution (higher = finer surfaces, more GPU memory) |

> Run each local server in its own terminal / tmux pane. `main.py` runs in the
> **`scenegen`** env and reaches the servers over HTTP on localhost.

---

## Quick start

```bash
conda activate scenegen

# --image is required; output defaults to outputs/<timestamp>/
python main.py --image data/indoor_images/my_room.jpg

# Explicit output directory
python main.py --image data/indoor_images/my_room.jpg --output outputs/my_room

# Resume an existing run (each stage skips work already on disk)
python main.py --image data/indoor_images/my_room.jpg --rerun-dir outputs/my_room

# Skip the slow 3D-generation stages while iterating
python main.py --image data/indoor_images/my_room.jpg \
    --skip object_generation furniture_object_generation \
           decoration_object_generation ceiling_object_generation

# Run only specific stages
python main.py --image data/indoor_images/my_room.jpg \
    --stages floorplan segment_wall_objects inpaint_wall_objects
```

### CLI flags

| Flag | Default | Purpose |
|---|---|---|
| `--image PATH` | **required** | Reference indoor photo |
| `--output DIR` | `outputs/<timestamp>/` | Output directory |
| `--rerun-dir DIR` | — | Resume from an existing output directory (mutually exclusive with `--output`) |
| `--stages STAGE …` | all | Run only the listed stages (`python main.py --help` prints every stage name) |
| `--skip STAGE …` | none | Run every stage except those listed |
| `--no-vlm` | off | Disable VLM post-checks in the placement stages |
| `--base-render PATH` | — | Override the background canvas used for compositing |
| `--gemini-model NAME` | `gemini-2.5-flash-image` | Image model for empty-room generation |
| `--animate` | off | Save `furniture/placement_animation.gif` of every optimization step |
| `--animate-width N` | `960` | Width of that GIF |
| `--animate-frame-ms N` | `1000` | Per-frame duration in ms |
| `--locate-anything` | — | Deprecated no-op; LocateAnything→SAM2 is the only segmentation backend |

On start, `main.py` copies the reference photo into the output directory, so
`--rerun-dir` is self-contained afterwards. A stage that raises is logged with
a traceback and the pipeline continues to the next one.

---

### Checking an install

```bash
python -m unittest discover -s tests -v          # no GPU, servers or API keys needed
bash scripts/smoke_run.sh path/to/room.jpg         # room stages end to end (servers running)
```

## How the pipeline runs

`main.py` runs these stages in order. Each stage reads the previous stages'
files from the output directory and writes its own, so any run can be resumed
from any stage (see *Resuming* below).

| # | Stage | What it does | Main outputs |
|---|---|---|---|
| 1 | `floorplan` | VLM room parse, VGGT depth + camera, room box, camera check (VLM labels each wall on a render and the camera is realigned until the labels match the photo) | `walls.obj`, `camera.json`, `camera_vggt.json`, `vggt/`, `camera_check/` |
| 2 | `geometry_refine` | Extends walls to their measured depth extent | `walls.obj` |
| 3 | `segment_scene` | Detects every object once (LocateAnything + SAM2) and sorts it into wall-mounted / ceiling / furniture / decoration by what it rests on; re-asks skipped types; a segment-everything pass finds misses | `scene_segmentation/`, `<level>/segment_results.json` |
| 4 | `room_scale` | Metric scale from the VLM's real heights of floor-standing furniture (camera height is a weak prior); scales room + camera, keeps the camera inside | `room_scale.json` |
| 5 | `gen_empty_room` | Removes the furniture from the photo (image-edit API) | `empty_room_ref.png` |
| 6 | `texture_from_reference` | Backprojects the empty-room photo onto walls / floor / ceiling | `*_texture*.png`, `walls_metadata_ref.json` |
| 7 | `outdoor_backdrop` | Outdoor scenes only: each building becomes a photo-textured facade at its measured depth | `background/backdrop.glb` |
| 8–13 | `segment_wall_objects` … `wall_mounted_placement` | Wall objects: inpaint, rectify windows, build flat panels (windows, doors, art, boards, posters) or 3D meshes (squared to the wall, front side checked by the VLM), materials, placement | `wall_mounted/` |
| 14–19 | `segment_furniture` … `furniture_materials` | Furniture: inpaint, VLM layout analysis, Hunyuan3D meshes, placement (VGGT-refined, yaw snapped to the top surface), materials; rugs are flat textured quads | `furniture/furniture_placements.json`, `furniture/scene_with_furniture.glb` |
| 20–25 | `detect_missing_decorations` … `decoration_materials` | Decorations: support furniture chosen with the photo, position on that furniture and height taken from the photo's VGGT points, then a VLM nudge loop compares photo and render until they match | `decorations/placements/` |
| 26–30 | `segment_ceiling_objects` … `ceiling_placement` | Ceiling fixtures | `ceiling/` |
| 31 | `lighting` | VLM light estimate, then the final Cycles render is matched to the photo (exposure, white balance, per-light balance) | `lightings/lights.json`, `lightings/render_blender.png` |
| 32 | `assemble_scene` | Shell + every object → one GLB | `scene_full.glb` |
| 33 | `check_missing` | VLM compares the final render with the photo; each absent object is built through its own domain's stages and the dependent stages re-run (one round, then a report-only re-check) | `missing_report.json`, `_missing_recovery/summary.json` |

A stage that raises is logged and the pipeline continues; a stage whose input
file is missing is skipped with the reason (`stage_outcomes.json`).

### Indoor and outdoor scenes

The VLM decides once per scene whether the photo is indoors or outdoors and
caches the answer in `<output>/scene_mode.json` (force it with
`SCENEWEAVE_SCENE_MODE=indoor|outdoor`). Outdoor scenes keep only a ground plane
(no walls or ceiling), skip the wall-mounted and ceiling stages, take their
scale from object heights (cars etc.), build buildings as facades, and are lit
by an HDRI + sun. Indoor scenes run none of these branches.

### Resuming

```bash
# re-run everything from one stage onward on an existing output directory
python main.py --image <photo> --rerun-dir <output> \
    --stages place_decorations decoration_materials segment_ceiling_objects \
             inpaint_ceiling_objects ceiling_object_generation ceiling_materials \
             ceiling_placement lighting assemble_scene
```

Generated meshes and inpaints already on disk are reused (a decoration mesh
only if it was built from the same source image), so a resume only pays for
the stages it re-runs. `room_scale` is applied once per room
(`_room_scale_applied` in `camera_vggt.json`).

### Pipeline settings

All are optional; the defaults are what the paper's runs use.

| Variable | Default | Purpose |
|---|---|---|
| `SCENEWEAVE_SCENE_MODE` | `auto` | `indoor` / `outdoor` / `auto` (VLM decides) |
| `SCENEWEAVE_UNIFIED_SEG` | `1` | `0` → per-stage segmentation instead of one scene pass |
| `SCENEWEAVE_ROOM_SCALE` | `1` | `0` → skip the metric room-scale stage |
| `SCENEWEAVE_SCALE_DEADBAND` | `1.08` | Scale corrections smaller than this factor are ignored |
| `SCENEWEAVE_SCALE_MASK_COVER` | `0.8` | An object whose mask spans less of its box height than this is measured from its box edge |
| `SCENEWEAVE_SCALE_FLOOR_PCT` | `10` | Percentile of the floor points used as the floor level when measuring object heights |
| `SCENEWEAVE_FAILED_EDIT` | `cutout` | When no image edit passes the quality check: `cutout` meshes the clean photo cut-out; `best` uses the best rejected edit |
| `SCENEWEAVE_CAMERA_VLM_CHECK` | `1` | `0` → skip the wall-label camera check |
| `SCENEWEAVE_VGGT_RECT_YAW` | `1` | `0` → don't snap box-like furniture to its VGGT top-surface yaw |
| `SCENEWEAVE_CANON_FLAT` | `1` | `0` → don't square flat wall meshes / check their front side |
| `SCENEWEAVE_DECO_VGGT_REL` | `1` | `0` → don't take decoration positions from the photo's VGGT points |
| `SCENEWEAVE_DECO_VGGT_SIZE` | `1` | `0` → don't take decoration heights from VGGT |
| `SCENEWEAVE_DECO_NUDGE` | `1` | `0` → skip the photo-vs-render decoration nudge loop |
| `SCENEWEAVE_LIGHT_MATCH` | `1` | `0` → skip matching the Cycles render to the photo |
| `SCENEWEAVE_HDRI` | `courtyard.exr` | Outdoor HDRI (absolute path, or a Blender bundled studio light) |
| `SCENEWEAVE_LA_MAX_SIDE` | `1536` | Detector input size (lower it on a busy GPU) |
| `SCENEWEAVE_MISSING_HINTS` | — | Path to a `missing_report.json`; segmentation re-asks each missing item |
| `SCENEWEAVE_CHECK_MISSING` | `recover` | Final completeness check. `recover`: objects absent from the render are added — furniture / wall / ceiling items are cut out of the photo with SAM2 from the VLM's box, appended to that domain's `segment_results.json` with a new index (existing segments are never renumbered) and run through that domain's stages for the new segments only (furniture: placed with the existing pieces kept fixed; floor coverings become flat rugs; wall placement re-places all wall objects); decorations go through the missing-item placer and are merged into `decoration_placements.json`. Then decorations are re-placed (new furniture/wall objects) or re-baked, and ceiling composite, lighting and `assemble_scene` re-run; the check then runs once more, report-only. A failed round restores the scene as it was. `report`: only write `missing_report.json`. `off`: skip |
| `SCENEWEAVE_MISSING_MIN_CONF` | `0.6` | Minimum VLM confidence for an absent object to be recovered (lower ones are only reported); an item whose box matches an existing segment (IoU ≥ 0.5) is reported as a placement problem, not added again |
| `SCENEWEAVE_ONLY_SEGMENTS` | — | Set by the recovery, e.g. `furniture:9;wall:3`: the inpaint / generation / materials stages of the named domains process only those segment indices |
| `SCENEWEAVE_CEILING_GUARD` | `1` | After room scale, raise a ceiling that sits below what the photo shows; `report` only reports, `0` skips |
| `SCENEWEAVE_SCALE_FLOOR_REF` | `1` | `0` → measure object heights from the room box's floor instead of VGGT's own floor |
| `SCENEWEAVE_EMPTY_PROMPT` | `short` | Empty-room removal prompt for the first image-edit pass; `long` → the long object-list prompt |
| `SCENEWEAVE_BRIGHTNESS_CHECK` | `luma` | Render-vs-photo brightness from mean luminance; `vlm` → ask the VLM instead |
| `SCENEWEAVE_CAMCHECK_MAX_PX` | `768` | Long-side cap for images sent to the camera check (`0` = send unchanged) |
| `SCENEWEAVE_VERIFY_CROP` | `1` | `0` → segmentation verify sends only the boxed photo, no close-up crop |
| `SCENEWEAVE_TRAITS_FILE` | — | Fixed object-trait answers (JSON) instead of asking the VLM; for tests and offline replays |
| `SCENEWEAVE_AXIS_CAP` | `1` | `0` → don't shrink a furniture mesh axis that is far past its type's typical size |
| `SCENEWEAVE_AXIS_CAP_FACTOR` | `1.8` | How far past typical size an axis must be before it is capped |
| `SCENEWEAVE_FINAL_REVIEW` | `1` | `0` → skip the VLM's review of the finished furniture layout |
| `SCENEWEAVE_FINAL_FACING` | `1` | `0` → skip the final facing check of every floor piece |
| `SCENEWEAVE_CEIL_BOXFIT` | `1` | `0` → don't fit ceiling fixtures to their photo box |
| `SCENEWEAVE_MISSING_REPLACE` | `1` | `0` → the completeness check only adds missing objects, never re-places a misplaced one |
| `SCENEWEAVE_VLM_SIZE_LOCK` | `1` | A furniture size the VLM's size check converged on is kept: mask fitting may only change it within the band below |
| `SCENEWEAVE_VLM_SIZE_BAND` | `0.15` | How far (fraction) mask fitting may move a converged VLM size |
| `SCENEWEAVE_VLM_SCALE_DOMINANT` | `1` | Scale a mesh to the VLM size by its largest dimension (width/depth paired long-with-long); `0` → the old mean of axis ratios |
| `SCENEWEAVE_WALL_PLANE_ALL` | `1` | Every wall-bound piece takes its along-wall position from its box-centre ray on the wall line (`0` → only flush pieces) |
| `SCENEWEAVE_KEEP_FINE_YAW` | `1` | The final wall snap keeps a photo-matched fine turn (up to 45°) instead of rounding it away |
| `SCENEWEAVE_BOTTOM_CLIP_DEPTH` | `1` | A piece whose box is cut by the bottom image edge is not placed at the (farthest) floor point under that edge |
| `SCENEWEAVE_KEEP_FIXED_CONTEXT` | `1` | A targeted furniture re-run (missing-object recovery) places new pieces among the existing ones, kept fixed |
| `SCENEWEAVE_DIRECT_CROP` | `0` | Testing only: `all` builds objects straight from their segmentation crop, no inpainting |
| `SCENEWEAVE_PROXY_MESH` | `0` | Testing only: `1` uses coarse stand-in meshes instead of Hunyuan3D |

### Checklist for running a scene (people or agents)

1. Start the three servers (VLM, image edit, Hunyuan3D) or set the hosted-API
   variables (*Backends* above); `main.py` runs in the `scenegen` env.
2. `python main.py --image <photo> --output <dir>`; the log prints a banner per
   stage and `[stage-time]` lines.
3. Check `stage_outcomes.json` for failed or skipped stages, and
   `missing_report.json` for objects in the photo that never got placed. To
   recover them, re-run from `segment_scene` with
   `SCENEWEAVE_MISSING_HINTS=<dir>/missing_report.json`.
4. Per-stage renders to compare with the photo: `render_vggt_overlay.png`
   (camera), `wall_mounted/placements/render_objects_placed.png`,
   `furniture/render_furniture_placed.png`,
   `decorations/placements/render_step_*.png`, `lightings/render_blender.png`.
5. To redo part of a run, resume from that stage (*Resuming* above); never
   delete `vggt/` or the mesh folders unless you want them rebuilt.

---

## Project structure

```
harmony-release/
├── main.py                       — pipeline entry point, stage registry
├── MODELS_AND_PATHS.md           — what you must supply before first run
├── .env.example                  — every environment variable, documented
├── floorplan/                    — photo → room shell
│   ├── pipeline.py                 stage-1 driver
│   ├── agent/                      VLM scene parsing & prompt construction
│   ├── vggt_estimates/             VGGT depth, Manhattan frame, camera alignment
│   ├── wall_line/                  wall mesh, camera placement, rasteriser
│   ├── openings/                   door & window detection
│   ├── geometry_refine.py          depth-guided wall-extent refinement
│   ├── ceiling_guard.py            raise a ceiling below what the photo shows
│   ├── gen_empty_room_ref.py       furniture removal → empty_room_ref.png
│   └── texture_from_reference.py   backproject real textures onto the shell
├── object_placement/
│   ├── segmentation_la_sam2.py     LocateAnything→SAM2 driver (all 3 domains)
│   ├── vlm_backend.py              qwen / gpt55 VLM router
│   ├── object_traits.py            VLM-decided object traits (support, wall-mounted, textile …)
│   ├── data/                       offline trait answers (object_traits_reference.json)
│   ├── prompt_text.py              shared prompt/log text helpers
│   ├── wall_mounted/               windows, doors, art, mirrors, sconces
│   ├── furniture/                  sofas, beds, tables, chairs, rugs
│   ├── decorations/                pillows, books, plants, vases
│   ├── ceiling/                    pendants, chandeliers, fans
│   ├── missing_items/              final completeness check: add missing / re-place misplaced objects
│   └── assemble_scene_glb.py       merge shell + all objects → scene_full.glb
├── lighting_module/               — VLM light estimation, pyrender & Cycles renders
├── Qwen/                          — image-edit server + backend adapter
├── evaluation/                    — CLIP / photometric / GPT-judge harness
├── scripts/                       — Hunyuan3D server launcher, smoke run, batch runner, debug runners
├── tests/                         — offline unit tests (no GPU or API needed)
├── data/                          — input photos (see PLACE_DATA_HERE.md)
├── outputs/                       — per-run output directories
├── environment_yml/               — conda environment specs
├── vggt/                          — VGGT (vendored, required)
├── Grounded-Segment-Anything/     — GroundingDINO + SAM (vendored, required)
└── Hunyuan3D-2/                   — Hunyuan3D (vendored, required)
```

Each object domain follows the same module layout: `segment_*` (or the shared
LocateAnything driver) → `inpaint_*` → `object_generation_*` →
`material_properties` → `place_*`. The furniture package holds the shared
implementations that the other domains import: `material_properties.py`
(`estimate_material` / `apply_to_glb`) and the Hunyuan3D client in
`object_generation.py`.

---

## Results

<p align="center"><img src="assets/results_strip.jpg" width="100%" alt="Reconstructed scenes rendered from each input viewpoint across the HARMONY300 benchmark"></p>

<p align="center"><em>Reconstructions across HARMONY300 — each rendered from its own recovered camera. More on the <a href="https://cwchenwang.github.io/harmony/">project page</a>.</em></p>

---

## Evaluation

`evaluation/` is the scoring code for the **HARMONY300** benchmark — the same
harness that produces the numbers on the HARMONY300 leaderboard
(linked from the [project page](https://cwchenwang.github.io/harmony/)). Get the 300
scenes, their reference photos and per-scene cameras from the
[dataset on Hugging Face](https://huggingface.co/datasets/ShufanSun/harmony).

It reports two families of metrics:

| Metric | Script | Scenes |
|---|---|---|
| N-CLIP, PL, LPIPS — rendered from each scene's own camera vs. the reference photo | `eval_runner.py` | all 300 |
| Chamfer distance, F@0.1 / F@0.01 / F@0.001 vs. ground-truth meshes | `chamfer_eval.py` | the 100 Front3D scenes that have GT |

Appearance scoring is independent of the pipeline and driven by environment
variables:

```bash
export REF_DIR=/path/to/harmony300/ref
export REGEN_DIR=/path/to/3D-RE-GEN/results
export GEN3DSR_DIR=/path/to/Gen3DSR/out
export HARMONY_ROOTS=/path/to/harmony/outputs
bash evaluation/evaluation.sh
```

Geometry scoring takes the method roots explicitly, since each baseline stores
its meshes differently:

```bash
python evaluation/chamfer_eval.py \
    --gt-root   /path/to/front3d_gt/sceneobjgt \
    --harmony-root /path/to/outputs/harmony300 \
    --out       results_geometry.json
```

Each `--<method>-root` is optional; a method with no root given is skipped. The
scene list is taken from `--gt-root`, so the same scenes are scored for every
method. Alignment is Sim(3)-normalised + ICP, because the methods do not share
the ground truth's world frame.

See [evaluation/README.md](evaluation/README.md) for the per-method directory
layouts expected by `loaders.py`.

---

## License

This repository is released under the [MIT License](LICENSE).

The vendored upstream repos (VGGT, Grounded-Segment-Anything, Hunyuan3D-2) and
the model weights they fetch keep their own licenses — check each before any
commercial use. HARMONY300's easy tier derives from 3D-FRONT, which is licensed
for **non-commercial research only**; per-scene provenance is recorded in the
dataset's `attribution.csv`.

---

## Citation

```bibtex
@article{sun2026harmony,
  title   = {HARMONY: Hierarchical Agentic Reasoning for Monocular Image-to-Scene Synthesis},
  author  = {Sun, Shufan and Wang, Chen and Song, Enxin and Gu, Jiatao and Liu, Lingjie},
  url     = {https://arxiv.org/abs/2609.26793},
  year    = {2026}
}
```
