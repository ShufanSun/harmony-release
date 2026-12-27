#!/usr/bin/env bash
# End-to-end smoke run: one photo through the room stages, with the slow
# 3D-generation stages skipped, then a check that the key outputs exist.
#
#   bash scripts/smoke_run.sh path/to/room.jpg [outputs/smoke]
#
# Needs the VLM backend (local Qwen on :8080 or SCENEWEAVE_VLM_BACKEND=gpt) and the
# image-edit backend (local Qwen-Image-Edit on :8000 or SCENEWEAVE_IMG_EDIT=gemini).
# Run inside the `scenegen` environment from the repository root.  The server-free
# checks are `python -m unittest discover -s tests`.
set -euo pipefail
IMG=${1:?usage: bash scripts/smoke_run.sh path/to/room.jpg [output_dir]}
OUT=${2:-outputs/smoke_$(date +%Y%m%d_%H%M%S)}

python main.py --image "$IMG" --output "$OUT" \
  --stages floorplan geometry_refine segment_scene room_scale ceiling_guard \
           gen_empty_room texture_from_reference

missing=0
for f in floorplan_analysis.json walls.obj camera_vggt.json room_scale.json empty_room_ref.png; do
  if [ -s "$OUT/$f" ]; then echo "ok       $f"; else echo "MISSING  $f"; missing=1; fi
done
[ "$missing" = 0 ] && echo "smoke run passed: $OUT" || { echo "smoke run FAILED: $OUT"; exit 1; }
