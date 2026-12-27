"""Hunyuan3D-2 shape server with a selectable model.

Hunyuan3D-2's own ``api_server.py`` always loads the small distilled
``Hunyuan3D-2mini / hunyuan3d-dit-v2-mini-turbo`` model.  This launcher serves the
same HTTP API (``/generate``, ``/status``) from that file, but lets you pick the
model.  The default is the full ``tencent/Hunyuan3D-2 / hunyuan3d-dit-v2-0`` model,
which gives markedly finer shapes (thin legs, open shelves) than the turbo one.

Usage (from the repository root, in the ``hunyuan3d`` environment):

    python scripts/hunyuan_server.py --port 8081 --enable_tex
    # the original fast model:
    python scripts/hunyuan_server.py --model_path tencent/Hunyuan3D-2mini \\
        --subfolder hunyuan3d-dit-v2-mini-turbo

Pair a full model with enough shape-diffusion steps on the client side
(``SCENEWEAVE_HUNYUAN_STEPS``, default 30); the turbo model needs only ~5.
"""
from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--hunyuan_dir", default=str(Path(__file__).resolve().parents[1] / "Hunyuan3D-2"),
                    help="Hunyuan3D-2 checkout (holds api_server.py)")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8081)
    ap.add_argument("--model_path", default="tencent/Hunyuan3D-2")
    ap.add_argument("--subfolder", default="hunyuan3d-dit-v2-0")
    ap.add_argument("--tex_model_path", default="tencent/Hunyuan3D-2")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit-model-concurrency", dest="limit_model_concurrency", type=int, default=5)
    ap.add_argument("--enable_tex", action="store_true")
    ap.add_argument("--dry-run", action="store_true",
                    help="import the server and check the arguments, but load no model")
    args = ap.parse_args()

    hdir = Path(args.hunyuan_dir).resolve()
    if not (hdir / "api_server.py").exists():
        sys.exit(f"api_server.py not found in {hdir} (set --hunyuan_dir)")
    sys.path.insert(0, str(hdir))
    os.chdir(hdir)                      # api_server writes its outputs relative to the cwd
    import api_server as srv            # the __main__ block does not run on import

    srv.args = args                     # read by ModelWorker.get_queue_length
    srv.model_semaphore = asyncio.Semaphore(args.limit_model_concurrency)
    print(f"[hunyuan_server] model {args.model_path} / {args.subfolder}  "
          f"texture={'on' if args.enable_tex else 'off'}  port {args.port}")
    if args.dry_run:
        return
    srv.worker = srv.ModelWorker(model_path=args.model_path, subfolder=args.subfolder,
                                 tex_model_path=args.tex_model_path, device=args.device,
                                 enable_tex=args.enable_tex)
    import uvicorn
    uvicorn.run(srv.app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
