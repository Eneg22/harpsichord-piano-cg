"""E1a: 描画の方式を比べる(1 フレームずつ。1920×1080 を 2 倍の大きさで描いて縮める)。

  A) GUI 接続 + ER_BULLET_HARDWARE_OPENGL
  B) DIRECT 接続 + ER_TINY_RENDERER(ソフトウェア)
出力: tests/output/e1a/render_gui_opengl.png、render_direct_tiny.png、時間はターミナルに出す。
実行: .venv/bin/python tests/e1a_renderer_compare.py [--camera 1] [--only gui|tiny]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pybullet as p

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.render.frames import Renderer  # noqa: E402

OUT = ROOT / "tests" / "output" / "e1a"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=1)
    ap.add_argument("--only", choices=["gui", "tiny"], default=None)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--supersample", type=int, default=2)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    from PIL import Image
    for mode in ("gui", "tiny"):
        if args.only and mode != args.only:
            continue
        t0 = time.perf_counter()
        r = Renderer(mode, args.width, args.height, args.supersample, args.camera)
        t1 = time.perf_counter()
        times = []
        img = None
        for _ in range(3):
            a = time.perf_counter()
            img = r.frame()
            times.append(time.perf_counter() - a)
        name = "render_gui_opengl.png" if mode == "gui" else "render_direct_tiny.png"
        Image.fromarray(img).save(OUT / name)
        print(f"{mode}: build {t1 - t0:.1f} s, frame {args.width}x{args.height} x{args.supersample}: "
              + ", ".join(f"{t:.2f}" for t in times) + f" s  -> {OUT / name}", flush=True)
        r.close()


if __name__ == "__main__":
    main()
