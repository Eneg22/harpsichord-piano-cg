"""E1a: 88 鍵の表示のウィンドウ(--mode full)。休止の姿勢を見せるだけ(物理は動かさない、弾けない)。

実行:  .venv/bin/python -m src.physics.keyboard_gui --mode full --instrument piano|harpsichord [--camera 1|2|3] [--seconds N]
       E1b: --instrument harpsichord = ハプシコード 61 鍵(F1〜F6。カメラは spec/view.yaml の harpsichord.keys61)
キー:  1・2・3 = カメラ(spec/view.yaml の piano.keys88。動画の書き出しと同じ値)
       V = 今のカメラの値を spec/view.yaml にそのまま貼れる 1 行で端末に出す
       マウスでの視点の操作は PyBullet の標準のまま。ほかのキーは何もしない(標準のショートカットも無効)。
窓は 1280×720(16:9。動画と同じ縦横比)。PyBullet の GUI の視野角は縦 90° で固定なので、動画も 90° にしてある
  (spec/view.yaml の fov_deg)。見える範囲は動画と同じ。
組み立て: GUI 接続では 88 鍵の組み立てに 約 30 秒かかる(GUI の API の呼び出しが遅い。描画は止めて組み立てる)。
"""
from __future__ import annotations

import time

import pybullet as p

from . import scene
from .frames import GUI_WINDOW

CAMERA_KEYS = {ord("1"): 1, ord("2"): 2, ord("3"): 3}
V_KEY = ord("v")


def main_full(args) -> None:
    t0 = time.perf_counter()
    cid = p.connect(p.GUI, options=f"--width={GUI_WINDOW[0]} --height={GUI_WINDOW[1]}")
    for flag in (p.COV_ENABLE_GUI, p.COV_ENABLE_KEYBOARD_SHORTCUTS, p.COV_ENABLE_RGB_BUFFER_PREVIEW,
                 p.COV_ENABLE_DEPTH_BUFFER_PREVIEW, p.COV_ENABLE_SEGMENTATION_MARK_PREVIEW):
        p.configureDebugVisualizer(flag, 0)
    p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 0)
    inst = getattr(args, "instrument", "piano") or "piano"
    print(f"building {'61 harpsichord' if inst == 'harpsichord' else '88 piano'} keys (about 30 s in the GUI) ...", flush=True)
    kbd = scene.build_full_scene(cid, inst)
    view = scene.load_full_view(instrument=inst)
    cam = getattr(args, "camera", 1) or 1
    p.resetDebugVisualizerCamera(**scene.gui_camera(view, cam))
    p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 1)
    lay = kbd.kb
    print(f"full: {inst} {kbd.n} keys {kbd.note_name(0)}..{kbd.note_name(kbd.n - 1)} "
          f"(white {sum(not lay.is_sharp(k) for k in range(kbd.n))}, black {sum(lay.is_sharp(k) for k in range(kbd.n))}), "
          f"rest pose, no physics. built in {time.perf_counter() - t0:.1f} s", flush=True)
    print("keys: 1 2 3 = camera | V = print camera line for spec/view.yaml | mouse = PyBullet default", flush=True)
    reason = "window closed"
    t_start = time.perf_counter()
    try:
        while p.isConnected(cid):
            keys = p.getKeyboardEvents()
            for code, n in CAMERA_KEYS.items():
                if keys.get(code, 0) & p.KEY_WAS_TRIGGERED:
                    cam = n
                    p.resetDebugVisualizerCamera(**scene.gui_camera(view, cam))
            if keys.get(V_KEY, 0) & p.KEY_WAS_TRIGGERED:
                print(f"camera (copy into spec/view.yaml, {inst}.{scene.VIEW_KEY[inst]}):  "
                      + scene.camera_line(cam, inst), flush=True)
            if args.seconds and time.perf_counter() - t_start >= args.seconds:
                reason = f"--seconds {args.seconds:g}"
                break
            time.sleep(0.02)   # 物理は動かさないので、キーを 50 Hz で読むだけ
    except KeyboardInterrupt:
        reason = "Ctrl+C"
    except p.error:
        reason = "window closed"
    if p.isConnected(cid):
        p.disconnect(cid)
    print(f"stopped: {reason}")
