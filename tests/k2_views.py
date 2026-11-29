"""K2: 画面の見え方を 1 枚の画像にする(2 つの楽器 × 13 鍵 / 1 鍵 × カメラ 1・2・3 = 12 通り)。

実行:  .venv/bin/python tests/k2_views.py      (GUI の窓が開いて、約 10 秒で閉じる)
出力:  tests/output/k2/views.png

GUI と同じ組み立て(dual_gui.build_scene)・同じ見せ方(view.Stage)・同じカメラ(spec/view.yaml)を使い、
GUI の窓のカメラの行列(getDebugVisualizerCamera)で getCameraImage(OpenGL)を撮る = 窓の見え方と同じ。
姿勢は物理(DualSession、DIRECT)を 0.3 s 進めた休止の姿勢を写す(GUI の起動時と同じ)。
あわせて、切り替え(Stage.show)にかかった時間を表示する。
"""
from __future__ import annotations

import multiprocessing as mp
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
import pybullet as p

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.audio.dual import HARPSICHORD, PIANO  # noqa: E402
from src.physics.dual import DualSession  # noqa: E402
from src.physics.dual_gui import build_scene, offset_of  # noqa: E402
from src.physics.piano.gui import N_POSE  # noqa: E402
from src.physics.piano.keyboard_gui import apply_angles  # noqa: E402
from src.physics.pose_share import HEADER, PoseReader, make_shared  # noqa: E402
from src.physics.view import camera, load_view_spec  # noqa: E402

OUT = ROOT / "tests" / "output" / "k2"
TITLE = {1: "camera 1 (front)", 2: "camera 2 (side)", 3: "camera 3 (back-diagonal)"}


def main() -> None:
    ctx = mp.get_context("spawn")
    harp_pose = make_shared(13, ctx)
    piano_pose = ctx.Array("d", HEADER + 13 * N_POSE, lock=True)
    s = DualSession(harp_pose=harp_pose, piano_pose=piano_pose)      # 休止の姿勢を作る(物理の組み立てのまま)
    s.run(0.3)
    s.switch()
    s.run(0.3)
    s.close()        # 物理の接続を閉じてから GUI を開く(開いたままだと GUI の組み立てが進まなかった。K2)
    print("physics rest poses ready", flush=True)

    cid = p.connect(p.GUI)
    p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 0)
    harp, piano, stage = build_scene(cid, None)
    p.configureDebugVisualizer(p.COV_ENABLE_KEYBOARD_SHORTCUTS, 0)
    p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
    rd = PoseReader(harp_pose, harp)
    got = rd.read()
    rd.apply(got[2])
    apply_angles(piano, piano_pose[HEADER:HEADER + 13 * N_POSE], [None] * 13)
    p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 1)
    spec = load_view_spec()

    shots = {}
    costs = []
    order = [(HARPSICHORD, False), (HARPSICHORD, True), (PIANO, False), (PIANO, True)]
    for inst, single in order:
        n, dt = stage.show(inst, single)
        costs.append((inst, single, n, dt))
        print(f"  {inst} single={single}: moved {n} bodies in {dt * 1e3:.1f} ms", flush=True)
        for cam in (1, 2, 3):
            p.resetDebugVisualizerCamera(**camera(spec, inst, single, cam, offset_of(inst)))
            for _ in range(3):        # 窓の描画を進めておく(撮るのは getCameraImage)
                p.getKeyboardEvents()
                time.sleep(0.03)
            w, h, view, proj = p.getDebugVisualizerCamera()[:4]
            img = p.getCameraImage(w, h, view, proj, renderer=p.ER_BULLET_HARDWARE_OPENGL)[2]
            shots[(inst, single, cam)] = np.reshape(img, (h, w, 4))[:, :, :3]
            print(f"    camera {cam}: {w}x{h}", flush=True)
    # 切り替えの時間(13 鍵 ⇔ 1 鍵、楽器の切り替え)を、行き来でもう少し測る
    for _ in range(5):
        for inst, single in ((PIANO, False), (PIANO, True), (HARPSICHORD, True), (HARPSICHORD, False)):
            n, dt = stage.show(inst, single)
            costs.append((inst, single, n, dt))
    p.disconnect(cid)

    fig, axes = plt.subplots(4, 3, figsize=(15, 15))
    for r, (inst, single) in enumerate(order):
        for c, cam in enumerate((1, 2, 3)):
            ax = axes[r, c]
            ax.imshow(shots[(inst, single, cam)])
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"{inst} / {'1 key (C4)' if single else '13 keys'} / {TITLE[cam]}", fontsize=10)
    fig.suptitle("K2 views (spec/view.yaml)", fontsize=13)
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "views.png", dpi=80)
    print(f"-> {OUT / 'views.png'}")
    for inst, single, n, dt in costs:
        if n:
            print(f"  show {inst:11s} {'1 key ' if single else '13 keys'}: {n:3d} bodies moved, {dt * 1e3:6.1f} ms")


if __name__ == "__main__":
    main()
