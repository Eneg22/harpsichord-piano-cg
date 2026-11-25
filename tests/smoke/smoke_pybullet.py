"""H0 smoke test: PyBullet で箱を1個落とす。

GUI で約1秒表示する。GUI が使えなければ DIRECT(画面なし)で物理だけ確認する。
使い方:  .venv/bin/python tests/smoke/smoke_pybullet.py [--direct]
"""
import sys
import time

import pybullet as p
import pybullet_data

DT = 1.0 / 240.0  # PyBullet の既定ステップ。明示しておくと後で変えたときに追いやすい
DURATION_S = 1.0


def connect(force_direct: bool) -> tuple[int, str]:
    # GUI は macOS で不安定なことがあるので、失敗したら DIRECT にフォールバックする
    if not force_direct:
        try:
            cid = p.connect(p.GUI)
            if cid >= 0:
                return cid, "GUI"
        except p.error as e:
            print(f"[warn] GUI 接続失敗: {e}")
    cid = p.connect(p.DIRECT)
    return cid, "DIRECT"


def main() -> int:
    cid, mode = connect("--direct" in sys.argv)
    print(f"connected: mode={mode}")

    # 床(plane.urdf)を読むため、pybullet 同梱データのパスを検索パスに追加
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    # 既定では重力 0 なので、明示的に設定する(SI 単位: m/s^2)
    p.setGravity(0, 0, -9.81)
    p.setTimeStep(DT)

    p.loadURDF("plane.urdf")  # 質量 0 の静的な床

    # primitive の箱を「衝突形状」と「見た目」を別々に作ってから1つのボディにまとめる
    half = [0.05, 0.05, 0.05]  # 半辺長 [m] → 10 cm の立方体
    col = p.createCollisionShape(p.GEOM_BOX, halfExtents=half)
    vis = p.createVisualShape(p.GEOM_BOX, halfExtents=half, rgbaColor=[0.8, 0.3, 0.2, 1])
    start_z = 1.0
    box = p.createMultiBody(baseMass=0.1, baseCollisionShapeIndex=col,
                            baseVisualShapeIndex=vis, basePosition=[0, 0, start_z])

    if mode == "GUI":
        # 箱がよく見える位置にカメラを置く
        p.resetDebugVisualizerCamera(cameraDistance=1.5, cameraYaw=45,
                                     cameraPitch=-20, cameraTargetPosition=[0, 0, 0.4])

    # stepSimulation は自動では進まない(リアルタイムモード OFF)ので、ループで1ステップずつ進める
    n_steps = int(DURATION_S / DT)
    for _ in range(n_steps):
        p.stepSimulation()
        if mode == "GUI":
            time.sleep(DT)  # GUI のときだけ実時間に合わせて表示する

    z = p.getBasePositionAndOrientation(box)[0][2]
    p.disconnect(cid)

    # 1秒後には床(z≈半辺長 0.05 m)付近に落ちているはず
    ok = abs(z - half[2]) < 0.01
    print(f"final z = {z:.4f} m (expected ≈ {half[2]}) -> {'OK' if ok else 'NG'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
