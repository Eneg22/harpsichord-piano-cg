"""E1a: 88 鍵の場面(表示のウィンドウと動画の書き出しで共通)。

  rest_angles()       休止の姿勢(1 鍵の組み立てを落ち着かせて読む。88 鍵とも C4 の値なので同じ角度を使う)
  build_full_scene()  見た目ありの 88 鍵(PianoKeyboard88、stepSimulation は呼ばない)を作り、休止の姿勢を写す
  load_full_view()    spec/view.yaml の piano.keys88(カメラ 1・2・3 と視野角)
  view_matrix() / projection_matrix()   getCameraImage に渡す行列(表示のウィンドウと同じ見え方)
  camera_line()       今の GUI のカメラを spec/view.yaml の 1 行の形にする(表示のウィンドウの V)
"""
from __future__ import annotations

import pybullet as p
import yaml

from src.physics.key import PROJECT_ROOT
from src.physics.piano.gui import N_POSE
from src.physics.piano.keyboard88 import PianoKeyboard88
from src.physics.piano.keyboard_gui import apply_angles

VIEW_SPEC = PROJECT_ROOT / "spec" / "view.yaml"
ASPECT = 16 / 9             # 表示のウィンドウと動画の縦横比
NEAR, FAR = 0.01, 20.0      # 投影の手前・奥の面 [m](PyBullet の GUI と同じ程度。楽器は 2 m 以内)


def load_full_view(path=VIEW_SPEC) -> dict:
    """{"fov_deg": 縦の視野角, 1|2|3: {target, distance, yaw, pitch}}。"""
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)["piano"]["keys88"]
    out = {"fov_deg": float(raw["fov_deg"])}
    for n in (1, 2, 3):
        c = raw[n]
        out[n] = dict(target=[float(x) for x in c["target"]], distance=float(c["distance"]),
                      yaw=float(c["yaw"]), pitch=float(c["pitch"]))
    return out


def gui_camera(view: dict, n: int) -> dict:
    """resetDebugVisualizerCamera の引数。"""
    c = view[n]
    return dict(cameraDistance=c["distance"], cameraYaw=c["yaw"], cameraPitch=c["pitch"],
                cameraTargetPosition=c["target"])


def view_matrix(view: dict, n: int) -> list:
    c = view[n]
    # GUI の resetDebugVisualizerCamera と同じ決め方(注視点・距離・yaw・pitch、z が上)
    return p.computeViewMatrixFromYawPitchRoll(cameraTargetPosition=c["target"], distance=c["distance"],
                                               yaw=c["yaw"], pitch=c["pitch"], roll=0.0, upAxisIndex=2)


def projection_matrix(view: dict, aspect: float = ASPECT) -> list:
    return p.computeProjectionMatrixFOV(fov=view["fov_deg"], aspect=aspect, nearVal=NEAR, farVal=FAR)


def camera_line(n: int) -> str:
    cam = p.getDebugVisualizerCamera()
    yaw, pitch, dist, t = cam[8], cam[9], cam[10], cam[11]
    return (f"piano keys88 camera {n}:  {n}: {{target: [{t[0]:.3f}, {t[1]:.4f}, {t[2]:.3f}], "
            f"distance: {dist:.3f}, yaw: {yaw:.0f}, pitch: {pitch:.0f}}}")


_REST: tuple | None = None


def rest_angles() -> tuple:
    """休止の姿勢(PianoAction.pose_angles の 7 個)。1 鍵の組み立て(PianoRack、DIRECT)を落ち着かせて読む(約 0.2 s)。
    88 鍵とも C4 の値なので同じ角度を使う(88 鍵の休止の差は 1e-4 rad 程度。前回の test_e1a_keyboard88)。"""
    global _REST
    if _REST is None:
        from src.physics.piano.rack import PianoRack
        r = PianoRack(1, share_pose=False)
        _REST = tuple(r.acts[0].pose_angles())
        r.close()
    return _REST


def build_full_scene(cid: int) -> PianoKeyboard88:
    """見た目ありの 88 鍵を cid に作り、休止の姿勢を写す(物理は動かさない)。"""
    kbd = PianoKeyboard88(cid=cid, share_pose=False, visuals=True, settle=False)
    set_angles(kbd, list(rest_angles()) * kbd.n)
    return kbd


def set_angles(kbd: PianoKeyboard88, vals, last: list | None = None) -> list:
    """88 鍵 × N_POSE 個の角度を模型に写す(前の値から変わった鍵だけ。apply_angles と同じ)。"""
    if last is None:
        last = [None] * kbd.n
    if len(vals) != kbd.n * N_POSE:
        raise ValueError("姿勢の数が鍵の数と合わない")
    apply_angles(kbd, vals, last)
    return last
