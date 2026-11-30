"""E1a: 88 鍵の場面(表示のウィンドウと動画の書き出しで共通)。

  rest_angles()       休止の姿勢(1 鍵の組み立てを落ち着かせて読む。88 鍵とも C4 の値なので同じ角度を使う)
  build_full_scene()  見た目ありの 88 鍵(PianoKeyboard88、stepSimulation は呼ばない)を作り、休止の姿勢を写す
  load_full_view()    spec/view.yaml の piano.keys88(カメラ 1・2・3 と視野角)
  view_matrix() / projection_matrix()   getCameraImage に渡す行列(表示のウィンドウと同じ見え方)
  camera_line()       今の GUI のカメラを spec/view.yaml の 1 行の形にする(表示のウィンドウの V)
E1b: どの関数も instrument("piano" が既定 = E1a のまま / "harpsichord" = 61 鍵 F1〜F6)を受け取る。
  ハプシコードのカメラは spec/view.yaml の harpsichord.keys61、模型は HarpsichordKeyboard61(src/physics/keyboard61.py)。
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


VIEW_KEY = {"piano": "keys88", "harpsichord": "keys61"}    # spec/view.yaml の楽器ごとの欄


def load_full_view(path=VIEW_SPEC, instrument: str = "piano") -> dict:
    """{"fov_deg": 縦の視野角, 1|2|3: {target, distance, yaw, pitch}}。"""
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)[instrument][VIEW_KEY[instrument]]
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


def camera_line(n: int, instrument: str = "piano") -> str:
    cam = p.getDebugVisualizerCamera()
    yaw, pitch, dist, t = cam[8], cam[9], cam[10], cam[11]
    return (f"{instrument} {VIEW_KEY[instrument]} camera {n}:  {n}: {{target: [{t[0]:.3f}, {t[1]:.4f}, {t[2]:.3f}], "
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


_REST_H: tuple | None = None


def rest_pose_harpsichord() -> tuple:
    """E1b: ハプシコード 61 鍵の休止の姿勢(61 鍵 × 5 個)。61 鍵の組み立て(DIRECT)を落ち着かせて読む(約 2 s)。
    白鍵と黒鍵で形が違うので、ピアノのように 1 鍵の値を使い回さず、全鍵をそのまま読む。"""
    global _REST_H
    if _REST_H is None:
        from src.physics.keyboard61 import HarpsichordKeyboard61
        cid = p.connect(p.DIRECT)
        try:
            k = HarpsichordKeyboard61(cid)
            k.settle(0.3)
            _REST_H = tuple(k.pose_angles())
        finally:
            p.disconnect(cid)
    return _REST_H


def build_full_scene(cid: int, instrument: str = "piano"):
    """見た目ありの 88 鍵(ハプシコードは 61 鍵)を cid に作り、休止の姿勢を写す(物理は動かさない)。"""
    if instrument == "harpsichord":
        from src.physics.keyboard61 import HarpsichordKeyboard61
        kbd = HarpsichordKeyboard61(cid)
        for a in kbd.keys:   # 演奏モードの描画(dual_gui.build_scene)と同じく、ジャックを半透明に(組み立て時の 1 回だけ)
            p.changeVisualShape(a.jack, 0, rgbaColor=[0.75, 0.55, 0.35, 0.35], physicsClientId=cid)
        kbd.set_pose(rest_pose_harpsichord())
        return kbd
    kbd = PianoKeyboard88(cid=cid, share_pose=False, visuals=True, settle=False)
    set_angles(kbd, list(rest_angles()) * kbd.n)
    return kbd


def set_angles(kbd, vals, last: list | None = None) -> list:
    """88 鍵 × N_POSE 個の角度を模型に写す(前の値から変わった鍵だけ。apply_angles と同じ)。
    E1b: ハプシコード 61 鍵は 61 鍵 × 5 個(HarpsichordKeyboard61.set_pose)。"""
    if not isinstance(kbd, PianoKeyboard88):
        return kbd.set_pose(vals, last)
    if last is None:
        last = [None] * kbd.n
    if len(vals) != kbd.n * N_POSE:
        raise ValueError("姿勢の数が鍵の数と合わない")
    apply_angles(kbd, vals, last)
    return last
