"""ピアノ 1 鍵(C4)のスロー動画(真横、1/10 の速さ)を 1 本書き出す。

実行:  .venv/bin/python -m src.render.single_key_clip [--out renders/piano_c4_side_slow.mp4] [--slow 10]
         [--width 1920 --height 1080] [--fps 60] [--supersample 2] [--workers 6]

模型と見え方: 演奏モード(src/physics/dual_gui.py)の「ピアノ・1 鍵(C4)」と同じ。
  物理: DualSession(DIRECT 接続 2 つ、ピアノを選び、set_single で C4 だけ)。物理の 1 ms 刻みは変えない。
  絵:   PianoKeyboard(13 鍵、visuals=True)を組み、view.Stage で C4 以外とペダルのレールを隠す(演奏モードと同じ隠し方)。
        カメラは spec/view.yaml の piano.keys1 のカメラ 2。視野角は GUI と同じ縦 90°(scene.py の説明)。
  なぜ毎ステップの姿勢を残して補間するか: 動画の 1 フレーム = 物理の 1/600 s(1.67 ms)で、ステップ(1 ms)と揃わない。
        「越えた最初のステップ」を取ると、フレームの間隔が 1 ms と 2 ms で揺れ、スローではガタつきが見える。
音:   演奏モードの --speed 0.1 と同じ考え方。イベントの時刻を slow 倍に引き延ばし、普通の速さ・高さで鳴らす。
      音源は演奏モードと同じ DualParams(ハプシコード human_v1 + ピアノ piano_human_v1、各リミッター + 和のリミッター)。
      回し方は audio_export.render(128 サンプルのブロック、実時間と同じ)。
動画: 書き出しの部品(frames.Renderer の描き方、auto_video.ffmpeg_cmd、audio_export)を流用。auto_video は変えない。

ハープシコードの爪の拡大(① 視点の候補の静止画):
  .venv/bin/python -m src.render.single_key_clip --instrument harpsichord --stills [--out-dir renders/harpsichord_views/gui]
         [--renderer gui|tiny] [--cands 2,3]
         [--cam-target x,y,z --cam-distance d --cam-yaw y --cam-pitch p --cam-fov f --cam-near n --cam-hide jack,string]
  カメラを指定しなければ HARP_CANDIDATES の 5 つ、指定すれば 1 つ(cand0)。候補ごとに 休止 / 爪がいちばんしなった瞬間 /
  戻りでタングがいちばん倒れた瞬間 の 3 枚、overview.png(一覧)、cameras.yaml を出す。
  物理: DualSession でハープシコードを選び、set_single で C4 だけ、押す力は既定(50 gf)。物理の値は変えない。
  描画器: 既定は gui(演奏モードと同じ OpenGL の見た目。窓が 1 つ開く)。tiny はソフト(背景が白、影なし、半透明なし)。
  絵だけの変更(物理は変えない):
    jack   (tiny だけ)ジャック本体の見た目を消す(ER_TINY_RENDERER は半透明を描けず、GUI の 0.35 の透明度が不透明になる。
           タングはジャックの溝の中にあり、弦の向き(x)から見るとジャック本体に完全に隠れる)
    string 長い弦(0.7 m)の見た目を消し、ジャックの中心から string_x の範囲だけの見た目の弦に置き換える
           (弦に沿って見ると、長い弦がカメラの手前まで伸びて画面をふさぐため。弦に沿った候補では、
           カメラの側の端を爪のすぐ手前(2.5 mm)で切り、断面が爪の横に見えるようにする)
    damper / rail  ダンパー・ジャックレール(とフェルト)の見た目を消す
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import shutil
import subprocess
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from src.physics.key import PROJECT_ROOT

OUT_DEFAULT = PROJECT_ROOT / "renders" / "piano_c4_side_slow.mp4"
CAMERA = 2
FOV_DEG = 90.0          # PyBullet の GUI の縦の視野角(固定)。演奏モードと同じ見え方にする
PRESS_GF = 200.0        # 演奏モードのピアノの既定の押す力

# 物理の時刻 [s](指示の表)
SCHEDULE = [(0.10, "press"), (0.40, "release"), (0.75, "pedal_down"), (0.85, "press"),
            (1.15, "release"), (1.35, "pedal_up")]
LENGTH_S = 1.50

# ---- ハープシコード(爪の拡大)
# 物理の時刻 [s]。1 回目の機構が休止に戻る(タングが戻るのは離して約 0.13 s 後)のを待ってから 2 回目を押す
HARP_SCHEDULE = [(0.10, "press"), (0.40, "release"), (0.85, "press"), (1.15, "release")]
STRING_SHORT_M = (-0.015, 0.015)   # 絵だけの短い弦の範囲 [m](ジャックの中心から x の向き。候補の string_x で上書き)
TIP = (0.180, 0.0045, 0.2605)   # 注視点の基準: 休止の爪の先(弦との接点のあたり)[m]。C4 の組み立ての座標
# 視点の候補(注視点 [m]・距離 [m]・yaw・pitch [度]・縦の視野角 [度]・手前の面 [m]・絵だけで消す部品)。
#   yaw: −90 = 前(奏者の側)から奥へ = 弦に沿う向き、90 = 奥から手前へ、0 = 右(−y)から、180 = 左(+y、弦の側)から。
#   爪のしなりとタングの回転はどちらも x 軸まわり(y-z 面の中の動き)なので、x に沿って見る候補を多くした。
HARP_CANDIDATES = {
    1: dict(label="front, along string, level", target=[TIP[0], 0.0015, 0.2615], distance=0.030, yaw=-90, pitch=-4,
            fov=30, near=0.005, hide=["jack", "string"], string_x=[-0.0025, 0.030]),
    2: dict(label="back, along string, level", target=[TIP[0], 0.0015, 0.2615], distance=0.030, yaw=90, pitch=-4,
            fov=30, near=0.005, hide=["jack", "string"], string_x=[-0.030, 0.0025]),
    3: dict(label="front-left, slightly below", target=[TIP[0], 0.0020, 0.2605], distance=0.045, yaw=-70, pitch=14,
            fov=30, near=0.005, hide=["jack", "string"], string_x=[-0.0025, 0.030]),
    4: dict(label="front-right, from above", target=[TIP[0], 0.0010, 0.2605], distance=0.036, yaw=-120, pitch=-30,
            fov=30, near=0.005, hide=["jack", "string", "damper"], string_x=[-0.0025, 0.030]),
    5: dict(label="side (string side), jack shown", target=[TIP[0], 0.0030, 0.2640], distance=0.060, yaw=180, pitch=-6,
            fov=35, near=0.005, hide=["string"], string_x=[-0.015, 0.015]),
}


def log(msg: str) -> None:
    print(msg, flush=True)


# ====================================================================== ① 物理
def run_physics(schedule=SCHEDULE, length=LENGTH_S):
    """(毎ステップの姿勢 (S+1, 13 × N_POSE)、時刻 (S+1,)、Routed のイベント)。姿勢 0 は t = 0(押す前)。"""
    from src.audio.dual import PIANO
    from src.input.commands import Action, KeyCommand, PedalAction, PedalCommand
    from src.physics.dual import SINGLE_KEY, DualSession

    s = DualSession(start=PIANO, record=True)
    s.set_single(True)
    s.set_force_gf(PRESS_GF)
    acts = s.piano.kbd.acts
    n_steps = int(round(length / s.dt))
    poses = np.zeros((n_steps + 1, len(acts) * len(acts[0].pose_angles())))
    poses[0] = [v for a in acts for v in a.pose_angles()]
    ci = 0
    for i in range(n_steps):
        while ci < len(schedule) and schedule[ci][0] <= s.t + 1e-9:   # このステップで受け取る入力
            t, what = schedule[ci]
            ci += 1
            if what == "press":
                s.apply(KeyCommand(Action.PRESS, SINGLE_KEY, PRESS_GF, t, "clip"))
            elif what == "release":
                s.apply(KeyCommand(Action.RELEASE, SINGLE_KEY, None, t, "clip"))
            else:
                s.apply_pedal(PedalCommand(PedalAction.DOWN if what == "pedal_down" else PedalAction.UP, t=t,
                                           source="clip"))
        s.tick()
        poses[i + 1] = [v for a in acts for v in a.pose_angles()]
    t_steps = np.arange(n_steps + 1) * s.dt
    routed = list(s.routed)
    s.close()
    return poses, t_steps, routed


def run_physics_harp(schedule=HARP_SCHEDULE, length=LENGTH_S):
    """ハープシコード 1 鍵(C4)。(毎ステップの姿勢 (S+1, 5)、時刻、Routed のイベント、爪とタングの量 (S+1, 4))。
    姿勢は pose_share と同じ並び(鍵の回転、ジャックの直動、ダンパー、タング、爪)。
    量: [爪の角度 rad、タングの角度 rad、ジャックの上昇 m、前端の沈み m]。"""
    from src.audio.dual import HARPSICHORD
    from src.input.commands import Action, KeyCommand
    from src.physics.dual import SINGLE_KEY, DualSession
    from src.physics.pose_share import joint_map

    import pybullet as p
    s = DualSession(start=HARPSICHORD, record=True)
    s.set_single(True)
    gf = s.harp.default_gf             # 演奏モードのハープシコードの既定(50 gf)
    s.set_force_gf(gf)
    a = s.harp.kbd.keys[SINGLE_KEY]
    kb, kj, jb, jj = joint_map(s.harp.kbd)[SINGLE_KEY]
    cid = a.cid

    def pose():
        return [p.getJointState(kb, kj[0], physicsClientId=cid)[0]] + \
               [st[0] for st in p.getJointStates(jb, jj, physicsClientId=cid)]

    def extra():
        f = a.plectrum_fields()
        return [f["pl_angle"], f["tg_angle"], a.jack_state()[0], a.key.front_dip()]
    n_steps = int(round(length / s.dt))
    poses, ex = [pose()], [extra()]
    ci = 0
    for _ in range(n_steps):
        while ci < len(schedule) and schedule[ci][0] <= s.t + 1e-9:
            t, what = schedule[ci]
            ci += 1
            act = Action.PRESS if what == "press" else Action.RELEASE
            s.apply(KeyCommand(act, SINGLE_KEY, gf if what == "press" else None, t, "clip"))
        s.tick()
        poses.append(pose())
        ex.append(extra())
    t_steps = np.arange(n_steps + 1) * s.dt
    routed = list(s.routed)
    s.close()
    return np.array(poses), t_steps, routed, np.array(ex), gf


def interp_poses(poses: np.ndarray, t_steps: np.ndarray, t: np.ndarray) -> np.ndarray:
    """フレームの物理の時刻 t での姿勢(ステップの間を直線で補間)。"""
    out = np.empty((len(t), poses.shape[1]))
    for j in range(poses.shape[1]):
        out[:, j] = np.interp(t, t_steps, poses[:, j])
    return out


# ====================================================================== ③ 絵(プロセスを並べる)
_W: dict = {}


def _make_renderer(width: int, height: int, ss: int):
    """frames.Renderer の描き方(getCameraImage + 箱フィルタで縮める)を、1 鍵の場面で使う。"""
    import pybullet as p

    from src.audio.dual import PIANO
    from src.physics.piano.keyboard import PianoKeyboard
    from src.physics.view import Stage, assign_keys, load_view_spec

    from . import scene
    from .frames import Renderer

    r = Renderer.__new__(Renderer)       # __init__ は 88 鍵を組むので通さず、属性だけ同じにする
    r.mode, r.w, r.h, r.ss = "tiny", width, height, max(1, int(ss))
    r.cid = p.connect(p.DIRECT)
    r.renderer = p.ER_TINY_RENDERER
    kbd = PianoKeyboard(cid=r.cid, share_pose=False, visuals=True, settle=False)   # 演奏モードの描画と同じ組み立て
    ids = [p.getBodyUniqueId(i, physicsClientId=r.cid) for i in range(p.getNumBodies(physicsClientId=r.cid))]
    groups = {PIANO: assign_keys(r.cid, ids, [kbd.kb.key_y(k) for k in range(kbd.n)],
                                 {kbd.rail} if kbd.rail is not None else set())}
    Stage(r.cid, groups).show(PIANO, True)   # C4 だけを見せる(レールも隠す。演奏モードの 1 鍵と同じ)
    r.kbd = kbd
    r.view = {"fov_deg": FOV_DEG, CAMERA: load_view_spec()["piano"]["keys1"][CAMERA]}
    r.camera = CAMERA
    r.vm = scene.view_matrix(r.view, CAMERA)
    r.pm = scene.projection_matrix(r.view, width / height)
    r.last = None
    return r


def _cam_matrices(cam: dict, width: int, height: int):
    """候補のカメラ(注視点・距離・yaw・pitch・視野角・手前の面)→ getCameraImage の行列。"""
    import pybullet as p
    vm = p.computeViewMatrixFromYawPitchRoll(cameraTargetPosition=cam["target"], distance=cam["distance"],
                                             yaw=cam["yaw"], pitch=cam["pitch"], roll=0.0, upAxisIndex=2)
    # 寄るので手前の面を scene.NEAR(10 mm)より近くする(距離 30 mm で 10 mm だと、手前の部品が欠ける)
    pm = p.computeProjectionMatrixFOV(fov=cam["fov"], aspect=width / height, nearVal=cam.get("near", 0.005),
                                      farVal=5.0)
    return vm, pm


JACK_GUI_RGBA = [0.75, 0.55, 0.35, 0.35]   # 演奏モードの描画と同じ半透明のジャック(dual_gui.build_scene)
HIDE_FAR = (0.0, 0.0, -50.0)              # 見せない物体を置く遠い位置 [m](view.Stage と同じ考え方)


class HarpStillScene:
    """ハープシコード 13 鍵(演奏モードの描画と同じ build_keyboard)を 1 つ組み、C4 だけを見せる。
    set_view(cam) で候補ごとのカメラと「絵だけで消す部品」を当てる(組み立て直さない)。

    mode = "gui":  GUI 接続 + ER_BULLET_HARDWARE_OPENGL(演奏モードで人間が見ている見た目。背景・光・影が同じ)。
                   1 つのプロセスで開ける GUI 接続は 1 つなので、候補ごとに作り直さない。
                   ジャックは演奏モードと同じ半透明で描けるので、hide の "jack" は無視する(中のタングが透けて見える)。
    mode = "tiny": DIRECT + ER_TINY_RENDERER(ソフト。半透明を描けないので、"jack" でジャック本体を消す)。"""

    def __init__(self, mode: str, width: int, height: int, ss: int):
        import pybullet as p

        from src.audio.dual import HARPSICHORD
        from src.physics.keyboard import build_keyboard
        from src.physics.pose_share import joint_map
        from src.physics.view import Stage, assign_keys

        from .frames import GUI_WINDOW, Renderer

        if mode not in ("gui", "tiny"):
            raise ValueError(mode)
        r = Renderer.__new__(Renderer)       # Renderer.frame(描画と縮小)だけを使う。__init__ は 88 鍵を組むので通さない
        r.mode, r.w, r.h, r.ss = mode, width, height, max(1, int(ss))
        if mode == "gui":                    # frames.Renderer("gui") と同じ開き方 + 背景を白
            # 背景だけ白にする(前回のピアノの動画 = tiny の背景と同じ)。光・影・半透明は GUI のまま
            bg = " ".join(f"--background_color_{c}=1" for c in ("red", "green", "blue"))
            r.cid = p.connect(p.GUI, options=f"--width={GUI_WINDOW[0]} --height={GUI_WINDOW[1]} {bg}")
            for flag in (p.COV_ENABLE_GUI, p.COV_ENABLE_RGB_BUFFER_PREVIEW, p.COV_ENABLE_DEPTH_BUFFER_PREVIEW,
                         p.COV_ENABLE_SEGMENTATION_MARK_PREVIEW, p.COV_ENABLE_KEYBOARD_SHORTCUTS):
                p.configureDebugVisualizer(flag, 0, physicsClientId=r.cid)
            p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 0, physicsClientId=r.cid)   # 組み立ての間は描かない
            r.renderer = p.ER_BULLET_HARDWARE_OPENGL
        else:
            r.cid = p.connect(p.DIRECT)
            r.renderer = p.ER_TINY_RENDERER
        cid = r.cid
        kbd, _, _ = build_keyboard(cid)
        ids = [p.getBodyUniqueId(i, physicsClientId=cid) for i in range(p.getNumBodies(physicsClientId=cid))]
        Stage(cid, {HARPSICHORD: assign_keys(cid, ids, [kbd.kb.key_y(k) for k in range(kbd.n)], set())}).show(
            HARPSICHORD, True)
        a = kbd.keys[0]
        if mode == "gui":
            p.changeVisualShape(a.jack, 0, rgbaColor=JACK_GUI_RGBA, physicsClientId=cid)
            p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 1, physicsClientId=cid)
        self.r, self.a, self.cid, self.mode = r, a, cid, mode
        self.jmap = joint_map(kbd)[0]
        self.pp_len = a.pp.capsule_length
        # 消すときに遠くへ動かす物体(弦、硬いレール、その直後に作るフェルト jack._build_rail)の元の位置
        self.home = {b: p.getBasePositionAndOrientation(b, physicsClientId=cid) for b in (a.string, a.rail, a.rail + 1)}
        self.short: dict[tuple, int] = {}   # 絵だけの短い弦 {(x0, x1): body}

    def _place(self, b: int, show: bool) -> None:
        import pybullet as p
        pos, orn = self.home[b]
        if not show:
            pos = (pos[0] + HIDE_FAR[0], pos[1] + HIDE_FAR[1], pos[2] + HIDE_FAR[2])
        p.resetBasePositionAndOrientation(b, pos, orn, physicsClientId=self.cid)

    def set_view(self, cam: dict) -> list[str]:
        """カメラと隠す部品を当てる。戻り値: 実際に消した部品。"""
        import pybullet as p

        from src.physics.jack import DAMPER_LINK, JACK_LINK
        a, cid = self.a, self.cid
        hide = set(cam.get("hide", []))
        if self.mode == "gui":
            hide.discard("jack")
        jack_rgba = [1, 1, 1, 0] if "jack" in hide else (JACK_GUI_RGBA if self.mode == "gui" else [0.75, 0.55, 0.35, 1])
        p.changeVisualShape(a.jack, JACK_LINK, rgbaColor=jack_rgba, physicsClientId=cid)
        p.changeVisualShape(a.jack, DAMPER_LINK, rgbaColor=[0.6, 0.1, 0.1, 0 if "damper" in hide else 1],
                            physicsClientId=cid)
        self._place(a.rail, "rail" not in hide)
        self._place(a.rail + 1, "rail" not in hide)
        self._place(a.string, "string" not in hide)
        rng = tuple(cam.get("string_x", STRING_SHORT_M))
        if "string" in hide and rng not in self.short:
            pos, orn = self.home[a.string]
            x0, x1 = rng
            vis = p.createVisualShape(p.GEOM_CAPSULE, radius=a.jp.string_radius, length=x1 - x0,
                                      rgbaColor=[0.8, 0.8, 0.85, 1], physicsClientId=cid)
            b = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=-1, baseVisualShapeIndex=vis,
                                  basePosition=[a.key.pivot_world[0] + a.jack_x + (x0 + x1) / 2, pos[1], pos[2]],
                                  baseOrientation=orn, physicsClientId=cid)
            self.short[rng] = b
            self.home[b] = p.getBasePositionAndOrientation(b, physicsClientId=cid)
        for k, b in self.short.items():
            self._place(b, "string" in hide and k == rng)
        self.r.vm, self.r.pm = _cam_matrices(cam, self.r.w, self.r.h)
        return sorted(hide)

    def draw(self, vals) -> np.ndarray:
        """C4 の 5 個の関節の位置を写して 1 枚描く(pose_share.PoseReader.apply と同じ写し方)。"""
        import pybullet as p
        kb, kj, jb, jj = self.jmap
        p.resetJointState(kb, kj[0], float(vals[0]), physicsClientId=self.cid)
        p.resetJointStatesMultiDof(jb, jj, [[float(x)] for x in vals[1:]], physicsClientId=self.cid)
        return self.r.frame(None)

    def close(self) -> None:
        self.r.close()


def _worker_init(npz: str, width: int, height: int, ss: int) -> None:
    import signal
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    with np.load(npz) as z:
        _W["frames"] = z["frame_poses"]
    _W["r"] = _make_renderer(width, height, ss)
    _W["last"] = [None] * _W["r"].kbd.n


def draw(r, last: list, vals) -> np.ndarray:
    from src.physics.piano.keyboard_gui import apply_angles
    apply_angles(r.kbd, list(vals), last)
    return r.frame(None)                 # None = 姿勢は写し済み(Renderer.frame の描画と縮小だけを使う)


def _worker_frame(i: int) -> bytes:
    return draw(_W["r"], _W["last"], _W["frames"][i]).tobytes()


# ====================================================================== ハープシコードの静止画
def _camera_from_args(args) -> dict | None:
    vals = [args.cam_target, args.cam_distance, args.cam_yaw, args.cam_pitch]
    if all(v is None for v in vals):
        return None
    if any(v is None for v in vals):
        raise SystemExit("--cam-target・--cam-distance・--cam-yaw・--cam-pitch はそろえて指定する")
    return dict(label="custom", target=[float(x) for x in args.cam_target.split(",")], distance=args.cam_distance,
                yaw=args.cam_yaw, pitch=args.cam_pitch, fov=args.cam_fov, near=args.cam_near,
                hide=[h for h in (args.cam_hide or "").split(",") if h])


def harp_shots(ex: np.ndarray, dt: float) -> dict:
    """3 つの瞬間のステップ(1 回目の押し離し): 休止 = 押す前、しなり = 爪の角度が最大、戻り = タングの角度が最大。"""
    i_rel, i_2nd = int(round(HARP_SCHEDULE[1][0] / dt)), int(round(HARP_SCHEDULE[2][0] / dt))
    return {"rest": int(round(0.05 / dt)), "bend": int(np.argmax(ex[:i_rel, 0])),
            "return": i_rel + int(np.argmax(ex[i_rel:i_2nd, 1]))}


def main_harp_stills(args) -> None:
    import math

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.image as mpimg
    import matplotlib.pyplot as plt
    import yaml

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cams = HARP_CANDIDATES
    if args.cands:
        cams = {int(n): HARP_CANDIDATES[int(n)] for n in args.cands.split(",")}
    custom = _camera_from_args(args)
    if custom is not None:
        cams = {0: custom}

    poses, t_steps, routed, ex, gf = run_physics_harp()
    dt = t_steps[1] - t_steps[0]
    ev = [r.ev for r in routed]
    for e in ev:
        log(f"   {e.t_sim:6.3f} s (video {e.t_sim * 10:6.2f} s)  {e.kind.value}")
    shots = harp_shots(ex, dt)
    t_rel = HARP_SCHEDULE[1][0]
    rest_pl, rest_tg = ex[i_rest, 0], ex[i_rest, 1]
    for name, i in shots.items():
        log(f"   {name:6s} step {i} t = {t_steps[i]:.3f} s: plectrum {math.degrees(ex[i, 0] - rest_pl):+6.2f} deg, "
            f"tongue {math.degrees(ex[i, 1] - rest_tg):+6.2f} deg, jack rise {ex[i, 2] * 1e3:5.2f} mm, "
            f"key dip {ex[i, 3] * 1e3:5.2f} mm")
    # 2 回目の前に休止へ戻ったか
    i2 = int(round(HARP_SCHEDULE[2][0] / dt)) - 1
    log("   rest check before 2nd press (|Δ| key jack damper tongue plectrum): "
        + " ".join(f"{d:.1e}" for d in np.abs(poses[i2] - poses[0])))
    for name, (lo, hi) in {"plectrum min": (t_rel, HARP_SCHEDULE[2][0])}.items():
        a, b = int(round(lo / dt)), int(round(hi / dt))
        k = a + int(np.argmin(ex[a:b, 0]))
        log(f"   return: plectrum most bent upward {math.degrees(ex[k, 0] - rest_pl):+.2f} deg at {t_steps[k]:.3f} s")

    files, hidden_used = {}, {}
    t0 = time.perf_counter()
    sc = HarpStillScene(args.renderer, args.width, args.height, args.supersample)
    t_build = time.perf_counter() - t0
    pp_len = sc.pp_len
    t_draw = []
    try:
        for n, cam in cams.items():
            hidden_used[n] = sc.set_view(cam)
            sc.draw(poses[shots["rest"]])          # 1 枚目は捨てる(GUI では最初の描画に準備の時間が入る)
            for name, i in shots.items():
                fn = out / f"cand{n}_{name}.png"
                t1 = time.perf_counter()
                img = sc.draw(poses[i])
                t_draw.append(time.perf_counter() - t1)
                mpimg.imsave(fn, img)
                files[(n, name)] = fn
            log(f"cand{n} ({cam['label']}) hidden {hidden_used[n]} -> {out}/cand{n}_*.png")
    finally:
        sc.close()
    log(f"   renderer {args.renderer}: build {t_build:.2f} s, draw {np.mean(t_draw):.3f} s/frame "
        f"({args.width}x{args.height} x supersample {args.supersample}, n = {len(t_draw)}); "
        f"900 frames ≈ {900 * np.mean(t_draw) / 60:.1f} min")
    for name, i in shots.items():
        d = ex[i, 0] - rest_pl
        log(f"   {name}: plectrum tip (L' = {pp_len * 1e3:.2f} mm) vertical {pp_len * math.sin(d) * 1e3:+.2f} mm, "
            f"toward jack {pp_len * (1 - math.cos(d)) * 1e3:.2f} mm")

    # 一覧(候補 × 3 枚)
    names = list(shots)
    fig, axs = plt.subplots(len(cams), 3, figsize=(15, 2.95 * len(cams)), squeeze=False)
    for row, n in enumerate(cams):
        for col, name in enumerate(names):
            ax = axs[row][col]
            ax.imshow(mpimg.imread(files[(n, name)]))
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(f"{name}  (t = {t_steps[shots[name]]:.3f} s)", fontsize=12)
            if col == 0:
                ax.set_ylabel(f"cand{n}\n{cams[n]['label']}", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "overview.png", dpi=110)
    plt.close(fig)
    meta = {f"cand{n}": dict(label=c["label"], target=[round(float(x), 4) for x in c["target"]],
                             distance=float(c["distance"]), yaw=float(c["yaw"]), pitch=float(c["pitch"]),
                             fov_deg=float(c["fov"]), near=float(c.get("near", 0.005)), hidden=hidden_used[n],
                             string_x_from_jack=[float(x) for x in c.get("string_x", STRING_SHORT_M)])
            for n, c in cams.items()}
    meta["_notes"] = dict(
        renderer=("gui = GUI + ER_BULLET_HARDWARE_OPENGL (same look as play mode; jack drawn semi-transparent "
                  "alpha 0.35, not hidden)" if args.renderer == "gui"
                  else "tiny = DIRECT + ER_TINY_RENDERER (no transparency; jack body hidden)"),
        units="m, deg (target/distance/near in m)",
        yaw="-90 = from player side along string (+x), 90 = from back, 0 = from right (-y), 180 = from left (+y, string side)",
        hidden="visual only in this render (physics unchanged). jack = jack body; damper = damper cloth; "
               "string = long string replaced by a visual segment string_x_from_jack [m] along x",
        press_gf=float(gf), shots={k: float(t_steps[i]) for k, i in shots.items()},
        events=[f"{e.t_sim:.3f} {e.kind.value}" for e in ev])
    with open(out / "cameras.yaml", "w", encoding="utf-8") as fh:
        yaml.safe_dump(meta, fh, sort_keys=False, allow_unicode=True)
    log(f"-> {out}/overview.png, cameras.yaml")


# ====================================================================== ハープシコードの動画
HARP_VIDEO_CAND = 3            # 人間が選んだ視点(前の左寄り、少し下から。距離 45 mm)
HARP_OUT_DEFAULT = PROJECT_ROOT / "renders" / "harpsichord_c4_pluck_slow.mp4"
MAX_MINUTES = 40.0             # 絵の見込みがこれを超えたら supersample を 1 にする(指示)


def main_harp_video(args) -> None:
    """ハープシコード 1 鍵(C4)の爪の拡大スロー動画。物理 → 音 → 絵(GUI + OpenGL、1 プロセス)→ ffmpeg。
    絵を 1 プロセスで描く理由: GUI 接続は 1 プロセスに 1 つで、窓を 6 つ並べるのは重い(静止画で 1 枚 約 1 s)。"""
    import math

    import matplotlib.image as mpimg

    from src.events.types import EventKind

    from .auto_video import ffmpeg_cmd
    out = Path(args.out) if args.out else HARP_OUT_DEFAULT
    out.parent.mkdir(parents=True, exist_ok=True)
    wav, npz = out.with_suffix(".wav"), out.with_name(out.stem + "_poses.npz")
    png = out.with_name(out.stem + "_frame.png")
    png_tg = out.with_name(out.stem + "_tongue.png")
    slow = args.slow
    T: dict = {}
    t_all = time.perf_counter()

    # ① 物理
    t0 = time.perf_counter()
    poses, t_steps, routed, ex, gf = run_physics_harp()
    dt = t_steps[1] - t_steps[0]
    n_frames = int(round(LENGTH_S * slow * args.fps))
    t_phys = np.arange(n_frames) / args.fps / slow
    frame_poses = interp_poses(poses, t_steps, t_phys)
    ev = [r.ev for r in routed]
    np.savez_compressed(npz, step_poses=poses, t_steps=t_steps, frame_poses=frame_poses, t_frames_phys=t_phys,
                        extra=ex, slow=slow, fps=args.fps, ev_t=np.array([e.t_sim for e in ev]),
                        ev_kind=np.array([e.kind.value for e in ev]))
    T["physics"] = time.perf_counter() - t0
    log(f"① physics {T['physics']:.1f} s, press {gf:.0f} gf, {len(routed)} events, {n_frames} frames -> {npz}")
    for e in ev:
        log(f"   {e.t_sim:6.3f} s (video {e.t_sim * slow:6.2f} s)  {e.kind.value}")
    shots = harp_shots(ex, dt)
    for name, i in shots.items():
        log(f"   {name:6s} t = {t_steps[i]:.3f} s (video {t_steps[i] * slow:5.2f} s): plectrum "
            f"{math.degrees(ex[i, 0] - ex[0, 0]):+6.2f} deg, tongue {math.degrees(ex[i, 1] - ex[0, 1]):+6.2f} deg")
    i2 = int(round(HARP_SCHEDULE[2][0] / dt)) - 1
    log("   rest check before 2nd press (|Δ| key jack damper tongue plectrum): "
        + " ".join(f"{d:.1e}" for d in np.abs(poses[i2] - poses[0])))

    # ② 音
    t0 = time.perf_counter()
    y = render_audio(routed, slow, LENGTH_S, wav)
    T["audio"] = time.perf_counter() - t0
    log(f"② audio {T['audio']:.1f} s, peak {20 * np.log10(max(1e-12, float(np.abs(y).max()))):.1f} dBFS -> {wav}")
    for e in ev:
        if e.kind == EventKind.DAMPER_TOUCH:
            tv = e.t_sim * slow
            log(f"   damper_touch at video {tv:5.2f} s: RMS before {rms_db(y, tv - 0.3):6.1f} dBFS, "
                f"+0.5 s {rms_db(y, tv + 0.5):6.1f}, +1.5 s {rms_db(y, tv + 1.5):6.1f}")

    # ③ ④ 絵(GUI + OpenGL、白い背景、半透明のジャック)と ffmpeg
    cam = HARP_CANDIDATES[HARP_VIDEO_CAND]
    t0 = time.perf_counter()
    sc = HarpStillScene("gui", args.width, args.height, args.supersample)
    hidden = sc.set_view(cam)
    T["build"] = time.perf_counter() - t0
    try:
        sc.draw(frame_poses[0])                  # 1 枚目は捨てる(最初の描画に準備の時間が入る)
        t1 = time.perf_counter()
        for i in range(5):
            sc.draw(frame_poses[i])
        est = (time.perf_counter() - t1) / 5 * n_frames / 60
        log(f"③ cand{HARP_VIDEO_CAND} hidden {hidden}; estimate {est:.1f} min at supersample {sc.r.ss}")
        if est > MAX_MINUTES and sc.r.ss > 1:
            sc.r.ss = 1                          # Renderer.frame の縮小だけが ss を使う
            log(f"   > {MAX_MINUTES:.0f} min -> supersample 1")
        T["supersample"] = sc.r.ss
        t0 = time.perf_counter()
        proc = subprocess.Popen(ffmpeg_cmd(out, wav, args.width, args.height, args.fps), stdin=subprocess.PIPE)
        try:
            for i in range(n_frames):
                proc.stdin.write(sc.draw(frame_poses[i]).tobytes())
                if (i + 1) % int(args.fps) == 0 or i + 1 == n_frames:
                    el = time.perf_counter() - t0
                    log(f"  [frames] {i + 1}/{n_frames}  {el:.0f} s, eta {el / (i + 1) * (n_frames - i - 1):.0f} s")
        finally:
            proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError("ffmpeg が失敗した")
        T["frames+ffmpeg"] = time.perf_counter() - t0
        # 確かめ用の 1 枚(補間なしのステップの姿勢): 1 回目の爪がいちばんしなった瞬間、タングがいちばん倒れた瞬間
        mpimg.imsave(png, sc.draw(poses[shots["bend"]]))
        mpimg.imsave(png_tg, sc.draw(poses[shots["return"]]))
        log(f"frames -> {png}, {png_tg}")
    finally:
        sc.close()
    T["total"] = time.perf_counter() - t_all
    log(f"-> {out} ({out.stat().st_size / 1e6:.1f} MB)")
    log("times [s]: " + ", ".join(f"{k} {v:.1f}" for k, v in T.items()))


# ====================================================================== ② 音(両方の楽器で共通)
def render_audio(routed, slow: float, length: float, wav: Path | None = None) -> np.ndarray:
    """演奏モードの --speed 0.1 と同じ考え方: イベントの時刻を slow 倍に引き延ばし、普通の速さ・高さで鳴らす。
    音源は演奏モードと同じ DualParams(ハプシコード human_v1(4' 込み)+ ピアノ piano_human_v1、各リミッター + 和のリミッター)。
    Routed の楽器の名前で、どちらの音源で鳴らすかが決まる。"""
    from . import audio_export as A
    from src.audio.dual import DualParams, Routed
    from src.audio.synths import load_synth_params
    from src.physics.piano.gui import piano_synth_params
    params = DualParams(load_synth_params(), piano_synth_params({})[0])
    stretched = [Routed(r.instrument, replace(r.ev, t_sim=r.ev.t_sim * slow), r.t * slow) for r in routed]
    y = A.render(stretched, length * slow, params=params)
    if wav is not None:
        A.write_wav24(wav, y)
    return y


def rms_db(y: np.ndarray, t_video: float, win_s: float = 0.05) -> float:
    """音が止まったかを見る: t_video から 50 ms の窓の RMS [dBFS]。"""
    from .audio_export import FS
    a, win = int(t_video * FS), int(win_s * FS)
    seg = y[a:a + win].astype(np.float64)
    return 20 * np.log10(max(1e-12, float(np.sqrt(np.mean(seg ** 2))))) if len(seg) else float("nan")


# ====================================================================== 全体
def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instrument", choices=("piano", "harpsichord"), default="piano")
    ap.add_argument("--stills", action="store_true", help="静止画だけ(ハープシコードの視点の候補)")
    ap.add_argument("--out-dir", default=str(PROJECT_ROOT / "renders" / "harpsichord_views" / "gui"))
    ap.add_argument("--renderer", choices=("gui", "tiny"), default="gui",
                    help="静止画の描画器(gui = 演奏モードと同じ OpenGL の見た目、tiny = ソフト)")
    ap.add_argument("--cands", help="描く候補の番号(例 2,3)。省略で全部")
    ap.add_argument("--cam-target", help="注視点 x,y,z [m]")
    ap.add_argument("--cam-distance", type=float)
    ap.add_argument("--cam-yaw", type=float)
    ap.add_argument("--cam-pitch", type=float)
    ap.add_argument("--cam-fov", type=float, default=30.0, help="縦の視野角 [度]")
    ap.add_argument("--cam-near", type=float, default=0.005, help="手前の面 [m]")
    ap.add_argument("--cam-hide", help="絵だけで消す部品 jack,string,damper,rail(カンマ区切り)")
    ap.add_argument("--out", default=None, help="既定: ピアノ renders/piano_c4_side_slow.mp4、"
                    "ハープシコード renders/harpsichord_c4_pluck_slow.mp4")
    ap.add_argument("--slow", type=float, default=10.0, help="引き延ばす倍率(10 = 1/10 の速さ)")
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--fps", type=float, default=60.0)
    ap.add_argument("--supersample", type=int, default=2)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args(argv)
    if args.stills:
        if args.instrument != "harpsichord":
            ap.error("静止画はハープシコードだけ(--instrument harpsichord --stills)")
        if args.width == 1920 and args.height == 1080:     # 静止画の大きさ(1280×720)を既定にする
            args.width, args.height = 1280, 720
        return main_harp_stills(args)
    if shutil.which("ffmpeg") is None:
        ap.error("ffmpeg が見つからない(PATH)")
    if args.instrument == "harpsichord":
        return main_harp_video(args)
    out = Path(args.out or OUT_DEFAULT)
    out.parent.mkdir(parents=True, exist_ok=True)
    wav, npz = out.with_suffix(".wav"), out.with_name(out.stem + "_poses.npz")
    png = out.with_name(out.stem + "_frame.png")
    slow = args.slow
    T: dict = {}
    t_all = time.perf_counter()

    # ① 物理
    t0 = time.perf_counter()
    poses, t_steps, routed = run_physics()
    n_frames = int(round(LENGTH_S * slow * args.fps))
    t_phys = np.arange(n_frames) / args.fps / slow          # フレーム i の物理の時刻
    frame_poses = interp_poses(poses, t_steps, t_phys)
    ev = [r.ev for r in routed]
    np.savez_compressed(npz, step_poses=poses, t_steps=t_steps, frame_poses=frame_poses, t_frames_phys=t_phys,
                        slow=slow, fps=args.fps, ev_t=np.array([e.t_sim for e in ev]),
                        ev_kind=np.array([e.kind.value for e in ev]))
    T["physics"] = time.perf_counter() - t0
    log(f"① physics {T['physics']:.1f} s, {len(routed)} events, {n_frames} frames -> {npz}")
    for e in ev:
        extra = f" v={e.data['velocity']:.3f} m/s" if "velocity" in e.data else ""
        log(f"   {e.t_sim:6.3f} s (video {e.t_sim * slow:6.2f} s)  {e.kind.value}{extra}")

    # 2 回目を押す前に休止へ戻ったか(C4 の 7 個の角度。押す直前のステップと t = 0 の差)
    from src.physics.piano.gui import N_POSE
    i2 = int(round(SCHEDULE[3][0] / (t_steps[1] - t_steps[0])))
    diff = np.abs(poses[i2, :N_POSE] - poses[0, :N_POSE])
    log("   rest check before 2nd press (|Δ| rad, key whippen jack hammer lever damper rail[m]): "
        + " ".join(f"{d:.2e}" for d in diff))

    # ② 音
    t0 = time.perf_counter()
    y = render_audio(routed, slow, LENGTH_S, wav)
    T["audio"] = time.perf_counter() - t0
    log(f"② audio {T['audio']:.1f} s, peak {20 * np.log10(max(1e-12, float(np.abs(y).max()))):.1f} dBFS -> {wav}")
    for tv in (1.5, 3.9, 4.6, 6.0, 9.0, 12.0, 13.3, 14.2, 14.9):
        log(f"   audio RMS at video {tv:5.2f} s: {rms_db(y, tv):6.1f} dBFS")

    # ③ ④ 絵と ffmpeg
    from .auto_video import ffmpeg_cmd
    t0 = time.perf_counter()
    proc = subprocess.Popen(ffmpeg_cmd(out, wav, args.width, args.height, args.fps), stdin=subprocess.PIPE)
    ctx = mp.get_context("spawn")
    done = 0
    try:
        with ctx.Pool(args.workers, initializer=_worker_init,
                      initargs=(str(npz), args.width, args.height, args.supersample)) as pool:
            for buf in pool.imap(_worker_frame, range(n_frames), chunksize=1):
                proc.stdin.write(buf)
                done += 1
                if done % int(args.fps) == 0 or done == n_frames:
                    el = time.perf_counter() - t0
                    log(f"  [frames] {done}/{n_frames}  {el:.0f} s, eta {el / done * (n_frames - done):.0f} s")
    finally:
        proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("ffmpeg が失敗した")
    T["frames+ffmpeg"] = time.perf_counter() - t0

    # 打弦の瞬間の 1 フレーム(構図の確かめ用)
    from src.events.types import EventKind
    strikes = [e.t_sim for e in ev if e.kind == EventKind.HAMMER_STRIKE]
    if strikes:
        import matplotlib.image as mpimg
        fi = int(round(strikes[0] * slow * args.fps))
        r = _make_renderer(args.width, args.height, args.supersample)
        mpimg.imsave(png, draw(r, [None] * r.kbd.n, frame_poses[min(fi, n_frames - 1)]))
        r.close()
        log(f"frame {fi} (1st hammer_strike) -> {png}")
    T["total"] = time.perf_counter() - t_all
    log(f"-> {out} ({out.stat().st_size / 1e6:.1f} MB)")
    log("times [s]: " + ", ".join(f"{k} {v:.1f}" for k, v in T.items()))


if __name__ == "__main__":
    main()
