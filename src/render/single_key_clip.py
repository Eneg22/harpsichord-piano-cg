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


# ====================================================================== 全体
def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    ap.add_argument("--slow", type=float, default=10.0, help="引き延ばす倍率(10 = 1/10 の速さ)")
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--fps", type=float, default=60.0)
    ap.add_argument("--supersample", type=int, default=2)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args(argv)
    if shutil.which("ffmpeg") is None:
        ap.error("ffmpeg が見つからない(PATH)")
    out = Path(args.out)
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
    from . import audio_export as A
    from src.audio.dual import DualParams, Routed
    from src.audio.synths import load_synth_params
    from src.physics.piano.gui import piano_synth_params
    t0 = time.perf_counter()
    params = DualParams(load_synth_params(), piano_synth_params({})[0])
    stretched = [Routed(r.instrument, replace(r.ev, t_sim=r.ev.t_sim * slow), r.t * slow) for r in routed]
    dur = LENGTH_S * slow
    y = A.render(stretched, dur, params=params)
    A.write_wav24(wav, y)
    T["audio"] = time.perf_counter() - t0
    log(f"② audio {T['audio']:.1f} s, peak {20 * np.log10(max(1e-12, float(np.abs(y).max()))):.1f} dBFS -> {wav}")
    # 音が止まったか: 50 ms の窓の RMS [dBFS] を、damper_touch の前後で出す
    win = int(0.05 * A.FS)

    def rms_db(t_video: float) -> float:
        a = int(t_video * A.FS)
        seg = y[a:a + win].astype(np.float64)
        return 20 * np.log10(max(1e-12, float(np.sqrt(np.mean(seg ** 2))))) if len(seg) else float("nan")
    for tv in (1.5, 3.9, 4.6, 6.0, 9.0, 12.0, 13.3, 14.2, 14.9):
        log(f"   audio RMS at video {tv:5.2f} s: {rms_db(tv):6.1f} dBFS")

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
