"""E1a: 楽譜を 88 鍵の物理(DIRECT、実時間の待ちなし)で最後まで回し、フレームごとの姿勢と全イベントを記録する。

なぜ実時間でなく先に計算するか: 88 鍵はペダルを踏むたびに全部の鍵が起き、1 ステップ 約 5 ms(持ち時間 1 ms の 5 倍)が
  0.1〜0.2 s 続く(E1a の前半の測定)。動画なら待つだけで済み、物理の動き(action.py / damper.py)を変えなくてよい。
入力は演奏モードと同じ共通層(KeyboardInput・PedalInput)に、楽譜の入力元(score.ScoreSource のコマンド)を流す。
  鍵の番号: コマンドは MIDI のノート番号。物理の鍵の番号(0〜87)へは PianoKeyboard88.index で直す。
  押す力は演奏モードと同じく、押した瞬間から一定(KeyboardInput.force)。
姿勢: フレーム i(時刻 i / fps)の姿勢 = その時刻を越えた最初のステップの後の角度(ずれは 1 ステップ = 1 ms 未満)。
イベント: 音声へ送るもの(sink。演奏モードと同じ。backcheck・damper_stop は入らない)を、鍵の番号を MIDI に直して残す。
E1b: ハプシコード 61 鍵(run_physics_harpsichord)。同じ形で、鍵盤は HarpsichordKeyboard61、イベント層は 13 鍵と同じ
  KeyboardEventLayer(鍵ごとの状態機械)、押す力の既定は 13 鍵と同じ(key.yaml の input.press_force = 50 gf)。ペダルなし。
  姿勢は鍵ごとに 5 個(鍵、ジャック、ダンパー、タング、爪)。
"""
from __future__ import annotations

import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from src.events.types import Event, EventKind
from src.input.commands import KeyboardInput, KeyCommand, PedalInput
from src.physics.piano.gui import N_POSE
from src.physics.piano.keyboard88 import PianoKeyboard88

from .score import Score


POSE_NAMES = {"piano": ["key", "whippen", "jack", "hammer", "rep_lever", "damper", "rail_offset_m"],
              "harpsichord": ["key", "jack", "damper", "tongue", "plectrum"]}


@dataclass
class Recording:
    fps: float
    t_frames: np.ndarray        # (F,) [s]
    poses: np.ndarray           # (F, 88, N_POSE) float32(鍵、ウィペン、ジャック、ハンマー、レバー、ダンパー、レールの高さ)
    events: list[Event]         # key_id = MIDI のノート番号
    lowest_midi: int
    length: float
    step_us: np.ndarray         # 1 ステップの計算時間 [µs]
    wall_s: float
    instrument: str = "piano"   # E1b: "harpsichord" のとき poses は (F, 61, 5)

    def save(self, path: str | Path) -> None:
        """npz(あとで描き方を変えるとき・ウェブで再生するときに読む)。イベントは列ごとの配列にする。"""
        ev = self.events
        np.savez_compressed(
            path, fps=self.fps, t_frames=self.t_frames, poses=self.poses, lowest_midi=self.lowest_midi,
            length=self.length,
            pose_names=np.array(POSE_NAMES[self.instrument]), instrument=self.instrument,
            ev_t=np.array([e.t_sim for e in ev]), ev_kind=np.array([e.kind.value for e in ev]),
            ev_midi=np.array([e.key_id for e in ev], np.int16),
            ev_velocity=np.array([float(e.data.get("velocity", np.nan)) for e in ev]),
            ev_speed_mm_s=np.array([float(e.data.get("speed_mm_s", np.nan)) for e in ev]))

    def count(self, kind: EventKind, midi: int | None = None) -> int:
        return sum(1 for e in self.events if e.kind == kind and (midi is None or e.key_id == midi))


def load_recording(path: str | Path) -> dict:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def run_physics(score: Score, fps: float = 60.0, progress=None) -> Recording:
    """楽譜を最後まで回す。progress(t_sim, 長さ, 起きている鍵の数) を 1 秒ごとに呼ぶ。"""
    events: list[Event] = []
    kbd = PianoKeyboard88(share_pose=False, sink=events.append)
    lowest = kbd.kb.lowest_midi

    ki = KeyboardInput(kbd.n, default_gf=200.0)
    pedal = PedalInput()
    cmds = score.commands()
    n_frames = int(round(score.length * fps))
    poses = np.zeros((n_frames, kbd.n, N_POSE), np.float32)
    t_frames = np.arange(n_frames) / fps
    n_steps = int(round(score.length / kbd.dt))
    step_us = np.zeros(n_steps)
    acts = kbd.acts

    def grab(i: int) -> None:
        poses[i] = [a.pose_angles() for a in acts]

    fi, ci = 0, 0
    if n_frames:
        grab(0)
        fi = 1
    pc = time.perf_counter
    w0 = pc()
    every = int(round(1.0 / kbd.dt))
    for s in range(n_steps):
        t = kbd.t
        while ci < len(cmds) and cmds[ci][0] <= t + 1e-9:     # このステップで受け取るコマンド
            c = cmds[ci][1]
            ci += 1
            if isinstance(c, KeyCommand):
                k = kbd.index(c.key)
                if k is not None:
                    ki.apply(replace(c, key=k))
            elif pedal.apply(c):
                kbd.set_pedal(pedal.down)
        a = pc()
        for k in range(kbd.n):
            kbd.set_force(k, ki.force(k))
        kbd.step()
        step_us[s] = (pc() - a) * 1e6
        while fi < n_frames and t_frames[fi] <= kbd.t + 1e-9:
            grab(fi)
            fi += 1
        if progress is not None and (s + 1) % every == 0:
            progress(kbd.t, score.length, sum(1 for x in acts if not x.asleep))
    while fi < n_frames:     # 丸めで最後のフレームが残ったとき
        grab(fi)
        fi += 1
    wall = pc() - w0
    kbd.close()
    evs = [replace(e, key_id=e.key_id + lowest) for e in events]   # 鍵の番号 → MIDI のノート番号
    return Recording(fps, t_frames, poses, evs, lowest, score.length, step_us, wall)


def run_physics_harpsichord(score: Score, fps: float = 60.0, progress=None) -> Recording:
    """E1b: ハプシコード 61 鍵で楽譜を最後まで回す。progress(t_sim, 長さ, 押している鍵の数) を 1 秒ごとに呼ぶ。"""
    import pybullet as p

    from src.events.keyboard_events import KeyboardEventLayer
    from src.input.commands import GF
    from src.physics.keyboard61 import N_POSE as N_POSE_H, HarpsichordKeyboard61

    events: list[Event] = []
    cid = p.connect(p.DIRECT)
    try:
        kbd = HarpsichordKeyboard61(cid)
        kbd.settle(0.3)
        lowest, dt = kbd.kb.lowest_midi, kbd.sim.time_step
        ev = KeyboardEventLayer(kbd.n, sink=events.append)
        ev.update(0.0, kbd.event_samples())
        ki = KeyboardInput(kbd.n, default_gf=kbd.inp.press_force / GF)
        cmds = score.commands()
        n_frames = int(round(score.length * fps))
        poses = np.zeros((n_frames, kbd.n, N_POSE_H), np.float32)
        t_frames = np.arange(n_frames) / fps
        n_steps = int(round(score.length / dt))
        step_us = np.zeros(n_steps)

        def grab(i: int) -> None:
            poses[i] = np.asarray(kbd.pose_angles()).reshape(kbd.n, N_POSE_H)

        fi, ci = 0, 0
        if n_frames:
            grab(0)
            fi = 1
        pc = time.perf_counter
        w0 = pc()
        every = int(round(1.0 / dt))
        t = 0.0
        for s in range(n_steps):
            while ci < len(cmds) and cmds[ci][0] <= t + 1e-9:     # このステップで受け取るコマンド(ペダルは無視)
                c = cmds[ci][1]
                ci += 1
                if isinstance(c, KeyCommand):
                    k = kbd.index(c.key)
                    if k is not None:
                        ki.apply(replace(c, key=k))
            a = pc()
            for k in range(kbd.n):
                kbd.set_force(k, ki.force(k))
            kbd.step()
            t = (s + 1) * dt
            ev.update(t, kbd.event_samples())     # イベントはこの中で events へ(sink)
            step_us[s] = (pc() - a) * 1e6
            while fi < n_frames and t_frames[fi] <= t + 1e-9:
                grab(fi)
                fi += 1
            if progress is not None and (s + 1) % every == 0:
                progress(t, score.length, len(ki.pressed_keys()))
        while fi < n_frames:
            grab(fi)
            fi += 1
        wall = pc() - w0
    finally:
        p.disconnect(cid)
    evs = [replace(e, key_id=e.key_id + lowest) for e in events]   # 鍵の番号 → MIDI のノート番号
    return Recording(fps, t_frames, poses, evs, lowest, score.length, step_us, wall, instrument="harpsichord")
