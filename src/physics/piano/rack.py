"""P0: 計測とテスト専用。同じ C4 の鍵(P6 の組み立て = stage "p5")を N 本、横(y)に並べて同時に動かす。

音高・鍵盤の並び・黒鍵は作らない(P7 で作る)。GUI の既定の動作は変えない(GUI はこれを使わない)。
並べる間隔の既定は 23.5 mm(白鍵の幅。鍵の胴の幅 20 mm より広いので、形どうしは重ならない)。

1 ステップ(step):
  ① 鍵ごとに 押す力 → apply_inputs(自前の力の計算と、PyBullet の状態の読み出し・力の書き込み)
  ② stepSimulation(1 回。全部の鍵をまとめて進める)
  ③ 鍵ごとに after_step(打弦・ダンパーの判定)と event_sample → イベント層(鍵ごとの状態機械)
  ④ (GUI と同じく 2 ms ごとに)姿勢を共有メモリ(multiprocessing.Array)に書く
timed=True のとき、①〜④の時間を毎ステップ記録する(rows)。
"""
from __future__ import annotations

import math
import multiprocessing as mp
import time
from dataclasses import dataclass

import pybullet as p

from src.events.piano_events import PianoEventLayer

from ..pose_share import HEADER
from .action import PianoAction, StrikeLog, load_action
from .damper import DamperLog

SPACING = 0.0235       # 鍵の間隔 [m](白鍵の幅)
STAGE = "p5"           # P6 の組み立て(GUI と同じ)
N_POSE = 7             # gui.py の N_POSE と同じ(鍵ごとの関節の角度の数)
PUBLISH_EVERY = 2      # [ステップ](gui.py の PUBLISH_EVERY_S = 2 ms)


@dataclass
class StepTimes:
    """1 ステップの内訳 [s]。"""
    forces: float      # ① 押す力 + apply_inputs
    step: float        # ② stepSimulation
    events: float      # ③ after_step + event_sample + イベント層
    pose: float        # ④ 姿勢の書き込み(書かないステップは 0)


class PianoRack:
    """C4 の鍵 N 本(同じ組み立て)を 1 つの接続の中に並べる。"""

    def __init__(self, n: int, cid: int | None = None, spacing: float = SPACING, time_step: float | None = None,
                 share_pose: bool = True, visuals: bool = False, sink=None, settle: bool = True):
        """visuals: False(既定)= 物理のプロセスと同じく、見た目だけの部品を作らない(PianoAction の説明)。
        P7: sink = イベント層の送り先(音声の post)。settle=False = 落ち着かせない(描画のプロセス。stepSimulation を呼ばない)。"""
        self.own = cid is None
        self.cid = p.connect(p.DIRECT) if cid is None else cid
        ap, _ = load_action(time_step=time_step, stage=STAGE)
        self.ap = ap
        self.acts = self._make_acts(ap, n, spacing, visuals)
        self.n = n
        self.dt = ap.sim.time_step
        self.forces_n = [0.0] * n
        if settle:
            self.settle()
        self.ev = PianoEventLayer(n, sink=sink)
        self.ev.update(0.0, [a.event_sample() for a in self.acts])
        self.t = 0.0
        self.k = 0
        # 共有メモリ: GUI と同じ形(回数, t_sim, t_wall, 角度 × N_POSE)を鍵の数だけ
        self.pose = mp.get_context("spawn").Array("d", HEADER + n * N_POSE, lock=True) if share_pose else None
        self._pub = 0

    def _make_acts(self, ap, n: int, spacing: float, visuals: bool) -> list[PianoAction]:
        """鍵を組み立てる(P7 の PianoKeyboard が並べ方を変える)。P0: 同じ C4 を y に spacing ずつ。"""
        return [PianoAction(ap, self.cid, pivot_xy=(0.0, i * spacing), visuals=visuals, key_index=i) for i in range(n)]

    # ------------------------------------------------------------------ 休止(PianoAction.settle を全部の鍵で同時に)
    def _step_untimed(self) -> None:
        for a, f in zip(self.acts, self.forces_n):
            a.set_front_force(f)
            a.apply_inputs()
        p.stepSimulation(physicsClientId=self.cid)
        for a in self.acts:
            a.after_step()

    def settle(self, seconds: float = 0.3) -> None:
        """PianoAction.settle と同じ手順を、全部の鍵をそろえて行う(1 本ずつ settle すると、その間 ほかの鍵には
        自前の力がかからず、落ちてしまう)。"""
        m = int(seconds / self.dt)
        self.forces_n = [0.0] * self.n
        enabled = [a.sleep_enabled for a in self.acts]
        for a in self.acts:
            a.sleep_enabled = False      # PianoAction.settle と同じく、この間は眠らせない
        for _ in range(m):
            self._step_untimed()
        for a in self.acts:
            a.key.calibrate_back_felt(a.key.joint_state()[0])
            a.reset_to_rest()
        for _ in range(m):
            self._step_untimed()
        for a in self.acts:
            a.rest_pose = (a.key.joint_state()[0], a.whippen_state()[0], a.jack_state()[0], a.hammer_state()[0])
            a.rep_rest = a.rep_state()[0]
            a.damper.rest_phi = a.damper.state()[0]
        for a in self.acts:
            a.reset_to_rest()
            a.log = StrikeLog()
            a.damper.log = DamperLog()
            a.t = 0.0
        for a, e in zip(self.acts, enabled):
            a.sleep_enabled = e

    # ------------------------------------------------------------------ 1 ステップ
    def set_force(self, i: int, force_n: float) -> None:
        self.forces_n[i] = force_n

    def publish(self) -> None:
        """姿勢を共有メモリに書く(gui.py の physics_main の publish と同じ形。角度は読み出し済みの状態から)。"""
        self._pub += 1
        vals = []
        for a in self.acts:
            vals += a.pose_angles()
        with self.pose.get_lock():
            self.pose[0], self.pose[1], self.pose[2] = float(self._pub), self.t, time.perf_counter()
            self.pose[HEADER:HEADER + len(vals)] = vals

    def step(self) -> tuple[list, StepTimes]:
        """1 ステップ進める。戻り値: (このステップのイベント, 内訳の時間)。"""
        pc = time.perf_counter
        t0 = pc()
        for a, f in zip(self.acts, self.forces_n):
            a.set_front_force(f)
            a.apply_inputs()
        t1 = pc()
        p.stepSimulation(physicsClientId=self.cid)
        t2 = pc()
        self.k += 1
        self.t = self.k * self.dt
        samples = []
        for a in self.acts:
            a.after_step()
            samples.append(a.event_sample())
        evs = self.ev.update(self.t, samples)
        t3 = pc()
        if self.pose is not None and self.k % PUBLISH_EVERY == 0:
            self.publish()
        t4 = pc()
        return evs, StepTimes(t1 - t0, t2 - t1, t3 - t2, t4 - t3)

    def close(self) -> None:
        if self.own and p.isConnected(self.cid):
            p.disconnect(self.cid)


# ====================================================================== 動かし方(計測用の台本)
PRESS_GF = 200.0       # GUI の既定(P0 で 200 gf)
RAMP_S = 0.01


def ramp(force_gf: float, t_since: float) -> float:
    from src.input.commands import GF
    return force_gf * GF * min(1.0, t_since / RAMP_S)


class Script:
    """鍵ごとの「押す時刻・離す時刻・力」の並び。force_at(i, t) が鍵 i の前端の力 [N]。"""

    def __init__(self, n: int, presses: list[list[tuple[float, float, float]]]):
        self.n = n
        self.presses = presses   # 鍵ごとに [(押す時刻, 離す時刻, 力 [gf]), ...]

    def force_at(self, i: int, t: float) -> float:
        for t_on, t_off, gf in self.presses[i]:
            if t_on <= t < t_off:
                return ramp(gf, t - t_on + 1e-3)   # 最初のステップで ramp の 1 段目(press_hold と同じ)
        return 0.0


def make_script(kind: str, n: int, seconds: float, seed: int = 1, hold: float = 0.3, period: float = 0.7,
                force_gf: float = PRESS_GF) -> Script:
    """kind:
      "rest"   全部休止
      "one"    鍵 0 だけ、hold 押す → 離すを period ごとに
      "all"    全部同時に(同じ時刻)
      "random" 鍵ごとにばらばらの時刻・長さ・力(演奏に近い。60〜1000 gf の対数一様、押す 0.08〜0.6 s、離す 0.05〜0.8 s)
    """
    import random
    pres: list[list] = [[] for _ in range(n)]
    if kind == "rest":
        pass
    elif kind in ("one", "all"):
        keys = [0] if kind == "one" else range(n)
        t = 0.05
        while t < seconds:
            for i in keys:
                pres[i].append((t, t + hold, force_gf))
            t += period
    elif kind == "random":
        rng = random.Random(seed)
        for i in range(n):
            t = rng.uniform(0.0, 0.5)
            while t < seconds:
                h = rng.uniform(0.08, 0.6)
                gf = math.exp(rng.uniform(math.log(60), math.log(1000)))
                pres[i].append((t, t + h, gf))
                t += h + rng.uniform(0.05, 0.8)
    else:
        raise ValueError(kind)
    return Script(n, pres)


def run_script(rack: PianoRack, script: Script, seconds: float, on_step=None) -> list:
    """台本どおりに seconds だけ進める。各ステップの StepTimes を返す。on_step(rack, evs) は毎ステップ呼ぶ。"""
    out = []
    t0 = rack.t
    for _ in range(int(round(seconds / rack.dt))):
        t = rack.t - t0
        for i in range(rack.n):
            rack.set_force(i, script.force_at(i, t))
        evs, st = rack.step()
        out.append(st)
        if on_step is not None:
            on_step(rack, evs)
    return out
