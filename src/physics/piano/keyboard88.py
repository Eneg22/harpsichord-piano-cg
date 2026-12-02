"""E1a: ピアノ 88 鍵(A0〜C8)。自動演奏モード(src/physics/auto_gui.py)だけが使う。仕様: spec/piano/keyboard88.yaml。

13 鍵の PianoKeyboard(P7)と同じ組み立て・並べ方で、鍵の数と最低音だけを替える:
  ・機構は 88 鍵とも C4 の値(簡略化。keyboard88.yaml)
  ・物理のプロセス(見た目なし)は 100 mm 間隔(keyboard.yaml の physics.spacing)、描画は鍵盤の並び
    (アクションは半音ごとに 13.71 mm、頭はピアノの並び。白鍵 52・黒鍵 36)
  ・鍵の番号 k は 0〜87(物理の中)。MIDI のノート番号は 21 + k(midi() / index())
  ・衝突のビットは 8 鍵ごとに使い回す(keyboard88.yaml の collision_bit_cycle。action.py の MAX_KEYS = 16 は実際は 15 鍵まで)
13 鍵のコード(keyboard.py・rack.py・action.py)は読むだけで変えない。
R1a: kinematic_idle_dampers=True(リアルタイム演奏だけが使う。既定は無効)で、弾いていない鍵のダンパーを物理で解かずに計算する
  (src/physics/piano/idle_dampers.py)。無効のときは今までと同じ道(PianoRack.step など)を通る。
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import time

import pybullet as p

from ..key import PROJECT_ROOT
from ..pose_share import HEADER
from ..units import load_spec
from .action import MAX_KEYS, PianoAction
from .keyboard import PianoKeyboard, key_action_params, load_piano_keyboard
from .idle_dampers import KinematicIdleDampers
from .rack import PUBLISH_EVERY, PianoRack, StepTimes

KEYBOARD88_SPEC = PROJECT_ROOT / "spec" / "piano" / "keyboard88.yaml"


def load_keyboard88(path: str | Path = KEYBOARD88_SPEC):
    """(ピアノの鍵盤の値(SI), 88 鍵の頭の並べ方 KeyboardParams, 使い回すビットの周期, assumed の一覧)。"""
    si88, a88 = load_spec(path)
    si, kb13, assumed = load_piano_keyboard()
    # 頭の並べ方の計算(head_boxes・key_y・is_sharp・note_name)は鍵の数と最低音しか見ないので、そこだけ替える。
    # pc_keys は使わない(自動演奏モードは PC キーボードで弾かない)
    kb = replace(kb13, lowest_midi=int(si88["lowest_midi"]), n_keys=int(si88["keys"]), pc_keys=())
    cycle = int(si88["collision_bit_cycle"])
    if not 0 < cycle <= MAX_KEYS:
        raise ValueError(f"collision_bit_cycle は 1〜{MAX_KEYS}: {cycle}")
    return si, kb, cycle, assumed + ["piano_keyboard88." + x for x in a88]


class PianoKeyboard88(PianoKeyboard):
    """88 鍵。使い方は PianoKeyboard と同じ(set_force(k, f) → step()、set_pedal、reset_to_rest)。k = 0〜87。"""

    def __init__(self, cid: int | None = None, time_step: float | None = None, share_pose: bool = True,
                 visuals: bool = False, sink=None, settle: bool = True, spread: bool | None = None,
                 kinematic_idle_dampers: bool = False):
        """kinematic_idle_dampers: R1a。True = 弾いていない(眠っている)鍵のダンパーを物理で解かずに計算する(リアルタイム演奏用)。
        MIDI の再生・動画・保存する計算は False(既定)のまま使う。"""
        # PianoKeyboard.__init__ は 13 鍵の値を読むので呼ばず、同じ手順をここで行う(並べ方は親の key_y をそのまま使う)
        self.si, self.kb, self.bit_cycle, self.assumed = load_keyboard88()
        self.spread = (not visuals) if spread is None else spread
        PianoRack.__init__(self, self.kb.n_keys, cid=cid, time_step=time_step, share_pose=share_pose,
                           visuals=visuals, sink=sink, settle=settle)
        self.pedal = False
        self.rail = self._build_shared_rail() if visuals else None
        self.idle = KinematicIdleDampers(self) if kinematic_idle_dampers else None
        if self.idle is not None:
            for k, a in enumerate(self.acts):
                if self.idle.can_adopt(a):
                    self.idle.adopt(k)

    def _make_acts(self, ap, n: int, spacing: float, visuals: bool) -> list[PianoAction]:
        # key_index は衝突のビット(と接触の記憶を消すステップのずらし方)だけに使われるので、使い回してよい(keyboard88.yaml)
        return [PianoAction(key_action_params(ap, self.si, self.kb, k), self.cid, pivot_xy=(0.0, self.key_y(k)),
                            visuals=visuals, key_index=k % self.bit_cycle) for k in range(n)]

    def midi(self, k: int) -> int:
        return self.kb.midi(k)

    def index(self, midi: int) -> int | None:
        """MIDI のノート番号 → 鍵の番号 0〜87(範囲外は None)。"""
        k = midi - self.kb.lowest_midi
        return k if 0 <= k < self.n else None

    # ------------------------------------------------------------------ R1a: 弾いていない鍵のダンパーを計算する
    def set_pedal(self, on: bool) -> bool:
        """無効のときは PianoKeyboard と同じ。有効のときは、計算の側の鍵にはペダルを伝えない(起こさない)。"""
        if self.idle is None:
            return super().set_pedal(on)
        if on == self.pedal:
            return False
        self.pedal = on
        self.idle.set_pedal(on)
        for a, kin in zip(self.acts, self.idle.on):
            if not kin:
                a.set_pedal(on)
        self.ev.pedal(self.t, on)
        return True

    def reset_to_rest(self) -> None:
        """R: 全部を物理に戻してから休止へ(ペダルの状態は今のまま)。計算の側も休止の角度へ。"""
        if self.idle is not None:
            self.idle.release_all()
            m = self.idle.model
            m.pedal = self.pedal
            self.idle._pedal_q.clear()
            m.rail_y, m.rail_v = (m.dp.rail_up_y if self.pedal else m.dp.rail_rest_y), 0.0
            m.reset_pose(m.dp.pedal_phi if self.pedal else m.rest_phi)
        super().reset_to_rest()

    def pose_angles(self, k: int) -> tuple:
        """鍵 k の描画の角度(PianoAction.pose_angles と同じ並び)。計算の側の鍵は、ダンパーとレールを計算の値にする。"""
        a = self.acts[k]
        if self.idle is None or not self.idle.on[k]:
            return a.pose_angles()
        s = a.state()
        m = self.idle.model
        return (s[0], s[2], s[4], s[8], s[6], m.phi, m.rail_y - m.dp.rail_rest_y)

    def publish(self) -> None:
        if self.idle is None:
            return super().publish()
        self._pub += 1
        vals = []
        for k in range(self.n):
            vals += self.pose_angles(k)
        with self.pose.get_lock():
            self.pose[0], self.pose[1], self.pose[2] = float(self._pub), self.t, time.perf_counter()
            self.pose[HEADER:HEADER + len(vals)] = vals

    def step(self) -> tuple[list, StepTimes]:
        """無効のときは PianoRack.step。有効のときの違い:
          ① 押す力を受け取った計算の側の鍵を、物理に戻す(release)。計算の側の鍵の apply_inputs は呼ばない(眠っていて何もしない)
          ③ 計算の側のダンパーを 1 ステップ進め、その鍵のイベントの値は計算の値にする。眠った鍵を計算の側にする(adopt)"""
        idle = self.idle
        if idle is None:
            return super().step()
        pc = time.perf_counter
        t0 = pc()
        on = idle.on
        for k, (a, f) in enumerate(zip(self.acts, self.forces_n)):
            if on[k]:
                if f <= 0:
                    a._f_req = 0.0      # set_front_force と同じ(眠っているので鍵への書き込みはしない)
                    continue
                idle.release(k)
            a.set_front_force(f)
            a.apply_inputs()
        t1 = pc()
        p.stepSimulation(physicsClientId=self.cid)
        t2 = pc()
        self.k += 1
        self.t = self.k * self.dt
        idle.advance()
        samples = []
        for k, a in enumerate(self.acts):
            a.after_step()
            if on[k]:
                samples.append(idle.samples[k])
            else:
                if a.asleep and idle.can_adopt(a):
                    idle.adopt(k)
                    samples.append(idle.samples[k])
                else:
                    samples.append(a.event_sample())
        idle.check_released()
        evs = self.ev.update(self.t, samples)
        t3 = pc()
        if self.pose is not None and self.k % PUBLISH_EVERY == 0:
            self.publish()
        t4 = pc()
        return evs, StepTimes(t1 - t0, t2 - t1, t3 - t2, t4 - t3)
