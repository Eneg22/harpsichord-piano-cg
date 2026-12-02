"""E1b: ハプシコード 61 鍵(F1〜F6)。表示(--mode full)と動画の書き出し(src/render/)だけが使う。仕様: spec/harpsichord/keyboard61.yaml。

13 鍵の Keyboard(H6、src/physics/keyboard.py)と同じ組み立て・並べ方で、鍵の数と最低音だけを替える:
  ・機構は 61 鍵とも今の C4 の値(黒鍵は今の黒鍵の値)。機構は半音ごとの等間隔、鍵の頭だけ鍵盤の並び、色は反転(13 鍵と同じ)
  ・鍵の番号 k は 0〜60(物理の中)。MIDI のノート番号は 29 + k(midi() / index())
  ・見た目の弦の長さ: C4 から上は 13 鍵と同じ式、C4 より下は短く詰める(string_geometry、keyboard61.yaml の strings_bass)
  ・衝突のビットは 8 鍵ごとに使い回す(keyboard61.yaml の collision_bit_cycle)
  ・物理と描画で同じ並べ方(実時間で動かさないので、ピアノ 88 鍵のように物理だけ離して置く必要がない)
姿勢: 鍵ごとに 5 個(鍵の回転、ジャックの直動、ダンパー、タング、爪。src/physics/pose_share.py と同じ並び)。
13 鍵のコード(keyboard.py・jack.py)は、弦の長さの計算を string_geometry に分けただけ(13 鍵の値は変わらない)。
H1: realtime=True のときだけ、settle() のあとに速い進め方(src/physics/keyboard61_rt.py の Realtime61。休止の鍵を眠らせる、
  呼び出しを減らす)を用意する。進めるのは step_events()(イベント層込み)。既定(False)は今のまま(動画の書き出しと同じ道。差 0)。
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pybullet as p

from .jack import load_mechanism
from .key import PROJECT_ROOT
from .keyboard import Keyboard, load_keyboard_params
from .pose_share import JOINTS_PER_KEY, joint_map
from .units import load_spec

KEYBOARD61_SPEC = PROJECT_ROOT / "spec" / "harpsichord" / "keyboard61.yaml"
C4_MIDI = 60
N_POSE = JOINTS_PER_KEY
MAX_BITS = 31            # 使えるビット 0〜30(1 << 31 は pybullet の符号付き 32 ビットを超える)


def load_keyboard61(path: str | Path = KEYBOARD61_SPEC):
    """(61 鍵の頭の並べ方 KeyboardParams, 61 鍵の値(SI), assumed の一覧)。"""
    si61, a61 = load_spec(path)
    kb13, a_kb = load_keyboard_params()
    # 頭の並べ方の計算は鍵の数と最低音しか見ないので、そこだけ替える。PC キーボードでは弾かない(pc_keys なし)
    kb = replace(kb13, lowest_midi=int(si61["lowest_midi"]), n_keys=int(si61["keys"]), pc_keys=())
    if kb.is_sharp(0):
        raise ValueError("鍵 0 は白鍵にする(頭の配置の基準)")
    cycle = int(si61["collision_bit_cycle"])
    if not 0 < cycle <= MAX_BITS:
        raise ValueError(f"collision_bit_cycle は 1〜{MAX_BITS}: {cycle}")
    return kb, si61, a_kb + ["keyboard61." + x for x in a61]


class HarpsichordKeyboard61(Keyboard):
    """61 鍵。使い方は Keyboard と同じ(set_force(k, f) → step()、event_samples()、settle)。k = 0〜60。"""

    def __init__(self, client: int, time_step: float | None = None, realtime: bool = False, sink=None):
        """realtime / sink: H1 のリアルタイム演奏だけ(上の説明)。組み立ては realtime によらず同じ。"""
        self.realtime, self._rt_sink, self.rt = bool(realtime), sink, None
        kp, sim, inp, jp, pp, tp, assumed = load_mechanism(time_step)
        if pp is None or tp is None:
            raise ValueError("61 鍵は爪とタングありの構成(13 鍵と同じ)")
        kb, si61, a61 = load_keyboard61()
        self.bit_cycle = int(si61["collision_bit_cycle"])
        self.bass_exp = float(si61["strings_bass"]["scaling_exponent"])
        self.max_front = float(si61["strings_bass"]["max_front"])
        self.inp, self.assumed = inp, assumed + a61
        super().__init__(client, kb, kp, sim, jp, pp, tp)
        self.jmap = joint_map(self)

    # ------------------------------------------------------------------ 組み立て(13 鍵から替えるところ)
    def string_geometry(self, k: int, jp) -> tuple[float, float]:
        s = self.kb.midi(k) - C4_MIDI                       # C4 からの半音の数
        e = self.kb.string_exp if s >= 0 else self.bass_exp
        length = jp.string_length * 2.0 ** (-e * s / 12)
        front = min(self.kb.pluck_fraction * length, self.max_front)   # C4 から上は 13 鍵と同じ(0.15·L ≤ 105 mm)
        return length, length / 2 - front

    def _set_collision_groups(self) -> None:
        for k in range(len(self.keys)):
            bit = 1 << (k % self.bit_cycle)
            for body in self.bodies_of(k):
                for link in range(-1, p.getNumJoints(body, physicsClientId=self.cid)):
                    p.setCollisionFilterGroupMask(body, link, bit, bit, physicsClientId=self.cid)

    # ------------------------------------------------------------------ H1: リアルタイム用
    def settle(self, seconds: float = 0.3) -> None:
        super().settle(seconds)
        if self.realtime:
            from .keyboard61_rt import Realtime61
            self.rt = Realtime61(self, self._rt_sink)    # 休止の状態を読むので、落ち着かせたあとに作る

    def step_events(self) -> list:
        """realtime のとき: 1 ステップ進めて、このステップのイベントを返す(sink にも渡す)。"""
        return self.rt.step()

    def n_awake(self) -> int:
        return self.rt.n_awake() if self.rt is not None else self.n

    # ------------------------------------------------------------------ 鍵の番号
    def midi(self, k: int) -> int:
        return self.kb.midi(k)

    def index(self, midi: int) -> int | None:
        k = midi - self.kb.lowest_midi
        return k if 0 <= k < self.n else None

    def note_name(self, k: int) -> str:
        return self.kb.note_name(k)

    # ------------------------------------------------------------------ 姿勢(記録と描画)
    def pose_angles(self) -> list[float]:
        """全鍵の関節の位置(鍵ごとに N_POSE 個。pose_share.PoseWriter と同じ並び)。"""
        cid, out = self.cid, []
        for kb_, kj, jb, jj in self.jmap:
            out.append(p.getJointState(kb_, kj[0], physicsClientId=cid)[0])
            out += [st[0] for st in p.getJointStates(jb, jj, physicsClientId=cid)]
        return out

    def set_pose(self, vals, last: list | None = None) -> list:
        """関節の位置を模型に写す(前の値から変わった鍵だけ。stepSimulation は呼ばない)。pose_share.PoseReader.apply と同じ。"""
        if last is None:
            last = [None] * self.n
        if len(vals) != self.n * N_POSE:
            raise ValueError("姿勢の数が鍵の数と合わない")
        cid = self.cid
        for k, (kb_, kj, jb, jj) in enumerate(self.jmap):
            q = tuple(vals[k * N_POSE:(k + 1) * N_POSE])
            if q == last[k]:
                continue
            last[k] = q
            p.resetJointState(kb_, kj[0], q[0], physicsClientId=cid)
            p.resetJointStatesMultiDof(jb, jj, [[x] for x in q[1:]], physicsClientId=cid)
        return last
