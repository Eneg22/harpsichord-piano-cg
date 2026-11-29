"""ピアノ 13 鍵(P7)の部品のうち、楽器の切り替え(src/physics/dual_gui.py・dual.py)が使うもの:
KeyboardSession(13 鍵の 1 ステップ)と apply_angles(共有メモリの姿勢を描画の模型に写す)。

C2: 1 鍵の GUI(P6、PIANO_KEYS=1)を消した。C2 の 2 回目で、ピアノだけの GUI(--instrument piano --no-switch)と
1 プロセス版(--single-process)、それ専用の部品(カメラ、入力、報告、物理・描画のプロセス)を消した(Git の履歴に残る)。
演奏の入口は src/physics/keyboard_gui.py(切り替えあり)だけ。
"""
from __future__ import annotations

import pybullet as p

from src.events.types import EventKind
from src.input.commands import KeyboardInput, PedalInput

from ..key import KEY_LINK
from .action import JACK_LINK, LINK, REP_LINK
from .damper import DAMPER_LINK
from .gui import N_POSE, StatusLine
from .keyboard import PianoKeyboard


def apply_angles(kbd: PianoKeyboard, vals, last: list) -> None:
    """共有メモリの姿勢を模型に写す。前の値から変わった鍵だけ(休止して眠っている鍵は呼び出しなし。GUI の呼び出しは重い)。
    並びは PianoAction.pose_angles(鍵、ウィペン、ジャック、ハンマー、レバー、ダンパー、レールの高さ)。レールは 1 本(鍵 0 の値)。"""
    cid = kbd.cid
    for k, a in enumerate(kbd.acts):
        ang = tuple(vals[k * N_POSE:(k + 1) * N_POSE])
        if ang == last[k]:
            continue
        old = last[k]
        last[k] = ang
        p.resetJointState(a.key.body, KEY_LINK, ang[0], physicsClientId=cid)
        p.resetJointState(a.whippen, LINK, ang[1], physicsClientId=cid)
        p.resetJointState(a.whippen, JACK_LINK, ang[2], physicsClientId=cid)
        p.resetJointState(a.hammer, LINK, ang[3], physicsClientId=cid)
        p.resetJointState(a.whippen, REP_LINK, ang[4], physicsClientId=cid)
        p.resetJointState(a.damper.body, DAMPER_LINK, ang[5], physicsClientId=cid)
        if k == 0 and (old is None or old[6] != ang[6]):
            kbd.show_rail(ang[6])


class KeyboardSession:
    """13 鍵の 1 ステップ(入力 → 力 → stepSimulation → イベント)。入力の受け付けと表示は dual.PianoPart。"""

    def __init__(self, kbd: PianoKeyboard, force_gf: float):
        self.kbd = kbd
        self.n_keys = kbd.n
        self.dt = kbd.dt
        self.names = [kbd.note_name(k) for k in range(kbd.n)]
        self.ki = KeyboardInput(kbd.n, default_gf=force_gf)
        self.pedal = PedalInput()
        self.force_gf = force_gf
        self.n_press = [0] * kbd.n
        self.t_press = [0.0] * kbd.n
        self.out = StatusLine()

    @property
    def n(self) -> int:
        return self.kbd.k

    def set_force_gf(self, gf: float) -> None:
        self.force_gf = gf
        self.ki.default_gf = gf

    def tick(self) -> None:
        kbd = self.kbd
        for k in range(self.n_keys):
            kbd.set_force(k, self.ki.force(k))
        evs, _ = kbd.step()           # イベントはこの中で音声へ送る(sink = audio.post)
        for e in evs:                 # 打弦ごとに 1 行(C2: 計算時間と打弦の記録は、消した GUI の報告だけが使っていたので外した)
            if e.kind == EventKind.HAMMER_STRIKE:
                k = e.key_id
                self.out.line(f"[strike] {self.names[k]:3s} {e.data['velocity']:5.2f} m/s  "
                              f"{(e.t_sim - self.t_press[k]) * 1e3:4.0f} ms after press (force {self.ki.strength_gf[k]:.0f} gf)")
