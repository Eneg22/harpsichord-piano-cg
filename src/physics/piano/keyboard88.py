"""E1a: ピアノ 88 鍵(A0〜C8)。自動演奏モード(src/physics/auto_gui.py)だけが使う。仕様: spec/piano/keyboard88.yaml。

13 鍵の PianoKeyboard(P7)と同じ組み立て・並べ方で、鍵の数と最低音だけを替える:
  ・機構は 88 鍵とも C4 の値(簡略化。keyboard88.yaml)
  ・物理のプロセス(見た目なし)は 100 mm 間隔(keyboard.yaml の physics.spacing)、描画は鍵盤の並び
    (アクションは半音ごとに 13.71 mm、頭はピアノの並び。白鍵 52・黒鍵 36)
  ・鍵の番号 k は 0〜87(物理の中)。MIDI のノート番号は 21 + k(midi() / index())
  ・衝突のビットは 8 鍵ごとに使い回す(keyboard88.yaml の collision_bit_cycle。action.py の MAX_KEYS = 16 は実際は 15 鍵まで)
13 鍵のコード(keyboard.py・rack.py・action.py)は読むだけで変えない。
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from ..key import PROJECT_ROOT
from ..units import load_spec
from .action import MAX_KEYS, PianoAction
from .keyboard import PianoKeyboard, key_action_params, load_piano_keyboard
from .rack import PianoRack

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
                 visuals: bool = False, sink=None, settle: bool = True, spread: bool | None = None):
        # PianoKeyboard.__init__ は 13 鍵の値を読むので呼ばず、同じ手順をここで行う(並べ方は親の key_y をそのまま使う)
        self.si, self.kb, self.bit_cycle, self.assumed = load_keyboard88()
        self.spread = (not visuals) if spread is None else spread
        PianoRack.__init__(self, self.kb.n_keys, cid=cid, time_step=time_step, share_pose=share_pose,
                           visuals=visuals, sink=sink, settle=settle)
        self.pedal = False
        self.rail = self._build_shared_rail() if visuals else None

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
