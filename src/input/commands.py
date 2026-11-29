"""H6: 入力の共通の形と、押されている鍵の状態。

入力元(PC キーボード・後で MIDI・テストの台本)はすべて KeyCommand を作り、KeyboardInput.apply() に渡す。
物理側は KeyboardInput.force(k) だけを見る(入力元を知らない)。

強さ v は「前端を押す力 [gf]」。省略したら既定(spec/harpsichord/key.yaml の input.press_force = 50 gf)。
  MIDI を足すときは、ベロシティ → gf の対応を MIDI の入力元の中で決めて、ここには gf で渡す。
  ハプシコードの音量は強さで変わらない(CLAUDE.md)。強さが変えるのは鍵の動き(と機構音の大きさ)だけ。
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from src.physics.units import GRAVITY_STD

GF = GRAVITY_STD * 1e-3   # 1 gf [N]

# ハプシコードの押す力の ↑↓(C2: src/physics/key_gui.py から移した)。ピアノの段は src/physics/piano/gui.py の FORCE_LEVELS_GF
FORCE_STEP_GF = 10.0                      # ↑↓ 1 回で変える押す力
FORCE_MIN_GF, FORCE_MAX_GF = 10.0, 200.0  # 下限は鍵の静的な重さ(約 4 gf)より大きく、上限は H1 の GUI のスライダーと同じ


class Action(str, Enum):
    PRESS = "press"
    RELEASE = "release"


@dataclass(frozen=True, slots=True)
class KeyCommand:
    action: Action
    key: int                     # 鍵の番号(0 = C4 … 12 = C5)
    strength_gf: float | None = None   # 押す強さ [gf]。None = 既定。RELEASE では使わない
    t: float = 0.0               # 入力元が受け取った時刻(perf_counter またはシミュレーション時刻。ログ用)
    source: str = ""             # "pc" / "midi" / "script" など(ログ用)


class KeyboardInput:
    """押されている鍵と、その強さを持つ。押した / 離した の通知(KeyCommand)だけで状態を変える。"""

    def __init__(self, n_keys: int, default_gf: float = 50.0):
        self.n_keys = n_keys
        self.default_gf = default_gf
        self.down = [False] * n_keys
        self.strength_gf = [default_gf] * n_keys
        self.log: list[KeyCommand] = []       # 受け付けたコマンド(状態が変わったものだけ)

    def apply(self, cmd: KeyCommand) -> bool:
        """コマンドを反映する。範囲外の鍵や、状態が変わらないもの(押下中にもう一度押す等)は無視して False。"""
        k = cmd.key
        if not 0 <= k < self.n_keys:
            return False
        if cmd.action == Action.PRESS:
            if self.down[k]:
                return False
            self.down[k] = True
            self.strength_gf[k] = self.default_gf if cmd.strength_gf is None else cmd.strength_gf
        else:
            if not self.down[k]:
                return False
            self.down[k] = False
        self.log.append(cmd)
        return True

    def press(self, key: int, strength_gf: float | None = None, t: float = 0.0, source: str = "") -> bool:
        return self.apply(KeyCommand(Action.PRESS, key, strength_gf, t, source))

    def release(self, key: int, t: float = 0.0, source: str = "") -> bool:
        return self.apply(KeyCommand(Action.RELEASE, key, None, t, source))

    def release_all(self, t: float = 0.0, source: str = "") -> None:
        for k in range(self.n_keys):
            self.release(k, t, source)

    def force(self, key: int) -> float:
        """鍵 key の前端を押す力 [N](離していれば 0)。"""
        return self.strength_gf[key] * GF if self.down[key] else 0.0

    def pressed_keys(self) -> list[int]:
        return [k for k in range(self.n_keys) if self.down[k]]


# ====================================================================== P5: ペダル
class PedalAction(str, Enum):
    DOWN = "down"   # 踏む
    UP = "up"       # 離す


@dataclass(frozen=True, slots=True)
class PedalCommand:
    """ペダルを踏む / 離す。入力元(PC キーボードの Option(B1 でスペースから変えた)、将来の MIDI の CC64)はこの形にする。
    今はオンとオフだけ(半分だけ踏む「ハーフペダル」は扱わない)。"""
    action: PedalAction
    pedal: str = "sustain"       # ペダルの種類(今はサステインだけ)
    t: float = 0.0
    source: str = ""


class PedalInput:
    """ペダルの状態。鍵と同じく、踏んだ / 離した の通知(PedalCommand)だけで状態を変える(キーリピートに頼らない)。"""

    def __init__(self):
        self.down = False
        self.log: list[PedalCommand] = []

    def apply(self, cmd: PedalCommand) -> bool:
        """状態が変わったら True(踏んだままもう一度踏む等は無視)。"""
        want = cmd.action == PedalAction.DOWN
        if want == self.down:
            return False
        self.down = want
        self.log.append(cmd)
        return True
