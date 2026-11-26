"""H6: PC キーボード(pybullet の GUI のキー通知)を入力元にする。A W S E D F T G Y H U J K → 鍵 0〜12。
P5: スペース → サステインペダル(PcPedalSource)。

H1 で作った方式(KeyLatch)を鍵ごとに使う: KEY_IS_DOWN は OS のキーリピートの影響を受けることがあるので見ない。
KEY_WAS_TRIGGERED(押した)と KEY_WAS_RELEASED(離した)の通知だけで状態を切り替える。

同時押しの取りこぼしの切り分け: PC キーボードは機種によって同時に押せるキーの数に制限がある(ロールオーバー)。
  raw_log を有効にすると、pybullet から受け取ったキーの通知(時刻・キー・フラグ)をすべて残す。
  押したはずのキーの TRIG がログに無ければ、キーボード(または OS)の段階で落ちている。
  ログに TRIG があるのに鍵が動かなければ、こちらの処理の問題。
"""
from __future__ import annotations

import pybullet as p

from .commands import Action, KeyCommand, PedalAction, PedalCommand

FLAG_NAMES = ((p.KEY_WAS_TRIGGERED, "TRIG"), (p.KEY_IS_DOWN, "DOWN"), (p.KEY_WAS_RELEASED, "REL"))


def flag_str(state: int | None) -> str:
    if state is None:
        return ""
    return "|".join(name for bit, name in FLAG_NAMES if state & bit)


class KeyLatch:
    """押されているかどうかを自分で保持する(H1)。

    getKeyboardEvents の KEY_IS_DOWN は OS のキーリピートの影響を受けることがあるので使わない。
    KEY_WAS_TRIGGERED(押した)と KEY_WAS_RELEASED(離した)の通知だけで状態を切り替え、
    押したままの繰り返し通知(すでに押下中の TRIGGERED)は無視する。
    """

    def __init__(self, code: int):
        self.code = code
        self.down = False

    def update(self, keys: dict[int, int]) -> bool:
        st = keys.get(self.code)
        if st is None:
            return self.down
        if st & p.KEY_WAS_TRIGGERED and st & p.KEY_WAS_RELEASED:
            # 1 回の取得の間に押して離した(ごく短い打鍵)。このループだけ押したことにして取りこぼさない
            self.down = False
            return True
        if st & p.KEY_WAS_TRIGGERED:
            self.down = True
        elif st & p.KEY_WAS_RELEASED:
            self.down = False
        return self.down


class PcKeyboardSource:
    """getKeyboardEvents() の結果から KeyCommand を作る。毎ループ poll() を呼ぶ。"""

    def __init__(self, chars: tuple[str, ...] | list[str], raw_log: bool = False):
        self.codes = [ord(c.lower()) for c in chars]     # pybullet は英字を小文字の文字コードで返す
        self.latches = [KeyLatch(c) for c in self.codes]
        self.was_down = [False] * len(self.codes)
        self.raw_log_enabled = raw_log
        self.raw_log: list[tuple[float, int, int]] = []  # (t, キーの文字コード, フラグ)。鍵盤のキーだけ

    def poll(self, keys: dict[int, int], t: float, strength_gf: float | None = None) -> list[KeyCommand]:
        """keys = p.getKeyboardEvents()。押した / 離した が変わった鍵のコマンドを返す。

        1 回の取得の間に押して離した(ごく短い打鍵)は、H1 と同じくこのループだけ押したことにし、次の poll で離す。
        """
        out: list[KeyCommand] = []
        for k, (code, latch) in enumerate(zip(self.codes, self.latches)):
            st = keys.get(code)
            if st is not None and self.raw_log_enabled:
                self.raw_log.append((t, code, st))
            down = latch.update(keys)   # 通知がない鍵も呼ぶ(短い打鍵の「このループだけ押した」を次で離すため)
            if down and not self.was_down[k]:
                out.append(KeyCommand(Action.PRESS, k, strength_gf, t, "pc"))
            elif not down and self.was_down[k]:
                out.append(KeyCommand(Action.RELEASE, k, None, t, "pc"))
            self.was_down[k] = down
        return out

    def held(self) -> list[int]:
        return [k for k, d in enumerate(self.was_down) if d]

    def save_raw_log(self, path) -> None:
        with open(path, "w") as fh:
            fh.write("t_s,key_char,code,flags\n")
            for t, code, st in self.raw_log:
                fh.write(f"{t:.6f},{chr(code)},{code},{flag_str(st)}\n")


PEDAL_KEY = ord(" ")   # P5: サステインペダル = スペースキー(CLAUDE.md)。pybullet はスペースを文字コード 32 で返す


class PcPedalSource:
    """スペースキー → サステインペダル(押している間だけ踏む)。鍵と同じ KeyLatch(押した・離したの通知だけを見る)。"""

    def __init__(self, code: int = PEDAL_KEY, raw_log: bool = False):
        self.code = code
        self.latch = KeyLatch(code)
        self.was_down = False
        self.raw_log_enabled = raw_log
        self.raw_log: list[tuple[float, int, int]] = []

    def poll(self, keys: dict[int, int], t: float) -> list[PedalCommand]:
        st = keys.get(self.code)
        if st is not None and self.raw_log_enabled:
            self.raw_log.append((t, self.code, st))
        down = self.latch.update(keys)
        out = []
        if down != self.was_down:
            out.append(PedalCommand(PedalAction.DOWN if down else PedalAction.UP, "sustain", t, "pc"))
        self.was_down = down
        return out
