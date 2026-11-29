"""H6: PC キーボード(pybullet の GUI のキー通知)を入力元にする。A W S E D F T G Y H U J K → 鍵 0〜12。
P5: スペース → サステインペダル(PcPedalSource)。B1 で Option(⌥)に変えた(スペースは何もしない)。

B1: 離した通知の取りこぼしの安全網(KeyLatch.update に t を渡したときだけ働く)。
  押している間、pybullet は毎回の取得にそのキーを KEY_IS_DOWN で返す(B1 で確かめた。2 ms おきの読み取りで取りこぼし 0)。
  そこで、押しているはずのキーが、KEY_IS_DOWN も KEY_WAS_TRIGGERED もないまま MISSING_RELEASE_S 続いたら、離したことにする。
  なぜすぐ離さないか: K2 では「押し続けている Shift の通知が約 90 ms おきにしか来ない」ことがあった。その間に誤って離さないため。
  状態の切り替えは今までどおり押した・離したの通知で行う(キーリピートに頼らない)。KEY_IS_DOWN は「まだ押している」の確認にだけ使う。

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

MISSING_RELEASE_S = 0.3   # B1: 押しているはずのキーが、これだけ「押している」と返らなければ離したことにする [s]
                          # K2 で見た通知の間(約 90 ms)の 3 倍。取りこぼしたときに鳴り続けるのは最大でこの時間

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

    def __init__(self, code: int, missing_release_s: float | None = None):
        self.code = code
        self.down = False
        self.missing_release_s = MISSING_RELEASE_S if missing_release_s is None else missing_release_s
        self.t_seen: float | None = None   # B1: 押している印(TRIG / IS_DOWN)を最後に見た時刻
        self.n_forced = 0                   # B1: 安全網で離したことにした回数(ログ用)

    def update(self, keys: dict[int, int], t: float | None = None) -> bool:
        """t(秒)を渡すと、B1 の安全網(離した通知の取りこぼし)が働く。t なしは今までどおり。"""
        st = keys.get(self.code)
        if t is not None and self.down:
            if st is not None and st & (p.KEY_IS_DOWN | p.KEY_WAS_TRIGGERED):
                self.t_seen = t
            elif st is None or not st & p.KEY_WAS_RELEASED:
                if self.t_seen is None:
                    self.t_seen = t
                elif t - self.t_seen >= self.missing_release_s:
                    # 押しているはずなのに、しばらく pybullet が「押している」と返さない → 離した通知が落ちたとみなす
                    self.down = False
                    self.n_forced += 1
                    return False
        if st is None:
            return self.down
        if st & p.KEY_WAS_TRIGGERED and st & p.KEY_WAS_RELEASED:
            # 1 回の取得の間に押して離した(ごく短い打鍵)。このループだけ押したことにして取りこぼさない
            self.down = False
            return True
        if st & p.KEY_WAS_TRIGGERED:
            self.down = True
            self.t_seen = t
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
            n0 = latch.n_forced
            down = latch.update(keys, t)   # 通知がない鍵も呼ぶ(短い打鍵の「このループだけ押した」を次で離すため)
            if down and not self.was_down[k]:
                out.append(KeyCommand(Action.PRESS, k, strength_gf, t, "pc"))
            elif not down and self.was_down[k]:
                # 安全網で離したときは source を分けて、ログで見分けられるようにする
                out.append(KeyCommand(Action.RELEASE, k, None, t, "pc-safety" if latch.n_forced > n0 else "pc"))
            self.was_down[k] = down
        return out

    def held(self) -> list[int]:
        return [k for k, d in enumerate(self.was_down) if d]

    def n_forced(self) -> int:
        """B1: 安全網で離したことにした回数(全鍵の合計)。"""
        return sum(l.n_forced for l in self.latches)

    def save_raw_log(self, path) -> None:
        with open(path, "w") as fh:
            fh.write("t_s,key_char,code,flags\n")
            for t, code, st in self.raw_log:
                fh.write(f"{t:.6f},{chr(code)},{code},{flag_str(st)}\n")


# B1: サステインペダル = Option(⌥)。pybullet は左右どちらの Option も B3G_ALT(65308)で返す(B1 で確かめた)。
#   スペースから変えた理由: キーボードの同時押しの限界(ロールオーバー)で、スペース + 3 つのキーが取れない機種がある。
#   Option は修飾キーなので、Option + 3 つのキーが取れる(人間がキーボードビューアで確かめた)。Option 中も英字は小文字のコードで届く。
#   スペース(32)は何にも割り当てない。
PEDAL_KEY = p.B3G_ALT

# R = 全鍵を休止位置へ(C2: src/physics/key_gui.py から移した)。鍵盤のキー(A W S E D F T G Y H U J K)と重ならない
RESET_KEY = ord("r")


class PcPedalSource:
    """Option → サステインペダル(押している間だけ踏む)。鍵と同じ KeyLatch(押した・離したの通知 + B1 の安全網)。"""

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
        n0 = self.latch.n_forced
        down = self.latch.update(keys, t)
        out = []
        if down != self.was_down:
            src = "pc-safety" if self.latch.n_forced > n0 else "pc"
            out.append(PedalCommand(PedalAction.DOWN if down else PedalAction.UP, "sustain", t, src))
        self.was_down = down
        return out
