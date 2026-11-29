"""PA6: ピアノの出力の最後に置くピークリミッター(先読みつき)。仕様: spec/audio/piano.yaml の output.limiter。

なぜ: 普段の大きさ(200 gf の音階で −14 LUFS)まで全体の音量を上げると、大きな和音のピークが 0 dBFS を超えて割れる。
  全体の音量を下げて割れを防ぐ(P7〜PA4 のやり方)のをやめ、上限を超える瞬間だけ音量を下げる。

作り方(サンプルごと、numba):
  r[n] = min(1, 上限 / |x[n]|)                         … その 1 サンプルを上限に収める倍率
  入ってきたサンプルは L サンプル(先読み)遅らせて出す。まだ出していない L + 1 個の r の最小値を「目標」とする。
  下げ(アタック): 目標が今の倍率 g より小さくなったら、L サンプルかけて直線で目標まで下げる
    (傾きは「今の傾き」と「(目標 − g)/L」の急な方。そのサンプルが出るときには、倍率が必ずその r 以下になっている)。
  戻り(リリース): 下げ終わってから、目標に向けて時定数 release_s で指数的に戻す(目標を超えない)。
  上限に届かない音: r が常に 1 → g も 1 のまま。L サンプル遅れるだけで、値は変わらない(1 との差が 1e-6 未満は 1 に丸める)。
  最後に、念のため上限で切る(数値の誤差のぶん。上の作り方では切られない)。
遅れ: 先読み L サンプル(spec の lookahead_s。2 ms 以下: 打弦 → 音の遅れを増やしすぎないため)。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numba import njit


@dataclass(frozen=True)
class LimiterParams:
    enabled: bool = False
    ceiling_db: float = -1.0       # 上限 [dBFS]
    lookahead_s: float = 0.001     # 先読み [s](= 遅れ)
    release_s: float = 0.2         # 戻りの時定数 [s]


@njit(cache=True)
def _limit(x, n, ceil, L, rel, dbuf, rbuf, st):
    """x[:n] をその場で処理する。dbuf / rbuf: 長さ L+1 のリングバッファ(遅らせたサンプル / その r)。
    st = [書く位置, g, 傾き, 下げの残りサンプル数, 下げの行き先, いちばん下げた倍率]。"""
    w = int(st[0])
    g, slope, left, dest, gmin = st[1], st[2], int(st[3]), st[4], st[5]
    M = L + 1
    for i in range(n):
        v = x[i]
        a = abs(v)
        r = 1.0 if a <= ceil else ceil / a
        dbuf[w] = v
        rbuf[w] = r
        w += 1
        if w == M:
            w = 0
        # 目標 = まだ出していない L + 1 個の r の最小値(L は 2 ms で 100 個未満。毎回数えても軽い)
        tgt = 1.0
        for j in range(M):
            if rbuf[j] < tgt:
                tgt = rbuf[j]
        if tgt < g - 1e-12 and (left == 0 or tgt < dest):
            s = (tgt - g) / L if L > 0 else tgt - g
            slope = s if (left == 0 or s < slope) else slope
            dest = tgt if left == 0 else min(dest, tgt)
            left = L if L > 0 else 1
        if left > 0:
            g += slope
            left -= 1
            if g <= dest or left == 0:
                g = dest
                left = 0
        elif g < tgt:
            g = tgt - (tgt - g) * rel
            if g > 1.0 - 1e-6 and tgt >= 1.0:
                g = 1.0
        if g < gmin:
            gmin = g
        y = dbuf[w] * g             # w は今いちばん古い(L サンプル前の)サンプル
        if y > ceil:
            y = ceil
        elif y < -ceil:
            y = -ceil
        x[i] = y
    st[0], st[1], st[2], st[3], st[4], st[5] = w, g, slope, left, dest, gmin


class Limiter:
    def __init__(self, fs: float, p: LimiterParams):
        self.p = p
        self.L = max(0, int(round(p.lookahead_s * fs)))
        self.ceil = 10.0 ** (p.ceiling_db / 20.0)
        self.rel = math.exp(-1.0 / max(1.0, p.release_s * fs))
        self.dbuf = np.zeros(self.L + 1)
        self.rbuf = np.ones(self.L + 1)
        self.st = np.array([0.0, 1.0, 0.0, 0.0, 1.0, 1.0])
        if p.enabled:
            self.process(np.zeros(16))     # numba のコンパイル(キャッシュ済みならすぐ)
            self.reset_stats()

    @property
    def latency_samples(self) -> int:
        """先読みによる遅れ(サンプル数)。"""
        return self.L

    def process(self, x: np.ndarray) -> None:
        """x(float64、その場で書き換える)。無効なら何もしない。"""
        if self.p.enabled:
            _limit(x, len(x), self.ceil, self.L, self.rel, self.dbuf, self.rbuf, self.st)

    @property
    def max_reduction_db(self) -> float:
        """これまでにいちばん下げた量 [dB](正の数。下げていなければ 0)。"""
        return max(0.0, -20.0 * math.log10(max(self.st[5], 1e-12)))

    def reset_stats(self) -> None:
        self.st[5] = self.st[1]
