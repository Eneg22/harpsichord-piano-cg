"""PA6: ラウドネス(ITU-R BS.1770-4 の integrated loudness、LUFS)。依存を足さず numpy・scipy で書く。

手順(BS.1770-4):
  1) K 特性の重み付け: 2 段の 2 次 IIR(1 段目 = 頭の影響を表す高域の棚 +4 dB、2 段目 = RLB の高域通過 約 38 Hz)
  2) 400 ms のブロック(75 % 重ね = 100 ms おき)ごとの平均二乗 z_j。チャンネルの重みはすべて 1(L・R・C)
  3) ブロックの大きさ l_j = −0.691 + 10·log10(Σ_c z_jc)
  4) 絶対ゲート −70 LUFS → 残ったブロックの平均から −10 dB の相対ゲート → 両方を通ったブロックの平均が integrated loudness
係数: 48 kHz は BS.1770-4 の表の値そのもの。ほかのレートは、同じ形のフィルタ(棚: f0 1681.97 Hz・+4.00 dB・Q 0.7072、
  高域通過: f0 38.135 Hz・Q 0.5003)を双一次変換で作る(48 kHz で表の値と一致する作り方。pyloudnorm などと同じ)。
モノラル(ピアノの合成の出力は 1 チャンネル)はそのまま 1 チャンネルとして測る(2 つのスピーカーに同じ音を出すと、
  聞こえ方は +3 dB になりうるが、ここでは数えない)。
"""
from __future__ import annotations

import math

import numpy as np
from scipy.signal import lfilter

# BS.1770-4 の表(48 kHz)
_B1_48K = np.array([1.53512485958697, -2.69169618940638, 1.19839281085285])
_A1_48K = np.array([1.0, -1.69065929318241, 0.73248077421585])
_B2_48K = np.array([1.0, -2.0, 1.0])
_A2_48K = np.array([1.0, -1.99004745483398, 0.99007225036621])


def k_weighting(fs: float) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """K 特性の 2 段のフィルタ ((b1, a1), (b2, a2))。"""
    if abs(fs - 48000.0) < 1e-6:
        return (_B1_48K, _A1_48K), (_B2_48K, _A2_48K)
    # 1 段目: 高域の棚
    f0, G, Q = 1681.974450955533, 3.999843853973347, 0.7071752369554196
    K = math.tan(math.pi * f0 / fs)
    Vh = 10 ** (G / 20)
    Vb = Vh ** 0.4996667741545416
    a0 = 1 + K / Q + K * K
    b1 = np.array([(Vh + Vb * K / Q + K * K) / a0, 2 * (K * K - Vh) / a0, (Vh - Vb * K / Q + K * K) / a0])
    a1 = np.array([1.0, 2 * (K * K - 1) / a0, (1 - K / Q + K * K) / a0])
    # 2 段目: 高域通過
    f0, Q = 38.13547087602444, 0.5003270373238773
    K = math.tan(math.pi * f0 / fs)
    a0 = 1 + K / Q + K * K
    b2 = np.array([1.0, -2.0, 1.0])
    a2 = np.array([1.0, 2 * (K * K - 1) / a0, (1 - K / Q + K * K) / a0])
    return (b1, a1), (b2, a2)


def integrated_loudness(x: np.ndarray, fs: float) -> float:
    """integrated loudness [LUFS]。x は (n,) か (n, チャンネル)。すべてゲートで落ちたら −inf。"""
    x = np.asarray(x, float)
    if x.ndim == 1:
        x = x[:, None]
    (b1, a1), (b2, a2) = k_weighting(fs)
    y = lfilter(b2, a2, lfilter(b1, a1, x, axis=0), axis=0)
    n_blk, hop = int(round(0.4 * fs)), int(round(0.1 * fs))
    if len(y) < n_blk:
        return float("-inf")
    starts = np.arange(0, len(y) - n_blk + 1, hop)
    c = np.cumsum(np.vstack([np.zeros((1, y.shape[1])), y * y]), axis=0)
    z = ((c[starts + n_blk] - c[starts]) / n_blk).sum(axis=1)       # ブロックごとの平均二乗(チャンネルの和)
    with np.errstate(divide="ignore"):
        lj = -0.691 + 10 * np.log10(z)
    keep = lj > -70.0                                                 # 絶対ゲート
    if not keep.any():
        return float("-inf")
    rel = -0.691 + 10 * np.log10(z[keep].mean()) - 10.0              # 相対ゲート
    keep &= lj > rel
    return float(-0.691 + 10 * np.log10(z[keep].mean()))
