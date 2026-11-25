"""A5: 響板・胴のフィルタ。仕様: spec/audio/waveguide_string.yaml の soundboard。

形: 共鳴(ピーキング形の 2 次 IIR、RBJ の式)を K 個、縦につなぐ。各共鳴は (中心周波数 Hz, Q, 山の高さ dB)。
  高さが負なら谷。全体の音量は output_gain_db でそろえる。
  なぜ 2 次 IIR の縦続か: 共鳴 1 つの形がパラメータ 3 つで決まり(spec に書ける)、fs が変わっても Hz から同じ形を
  設計し直せる。計算は 1 サンプルあたり K × 5 回の積和で、13 音の弦の計算(数千回)に比べて無視できる。
  短いインパルス応答(FIR)より、低い周波数の細い共鳴を少ない計算で表せる。
  共鳴の帯域幅は f/Q(例: 6 kHz, Q=4 で 1.5 kHz → 鳴り続ける時間 T60 ≈ 6.9·Q/(π·f) ≈ 1.5 ms)。倍音の減衰
  (T60 は 1 s 前後)よりずっと速いので、倍音には周波数ごとの一定の倍率としてかかり、音高・T60・うなりはほぼ変わらない。

入口: Soundboard.process(x) は 1 本の信号(すべての音源の和)を受けて、その場で書き換える。
  弦のほかの音源(A4 の機構音など)は、弦の出力と同じバッファに足してから process に渡す(WaveguideSynth.body_sources)。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numba import njit


@dataclass(frozen=True)
class SoundboardParams:
    enabled: bool = False
    freqs_hz: tuple[float, ...] = ()
    q: tuple[float, ...] = ()
    gains_db: tuple[float, ...] = ()
    output_gain_db: float = 0.0
    strength: float = 1.0        # 聞き比べ用(弱め = 0.5)。共鳴の高さ dB と output_gain_db に掛ける


def peaking_coefs(fs: float, f: float, q: float, gain_db: float) -> np.ndarray:
    """RBJ のピーキング EQ。戻り値は sos の 1 行 [b0, b1, b2, 1, a1, a2](a0 で正規化)。"""
    f = min(f, 0.49 * fs)
    A = 10.0 ** (gain_db / 40.0)
    w = 2 * math.pi * f / fs
    al = math.sin(w) / (2 * q)
    b = np.array([1 + al * A, -2 * math.cos(w), 1 - al * A])
    a = np.array([1 + al / A, -2 * math.cos(w), 1 - al / A])
    return np.concatenate([b / a[0], a / a[0]])


def design_sos(fs: float, p: SoundboardParams) -> np.ndarray:
    rows = [peaking_coefs(fs, f, q, g * p.strength) for f, q, g in zip(p.freqs_hz, p.q, p.gains_db)]
    if not rows:
        rows = [np.array([1.0, 0, 0, 1.0, 0, 0])]
    sos = np.array(rows)
    sos[0, :3] *= 10.0 ** (p.output_gain_db * p.strength / 20.0)
    return sos


def response_db(fs: float, p: SoundboardParams, f: np.ndarray) -> np.ndarray:
    """周波数 f [Hz] での利得 [dB](設計・評価用)。"""
    sos = design_sos(fs, p)
    z = np.exp(-1j * 2 * np.pi * np.asarray(f, float) / fs)
    H = np.ones(len(z), complex)
    for b0, b1, b2, _, a1, a2 in sos:
        H *= (b0 + b1 * z + b2 * z * z) / (1 + a1 * z + a2 * z * z)
    return 20 * np.log10(np.abs(H))


@njit(cache=True)
def _sos_kernel(x, n, sos, zi):
    """2 次 IIR の縦続(転置直接形 II)。x[:n] をその場で書き換える。zi[k] = 段 k の 2 つの状態。"""
    K = sos.shape[0]
    for i in range(n):
        v = x[i]
        for k in range(K):
            y = sos[k, 0] * v + zi[k, 0]
            zi[k, 0] = sos[k, 1] * v - sos[k, 4] * y + zi[k, 1]
            zi[k, 1] = sos[k, 2] * v - sos[k, 5] * y
            v = y
        x[i] = v


class Soundboard:
    def __init__(self, fs: float, p: SoundboardParams):
        self.p = p
        self.sos = design_sos(fs, p)
        self.zi = np.zeros((len(self.sos), 2))
        tmp = np.zeros(8)
        _sos_kernel(tmp, 8, self.sos, self.zi.copy())   # numba のコンパイルを起動時に済ませる

    def process(self, x: np.ndarray) -> None:
        if self.p.enabled:
            _sos_kernel(x, len(x), self.sos, self.zi)
