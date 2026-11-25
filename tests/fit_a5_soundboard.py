"""A5: 響板の共鳴(ピーキング形の 2 次 IIR × K)を、診断の「参照音 − 合成(A3 の最終版)」に当てはめる。

実行:  .venv/bin/python tests/diag_a5.py --a3   (先に。合成は響板なしで測る)
       .venv/bin/python tests/fit_a5_soundboard.py [--k 8]
入力:  tests/output/a5_diag/a5_diag.json の diff_f / diff_db(鍵盤 5 音の倍音ごとの差。約 280 点)
出力:  spec に書く値(YAML の断片)と、あてはめの残差。spec へは人(または Claude)が写す(自動で書き換えない)。

あてはめ: 誤差 = 倍音ごとの差 −(フィルタの利得 dB + 定数)。定数は音量の違い(0 dB の取り方)を吸収する。
  外れ値(弾く位置のくし形の谷・マイクの打ち消し)に引っぱられないよう、soft_l1(4 dB で切り替え)で最小化する。
  共鳴の中心は初期値から ±0.5 オクターブ、Q は 0.7〜6、高さは ±12 dB の範囲に限る(点が少ないので細い共鳴は作らない)。
  高さには罰則(0.15 dB⁻¹)を付ける。0.05 では隣り合う山と谷が打ち消し合う組(7.6 kHz −9 dB と 8.6 kHz +12 dB)ができた。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.audio.soundboard import SoundboardParams, response_db  # noqa: E402

FS = 44100.0
DIAG = ROOT / "tests" / "output" / "a5_diag" / "a5_diag.json"


def fit(f, d, init_f):
    K = len(init_f)

    def unpack(x):
        return np.exp(x[:K]), np.exp(x[K:2 * K]), x[2 * K:3 * K], x[3 * K]

    def resid(x):
        fc, q, g, off = unpack(x)
        H = response_db(FS, SoundboardParams(True, tuple(fc), tuple(q), tuple(g)), f)
        return np.concatenate([d - (H + off), 0.15 * g * np.sqrt(len(f) / K)])

    x0 = np.concatenate([np.log(init_f), np.log(np.full(K, 2.0)), np.zeros(K), [0.0]])
    lo = np.concatenate([np.log(init_f) - 0.35, np.log(np.full(K, 0.7)), np.full(K, -12.0), [-30]])
    hi = np.concatenate([np.log(init_f) + 0.35, np.log(np.full(K, 6.0)), np.full(K, 12.0), [30]])
    r = least_squares(resid, x0, bounds=(lo, hi), loss="soft_l1", f_scale=4.0)
    return unpack(r.x)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=6)
    args = ap.parse_args()
    j = json.load(open(DIAG))
    f, d = np.array(j["diff_f"]), np.array(j["diff_db"])
    init = np.geomspace(450, 11000, args.k)     # 鍵盤 5 音の倍音がある範囲(262 Hz〜16 kHz)に一様に並べる
    fc, q, g, off = fit(f, d, init)
    order = np.argsort(fc)
    fc, q, g = fc[order], q[order], g[order]
    p = SoundboardParams(True, tuple(fc), tuple(q), tuple(g))
    H = response_db(FS, p, f)
    r0 = d - np.median(d)
    r1 = d - (H + off)
    mad = lambda x: float(np.median(np.abs(x - np.median(x))))
    print(f"点の数 {len(f)}、残差の中央絶対偏差: フィルタなし {mad(r0):.2f} dB → あり {mad(r1):.2f} dB、"
          f"RMS {np.sqrt(np.mean(r0 ** 2)):.2f} → {np.sqrt(np.mean(r1 ** 2)):.2f} dB")
    edges = 250 * 2 ** (np.arange(0, 6.5, 0.5))
    print("| 区間 Hz | 点 | 差の中央値 dB | フィルタ dB(+定数) | 残差の中央値 |")
    print("|---|---|---|---|---|")
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (f >= lo) & (f < hi)
        if s.any():
            print(f"| {lo:.0f}–{hi:.0f} | {s.sum()} | {np.median(d[s]):+.1f} | {np.median(H[s] + off):+.1f} | {np.median(r1[s]):+.1f} |")
    print("\n  resonances:")
    print(f"    freqs_hz: {{value: [{', '.join(f'{x:.0f}' for x in fc)}], assumed: true}}")
    print(f"    q_coef:   {{value: [{', '.join(f'{x:.2f}' for x in q)}], assumed: true}}")
    print(f"    gains_db: {{value: [{', '.join(f'{x:+.1f}' for x in g)}], assumed: true}}")


if __name__ == "__main__":
    main()
