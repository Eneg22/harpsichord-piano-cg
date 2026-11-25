"""A3: 弾き始めの音と高い倍音の測り方(参照音と合成音を同じ手順で測る)。

A0 の analyze()(f0・B・発音時刻・スペクトル重心・A0 の attack_noise)に加えて、ここで次を測る:
  - 倍音ごとの強さ(第 1〜第 60 倍音, 16 kHz まで): 窓 [0, 50 ms], 中心 0.1 s, 中心 0.5 s(各 50 ms の Hann)。
      倍音 n の強さ = f_n ± 0.25 f0 の帯域のエネルギー(A0 の band_amp と同じ)。
      ステレオの参照音は L/R のパワー平均(A0 と同じ。マイク 2 本の打ち消しを避ける)。
      強さは「第 1〜5 倍音のパワー和」を 0 dB とする相対値(音量の違いを除き、形だけを比べる)。
  - 傾き [dB/オクターブ]: 強さ(dB)を log2(n) に直線あてはめ。n = 1〜60 全体と、n = 1〜10 / 11〜60 に分ける。
  - 帯域ごとのエネルギー(〜1, 1〜2, 2〜4, 4〜8, 8〜16 kHz)の割合 [dB](0〜16 kHz の合計に対して)。
  - 倍音の間の雑音:
      (1) A0 の attack_noise(モノラル, 10 kHz まで, 倍音 ±0.15 f0 の外の割合)。0〜50 ms と 300〜350 ms の比も。
      (2) 倍音対雑音 [dB] = 倍音の帯域 ±0.1 f0 のエネルギー / 同じ幅の倍音の間(n + 0.5)の帯域のエネルギー
          の、倍音ごとの中央値(帯域 1〜4 kHz と 4〜16 kHz に分ける)。「雑音は倍音より何 dB 低いか」。
  - 高い倍音(第 21 倍音より上)の減衰: STFT(A0 の partial_tracks)で倍音ごとの包絡を取り、A0 の fit_decay で T60。
      A0 の T60(f) = 5.73 s·(f/1 kHz)^−0.75 との比を、倍音番号の区間ごとの中央値で出す。
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis import harpsichord_a0 as a0  # noqa: E402

WIN_S = 0.050
TIMES = {"0-50ms": 0.0, "0.1s": 0.1 - WIN_S / 2, "0.5s": 0.5 - WIN_S / 2}   # 窓の始まり(発音から)
NMAX = 60
F_MAX = 16000.0
BANDS = [(0, 1000), (1000, 2000), (2000, 4000), (4000, 8000), (8000, 16000)]
BAND_NAMES = ["<1k", "1-2k", "2-4k", "4-8k", "8-16k"]
DECAY_BINS = [(1, 10), (11, 20), (21, 30), (31, 45), (46, 60)]
T60_1K, T60_EXP = 5.73, 0.75


def T60_law(f):
    return T60_1K * (np.asarray(f) / 1000.0) ** (-T60_EXP)


@dataclass
class Measure:
    name: str
    f0: float
    B: float
    onset: float
    levels: dict          # 時刻 → 倍音ごとの dB(相対)
    n: np.ndarray
    f: np.ndarray
    slope: dict           # 時刻 → {"all", "lo", "hi"} dB/oct
    bands: dict           # 時刻 → 帯域ごとの dB(割合)
    hnr: dict             # 時刻 → {"1-4k", "4-16k"} 倍音対雑音 dB
    a0_attack: dict       # A0 の attack_noise
    inharm_hf: dict       # 倍音の間のエネルギーの割合(1〜10 kHz の帯域だけ。モノラル)。時刻 → 割合
    centroid: dict        # A0 の重心
    decay_ratio: dict     # 区間 → T60 / 法則 の中央値
    decay_T60: np.ndarray  # 倍音ごとの T60 [s](nan = 測れない)


def track_partials(m, sr, onset, f0):
    """倍音の実際の周波数を、長い窓(0.03〜1.0 s)の FFT で低い方から順にたどる。

    なぜ: B の式 f_n = n f0 √(1 + B n²) の位置だけを見ると、式から外れた倍音を取りこぼす。合成音は 9 kHz より上で
      式より低い側にずれる(分散の合わせ込みが 9 kHz まで。C4 第 50 倍音で −0.4 f0)。参照音も式どおりとは限らない。
    次の倍音の予測 = 直前の倍音 + 直前の 2 本の間隔。予測 ±0.3 f0 の最大の山。山が見えなければ予測のまま。
    """
    seg = m[int((onset + 0.03) * sr): int((onset + 1.0) * sr)]
    n_fft = 1 << int(np.ceil(np.log2(len(seg) * 4)))
    mag = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), n=n_fft))
    df = sr / n_fft
    fs_, ns_ = [], []
    prev, gap = 0.0, f0
    for n in range(1, NMAX + 1):
        pred = prev + gap
        if pred > min(F_MAX, sr / 2 - f0):
            break
        k_lo, k_hi = int((pred - 0.3 * f0) / df), int((pred + 0.3 * f0) / df) + 1
        k = k_lo + int(np.argmax(mag[k_lo:k_hi]))
        fc = k * df if 0 < k - k_lo < k_hi - k_lo - 1 else pred   # 端の最大 = 山が無い
        if n >= 2:
            gap = fc - prev if 0.8 * f0 < fc - prev < 1.3 * f0 else gap
        prev = fc
        fs_.append(fc)
        ns_.append(n)
    return np.array(ns_), np.array(fs_)


def _spec(chs, sr, i0, n_win):
    """チャンネルごとの Hann 窓パワースペクトルの平均。"""
    n_fft = 8 * n_win
    w = np.hanning(n_win)
    P = 0
    for x in chs:
        s = x[i0:i0 + n_win]
        s = np.pad(s, (0, n_win - len(s)))
        P = P + np.abs(np.fft.rfft(s * w, n=n_fft)) ** 2
    return P / len(chs), np.fft.rfftfreq(n_fft, 1 / sr)


def _band(P, fr, lo, hi):
    return P[(fr >= lo) & (fr < hi)].sum()


def measure_file(path: Path, name: str, nominal_hz: float) -> tuple[Measure, object]:
    r, _ = a0.analyze(path, {"sounding_note": name, "nominal_hz_A440": nominal_hz})
    x, sr, _ = a0.load(path)
    chs = [x[:, c] for c in range(x.shape[1])]
    f0, B = r.f0_fit, max(r.B, 0.0)
    n, f = track_partials(x.mean(axis=1), sr, r.onset_s, f0)
    n_win = int(WIN_S * sr)
    levels, slope, bands, hnr = {}, {}, {}, {}
    for lab, t0 in TIMES.items():
        P, fr = _spec(chs, sr, int((r.onset_s + t0) * sr), n_win)
        E = np.array([_band(P, fr, fc - 0.25 * f0, fc + 0.25 * f0) for fc in f])
        if lab == "0-50ms":
            ref = E[:5].sum()        # 0 dB の基準は最初の窓の第 1〜5 倍音(0.1 s, 0.5 s も同じ基準 → 時間変化が見える)
        L = 10 * np.log10(np.maximum(E, 1e-30) / ref)
        levels[lab] = L
        lg = np.log2(n)
        sl = {}
        for k, sel in (("all", n >= 1), ("lo", n <= 10), ("hi", n >= 11)):
            ok = sel & (L > L.max() - 90)
            sl[k] = float(np.polyfit(lg[ok], L[ok], 1)[0]) if ok.sum() >= 3 else np.nan
        slope[lab] = sl
        tot = _band(P, fr, 0, F_MAX)
        bands[lab] = [10 * np.log10(_band(P, fr, lo, hi) / tot) for lo, hi in BANDS]
        # 倍音対雑音: 同じ幅(±0.1 f0)で倍音の上と倍音の間を比べる
        hb = np.array([_band(P, fr, fc - 0.1 * f0, fc + 0.1 * f0) for fc in f])
        ib = np.array([_band(P, fr, fc + 0.4 * f0, fc + 0.6 * f0) for fc in f])
        d = 10 * np.log10(np.maximum(hb, 1e-30) / np.maximum(ib, 1e-30))
        hnr[lab] = {"1-4k": float(np.median(d[(f >= 1000) & (f < 4000)])) if ((f >= 1000) & (f < 4000)).any() else np.nan,
                    "4-16k": float(np.median(d[(f >= 4000) & (f < 16000)])) if ((f >= 4000) & (f < 16000)).any() else np.nan}
    # 倍音の間のエネルギー(1〜10 kHz だけ): A0 の attack_noise と同じ窓・同じ倍音の帯域(±0.15 f0)。
    # なぜ分けるか: 参照音の倍音の間のエネルギーは 1 kHz 未満(第 1 倍音より下を含む)が最も強く、300 ms 後も残る
    # (機構の音・胴の響きの候補)。こすれ音(高い帯域で速く消える成分)の評価は 1〜10 kHz で行う。
    m = x.mean(axis=1)
    ih = {}
    for lab, t0 in (("0-50ms", 0.0), ("0.1s", 0.1 - WIN_S / 2), ("300ms", 0.30)):
        s = m[int((r.onset_s + t0) * sr): int((r.onset_s + t0) * sr) + n_win]
        X = np.abs(np.fft.rfft(s * np.hanning(len(s)), n=8 * n_win)) ** 2
        fr = np.fft.rfftfreq(8 * n_win, 1 / sr)
        harm = np.zeros_like(fr, bool)
        for fc in f[f < 10500]:
            harm |= np.abs(fr - fc) < 0.15 * f0
        band = (fr >= 1000) & (fr < 10000)
        ih[lab] = float(X[band & ~harm].sum() / X[fr < 10000].sum())
    # 高い倍音の減衰(モノラル。A0 の減衰の測り方と同じ)
    t, Lm, _, _ = a0.partial_tracks(m, sr, r.onset_s, f, f0)
    T60 = np.full(len(n), np.nan)
    for i in range(len(n)):
        fit = a0.fit_decay(t, Lm[i], float(np.percentile(Lm[i], 5)), r.note_end_s, min_len=0.15)
        if fit and fit["r2"] > 0.8 and np.isfinite(fit["T60_s"]) and fit["T60_s"] > 0 and fit["dyn_range_db"] >= 15:
            T60[i] = fit["T60_s"]
    ratio = T60 / T60_law(f)
    dr = {}
    for lo, hi in DECAY_BINS:
        sel = (n >= lo) & (n <= hi) & np.isfinite(ratio)
        dr[f"{lo}-{hi}"] = (float(np.median(ratio[sel])) if sel.any() else np.nan, int(sel.sum()))
    ms = Measure(name=name, f0=f0, B=B, onset=r.onset_s, levels=levels, n=n, f=f, slope=slope, bands=bands, hnr=hnr,
                 a0_attack=r.attack, inharm_hf=ih, centroid=r.centroid["at"], decay_ratio=dr, decay_T60=T60)
    return ms, r
