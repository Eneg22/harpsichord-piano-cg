"""A5: スペクトル包絡(倍音の強さを周波数で並べた形)の測り方。参照音と合成音を同じ手順で測る。

1 音の包絡:
  - 倍音の実際の周波数を、低い方から順にたどる(tests/a3_measure.py の track_partials と同じ。16 kHz まで)。
  - 倍音の強さ = 窓 [WIN_T0, WIN_T1] の長い FFT で f_n ± 0.25 f0 の帯域のエネルギー(dB)。
    ステレオの参照音は L/R のパワー平均(A0 と同じ。マイク 2 本の打ち消しを避ける)。
    窓を発音直後に置くのは、倍音ごとの減衰の違いをなるべく含めないため(響板の形を見たい)。
  - 0 dB = その音の倍音のパワーの合計。山が見えない倍音(周りの床から 10 dB 未満)は使わない。

全音に共通する形(響板・胴・部屋・マイクの共鳴の候補):
  倍音の強さ L(音 j, 倍音 n) = a_j + b_j·log2(n) + R(f)  を全音まとめて最小二乗であてはめる。
    a_j + b_j·log2 n : 音ごとの弦の側の形(音量と傾き。弾く位置のくし形などの細かい形は R に入らず残差になる)
    R(f)            : 周波数だけで決まる形。1/6 オクターブの区間ごとの値(区間の間は直線で補間)
  R は「直線の傾き(log f に比例する分)」を区別できない(b_j と入れ替えられる)ので、R の平均と傾きを 0 に固定する。
  外れ値(くし形の谷など)に引っぱられないよう、残差を ±12 dB で切る反復重みづけを 3 回行う。
  なぜ: 音が違えば同じ倍音番号でも周波数が違う。周波数に固定された山と谷だけが、全音で同じ位置に重なる。
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis import harpsichord_a0 as a0  # noqa: E402

WIN_T0, WIN_T1 = 0.03, 0.33     # 包絡を測る窓(発音から)[s]
F_MAX = 16000.0
F_MIN = 50.0
BIN_OCT = 1 / 6                 # R(f) の区間の幅 [オクターブ]
SNR_MIN_DB = 10.0
CLIP_DB = 12.0


@dataclass
class Envelope:
    name: str
    f0: float
    n: np.ndarray
    f: np.ndarray
    L: np.ndarray        # dB(0 dB = 倍音のパワーの合計)
    ok: np.ndarray       # 山が見えた倍音


def track(m, sr, onset, f0, f_max=F_MAX):
    """倍音の周波数を低い方から順にたどる(次の予測 = 直前 + 直前の間隔、予測 ±0.3 f0 の最大の山)。"""
    seg = m[int((onset + WIN_T0) * sr): int((onset + WIN_T1) * sr)]
    n_fft = 1 << int(np.ceil(np.log2(len(seg) * 4)))
    mag = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), n=n_fft))
    df = sr / n_fft
    out = []
    prev, gap = 0.0, f0
    n = 0
    while True:
        n += 1
        pred = prev + gap
        if pred > min(f_max, sr / 2 - f0):
            break
        k_lo, k_hi = int((pred - 0.3 * f0) / df), int((pred + 0.3 * f0) / df) + 1
        k = k_lo + int(np.argmax(mag[k_lo:k_hi]))
        fc = k * df if 0 < k - k_lo < k_hi - k_lo - 1 else pred
        if n >= 2 and 0.8 * f0 < fc - prev < 1.3 * f0:
            gap = fc - prev
        prev = fc
        out.append(fc)
    return np.arange(1, len(out) + 1), np.array(out)


def envelope_file(path: Path, name: str, nominal_hz: float) -> Envelope:
    x, sr, _ = a0.load(path)
    m = x.mean(axis=1)
    onset, _ = a0.detect_onset(m, sr)
    # f0 は A0 と同じ倍音のあてはめ(B の式)で求める
    f0p, _, _ = a0.f0_pyin(m, sr, onset, nominal_hz)
    rows, _ = a0.partial_peaks(m, sr, onset, f0p)
    f0, _, _ = a0.fit_B([r for r in rows if r["ok"]])
    n, f = track(m, sr, onset, f0)
    i0, i1 = int((onset + WIN_T0) * sr), int((onset + WIN_T1) * sr)
    n_win = i1 - i0
    n_fft = 1 << int(np.ceil(np.log2(n_win * 2)))
    w = np.hanning(n_win)
    P = 0
    for c in range(x.shape[1]):
        P = P + np.abs(np.fft.rfft(x[i0:i1, c] * w, n=n_fft)) ** 2
    P = P / x.shape[1]
    fr = np.fft.rfftfreq(n_fft, 1 / sr)
    E = np.array([P[(fr >= fc - 0.25 * f0) & (fr < fc + 0.25 * f0)].sum() for fc in f])
    Ein = np.array([P[(fr >= fc + 0.4 * f0) & (fr < fc + 0.6 * f0)].sum() * 2.5 for fc in f])  # 同じ幅に直した床
    ok = 10 * np.log10(np.maximum(E, 1e-30) / np.maximum(Ein, 1e-30)) > SNR_MIN_DB
    L = 10 * np.log10(np.maximum(E, 1e-30) / E.sum())
    return Envelope(name, f0, n, f, L, ok)


def bin_edges():
    k = int(np.ceil(np.log2(F_MAX / F_MIN) / BIN_OCT))
    return F_MIN * 2.0 ** (BIN_OCT * np.arange(k + 1))


def _hat(f, centers):
    """区間の中心の値から直線補間する重み(log f で)。行 = 観測、列 = 区間。"""
    lf, lc = np.log2(f), np.log2(centers)
    W = np.zeros((len(f), len(centers)))
    j = np.clip(np.searchsorted(lc, lf) - 1, 0, len(lc) - 2)
    t = np.clip((lf - lc[j]) / (lc[j + 1] - lc[j]), 0, 1)
    W[np.arange(len(f)), j] = 1 - t
    W[np.arange(len(f)), j + 1] = t
    return W


def common_shape(envs: list[Envelope], min_count: int = 3):
    """全音に共通する R(f) を求める。戻り値: (区間の中心 Hz, R dB, 区間ごとの観測の数, 残差の RMS dB)。

    観測が min_count 未満の区間は求めない(nan)。自由な値にするのは、観測のある最初の区間から最後の区間まで。
    """
    edges = bin_edges()
    centers_all = np.sqrt(edges[:-1] * edges[1:])
    rows_f, rows_L, rows_j, rows_n = [], [], [], []
    for j, e in enumerate(envs):
        s = e.ok & (e.f >= F_MIN) & (e.f <= F_MAX)
        rows_f += list(e.f[s])
        rows_L += list(e.L[s])
        rows_n += list(np.log2(e.n[s]))
        rows_j += [j] * int(s.sum())
    f, L, ln, jj = map(np.array, (rows_f, rows_L, rows_n, rows_j))
    used = np.array([((f >= lo) & (f < hi)).sum() for lo, hi in zip(edges[:-1], edges[1:])])
    have = np.nonzero(used >= min_count)[0]
    k0, k1 = have[0], have[-1] + 1
    centers = centers_all[k0:k1]
    sel = (f >= centers[0]) & (f <= centers[-1])          # 端の区間の中心より外は直線補間できないので使わない
    f, L, ln, jj = f[sel], L[sel], ln[sel], jj[sel]
    W = _hat(f, centers)
    J = len(envs)
    K = len(centers)
    A = np.zeros((len(f), 2 * J + K))
    A[np.arange(len(f)), jj] = 1.0
    A[np.arange(len(f)), J + jj] = ln
    A[:, 2 * J:] = W
    lc = np.log2(centers)
    # 制約: R の平均 = 0、R の log f に対する傾き = 0(b_j と区別できない成分を固定する)
    C = np.zeros((2, A.shape[1]))
    C[0, 2 * J:] = 1.0 / K
    C[1, 2 * J:] = (lc - lc.mean()) / K
    # 滑らかさ(2 階差分を弱く): 観測の少ない区間が暴れないように
    D = np.zeros((K - 2, A.shape[1]))
    for k in range(K - 2):
        D[k, 2 * J + k:2 * J + k + 3] = [1.0, -2.0, 1.0]
    wts = np.ones(len(f))
    for _ in range(4):
        M = np.vstack([A * wts[:, None], 100.0 * C, 0.7 * D])
        y = np.concatenate([L * wts, np.zeros(2), np.zeros(K - 2)])
        c, *_ = np.linalg.lstsq(M, y, rcond=None)
        res = L - A @ c
        wts = np.minimum(1.0, CLIP_DB / np.maximum(np.abs(res), 1e-9))   # Huber 型の重み(くし形の谷などの外れ値)
    R = np.full(len(centers_all), np.nan)
    R[k0:k1] = c[2 * J:]
    R[used < min_count] = np.nan
    rms = float(np.sqrt(np.mean(res ** 2)))
    return centers_all, R, used, rms


def detrend(centers, R, lo, hi):
    """lo〜hi Hz で R から直線(log f)を引く。範囲の違う曲線どうしを比べるため(R は直線の分を区別できない)。"""
    s = np.isfinite(R) & (centers >= lo) & (centers <= hi)
    if s.sum() < 3:
        return R * np.nan
    c = np.polyfit(np.log2(centers[s]), R[s], 1)
    out = R - np.polyval(c, np.log2(centers))
    out[~((centers >= lo) & (centers <= hi))] = np.nan
    return out


def extrema(centers, R, min_db=1.5):
    """R(f) の山と谷(隣より高い/低い区間で、両側の低い方/高い方の点との差が min_db 以上)。"""
    out = []
    v = R
    for k in range(1, len(v) - 1):
        if not (np.isfinite(v[k - 1]) and np.isfinite(v[k]) and np.isfinite(v[k + 1])):
            continue
        if v[k] > v[k - 1] and v[k] > v[k + 1]:
            kind = "山"
        elif v[k] < v[k - 1] and v[k] < v[k + 1]:
            kind = "谷"
        else:
            continue
        # 卓越度: 左右それぞれ、逆向きの極値まで進んだときの差の小さい方
        def side(step):
            j, best = k, v[k]
            while 0 <= j + step < len(v) and np.isfinite(v[j + step]):
                j += step
                best = min(best, v[j]) if kind == "山" else max(best, v[j])
                if (kind == "山" and v[j] > v[k]) or (kind == "谷" and v[j] < v[k]):
                    break
            return abs(v[k] - best)
        prom = min(side(-1), side(+1))
        if prom >= min_db:
            out.append((kind, float(centers[k]), float(v[k]), float(prom)))
    return out
