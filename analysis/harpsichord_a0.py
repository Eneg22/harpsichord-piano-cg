"""A0: ハプシコード参照音の解析(測定専用。録音を再生用に使わない)。

実行:  .venv/bin/python analysis/harpsichord_a0.py
出力:  analysis/output/a0/   (グラフ・CSV・results.json。コミットしない)
       analysis/targets/harpsichord_targets.yaml  (目標値の要約。コミット対象)

方針:
- 解析はモノラル(L+R)/2 で行う。ただし左右のマイク間隔による打ち消し(くし形)が
  倍音の強さに出るので、「倍音ごとの強さ」の比較(弾く位置・4フィート)は L と R の
  パワー平均でも求め、モノラルとの差を記録する。
- 減衰は dB の直線あてはめ(T60 = -60 / 傾き)。録音には部屋・響板が含まれるので
  「録音された音の目標」として扱う。
- 依存は numpy / scipy / matplotlib / librosa(+ librosa が使う soundfile)だけ。
"""
from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import librosa
import matplotlib

matplotlib.use("Agg")  # 画面を出さずにファイルへ描く
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import yaml  # 既存の依存(spec の読み込みで使っている PyYAML)
from scipy.signal import find_peaks

ROOT = Path(__file__).resolve().parents[1]
REF_DIR = ROOT / "reference" / "harpsichord"
OUT_DIR = ROOT / "analysis" / "output" / "a0"
TARGETS = ROOT / "analysis" / "targets" / "harpsichord_targets.yaml"

N_PARTIALS_DECAY = 20      # 減衰を測る倍音の数
HOP_S = 0.010              # 包絡の時間刻み [s]
ATTACK_S = 0.050           # 「発音直後」の長さ [s]
# ファイル名 → 実際に鳴っている音名の対応表。全ファイルがファイル名より 1 オクターブ上で鳴る
# (A0 で確認。人間の判断でファイル名のずれとして扱う)。元のファイル名は変えず、ここで読み替える。
PITCH_MAP = REF_DIR / "pitch_map.yaml"
# 補間の検証: 鍵盤の両端(実際の C4 と C5)から、間の音を予測する。範囲外の音は傾向の参考。
INTERP_LO, INTERP_HI = "C4", "C5"
INTERP_IN = ("D4", "E4", "G4")
INTERP_OUT = ("D5", "E5", "G5")
NOTE_NAMES = {"c": 0, "d": 2, "e": 4, "f": 5, "g": 7, "a": 9, "b": 11}


# ---------------------------------------------------------------- 基本

def note_to_midi(name: str) -> int:
    # A1 で 13 鍵(C#4 など)を同じスクリプトで測るため、# を受け付ける(A0 の音名には # が無いので結果は変わらない)
    m = re.fullmatch(r"([a-g])(#?)(\d)", name.lower())
    return 12 * (int(m.group(3)) + 1) + NOTE_NAMES[m.group(1)] + (1 if m.group(2) else 0)


def et_freq(midi: int, a4: float) -> float:
    """平均律の周波数(比較用。目標にはしない)。"""
    return a4 * 2 ** ((midi - 69) / 12)


def cents(f: float, ref: float) -> float:
    return 1200 * np.log2(f / ref)


def db(x, floor=1e-12):
    return 20 * np.log10(np.maximum(np.abs(x), floor))


def frames_fft(x: np.ndarray, sr: int, n_win: int, hop: int, n_fft: int):
    """Hann 窓の短時間 FFT。返す時刻は窓の中心。"""
    w = np.hanning(n_win)
    pad = np.concatenate([x, np.zeros(n_win)])
    n_frames = max(1, (len(x) - n_win) // hop + 1)
    idx = np.arange(n_win)[None, :] + hop * np.arange(n_frames)[:, None]
    X = np.fft.rfft(pad[idx] * w, n=n_fft, axis=1)
    t = (hop * np.arange(n_frames) + n_win / 2) / sr
    return X, t, w


def band_amp(X: np.ndarray, freqs: np.ndarray, f_c: float, half_bw: float, n_fft: int, w):
    """帯域 f_c±half_bw のエネルギーから正弦波の振幅を推定する(Parseval)。
    帯域のエネルギーで測るのは、倍音のわずかな周波数の揺れに強くするため。"""
    sel = (freqs >= f_c - half_bw) & (freqs <= f_c + half_bw)
    e = (np.abs(X[..., sel]) ** 2).sum(axis=-1)
    return 2 * np.sqrt(e / (n_fft * (w ** 2).sum()))


def parabolic_peak(mag_db: np.ndarray, k: int):
    """3点の放物線で山の位置(分数ビン)と高さを求める。"""
    if k <= 0 or k >= len(mag_db) - 1:
        return float(k), float(mag_db[k])
    a, b, c = mag_db[k - 1], mag_db[k], mag_db[k + 1]
    d = a - 2 * b + c
    if d == 0:
        return float(k), float(b)
    p = 0.5 * (a - c) / d
    return k + p, b - 0.25 * (a - c) * p


# ---------------------------------------------------------------- 結果の入れ物

@dataclass
class NoteResult:
    name: str
    file: str
    midi: int
    sr: int = 0
    info: dict = field(default_factory=dict)
    onset_s: float = 0.0
    note_end_s: float | None = None
    f0_pyin: float = 0.0
    f0_pyin_early: float = 0.0
    f0_fft_p1: float = 0.0
    f0_fit: float = 0.0
    B: float = 0.0
    B_se: float = 0.0
    partials: list = field(default_factory=list)   # 倍音ごとの dict
    sigma_fit: dict = field(default_factory=dict)  # σ(f) = b1 + b3 f^2
    pluck: dict = field(default_factory=dict)
    centroid: dict = field(default_factory=dict)
    attack: dict = field(default_factory=dict)
    four_foot: dict = field(default_factory=dict)
    ending: dict = field(default_factory=dict)
    stereo: dict = field(default_factory=dict)
    extra_onsets: list = field(default_factory=list)


# ---------------------------------------------------------------- 1. ファイル確認・発音検出

def load(path: Path):
    x, sr = sf.read(path, always_2d=True)
    info = {
        "sr": sr,
        "channels": x.shape[1],
        "subtype": sf.info(path).subtype,
        "duration_s": round(len(x) / sr, 3),
        "peak": [round(float(v), 4) for v in np.abs(x).max(axis=0)],
        # 16bit の最大値付近(>= 0.999)のサンプル数。連続していれば音割れ。
        "clip_samples": [int(v) for v in (np.abs(x) >= 0.999).sum(axis=0)],
        "dc": [float(f"{v:.2e}") for v in x.mean(axis=0)],
    }
    if x.shape[1] == 2:
        L, R = x[:, 0], x[:, 1]
        info["lr_corr"] = round(float(np.corrcoef(L, R)[0, 1]), 3)
        info["lr_rms_db"] = round(float(db(np.sqrt((L ** 2).mean())) - db(np.sqrt((R ** 2).mean()))), 2)
        # 最も相関が高くなる左右の時間差(マイク間隔の目安)。±3 ms の範囲で探す。
        seg = slice(int(0.05 * sr), int(1.0 * sr))
        lags = np.arange(-int(0.003 * sr), int(0.003 * sr) + 1)
        cc = [np.dot(L[seg], np.roll(R, -k)[seg]) for k in lags]
        cc = np.array(cc) / (np.linalg.norm(L[seg]) * np.linalg.norm(R[seg]) + 1e-12)
        info["lr_best_lag_ms"] = round(float(lags[np.argmax(cc)] / sr * 1e3), 3)
        info["lr_best_corr"] = round(float(cc.max()), 3)
    x = x - x.mean(axis=0)  # 直流を除く(実際にはほぼ 0)
    return x, sr, info


def detect_onset(m: np.ndarray, sr: int):
    """1 ms 刻みの包絡で、ピークの -20 dB を最初に超える点を探し、
    そこから「無音の床 ×4」を下回るまで戻った点を発音の始まりとする。"""
    h = int(0.001 * sr)
    n = len(m) // h
    env = np.sqrt((m[: n * h].reshape(n, h) ** 2).mean(axis=1))
    peak = env.max()
    first = int(np.argmax(env > peak * 0.1))
    floor = np.median(env[: max(first - 5, 1)]) if first > 10 else env[:3].min()
    k = first
    while k > 0 and env[k - 1] > 4 * floor and first - k < 30:
        k -= 1
    # サンプル単位で詰める: その 1 ms の中で |x| が床を超える最初のサンプル
    seg = np.abs(m[k * h: (first + 1) * h])
    thr = 4 * max(floor, 1e-6) * np.sqrt(2)
    s = k * h + int(np.argmax(seg > thr)) if np.any(seg > thr) else k * h
    return s / sr, {"pre_onset_s": round(s / sr, 4), "pre_floor_db": round(float(db(floor)), 1)}


def other_onsets(m: np.ndarray, sr: int, onset_s: float):
    """主発音以外の立ち上がり(2回目の打鍵・鍵を離す音など)を探す。"""
    env = librosa.onset.onset_strength(y=m, sr=sr, hop_length=512)
    t = librosa.times_like(env, sr=sr, hop_length=512)
    main = env[(t >= onset_s - 0.02) & (t <= onset_s + 0.1)].max()
    pk, _ = find_peaks(env, height=0.15 * main, distance=int(0.2 * sr / 512))
    out = []
    for k in pk:
        if t[k] > onset_s + 0.15:
            out.append({"t_s": round(float(t[k] - onset_s), 3), "strength_rel": round(float(env[k] / main), 3)})
    return out


# ---------------------------------------------------------------- 2. 基本周波数・非調和性

def f0_pyin(m, sr, onset_s, nominal):
    seg = m[int((onset_s + 0.10) * sr): int((onset_s + 1.5) * sr)]
    frame = 8192 if nominal < 60 else 4096
    f0, vflag, _ = librosa.pyin(seg, fmin=nominal * 0.85, fmax=nominal * 1.12, sr=sr,
                                frame_length=frame, hop_length=256)
    t = librosa.times_like(f0, sr=sr, hop_length=256) + 0.10
    good = vflag & np.isfinite(f0)
    med = float(np.median(f0[good])) if good.any() else float("nan")
    early = good & (t < 0.3)
    med_early = float(np.median(f0[early])) if early.any() else float("nan")
    return med, med_early, (t, f0, good)


def partial_peaks(m, sr, onset_s, f0_guess, t0=0.05, t1=3.0, nmax=None):
    """長い窓の FFT で倍音の山を探す。B を少しずつ更新しながら次の倍音の位置を予測する。"""
    seg = m[int((onset_s + t0) * sr): int((onset_s + t1) * sr)]
    n_fft = 1 << int(np.ceil(np.log2(len(seg) * 8)))
    X = np.fft.rfft(seg * np.hanning(len(seg)), n=n_fft)
    mag = db(X)
    freqs = np.fft.rfftfreq(n_fft, 1 / sr)
    df = freqs[1]
    if nmax is None:
        nmax = int(min(60, 9000 / f0_guess))
    B, f0 = 0.0, f0_guess
    rows = []
    for n in range(1, nmax + 1):
        f_pred = n * f0 * np.sqrt(1 + B * n * n)
        if f_pred + 0.5 * f0 > sr / 2:
            break
        lo, hi = f_pred - 0.25 * f0, f_pred + 0.25 * f0
        k_lo, k_hi = int(lo / df), int(hi / df)
        k = k_lo + int(np.argmax(mag[k_lo:k_hi]))
        kp, h = parabolic_peak(mag, k)
        # 周りの床: 倍音の間(n±0.5)の中央値
        around = np.concatenate([mag[int((f_pred - 0.5 * f0) / df): k_lo], mag[k_hi: int((f_pred + 0.5 * f0) / df)]])
        floor = float(np.median(around)) if len(around) else -200
        ok = h - floor > 15
        rows.append({"n": n, "f": kp * df, "level_db": h, "snr_db": h - floor, "ok": bool(ok)})
        good = [r for r in rows if r["ok"]]
        if len(good) >= 4:
            f0, B, _ = fit_B(good)
            B = min(max(B, 0.0), 1e-3)  # 途中の誤った山で B が暴れないように上限をつける
    return rows, (freqs, mag)


def fit_B(rows):
    """(f_n/n)^2 = f0^2 + f0^2·B·n^2 の直線あてはめ。外れ値は 2 回まで除く。"""
    n = np.array([r["n"] for r in rows], float)
    f = np.array([r["f"] for r in rows], float)
    y = (f / n) ** 2
    keep = np.ones(len(n), bool)
    for _ in range(3):
        A = np.vstack([np.ones(keep.sum()), n[keep] ** 2]).T
        coef, *_ = np.linalg.lstsq(A, y[keep], rcond=None)
        res = y - (coef[0] + coef[1] * n ** 2)
        mad = np.median(np.abs(res[keep])) + 1e-12
        new = np.abs(res) < 5 * 1.4826 * mad
        if new.sum() < 3 or (new == keep).all():
            break
        keep = new
    A = np.vstack([np.ones(keep.sum()), n[keep] ** 2]).T
    coef, *_ = np.linalg.lstsq(A, y[keep], rcond=None)
    dof = max(keep.sum() - 2, 1)
    s2 = ((y[keep] - A @ coef) ** 2).sum() / dof
    cov = s2 * np.linalg.inv(A.T @ A)
    f0 = np.sqrt(coef[0])
    B = coef[1] / coef[0]
    B_se = np.sqrt(cov[1, 1]) / coef[0]
    return float(f0), float(B), float(B_se)


# ---------------------------------------------------------------- 倍音ごとの減衰

def stft_setup(f0, sr):
    # 隣の倍音と分離できる長さ(約 4 周期以上)。低音ほど長い窓になる。
    n_win = int(2 ** np.ceil(np.log2(max(4 * sr / f0, 2048))))
    return n_win, int(HOP_S * sr), 2 * n_win


def partial_tracks(x_ch, sr, onset_s, f_list, f0):
    n_win, hop, n_fft = stft_setup(f0, sr)
    start = int(onset_s * sr)
    X, t, w = frames_fft(x_ch[start:], sr, n_win, hop, n_fft)
    freqs = np.fft.rfftfreq(n_fft, 1 / sr)
    A = np.array([band_amp(X, freqs, f, 0.25 * f0, n_fft, w) for f in f_list])
    # 倍音の間の帯域(雑音・残響の床の目安)
    Ain = np.array([band_amp(X, freqs, f + 0.5 * f0, 0.1 * f0, n_fft, w) for f in f_list])
    return t, db(A), db(Ain), n_win


def fit_decay(t, L, floor_db, note_end, min_len=0.3):
    """dB の直線あてはめ。ピーク(最初の 0.5 s 内)から、床+10 dB を下回るまで(または音の終わりまで)。"""
    sm = np.convolve(L, np.ones(9) / 9, mode="same")
    i_pk = int(np.argmax(sm[t < 0.5]))
    lim = floor_db + 10
    below = np.where(sm[i_pk:] < lim)[0]
    i_end = i_pk + (below[0] if len(below) else len(sm) - i_pk) - 1
    if note_end is not None:
        i_end = min(i_end, int(np.searchsorted(t, note_end)) - 1)
    if i_end <= i_pk or t[i_end] - t[i_pk] < min_len:
        return None
    tt, LL = t[i_pk: i_end + 1], L[i_pk: i_end + 1]
    p = np.polyfit(tt, LL, 1)
    res = LL - np.polyval(p, tt)
    r2 = 1 - res.var() / (LL.var() + 1e-12)
    out = {"t_start": float(tt[0]), "t_end": float(tt[-1]), "slope_db_s": float(p[0]),
           "T60_s": float(-60 / p[0]) if p[0] < 0 else float("inf"),
           "r2": float(r2), "res_std_db": float(res.std()), "peak_db": float(sm[i_pk]),
           "dyn_range_db": float(sm[i_pk] - sm[i_end])}
    # 最初の 30 dB の減衰だけのあてはめ(聞こえ方に効く部分。後の長い尾の影響を受けない)
    b30 = np.where(sm[i_pk:i_end + 1] < sm[i_pk] - 30)[0]
    i30 = i_pk + (b30[0] if len(b30) else i_end - i_pk)
    if t[i30] - t[i_pk] >= 0.2:
        p30 = np.polyfit(t[i_pk:i30 + 1], L[i_pk:i30 + 1], 1)
        out["T60_first30_s"] = float(-60 / p30[0]) if p30[0] < 0 else float("inf")
        out["first30_reached"] = bool(len(b30))
    # 2段減衰の確認: 前半(ピークから 1.0 s)と後半で別々にあてはめる
    split = tt[0] + 1.0
    e, l = tt < split, tt >= split
    if e.sum() > 10 and l.sum() > 20:
        pe, pl = np.polyfit(tt[e], LL[e], 1), np.polyfit(tt[l], LL[l], 1)
        out["T60_early_s"] = float(-60 / pe[0]) if pe[0] < 0 else float("inf")
        out["T60_late_s"] = float(-60 / pl[0]) if pl[0] < 0 else float("inf")
    out["beat"] = beating(tt, res)
    out["_fit"] = (tt, np.polyval(p, tt))
    return out


def beating(t, res):
    """直線からの残差に周期的な揺れがあるか(うなり)。周期と山谷の深さ(dB)。"""
    T = t[-1] - t[0]
    if T < 0.6:
        return {"period_s": None, "depth_db": 0.0, "frac_var": 0.0}
    r = res - res.mean()
    n_fft = 1 << int(np.ceil(np.log2(len(r) * 16)))
    R = np.fft.rfft(r * np.hanning(len(r)), n=n_fft)
    fm = np.fft.rfftfreq(n_fft, HOP_S)
    sel = (fm >= 1.5 / T) & (fm <= 12)   # 窓の中に 1.5 周期以上入る揺れだけを見る
    if not sel.any():
        return {"period_s": None, "depth_db": 0.0, "frac_var": 0.0}
    k = np.where(sel)[0][np.argmax(np.abs(R[sel]))]
    fmod = fm[k]
    # その周波数の正弦波を最小二乗であてはめて深さを出す
    A = np.vstack([np.cos(2 * np.pi * fmod * t), np.sin(2 * np.pi * fmod * t), np.ones_like(t)]).T
    c, *_ = np.linalg.lstsq(A, r, rcond=None)
    amp = np.hypot(c[0], c[1])
    fv = float(1 - ((r - A @ c) ** 2).sum() / ((r ** 2).sum() + 1e-12))
    return {"period_s": float(1 / fmod), "depth_db": float(2 * amp), "frac_var": fv}


def detect_note_end(t, Lsum):
    """ファイルの最後まで続く急な下降(ダンパー/フェードの候補)の始まり。
    うなりによる途中のくぼみを拾わないよう、「そこから最後まで」ずっと急な区間だけを見る。"""
    sm = np.convolve(Lsum, np.ones(15) / 15, mode="same")
    win = int(0.3 / HOP_S)
    slopes = np.full(len(t), np.nan)
    for i in range(0, len(t) - win):
        slopes[i] = np.polyfit(t[i:i + win], sm[i:i + win], 1)[0]
    last = len(t) - win - 8   # 平滑化の端の影響を避ける
    ref = np.nanmedian(slopes[(t > 1.0) & (t < t[last] - 1.5)])   # それまでの普段の傾き
    thr = min(2.5 * ref, -12.0)
    i = last
    while i > 0 and slopes[i] < thr:
        i -= 1
    i += 1
    if i > last or t[last] + 0.3 - t[i] < 0.3 or sm[i] - sm[-8] < 10:
        return None, slopes
    return float(t[i]), slopes


# ---------------------------------------------------------------- 弾く位置

def pluck_fit(levels_db, n):
    """L_n = c0 + c1·log2(n) + c2·n + 20log10|sin(π n β)| を β で格子探索。
    滑らかな傾き(c0..c2)はプレクトラム・響板・マイクの色付けを吸収する分。"""
    betas = np.arange(0.03, 0.5005, 0.001)
    A0 = np.vstack([np.ones_like(n, dtype=float), np.log2(n), n]).T
    cost = []
    for b in betas:
        comb = 20 * np.log10(np.maximum(np.abs(np.sin(np.pi * n * b)), 10 ** (-30 / 20)))
        y = levels_db - comb
        c, *_ = np.linalg.lstsq(A0, y, rcond=None)
        cost.append(np.sqrt(((y - A0 @ c) ** 2).mean()))
    cost = np.array(cost)
    # くし形なし(滑らかな傾きだけ)との比較
    c, *_ = np.linalg.lstsq(A0, levels_db, rcond=None)
    base = float(np.sqrt(((levels_db - A0 @ c) ** 2).mean()))
    i = int(np.argmin(cost))
    # 2番目に良い谷(最良から ±0.02 以上離れたもの)
    mask = np.abs(betas - betas[i]) > 0.02
    pk, _ = find_peaks(-cost)
    pk = [k for k in pk if mask[k]]
    second = (float(betas[pk[int(np.argmin(cost[pk]))]]), float(cost[pk].min())) if pk else (None, None)
    return {"beta": float(betas[i]), "rms_db": float(cost[i]), "rms_no_comb_db": base,
            "second_beta": second[0], "second_rms_db": second[1]}, (betas, cost)


# ---------------------------------------------------------------- 1音の解析

def load_pitch_map() -> dict:
    return yaml.safe_load(PITCH_MAP.read_text())["files"]


def analyze(path: Path, entry: dict) -> tuple[NoteResult, dict]:
    name = entry["sounding_note"]  # 以後の表記はすべて実際の音名
    res = NoteResult(name=name, file=path.name, midi=note_to_midi(name))
    x, sr, info = load(path)
    res.sr, res.info = sr, info
    m = x.mean(axis=1)
    nominal = float(entry["nominal_hz_A440"])  # 探索範囲を決めるためだけに使う

    res.onset_s, oinfo = detect_onset(m, sr)
    res.info.update(oinfo)
    res.extra_onsets = other_onsets(m, sr, res.onset_s)

    res.f0_pyin, res.f0_pyin_early, pyin_track = f0_pyin(m, sr, res.onset_s, nominal)
    rows, (spec_f, spec_mag) = partial_peaks(m, sr, res.onset_s, res.f0_pyin)
    good = [r for r in rows if r["ok"]]
    res.f0_fit, res.B, res.B_se = fit_B(good)
    res.f0_fft_p1 = rows[0]["f"] if rows[0]["ok"] else float("nan")
    f0 = res.f0_fit

    # 減衰を測る倍音の周波数: 見つかった山はその周波数、無ければ B の式で予測
    n_list = np.arange(1, N_PARTIALS_DECAY + 1)
    f_list = []
    for n in n_list:
        r = rows[n - 1] if n <= len(rows) else None
        f_list.append(r["f"] if (r and r["ok"]) else n * f0 * np.sqrt(1 + res.B * n * n))
    f_list = np.array(f_list)
    f_list = f_list[f_list < sr / 2 - f0]
    n_list = n_list[: len(f_list)]

    # 包絡(モノラル)
    t, Lm, Lin, n_win = partial_tracks(m, sr, res.onset_s, f_list, f0)
    # 全体の包絡(1〜20倍音のパワー和)から音の終わりを探す
    Lsum = 10 * np.log10((10 ** (Lm / 10)).sum(axis=0) + 1e-24)
    res.note_end_s, slopes = detect_note_end(t, Lsum)

    fits = []
    for i, n in enumerate(n_list):
        floor = float(np.percentile(Lm[i], 5))
        fit = fit_decay(t, Lm[i], floor, res.note_end_s)
        fits.append(fit)
        row = {"n": int(n), "f_hz": float(f_list[i]),
               "peak_found": bool(rows[n - 1]["ok"]) if n <= len(rows) else False,
               "snr_long_fft_db": float(rows[n - 1]["snr_db"]) if n <= len(rows) else None}
        if fit:
            row.update({k: v for k, v in fit.items() if not k.startswith("_") and k != "beat"})
            row.update({"beat_period_s": fit["beat"]["period_s"], "beat_depth_db": fit["beat"]["depth_db"],
                        "beat_frac_var": fit["beat"]["frac_var"]})
        res.partials.append(row)

    # 減衰率 σ = ln(1000)/T60 [1/s] を σ(f) = b1 + b3·f^2 であてはめる(A1 損失フィルタの目標形)
    ok = [(r["f_hz"], 6.9078 / r["T60_s"]) for r in res.partials
          if r.get("T60_s") and np.isfinite(r["T60_s"]) and r["T60_s"] > 0 and r.get("r2", 0) > 0.5]
    if len(ok) >= 4:
        ff, ss = np.array(ok).T
        A = np.vstack([np.ones_like(ff), ff ** 2]).T
        c, *_ = np.linalg.lstsq(A, ss, rcond=None)
        pred = A @ c
        res.sigma_fit = {"b1_per_s": float(c[0]), "b3_s": float(c[1]),
                         "rms_rel_err": float(np.sqrt(np.mean(((ss - pred) / ss) ** 2))), "n_used": len(ok)}

    # ---- 左右の比較と、モノラル化による打ち消し(倍音ごと)
    n_e = n_win  # 発音直後の窓 = STFT と同じ長さ(倍音が分離できる最短)
    stereo = {}
    if x.shape[1] == 2:
        lev = []
        for ch in range(2):
            _, Lc, _, _ = partial_tracks(x[:, ch], sr, res.onset_s, f_list, f0)
            lev.append(Lc)
        k0 = 0  # 最初のフレーム(窓の中心 = onset + 窓長/2)
        Lp = 10 * np.log10((10 ** (lev[0][:, k0] / 10) + 10 ** (lev[1][:, k0] / 10)) / 2)
        cancel = Lm[:, k0] - Lp   # 0 dB なら打ち消しなし、−3 dB で無相関、大きな負は打ち消し
        stereo = {"lr_diff_db": (lev[0][:, k0] - lev[1][:, k0]).round(1).tolist(),
                  "mono_minus_powavg_db": cancel.round(1).tolist()}
        early_lp = Lp
    else:
        early_lp = Lm[:, 0]
    res.stereo = stereo

    # ---- 弾く位置: 発音直後のスペクトル(L/R パワー平均。モノラル化の打ち消しを避けるため)
    rows_e, _ = partial_peaks(m, sr, res.onset_s, f0, t0=0.0, t1=n_e / sr * 1.0, nmax=None)
    nmax_p = int(min(40, 9000 / f0))
    f_p = np.array([n * f0 * np.sqrt(1 + res.B * n * n) for n in range(1, nmax_p + 1)])
    lev_p = []
    for ch in range(x.shape[1]):
        _, Lc, Lc_in, _ = partial_tracks(x[:, ch], sr, res.onset_s, f_p, f0)
        lev_p.append((Lc[:, 0], Lc_in[:, 0]))
    Lpp = 10 * np.log10(np.mean([10 ** (a / 10) for a, _ in lev_p], axis=0))
    Lin_p = 10 * np.log10(np.mean([10 ** (b / 10) for _, b in lev_p], axis=0))
    usable = Lpp - Lin_p > 6  # 床から 6 dB 以上ある倍音だけ使う
    n_p = np.arange(1, nmax_p + 1)
    pf, (betas, cost) = pluck_fit(Lpp[usable], n_p[usable].astype(float))
    pf["n_used"] = int(usable.sum())
    pf["window_s"] = n_win / sr
    # モノラル(打ち消しを含む)で同じことをしたときの値も残す
    _, Lmono_p, _, _ = partial_tracks(m, sr, res.onset_s, f_p, f0)
    pf_mono, _ = pluck_fit(Lmono_p[usable, 0], n_p[usable].astype(float))
    pf["beta_mono"] = pf_mono["beta"]
    for ch in range(x.shape[1]):
        pf_c, _ = pluck_fit(lev_p[ch][0][usable], n_p[usable].astype(float))
        pf[f"beta_ch{ch}"] = pf_c["beta"]
    res.pluck = pf

    # ---- 4 フィートの兆候: 偶数倍音が両隣の奇数倍音より系統的に強いか、偶数だけうなるか
    ev = [Lpp[k - 1] - 0.5 * (Lpp[k - 2] + Lpp[k]) for k in range(2, min(16, nmax_p - 1), 2)]
    od = [Lpp[k - 1] - 0.5 * (Lpp[k - 2] + Lpp[k]) for k in range(3, min(17, nmax_p - 1), 2)]
    bev = [r["beat_depth_db"] for r in res.partials if r["n"] % 2 == 0 and r.get("beat_depth_db") is not None and r["n"] <= 12]
    bod = [r["beat_depth_db"] for r in res.partials if r["n"] % 2 == 1 and r.get("beat_depth_db") is not None and r["n"] <= 12]
    tev = [r["T60_s"] for r in res.partials if r["n"] % 2 == 0 and r.get("T60_s") and r["n"] <= 12]
    tod = [r["T60_s"] for r in res.partials if r["n"] % 2 == 1 and r.get("T60_s") and r["n"] <= 12]
    # 偶数倍音のピークが2つに割れているか(4' の弦がわずかにずれていれば割れる)
    split = split_peaks(spec_f, spec_mag, f0, res.B)
    res.four_foot = {"even_minus_neighbors_db_mean": float(np.mean(ev)),
                     "odd_minus_neighbors_db_mean": float(np.mean(od)),
                     "even_beat_depth_mean_db": float(np.mean(bev)) if bev else None,
                     "odd_beat_depth_mean_db": float(np.mean(bod)) if bod else None,
                     "even_T60_median_s": float(np.median(tev)) if tev else None,
                     "odd_T60_median_s": float(np.median(tod)) if tod else None,
                     "p2_minus_p1_db": float(Lpp[1] - Lpp[0]),
                     **split}

    # ---- スペクトル重心
    hop_c = int(HOP_S * sr)
    seg = m[int(res.onset_s * sr):]
    S = np.abs(librosa.stft(seg, n_fft=4096, hop_length=hop_c, center=False))
    fr = librosa.fft_frequencies(sr=sr, n_fft=4096)
    cen = (S * fr[:, None]).sum(0) / (S.sum(0) + 1e-12)
    tc = (np.arange(S.shape[1]) * hop_c + 2048) / sr
    rms = db(np.sqrt((S ** 2).mean(0)))
    valid = rms > rms.max() - 45   # 雑音の床が重心を引き上げるので、十分大きい区間だけ使う
    cent = {}
    for tq in (0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 3.0):
        k = int(np.argmin(np.abs(tc - tq)))
        if valid[k]:
            cent[f"{tq}s_hz"] = float(np.median(cen[max(k - 2, 0): k + 3]))
    res.centroid = {"at": cent, "per_f0_at_0.1s": cent.get("0.1s_hz", np.nan) / f0}

    # ---- 発音直後(最初の 50 ms)と 300 ms 後の比較: 倍音の間のエネルギー(雑音成分の目安)
    res.attack = attack_noise(m, sr, res.onset_s, f0, res.B)

    # ---- 音の終わり
    tail = Lsum[-int(0.3 / HOP_S):]
    res.ending = {"note_end_s": res.note_end_s,
                  "last_0.3s_slope_db_s": float(np.polyfit(t[-len(tail):], tail, 1)[0]),
                  "final_level_rel_db": float(Lsum[-5:].mean() - Lsum.max()),
                  "file_tail_abs_max": float(np.abs(m[-int(0.01 * sr):]).max()),
                  "late_onsets": [o for o in res.extra_onsets if o["t_s"] > 0.5],
                  "hf_burst_at_end": hf_burst(m, sr, res.onset_s, res.note_end_s)}

    plots = {"t": t, "Lm": Lm, "Lin": Lin, "fits": fits, "n_list": n_list, "f_list": f_list,
             "Lsum": Lsum, "slopes": slopes, "x": x, "m": m, "pyin": pyin_track,
             "spec_f": spec_f, "spec_mag": spec_mag, "rows": rows, "Lpp": Lpp, "Lin_p": Lin_p,
             "usable": usable, "betas": betas, "cost": cost, "tc": tc, "cen": cen, "valid": valid}
    return res, plots


def split_peaks(freqs, mag, f0, B):
    """各倍音の ±1.5% に、最大から 10 dB 以内の別の山がいくつあるか(偶数と奇数で比べる)。"""
    cnt = {0: [], 1: []}
    df = freqs[1]
    for n in range(1, 13):
        fc = n * f0 * np.sqrt(1 + B * n * n)
        k_lo, k_hi = int(fc * 0.985 / df), int(fc * 1.015 / df)
        seg = mag[k_lo:k_hi]
        pk, _ = find_peaks(seg, prominence=3)
        c = int((seg[pk] > seg.max() - 10).sum()) if len(pk) else 0
        cnt[n % 2].append(c)
    return {"even_split_peaks_mean": float(np.mean(cnt[0])), "odd_split_peaks_mean": float(np.mean(cnt[1]))}


def attack_noise(m, sr, onset_s, f0, B):
    """倍音の帯域(±0.15 f0)の外にあるエネルギーの割合。窓が短いので低音ほど不確か。"""
    n_win = int(ATTACK_S * sr)
    out = {}
    for label, t0 in (("attack", 0.0), ("t300ms", 0.30)):
        s = m[int((onset_s + t0) * sr): int((onset_s + t0) * sr) + n_win]
        n_fft = 8 * n_win
        X = np.abs(np.fft.rfft(s * np.hanning(len(s)), n=n_fft)) ** 2
        fr = np.fft.rfftfreq(n_fft, 1 / sr)
        sel = fr < 10000
        harm = np.zeros_like(fr, bool)
        n = 1
        while True:
            fc = n * f0 * np.sqrt(1 + B * n * n)
            if fc > 10000:
                break
            harm |= np.abs(fr - fc) < 0.15 * f0
            n += 1
        out[f"{label}_inharmonic_energy_frac"] = float(X[sel & ~harm].sum() / X[sel].sum())
        out[f"{label}_hf_above_5k_frac"] = float(X[fr > 5000].sum() / X.sum())
    out["main_lobe_hz"] = 2 * sr / n_win  # Hann の主ローブ半幅。0.15·f0 より大きいと区別できない
    out["resolvable"] = bool(out["main_lobe_hz"] < 0.15 * f0)
    return out


def hf_burst(m, sr, onset_s, note_end_s):
    """音の終わりの候補の前後 0.3 s に、5 kHz 以上の短い盛り上がり(ダンパー・鍵の音)があるか。"""
    if note_end_s is None:
        return None
    from scipy.signal import butter, sosfiltfilt
    sos = butter(4, 5000, btype="high", fs=sr, output="sos")
    h = sosfiltfilt(sos, m)
    k = int(0.01 * sr)
    n = len(h) // k
    e = db(np.sqrt((h[: n * k].reshape(n, k) ** 2).mean(1)))
    tt = np.arange(n) * 0.01 - onset_s
    near = (tt > note_end_s - 0.3) & (tt < note_end_s + 0.5)
    before = (tt > note_end_s - 1.3) & (tt < note_end_s - 0.3)
    if not near.any() or not before.any():
        return None
    return {"max_near_minus_median_before_db": float(e[near].max() - np.median(e[before])),
            "t_of_max_s": float(tt[near][np.argmax(e[near])])}


# ---------------------------------------------------------------- グラフ

def plot_note(res: NoteResult, P: dict, outdir: Path):
    t = P["t"]
    sr = res.sr
    # 1) 全体
    fig, ax = plt.subplots(3, 1, figsize=(11, 8))
    tt = np.arange(len(P["m"])) / sr - res.onset_s
    for ch in range(P["x"].shape[1]):
        ax[0].plot(tt, P["x"][:, ch], lw=0.4, alpha=0.7, label=f"ch{ch}")
    ax[0].legend(); ax[0].set_title(f"{res.name}: waveform (t=0 at onset)")
    ax[1].plot(t, P["Lsum"], lw=0.8, label="sum of partials 1–20 (mono)")
    if res.note_end_s:
        ax[1].axvline(res.note_end_s, color="r", ls="--", label="note end candidate")
    for o in res.extra_onsets:
        ax[1].axvline(o["t_s"], color="g", ls=":", lw=0.8)
    ax[1].legend(); ax[1].set_ylabel("dB")
    ax[2].plot(t, P["slopes"], lw=0.8); ax[2].set_ylabel("local slope dB/s (0.5 s)"); ax[2].set_xlabel("s")
    fig.tight_layout(); fig.savefig(outdir / f"{res.name}_overview.png", dpi=110); plt.close(fig)

    # 2) 倍音ごとの包絡と直線
    n = len(P["n_list"])
    fig, axs = plt.subplots(5, 4, figsize=(15, 12), sharex=True)
    for i in range(min(n, 20)):
        a = axs.flat[i]
        a.plot(t, P["Lm"][i], lw=0.6)
        a.plot(t, P["Lin"][i], lw=0.4, color="0.6")
        f = P["fits"][i]
        if f:
            a.plot(*f["_fit"], "r", lw=1)
            bt = f"  beat {f['beat']['period_s']:.2f}s/{f['beat']['depth_db']:.1f}dB" if f["beat"]["period_s"] else ""
            a.set_title(f"n={i+1} {P['f_list'][i]:.0f}Hz T60={f['T60_s']:.1f}s{bt}", fontsize=8)
        else:
            a.set_title(f"n={i+1} (no fit)", fontsize=8)
    fig.suptitle(f"{res.name}: partial envelopes (blue), inter-partial floor (grey), fit (red)")
    fig.tight_layout(); fig.savefig(outdir / f"{res.name}_partials.png", dpi=100); plt.close(fig)

    # 3) 発音直後の倍音の強さと弾く位置のくし形
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
    nn = np.arange(1, len(P["Lpp"]) + 1)
    ax[0].plot(nn, P["Lpp"], "o-", ms=3, label="partial level (L/R power avg)")
    ax[0].plot(nn, P["Lin_p"], "x", color="0.6", ms=3, label="inter-partial floor")
    b = res.pluck["beta"]
    comb = 20 * np.log10(np.maximum(np.abs(np.sin(np.pi * nn * b)), 10 ** (-30 / 20)))
    ax[0].plot(nn, comb + np.max(P["Lpp"]) + 3, "r--", lw=0.8, label=f"|sin(nπβ)|, β={b:.3f} (offset)")
    for k in range(1, 40):
        if k / b <= nn[-1]:
            ax[0].axvline(k / b, color="r", lw=0.5, alpha=0.4)
    ax[0].set_xlabel("partial n"); ax[0].set_ylabel("dB"); ax[0].legend(fontsize=8)
    ax[0].set_title(f"{res.name}: first-window spectrum ({res.pluck['window_s']*1e3:.0f} ms)")
    ax[1].plot(P["betas"], P["cost"]); ax[1].axvline(b, color="r", ls="--")
    ax[1].axhline(res.pluck["rms_no_comb_db"], color="0.5", ls=":", label="no comb")
    ax[1].set_xlabel("β (pluck point / length)"); ax[1].set_ylabel("rms residual dB"); ax[1].legend()
    fig.tight_layout(); fig.savefig(outdir / f"{res.name}_pluck.png", dpi=110); plt.close(fig)

    # 4) 発音直後 50 ms の波形とスペクトル
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
    s0 = int(res.onset_s * sr)
    w = P["m"][max(s0 - int(0.005 * sr), 0): s0 + int(ATTACK_S * sr)]
    ax[0].plot((np.arange(len(w)) - min(int(0.005 * sr), s0)) / sr * 1e3, w, lw=0.6)
    ax[0].set_xlabel("ms from onset"); ax[0].set_title(f"{res.name}: first 50 ms")
    for label, t0, c in (("0–50 ms", 0.0, "C0"), ("300–350 ms", 0.30, "C1")):
        s = P["m"][s0 + int(t0 * sr): s0 + int((t0 + ATTACK_S) * sr)]
        Xs = db(np.fft.rfft(s * np.hanning(len(s)), n=8 * len(s)))
        fr = np.fft.rfftfreq(8 * len(s), 1 / sr)
        ax[1].plot(fr, Xs, lw=0.6, color=c, label=label)
    ax[1].set_xlim(0, 12000); ax[1].set_xlabel("Hz"); ax[1].legend()
    ax[1].set_ylim(np.max(Xs) - 100, None)
    fig.tight_layout(); fig.savefig(outdir / f"{res.name}_attack.png", dpi=110); plt.close(fig)

    # 5) 重心・f0
    fig, ax = plt.subplots(1, 2, figsize=(14, 4))
    c = np.where(P["valid"], P["cen"], np.nan)
    ax[0].plot(P["tc"], c); ax[0].set_xlabel("s"); ax[0].set_ylabel("Hz"); ax[0].set_title(f"{res.name}: spectral centroid")
    tp, f0p, good = P["pyin"]
    ax[1].plot(tp, np.where(good, cents(f0p, res.f0_pyin), np.nan), ".", ms=2)
    ax[1].set_ylabel(f"cents re {res.f0_pyin:.2f} Hz"); ax[1].set_xlabel("s"); ax[1].set_title("pyin f0")
    fig.tight_layout(); fig.savefig(outdir / f"{res.name}_centroid_f0.png", dpi=110); plt.close(fig)


def global_decay_fit(results, f_min=300.0, r2_min=0.8):
    """全音の倍音をまとめて T60 = T1k·(f/1kHz)^(-p) をあてはめる(log-log の直線)。
    低い倍音(f_min 未満)は音ごとの差が大きいので除く。"""
    ff, tt = [], []
    for r in results:
        for p in r.partials:
            T = p.get("T60_s")
            if T and np.isfinite(T) and T > 0 and p.get("r2", 0) > r2_min and p["f_hz"] >= f_min:
                ff.append(p["f_hz"]); tt.append(T)
    x, y = np.log(np.array(ff) / 1000), np.log(tt)
    c = np.polyfit(x, y, 1)
    res = y - np.polyval(c, x)
    return {"T60_at_1kHz_s": float(np.exp(c[1])), "exponent": float(-c[0]), "n_used": len(ff),
            "rms_log_err": float(res.std()), "factor_1sigma": float(np.exp(res.std())), "f_min_hz": f_min}


def plot_global(results: list[NoteResult], outdir: Path):
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    g = global_decay_fit(results)
    for i, r in enumerate(results):
        col = f"C{i}"
        ff = [p["f_hz"] for p in r.partials if p.get("T60_s") and np.isfinite(p["T60_s"]) and p.get("r2", 0) > 0.5]
        tt = [p["T60_s"] for p in r.partials if p.get("T60_s") and np.isfinite(p["T60_s"]) and p.get("r2", 0) > 0.5]
        ax[0].loglog(ff, tt, "o-", ms=3, color=col, label=r.name)
        if r.sigma_fit:
            fg = np.linspace(min(ff), max(ff), 100)
            ax[1].plot(fg, r.sigma_fit["b1_per_s"] + r.sigma_fit["b3_s"] * fg ** 2, lw=0.8, color=col)
        ax[1].plot(ff, 6.9078 / np.array(tt), "o", ms=3, color=col, label=r.name)
    fg = np.geomspace(300, 16000, 50)
    ax[0].loglog(fg, g["T60_at_1kHz_s"] * (fg / 1000) ** (-g["exponent"]), "k--", lw=1.5,
                 label=f"all: {g['T60_at_1kHz_s']:.1f}s·(f/1k)^-{g['exponent']:.2f}")
    ax[0].set_xlabel("partial frequency Hz"); ax[0].set_ylabel("T60 s"); ax[0].legend(); ax[0].grid(True, which="both", alpha=0.3)
    ax[0].set_title("T60 per partial (r² > 0.5)")
    ax[1].set_xlabel("partial frequency Hz"); ax[1].set_ylabel("σ = ln(1000)/T60  [1/s]"); ax[1].set_xscale("log")
    ax[1].set_title("decay rate and fit σ = b1 + b3 f²"); ax[1].legend()
    fig.tight_layout(); fig.savefig(outdir / "decay_vs_frequency.png", dpi=110); plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    f0s = [r.f0_fit for r in results]
    ax[0].loglog(f0s, [max(r.B, 1e-8) for r in results], "o")
    for r in results:
        ax[0].annotate(r.name, (r.f0_fit, max(r.B, 1e-8)))
    ax[0].set_xlabel("f0 Hz"); ax[0].set_ylabel("B"); ax[0].set_title("inharmonicity")
    ax[1].plot(f0s, [cents(r.f0_fit, et_freq(r.midi, 440)) for r in results], "o-", label="re A=440 ET")
    ax[1].plot(f0s, [cents(r.f0_fit, et_freq(r.midi, 415)) for r in results], "s-", label="re A=415 ET")
    ax[1].set_xscale("log"); ax[1].legend(); ax[1].set_ylabel("cents"); ax[1].set_title("tuning")
    ax[2].plot(f0s, [r.centroid["per_f0_at_0.1s"] for r in results], "o")
    for r in results:
        ax[2].annotate(r.name, (r.f0_fit, r.centroid["per_f0_at_0.1s"]))
    ax[2].set_xscale("log"); ax[2].set_ylabel("centroid / f0 at 0.1 s"); ax[2].set_xlabel("f0 Hz")
    fig.tight_layout(); fig.savefig(outdir / "B_tuning_centroid.png", dpi=110); plt.close(fig)


# ---------------------------------------------------------------- 補間の検証

def interp_check(by: dict[str, NoteResult]):
    """鍵盤の両端の値を log f0 に対して直線補間(量は log でとる)し、間の音の実測と比べる。
    範囲外の音(u > 1)は外挿になるので in_range=False を付けて参考として残す。"""
    if INTERP_LO not in by or INTERP_HI not in by:
        return []
    a, b = by[INTERP_LO], by[INTERP_HI]

    def qty(r):
        q = {"B": r.B, "centroid_per_f0_0.1s": r.centroid["per_f0_at_0.1s"],
             "centroid_hz_0.1s": r.centroid["at"].get("0.1s_hz", np.nan)}
        for n in (1, 2, 3, 5):
            p = r.partials[n - 1]
            q[f"T60_p{n}"] = p.get("T60_s", np.nan)
        T = [p["T60_s"] for p in r.partials[:5] if p.get("T60_s")]
        q["T60_median_p1_5"] = float(np.median(T)) if T else np.nan
        return q

    qa, qb = qty(a), qty(b)
    out = []
    for nm in INTERP_IN + INTERP_OUT:
        if nm not in by:
            continue
        r = by[nm]
        u = (np.log(r.f0_fit) - np.log(a.f0_fit)) / (np.log(b.f0_fit) - np.log(a.f0_fit))
        qr = qty(r)
        for k in qa:
            if not (qa[k] > 0 and qb[k] > 0 and np.isfinite(qa[k]) and np.isfinite(qb[k])):
                continue
            pred = float(np.exp((1 - u) * np.log(qa[k]) + u * np.log(qb[k])))
            meas = float(qr[k])
            out.append({"note": nm, "in_range": nm in INTERP_IN, "quantity": k, "lo": float(qa[k]), "hi": float(qb[k]), "pred": pred,
                        "meas": meas, "err_pct": float(100 * (meas - pred) / pred) if np.isfinite(meas) else None})
        # 倍音ごとの T60 を「倍音の周波数」で補間する方式: C4 と C5 の T60(f) 曲線を
        # log f で直線補間し、その平均(u で重み付け)を予測値とする。比は実測/予測の中央値。
        def curve(rr):
            pts = [(p["f_hz"], p["T60_s"]) for p in rr.partials
                   if p.get("T60_s") and np.isfinite(p["T60_s"]) and p.get("r2", 0) > 0.8]
            f, T = np.array(pts).T
            o = np.argsort(f)
            return np.log(f[o]), np.log(T[o])
        (fa, Ta), (fb, Tb) = curve(a), curve(b)
        fr, Tr = curve(r)
        lo, hi = max(fa[0], fb[0]), min(fa[-1], fb[-1])
        sel = (fr >= lo) & (fr <= hi)
        if sel.sum() >= 3:
            pred = (1 - u) * np.interp(fr[sel], fa, Ta) + u * np.interp(fr[sel], fb, Tb)
            ratio = np.exp(Tr[sel] - pred)
            out.append({"note": nm, "in_range": nm in INTERP_IN, "quantity": "T60_by_partial_freq_ratio_median", "lo": None, "hi": None,
                        "pred": 1.0, "meas": float(np.median(ratio)),
                        "err_pct": float(100 * (np.median(ratio) - 1)),
                        "abs_log_err_median_pct": float(100 * (np.exp(np.median(np.abs(np.log(ratio)))) - 1)),
                        "n_partials": int(sel.sum())})
    return out


def keyboard_targets(by: dict[str, NoteResult], results):
    """鍵盤(実際の C4〜C5、13 鍵)の目標値。B と明るさは両端から log-log 補間、
    T60(f) は鍵盤の範囲の音だけでべき乗則をあてはめる(全音のあてはめと比べるため)。"""
    a, b = by[INTERP_LO], by[INTERP_HI]
    keys = []
    for k in range(13):
        midi = a.midi + k
        f0 = a.f0_fit * 2 ** (k / 12)   # 録音の調律(平均律 A=440 に近い)に合わせて半音ずつ
        u = (np.log(f0) - np.log(a.f0_fit)) / (np.log(b.f0_fit) - np.log(a.f0_fit))
        lerp = lambda x, y: float(np.exp((1 - u) * np.log(x) + u * np.log(y)))
        keys.append({"midi": midi, "f0_hz": float(f0), "B": lerp(a.B, b.B),
                     "centroid_hz_0.1s": lerp(a.centroid["at"]["0.1s_hz"], b.centroid["at"]["0.1s_hz"])})
    kb = [r for r in results if a.midi <= r.midi <= b.midi]
    return {"keys": keys, "decay_keyboard_notes": global_decay_fit(kb),
            "keyboard_notes": [r.name for r in kb]}


# ---------------------------------------------------------------- 出力

def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def write_csv(res: NoteResult, outdir: Path):
    keys = sorted({k for p in res.partials for k in p})
    first = ["n", "f_hz", "T60_s", "T60_first30_s", "T60_early_s", "T60_late_s", "r2", "res_std_db", "beat_period_s", "beat_depth_db"]
    keys = first + [k for k in keys if k not in first]
    with open(outdir / f"{res.name}_partials.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for p in res.partials:
            w.writerow({k: p.get(k, "") for k in keys})


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pmap = load_pitch_map()
    missing = [f.name for f in REF_DIR.glob("*.wav") if f.name not in pmap]
    if missing:
        raise SystemExit(f"pitch_map.yaml に無いファイル: {missing}")
    files = sorted(pmap, key=lambda k: note_to_midi(pmap[k]["sounding_note"]))
    results = []
    for fname in files:
        f = REF_DIR / fname
        if not f.exists():
            print("skip (not found)", fname)
            continue
        print("analyzing", fname, "->", pmap[fname]["sounding_note"])
        r, P = analyze(f, pmap[fname])
        r.info["file_note"] = pmap[fname]["file_note"]
        plot_note(r, P, OUT_DIR)
        write_csv(r, OUT_DIR)
        results.append(r)
    plot_global(results, OUT_DIR)
    by = {r.name: r for r in results}
    interp = interp_check(by)
    summary = {"notes": [clean(r.__dict__) for r in results], "interp": clean(interp),
               "global_decay": global_decay_fit(results)}
    if INTERP_LO in by and INTERP_HI in by:
        summary["keyboard_targets"] = keyboard_targets(by, results)
    # 調律: オクターブの幅と、C4 からの音程
    cs = [r for r in results if r.name.startswith("C")]
    summary["octaves"] = [{"from": lo.name, "to": hi.name,
                           "f0_ratio_minus_1200_cents": cents(hi.f0_fit, 2 * lo.f0_fit),
                           "hi_p1_vs_lo_p2_cents": cents(hi.partials[0]["f_hz"], lo.partials[1]["f_hz"])}
                          for lo, hi in zip(cs, cs[1:]) if hi.midi - lo.midi == 12]
    if "C4" in by:
        summary["intervals_from_C4_cents"] = {r.name: cents(r.f0_fit, by["C4"].f0_fit) for r in results}
    (OUT_DIR / "results.json").write_text(json.dumps(clean(summary), indent=1, ensure_ascii=False))
    print_tables(results, summary)


def print_tables(results, summary):
    print("\nnote  f0_pyin  f0_fit   p1_fft   B          c440   c415   T60p1 T60p2 T60p3 beta  cent0.1/f0 end")
    for r in results:
        T = [r.partials[i].get("T60_s", np.nan) for i in range(3)]
        print(f"{r.name:4s} {r.f0_pyin:8.3f} {r.f0_fit:8.3f} {r.f0_fft_p1:8.3f} {r.B:.2e}±{r.B_se:.0e} "
              f"{cents(r.f0_fit, et_freq(r.midi, 440)):6.1f} {cents(r.f0_fit, et_freq(r.midi, 415)):6.1f} "
              f"{T[0]:5.1f} {T[1]:5.1f} {T[2]:5.1f} {r.pluck['beta']:.3f} {r.centroid['per_f0_at_0.1s']:6.2f} "
              f"{r.note_end_s}")
    print("octaves", json.dumps(clean(summary["octaves"]), indent=0))
    print("intervals", json.dumps(clean(summary.get("intervals_from_C4_cents")), indent=0))
    for row in summary["interp"]:
        print(row)


if __name__ == "__main__":
    main()
