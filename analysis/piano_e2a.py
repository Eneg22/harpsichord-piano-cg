"""E2a: ピアノの全音域(A0〜C8、30 音 × v4・v8・v12・v16)の録音の解析と目標値。測定専用(録音を再生に使わない)。合成は変えない。

実行:  .venv/bin/python analysis/piano_e2a.py            (8 プロセスで約 15〜20 分。PA2 の当てはめが重い)
       .venv/bin/python analysis/piano_e2a.py --from-json (解析はやり直さず、まとめ・グラフ・YAML だけ作り直す)
出力:  tests/output/e2a/            グラフ 2 枚、summary.txt、e2a_results.json(コミットしない)
       analysis/targets/piano_targets.yaml   最後に「# ---- E2a:」の項目を足す(PA0・PA2 の値は消さない)
       reference/piano/pitch_map.yaml        E2a の 100 ファイルを足す(PA0 の 80 ファイルの行はそのまま)

測り方: PA0(analysis/piano_pa0.py の analyze)と PA2(analysis/piano_decay_fit.py)をそのまま使う。
  全音域で破綻するところだけを、条件が当てはまるときにだけ広げる(C4〜C5 では PA0 と同じ計算になる。検収 2 で確かめる):
  1) 倍音の探索の上限(PA0 は 9 kHz)と、探索の途中の B の上限(PA0 は 5e-3):
       f0 が 750 Hz を超える音(F#5 から上)だけ 20 kHz・0.05 にする(9 kHz では C7 から上の倍音が 4 本以下で B が決まらない)。
  2) 2 kHz の整数倍の一定の線(6・8・10・12 kHz。録音の全体に、発音の前から終わりまで同じ大きさで乗っている。電気の雑音とみられる)
       を倍音の候補から外す(±15 Hz)。高音(1) と同じ f0 > 750 Hz の音だけ。高音では倍音より大きく、倍音と取り違えた。
       19.2 kHz にも線があるので、高音の探索の上限は 18 kHz にした。
  3) 打弦の直後 20 ms の雑音(attack_residual): 倍音の正弦波で引く列の数が窓のサンプル数に近づくと、雑音まで当てはめて残りが 0 に
       なる(A0 で 10 kHz までの倍音は 300 本以上 → 列 1200 > 960 サンプル)。倍音を 60 本まで(列 240)にし、
       60 本で 10 kHz に届かない音(C3 より下)は、60 本目までの帯域だけで「全体」と「残り」を比べる。
  4) 低音の音高: 第 1 倍音の山の SNR が 15 dB 未満(PA0 の基準)のときは、第 2〜12 倍音に B の式を当てはめて第 1 倍音を延ばして決める
       (f1 = f0·√(1+B))。第 1 倍音の見える低音(A0・C1・D#1)で、延ばした値と実測が ±2 セントで合うことを確かめた。
       低音では 1 つの B で 40 本の倍音を表せない(A0 で ±6〜9 セントの S 字のずれ)ので、B は PA0 と同じ定義(9 kHz・40 本まで)と、
       低い倍音だけの B(第 2〜12 倍音、B_low)の両方を出す。
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import piano_decay_fit as F  # noqa: E402
import piano_pa0 as P  # noqa: E402
from harpsichord_a0 import cents, clean, db, et_freq, fit_B, note_to_midi, parabolic_peak  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

ROOT = P.ROOT
OUT = ROOT / "tests" / "output" / "e2a"
RES_JSON = OUT / "e2a_results.json"
MARK = "# ---- E2a: 全音域"

NOTES = ("A0", "C1", "D#1", "F#1", "A1", "C2", "D#2", "F#2", "A2", "C3", "D#3", "F#3", "A3",
         "C4", "D#4", "F#4", "A4", "C5", "D#5", "F#5", "A5", "C6", "D#6", "F#6", "A6",
         "C7", "D#7", "F#7", "A7", "C8")
LAYERS = (4, 8, 12, 16)
PA0_NOTES = P.NOTES                      # C4 D#4 F#4 A4 C5(16 段階)
HIGH_F0 = 750.0                          # これより高い音だけ探索の上限を広げる(1)
HIGH_FMAX, HIGH_BMAX = 18000.0, 0.05     # 19.2 kHz にも一定の線がある(倍音は 12 kHz より上で SNR 15 dB に届かない)
LINE_STEP_HZ, LINE_TOL_HZ = 2000.0, 15.0   # (2) 一定の線
ATTACK_MAX_PARTIALS = 60                 # (3)
ATTACK_MIN_F0 = 120.0                    # (3) これより低い音は 20 ms の窓で倍音を分けられない(下の attack_residual)
B_VALID_MIN_N, B_VALID_MAX_RMS = 4, 3.0  # B が決まったとみなす条件: 倍音 4 本以上、式からのずれの RMS 3 セント未満、B > 0
F1_SNR_DB = 15.0                         # (4) PA0 の f1_fft の基準
LOW_FIT_N = (2, 12)                      # (4) 低い倍音の B
ND = (1, 2, 3, 4, 5, 6)                  # 音の代表値に使う倍音(PA2 と同じ)


# ====================================================================== PA0 の関数を全音域に広げる(C4〜C5 では同じ計算)

_orig_attack = P.attack_residual


def _near_line(f):
    k = round(f / LINE_STEP_HZ)
    return k >= 1 and abs(f - k * LINE_STEP_HZ) < LINE_TOL_HZ


def partial_peaks(m, sr, onset_s, f0_guess, t0=0.05, t1=3.0, nmax=40):
    """P.partial_peaks と同じ。違い: (2) 一定の線の周りの値を窓の中で下げてから山を探す(線しかない窓は SNR で落ちる)。"""
    seg = m[int((onset_s + t0) * sr): int((onset_s + t1) * sr)]
    n_fft = 1 << int(np.ceil(np.log2(len(seg) * 8)))
    X = np.fft.rfft(seg * np.hanning(len(seg)), n=n_fft)
    mag = db(X)
    freqs = np.fft.rfftfreq(n_fft, 1 / sr)
    df = freqs[1]
    k_line = int(LINE_TOL_HZ / df)
    mag_s = mag.copy()                    # 山を探す用(線を消したもの)
    # 線を消すのは高音だけ(f0 > 750 Hz)。中音で消すと、倍音の周りの床(SNR の基準)が変わり、PA0 と値がずれた(試した)
    for kk in (range(1, int(freqs[-1] / LINE_STEP_HZ) + 1) if f0_guess > HIGH_F0 else ()):
        c = int(round(kk * LINE_STEP_HZ / df))
        lo, hi = max(c - k_line, 0), min(c + k_line + 1, len(mag))
        mag_s[lo:hi] = -300.0
    B, f0 = 0.0, f0_guess
    rows = []
    for n in range(1, nmax + 1):
        f_pred = n * f0 * np.sqrt(1 + B * n * n)
        if f_pred > P.F_MAX_PARTIAL + 0.5 * f0:
            break
        lo, hi = f_pred - 0.25 * f0, f_pred + 0.25 * f0
        k_lo, k_hi = int(lo / df), int(hi / df)
        if k_hi >= len(mag):
            break
        k = k_lo + int(np.argmax(mag_s[k_lo:k_hi]))
        kp, h = parabolic_peak(mag, k)
        around = np.concatenate([mag_s[int((f_pred - 0.5 * f0) / df): k_lo], mag_s[k_hi: int((f_pred + 0.5 * f0) / df)]])
        around = around[around > -299]
        floor = float(np.median(around)) if len(around) else -200
        ok = h - floor > 15 and not (f0_guess > HIGH_F0 and _near_line(kp * df))
        rows.append({"n": n, "f": kp * df, "level_db": h, "snr_db": h - floor, "ok": bool(ok)})
        good = [r for r in rows if r["ok"]]
        if len(good) >= 4:
            f0, B, _ = fit_B(good)
            B = min(max(B, 0.0), P.B_MAX)
    return rows


def attack_residual(m, sr, onset_s, f0, B, t0=0.0, win=P.NOISE_WIN_S, f_top=10000.0, keep_resid=False):
    """(3) 倍音が ATTACK_MAX_PARTIALS 本を超える音だけ、倍音を 60 本までにして、その帯域の中で比べる。それ以外は PA0 のまま。"""
    if f0 < ATTACK_MIN_F0:
        # 20 ms の窓の自由度は帯域 1 kHz あたり 40(= 2·1000·0.02)。倍音 1 本に 4 列使うので、倍音の間隔が 100 Hz 前後より狭いと
        # 雑音まで倍音として引いてしまう(C2 で残り −111 dB)。測れないので NaN にする(雑音の目標は C3 より上から延ばす)
        nan = float("nan")
        return {"res_frac": nan, "res_rel_db": nan, "res_rms_dbfs": nan, "n_partials": 0, "unmeasurable": True,
                "res_band_db": {str(fc): nan for fc in (125, 250, 500, 1000, 2000, 4000, 8000, 16000)}, "res_centroid_hz": nan}
    n_all = 0
    while (n_all + 1) * f0 * math.sqrt(1 + B * (n_all + 1) ** 2) <= f_top:
        n_all += 1
    if n_all <= ATTACK_MAX_PARTIALS:
        return _orig_attack(m, sr, onset_s, f0, B, t0=t0, win=win, f_top=f_top, keep_resid=keep_resid)
    N = ATTACK_MAX_PARTIALS
    f_cut = (N + 0.5) * f0 * math.sqrt(1 + B * N * N)
    i0 = int((onset_s + t0) * sr)
    s = m[i0:i0 + int(win * sr)]
    tt = np.arange(len(s)) / sr
    cols = []
    for n in range(1, N + 1):
        w = 2 * np.pi * n * f0 * math.sqrt(1 + B * n * n) * tt
        cols += [np.cos(w), np.sin(w), tt * np.cos(w), tt * np.sin(w)]
    A = np.vstack(cols).T
    c, *_ = np.linalg.lstsq(A, s, rcond=None)
    r = s - A @ c
    n_fft = 8192
    fr = np.fft.rfftfreq(n_fft, 1 / sr)
    Sx = np.abs(np.fft.rfft(s * np.hanning(len(s)), n=n_fft)) ** 2
    R = np.abs(np.fft.rfft(r * np.hanning(len(r)), n=n_fft)) ** 2
    sel = fr < f_cut
    e_tot, e_res = float(Sx[sel].sum()), float(R[sel].sum())
    w2 = float((np.hanning(len(s)) ** 2).sum())
    out = {"res_frac": e_res / max(e_tot, 1e-30), "res_rel_db": float(10 * np.log10(max(e_res, 1e-30) / max(e_tot, 1e-30))),
           # 窓のパワーで割って時間の RMS に直す(帯域の中だけ。PA0 の値と同じ桁になる)
           "res_rms_dbfs": float(db(np.sqrt(2 * e_res / w2 / n_fft))),
           "n_partials": N, "band_limited_hz": float(f_cut)}
    bands = {}
    for fc in (125, 250, 500, 1000, 2000, 4000, 8000, 16000):
        b = (fr >= fc / np.sqrt(2)) & (fr < fc * np.sqrt(2))
        bands[str(fc)] = float(10 * np.log10(R[b].sum() + 1e-30))
    out["res_band_db"] = bands
    out["res_centroid_hz"] = float((R[sel] * fr[sel]).sum() / (R[sel].sum() + 1e-30))
    if keep_resid:
        out["_resid"], out["_e_tot"] = r, e_tot
    return out


def fit_B_safe(rows):
    """倍音が 3 本未満(C8 は 2 本)では B の式を当てはめられない → B = 0 とし、f0 は最も低い倍音から(B は「測れない」と記録する)。"""
    if len(rows) >= 3:
        return fit_B(rows)
    q = min(rows, key=lambda r: r["n"])
    return float(q["f"] / q["n"]), 0.0, float("nan")


def install(f0_nominal: float):
    """音ごとに PA0 のモジュールの値と関数を差し替える(プロセスごとに 1 ファイルずつ処理するので安全)。"""
    P.F_MAX_PARTIAL = HIGH_FMAX if f0_nominal > HIGH_F0 else 9000.0
    P.B_MAX = HIGH_BMAX if f0_nominal > HIGH_F0 else 5e-3
    P.partial_peaks = partial_peaks
    P.attack_residual = attack_residual
    P.fit_B = fit_B_safe


# ====================================================================== 1 ファイル

def low_series(rows):
    """(4) 第 2〜12 倍音の B の式 → 第 1 倍音の推定、B_low。"""
    g = [q for q in rows if q["ok"] and LOW_FIT_N[0] <= q["n"] <= LOW_FIT_N[1]]
    if len(g) < 4:
        return None, None
    f0, B, _ = fit_B(g)
    return float(f0 * math.sqrt(1 + B)), float(B)


def t30_sum(t, Lm, n_use=None):
    """倍音の大きさの和(全体の音の包絡)が、ピークから 30 dB 下がるまでの時間 [s](届かなければ None)。"""
    Ls = 10 * np.log10((10 ** (Lm[:n_use] / 10)).sum(axis=0) + 1e-24)
    sm = np.convolve(Ls, np.ones(9) / 9, mode="same")
    i_pk = int(np.argmax(sm[t < 0.5]))
    below = np.where(sm[i_pk:] < sm[i_pk] - 30)[0]
    return float(t[i_pk + below[0]] - t[i_pk]) if len(below) else None


def analyze_file(item):
    path, note, v, do_fit = item
    nominal = et_freq(note_to_midi(note), 440.0)
    install(nominal)
    r = P.analyze(Path(path), note, keep_tracks=True)
    t, Lm, f_list = r.pop("_tracks")
    # 第 1 倍音の山の SNR(PA0 の f1_fft と同じ山)と、低い倍音からの推定
    from harpsichord_a0 import detect_onset, load
    x, sr, _ = load(Path(path))
    m = x.mean(axis=1)
    on, _ = detect_onset(m, sr)
    rows = partial_peaks(m, sr, on, r["f0_pyin"] if np.isfinite(r["f0_pyin"]) else nominal)
    f1_series, B_low = low_series(rows)
    snr1 = rows[0]["snr_db"]
    if snr1 >= F1_SNR_DB and np.isfinite(r["f1_fft"]):
        f1, src = r["f1_fft"], "f1_peak"
    elif f1_series:
        f1, src = f1_series, "series_n2_12"
    else:
        f1, src = r["f0_fit"] * math.sqrt(1 + r["B"]), "series_all"
    r["B_valid"] = bool(r["n_partials_found"] >= B_VALID_MIN_N and r["B"] > 0 and r["B_fit_rms_cents"] < B_VALID_MAX_RMS)
    r.update(v=v, f1_snr_db=float(snr1), f1_series_hz=f1_series, B_low=B_low, f1_hz=float(f1), f1_source=src,
             cents_f1_used_et440=cents(f1, nominal), t30_sum_s=t30_sum(t, Lm, 6), t30_sum_all_s=t30_sum(t, Lm),
             f_max_used=P.F_MAX_PARTIAL, nominal_hz=nominal)
    if do_fit:
        floors = [p["floor_db"] for p in r["partials"]]
        r["pa2_fits"] = F.fit_tracks(t, Lm, floors, r["note_end_s"], 20)
        r["pa2_f_hz"] = [float(x) for x in f_list[:20]]
    return r


# ====================================================================== まとめ

def med(v):
    v = [x for x in v if x is not None and np.isfinite(x)]
    return float(np.median(v)) if v else None


def rnd(x, k=None):
    """None・NaN を None にする丸め(JSON から読み直すと NaN は None になる)。"""
    if x is None or not np.isfinite(x):
        return None
    return round(float(x), k) if k is not None else int(round(float(x)))


def _num(x):
    return float("nan") if x is None else float(x)


def _late6(r):
    v = [f["T60_late_s"] for f in r.get("pa2_fits", [])[:6] if f and f.get("T60_late_s") and np.isfinite(f["T60_late_s"])]
    return float(np.median(v)) if v else None


def _first30_6(r):
    v = [p.get("T60_first30_s") for p in r["partials"][:6]
         if p.get("r2", 0) > 0.5 and p.get("T60_first30_s") and np.isfinite(p["T60_first30_s"])]
    return float(np.median(v)) if v else None


LAYER_VALUE = {"B": lambda r: r["B"] if r["B_valid"] else None, "B_low": lambda r: r["B_low"],
               "T60_first30_s": _first30_6, "t30_sum_s": lambda r: r["t30_sum_s"], "T60_late": _late6}


def classify(SM, R):
    """外れた音の分類: 4 段階の値の比(最大/最小)が 2 以下、または強さで単調に変わる(隣の段階との比が 2 倍以内)なら
    「録音の性質」(その音の弦・調律の性質)、それ以外は「測り方」(段階で値が定まらない)。両隣の値が外れているために外れと出た音は「隣の影響」。基準は仮置き。"""
    out = {}
    for key, v in SM.items():
        rows = {r["note"]: r for r in v["rows"]}
        for n in v["flagged"]:
            vals = [LAYER_VALUE[key](r) for r in sorted([r for r in R if r["note"] == n and r["v"] in LAYERS], key=lambda r: r["v"])]
            good = [x for x in vals if x and x > 0]
            ratio = max(good) / min(good) if len(good) >= 2 else None
            i = NOTES.index(n)
            nb = [NOTES[j] for j in (i - 1, i + 1) if 0 <= j < len(NOTES)]
            nb_bad = [m for m in nb if m in v["flagged"] or rows[m].get("reason") == "測れない"]
            steps = [good[j + 1] / good[j] for j in range(len(good) - 1)] if len(good) == len(vals) else []
            monotone = bool(steps) and (all(x <= 1 for x in steps) or all(x >= 1 for x in steps)) and \
                all(0.5 <= x <= 2.0 for x in steps)
            if ratio is not None and ratio > 2.0 and monotone:
                kind = "録音の性質(強さで単調に変わる。隣の段階との比は 2 倍以内)"
            elif ratio is None or ratio > 2.0:
                kind = "測り方(段階で値が定まらない。弱い段階だけが外れるなど)"
            elif nb_bad and abs(rows[n]["dev_log2"]) < 2 * v["threshold_log2"]:
                kind = f"隣の影響({'・'.join(nb_bad)} が外れ / 測れない)。この音は 4 段階でそろう"
            else:
                kind = "録音の性質(4 段階でそろう。その音の弦・調律による)"
            out.setdefault(key, []).append({"note": n, "dev_log2": rows[n]["dev_log2"],
                                            "layers_v4_8_12_16": [None if x is None else float(f"{x:.3g}") for x in vals],
                                            "max_over_min": ratio, "kind": kind})
    return out


def note_summary(rs: list[dict]) -> dict:
    """1 音(v4・v8・v12・v16)のまとめ。T60 は PA0 と同じく v5 以上(= v8・v12・v16)。"""
    rs = sorted(rs, key=lambda r: r["v"])
    d = {"layers": [r["v"] for r in rs]}
    d["f1_hz"] = med([r["f1_hz"] for r in rs])
    d["f1_source"] = sorted({r["f1_source"] for r in rs})
    d["f1_snr_db"] = [round(r["f1_snr_db"], 1) for r in rs]
    d["f1_peak_hz"] = med([r["f1_fft"] if r["f1_snr_db"] >= F1_SNR_DB else None for r in rs])
    d["f1_series_hz"] = med([r["f1_series_hz"] for r in rs])
    d["f0_fit_hz"] = med([r["f0_fit"] for r in rs])
    d["cents_et440"] = cents(d["f1_hz"], rs[0]["nominal_hz"])
    d["nominal_hz"] = rs[0]["nominal_hz"]
    val = [r for r in rs if r["B_valid"]]
    d["B_valid_layers"] = len(val)
    d["B"] = med([r["B"] for r in val])                 # 決まった段階だけの中央値(決まらなければ None = 測れない)
    d["B_any"] = med([r["B"] for r in rs])              # 参考: 条件によらない中央値
    d["B_low"] = med([r["B_low"] for r in rs])
    d["B_fit_rms_cents"] = med([r["B_fit_rms_cents"] for r in rs])
    d["n_partials_found"] = med([r["n_partials_found"] for r in rs])
    d["B_spread_log2"] = float(np.log2(max(r["B"] for r in val) / min(r["B"] for r in val))) if len(val) >= 2 else None
    hi = [r for r in rs if r["v"] >= 5]
    nP = max(len(r["partials"]) for r in rs)
    T1, T30 = [], []
    for i in range(nP):
        ps = [r["partials"][i] for r in hi if i < len(r["partials"])]
        ok = [p for p in ps if p.get("r2", 0) > 0.5 and p.get("T60_s") and np.isfinite(p["T60_s"])]
        T1.append(med([p["T60_s"] for p in ok]))
        T30.append(med([p.get("T60_first30_s") for p in ok]))
    d["T60_single_per_partial_s"] = T1
    d["T60_first30_per_partial_s"] = T30
    d["T60_single_s"] = med(T1[:6])
    d["T60_first30_s"] = med(T30[:6])
    d["t30_sum_s"] = med([r["t30_sum_s"] for r in hi])
    d["t30_sum_all_s"] = med([r["t30_sum_all_s"] for r in hi])
    d["note_end_found"] = sum(r["note_end_s"] is not None for r in rs)
    d["duration_s"] = med([r["duration_s"] for r in rs])
    # PA2(v4 以上の 4 段階)
    if all("pa2_fits" in r for r in rs):
        rows = F.summarize_partials([r["pa2_fits"] for r in rs], 20)
        nv = F.note_values(rows)
        d["pa2"] = {k: nv[k] for k in ("T60_early_s", "T60_late_s", "early_late_ratio", "drop_db", "beat_period_s",
                                       "beat_depth_db", "rms_db")}
        rr = [x for x in rows if x["n"] in ND]
        d["pa2"]["two_stage_frac"] = med([x["two_stage_frac"] for x in rr if x["n_fits"]])
        d["pa2"]["beat_frac"] = med([x["beat_frac"] for x in rr if x["n_fits"]])
        d["pa2"]["three_mode_frac"] = med([x["k3_frac"] for x in rr if x["n_fits"]])
        d["pa2"]["n_fits_p1_6"] = [x["n_fits"] for x in rr]
        d["pa2"]["rms_line_db"] = med([x["rms_line_db"] for x in rr])
        # あとの段が録音の中で何 dB 見えているか: 60·(区間の終わり − 切り替わり)/T60_late(倍音 1〜6・4 段階の中央値)。
        # 10 dB 未満なら、あとの T60 は録音の外への延長なので「測れない」(高音の録音は 3〜4 s しかない)。基準は仮置き
        obs = [60.0 * (f["range_s"] - (f["t_x_s"] or 0.0)) / f["T60_late_s"]
               for r in rs for f in r["pa2_fits"][:6] if f and f.get("T60_late_s") and np.isfinite(f["T60_late_s"]) and f["T60_late_s"] > 0]
        d["pa2"]["late_observed_db"] = med(obs)
        lv = [x for x in (_late6(r) for r in rs) if x]
        d["pa2"]["late_by_layer_s"] = lv
        # さらに、段階ごとの値の比(最大/最小)が 10 倍を超えるものは決まっていない(C8: 253 s と 2.7 s)。基準は仮置き
        d["pa2"]["late_valid"] = bool(d["pa2"]["late_observed_db"] is not None and d["pa2"]["late_observed_db"] >= 10.0
                                      and len(lv) >= 2 and max(lv) / min(lv) <= 10.0)
        d["pa2"]["T60_late_raw_s"] = d["pa2"]["T60_late_s"]
        if not d["pa2"]["late_valid"]:
            d["pa2"]["T60_late_s"] = None
    # 強さによる変化(v4 → v16)
    by = {r["v"]: r for r in rs}
    lo, hv = by[min(by)], by[max(by)]
    d["velocity"] = {
        "peak_dbfs": [rnd(r["peak_dbfs"], 2) for r in rs],
        "peak_range_v4_v16_db": hv["peak_dbfs"] - lo["peak_dbfs"],
        "rms01_range_v4_v16_db": hv["rms01_dbfs"] - lo["rms01_dbfs"],
        "centroid_hz": [rnd(r["centroid_hz"]) for r in rs],
        "centroid_ratio_v16_v4": hv["centroid_hz"] / lo["centroid_hz"],
        "harm_centroid_ratio_v16_v4": hv["harm_centroid_hz"] / lo["harm_centroid_hz"],
        "slope_all_db_oct": [None if r["slope_all_db_oct"] is None else round(r["slope_all_db_oct"], 2) for r in rs],
        "attack_res_rel_db": [rnd(r["attack"]["res_rel_db"], 2) for r in rs],
        "attack_res_centroid_hz": [rnd(r["attack"]["res_centroid_hz"]) for r in rs],
        "attack_ref300ms_rel_db": [rnd(r["attack_ref300ms"]["res_rel_db"], 2) for r in rs],
        "attack_band_limited_hz": rs[0]["attack"].get("band_limited_hz"),
    }
    # 打弦の雑音が測れたとみなす条件: 0.3 s 後の同じ測り方(倍音で引けない残り = 方法の床)より 6 dB 以上大きい(仮置きの基準)
    av = [bool(np.isfinite(_num(r["attack"]["res_rel_db"])) and _num(r["attack"]["res_rel_db"]) - _num(r["attack_ref300ms"]["res_rel_db"]) >= 6.0)
          for r in rs]
    d["velocity"]["attack_valid"] = av
    r8 = by.get(8, lo)
    ok8 = av[[r["v"] for r in rs].index(r8["v"])]
    d["attack_rel_db_v8"] = r8["attack"]["res_rel_db"] if ok8 else None
    d["attack_centroid_hz_v8"] = r8["attack"]["res_centroid_hz"] if ok8 else None
    d["attack_unmeasurable_reason"] = (None if ok8 else
                                       ("低音: 20 ms の窓で倍音を分けられない" if (r8["attack"].get("unmeasurable") or r8["attack"]["res_rel_db"] is None
                                                                     or not np.isfinite(r8["attack"]["res_rel_db"]))
                                        else "方法の床(0.3 s 後)と差が 6 dB 未満"))
    d["slope_v4"], d["slope_v16"] = lo["slope_all_db_oct"], hv["slope_all_db_oct"]
    d["lr_corr_median"] = med([r["info"].get("lr_corr") for r in rs])
    return d


def stretch_fit(S):
    """音高のずれ(第 1 倍音、平均律 A=440 からのセント)の、A4 を 0 にした値と、なめらかな曲線(3 次の多項式、半音の数)。"""
    k = np.array([note_to_midi(n) for n in NOTES], float)
    c = np.array([S[n]["cents_et440"] for n in NOTES])
    a4 = S["A4"]["cents_et440"]
    good = np.array([n != "C8" for n in NOTES])          # C8 は外れ(summary を参照)
    p = np.polyfit(k[good] - 69, c[good] - a4, 3)
    return {"cents_rel_A4": (c - a4).tolist(), "poly3_rel_A4": p.tolist(), "excluded": ["C8"]}


def smoothness(S):
    """検収 3: B と T60 が音高に対して大きく飛ばないか。両隣の音の log の平均からのずれ(log2)。端の音は片側の 2 音から直線で延ばす。"""
    out = {}
    for key, thr in (("B", 0.6), ("B_low", 0.6), ("T60_first30_s", 0.8), ("t30_sum_s", 0.8), ("T60_late", 0.8)):
        vals = []
        for n in NOTES:
            x = S[n]["pa2"]["T60_late_s"] if key == "T60_late" else S[n].get(key)
            vals.append(math.log2(x) if x and x > 0 and np.isfinite(x) else None)
        rows = []
        for i, n in enumerate(NOTES):
            if vals[i] is None:
                rows.append({"note": n, "dev_log2": None, "flag": False, "reason": "測れない"})
                continue
            if 0 < i < len(NOTES) - 1 and vals[i - 1] is not None and vals[i + 1] is not None:
                ref = 0.5 * (vals[i - 1] + vals[i + 1])
            elif i == 0 and vals[1] is not None and vals[2] is not None:
                ref = 2 * vals[1] - vals[2]
            elif i == len(NOTES) - 1 and vals[-2] is not None and vals[-3] is not None:
                ref = 2 * vals[-2] - vals[-3]
            else:
                rows.append({"note": n, "dev_log2": None, "flag": False, "reason": "隣が欠け"})
                continue
            dv = vals[i] - ref
            rows.append({"note": n, "dev_log2": dv, "flag": bool(abs(dv) > thr)})
        out[key] = {"threshold_log2": thr, "rows": rows, "flagged": [r["note"] for r in rows if r["flag"]],
                    "unmeasured": [r["note"] for r in rows if r.get("reason") == "測れない"]}
    return out


# ====================================================================== 検収 2: C4〜C5 が PA0 の目標と一致

def compare_pa0(R16: list[dict]) -> dict:
    """5 音 × 16 段階を、差し替えた関数で解析 → PA0 の per_note_summary → PA0 の YAML の値と比べる(同じ桁に丸めて)。"""
    P.NOTES = PA0_NOTES
    S = P.per_note_summary(R16)
    T = yaml.safe_load(P.TARGETS.read_text())["notes"]
    r3 = P.r3
    res = {"n_compared": 0, "n_equal": 0, "mismatch": []}

    def cmp(name, a, b):
        res["n_compared"] += 1
        if a == b:
            res["n_equal"] += 1
        else:
            res["mismatch"].append({"item": name, "now": a, "pa0": b})

    for note in PA0_NOTES:
        d, t = S[note], T[note]
        cmp(f"{note}.f0_hz", r3(d["f0_fit_hz_median"], 7), t["f0_hz"]["value"])
        cmp(f"{note}.first_partial_hz", r3(d["f1_hz_median"], 7), t["first_partial_hz"]["value"])
        cmp(f"{note}.first_partial_cents", r3(d["cents_f1_et440_median"], 3), t["first_partial_cents_vs_et440"]["value"])
        cmp(f"{note}.B", r3(d["B_median"], 3), t["B"]["value"])
        cmp(f"{note}.T60_single", [r3(p["T60_s"], 3) for p in d["partials"]], t["T60_per_partial"]["T60_single_s"])
        cmp(f"{note}.T60_first30", [r3(p["T60_first30_s"], 3) for p in d["partials"]], t["T60_per_partial"]["T60_first30dB_s"])
        bv = d["by_velocity"]
        cmp(f"{note}.peak_dbfs", [r3(x, 4) for x in bv["peak_dbfs"]], t["velocity"]["peak_dbfs"])
        cmp(f"{note}.centroid", [r3(x, 4) for x in bv["centroid_hz"]], t["velocity"]["centroid_0.1s_hz"])
        cmp(f"{note}.slope_all", [r3(x, 3) for x in bv["slope_all_db_oct"]], t["velocity"]["harmonic_slope_db_per_oct"])
        cmp(f"{note}.attack_rel_db", [r3(x, 3) for x in bv["attack_res_rel_db"]], t["velocity"]["attack_noise_0_20ms_rel_db"])
        cmp(f"{note}.attack_centroid", [r3(x, 4) for x in bv["attack_res_centroid_hz"]], t["velocity"]["attack_noise_centroid_hz"])
    return res


def compare_pa2(R: list[dict]) -> dict:
    """PA2 の音の代表値(v4..v16 の 13 段階)を同じ当てはめで作り直して、YAML の pa2_two_stage_beating と比べる。"""
    T = yaml.safe_load(P.TARGETS.read_text())["pa2_two_stage_beating"]["notes"]
    out = {"n_compared": 0, "n_equal": 0, "mismatch": []}
    for note in PA0_NOTES:
        rs = sorted([r for r in R if r["note"] == note and r["v"] >= 4 and "pa2_fits" in r], key=lambda r: r["v"])
        rows = F.summarize_partials([r["pa2_fits"] for r in rs], 20)
        nv = F.note_values(rows)
        for k in ("T60_early_s", "T60_late_s", "early_late_ratio", "drop_db", "beat_period_s", "beat_depth_db"):
            a = float(f"{nv[k]:.3g}") if nv[k] is not None else None
            b = T[note]["note_value"][k]
            out["n_compared"] += 1
            if a == b:
                out["n_equal"] += 1
            else:
                out["mismatch"].append({"item": f"{note}.{k}", "now": a, "pa2": b})
    return out


def layer4_vs_16(S4, R16):
    """5 音で、4 段階だけのまとめ(他の 25 音と同じ)と 16 段階のまとめ(PA0)の差。"""
    out = {}
    P.NOTES = PA0_NOTES
    S16 = P.per_note_summary(R16)
    for n in PA0_NOTES:
        a, b = S4[n], S16[n]
        out[n] = {"f1_cents_diff": cents(a["f1_hz"], b["f1_hz_median"]),
                  "B_ratio": a["B"] / b["B_median"],
                  "T60_first30_ratio": (a["T60_first30_s"] / med([p["T60_first30_s"] for p in b["partials"][:6]]))
                  if a["T60_first30_s"] else None}
    return out


# ====================================================================== 出力

def plot_B_stretch(S, ST, sfz_tune):
    f = np.array([S[n]["f1_hz"] for n in NOTES])
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    B = np.array([S[n]["B"] or np.nan for n in NOTES], float)
    Bany = np.array([S[n]["B_any"] or np.nan for n in NOTES], float)
    Bl = np.array([S[n]["B_low"] or np.nan for n in NOTES], float)
    ax[0].loglog(f[np.isnan(B)], Bany[np.isnan(B)], "x", color="gray", ms=7, label="not determined (few partials / poor fit), raw value")
    ax[0].loglog(f, B, "o-", label="B (PA0 method: partials ≤ 9 kHz, n ≤ 40; ≤ 18 kHz above F#5)")
    ax[0].loglog(f, Bl, "s--", ms=4, alpha=0.8, label="B_low (partials n = 2..12)")
    fc = np.array([S[n]["f1_hz"] for n in PA0_NOTES])
    ax[0].loglog(fc, 2.919e-4 * (fc / fc[0]) ** 1.51, "k-", lw=2, label="current synth (C4–C5 power law)")
    for n, x, y in zip(NOTES, f, B):
        ax[0].annotate(n, (x, y), fontsize=6, xytext=(2, 3), textcoords="offset points")
    ax[0].set_xlabel("first partial f1 [Hz]"); ax[0].set_ylabel("inharmonicity B")
    ax[0].set_title("B vs pitch (median of v4, v8, v12, v16)"); ax[0].grid(alpha=0.3, which="both"); ax[0].legend(fontsize=7)
    c = np.array(ST["cents_rel_A4"])
    k = np.array([note_to_midi(n) for n in NOTES], float)
    ax[1].semilogx(f, c, "o-", label="recording: f1 (cents vs ET, A4 = 0)")
    kk = np.linspace(21, 108, 200)
    ax[1].semilogx(et_freq(kk, 440.0), np.polyval(ST["poly3_rel_A4"], kk - 69), "k--", lw=1, label="cubic fit (C8 excluded)")
    a4 = S["A4"]["cents_et440"]
    tu = [(-sfz_tune.get(n, np.nan) - a4) for n in NOTES]
    ax[1].semilogx(f, tu, "*", color="gray", ms=6, label="−tune of Retuned.sfz (A4 = 0)")
    src = [S[n]["f1_source"] for n in NOTES]
    for n, x, y, s in zip(NOTES, f, c, src):
        if "series_n2_12" in s:
            ax[1].plot(x, y, "o", mfc="none", mec="C3", ms=10)
        ax[1].annotate(n, (x, y), fontsize=6, xytext=(2, 3), textcoords="offset points")
    ax[1].plot([], [], "o", mfc="none", mec="C3", ms=10, label="f1 from partials 2–12 (weak fundamental in some layers)")
    ax[1].axhline(0, color="gray", lw=0.8)
    ax[1].set_xlabel("first partial f1 [Hz]"); ax[1].set_ylabel("cents (A4 = 0)")
    ax[1].set_title("tuning stretch"); ax[1].grid(alpha=0.3, which="both"); ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "e2a_B_stretch.png", dpi=120)
    plt.close(fig)


def plot_decay_brightness(S):
    f = np.array([S[n]["f1_hz"] for n in NOTES])
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    g = lambda key: np.array([S[n].get(key) or np.nan for n in NOTES], float)  # noqa: E731
    ax[0].loglog(f, g("t30_sum_s"), "o-", label="time to −30 dB (sum of partials 1–6)")
    ax[0].loglog(f, g("T60_first30_s"), "v--", ms=4, label="T60 of first 30 dB (PA0, median of partials 1–6)")
    ax[0].loglog(f, [S[n]["pa2"]["T60_late_s"] or np.nan for n in NOTES], "^-", label="late T60 (PA2 fit, partials 1–6)")
    ax[0].loglog(f, [S[n]["pa2"]["T60_early_s"] or np.nan for n in NOTES], "x:", label="early T60 (PA2 fit)")
    for n, x, y in zip(NOTES, f, g("t30_sum_s")):
        ax[0].annotate(n, (x, y), fontsize=6, xytext=(2, 3), textcoords="offset points")
    ax[0].set_xlabel("first partial f1 [Hz]"); ax[0].set_ylabel("s"); ax[0].set_title("decay vs pitch (v8, v12, v16)")
    ax[0].grid(alpha=0.3, which="both"); ax[0].legend(fontsize=7)
    ax2 = ax[1]
    ax2.semilogx(f, [S[n]["velocity"]["centroid_ratio_v16_v4"] for n in NOTES], "o-", label="spectral centroid ratio v16 / v4")
    ax2.semilogx(f, [S[n]["velocity"]["harm_centroid_ratio_v16_v4"] for n in NOTES], "s--", ms=4,
                 label="harmonic centroid ratio v16 / v4")
    ax2.set_xlabel("first partial f1 [Hz]"); ax2.set_ylabel("ratio"); ax2.grid(alpha=0.3, which="both")
    ax3 = ax2.twinx()
    ax3.semilogx(f, [S[n]["velocity"]["peak_range_v4_v16_db"] for n in NOTES], "^:", color="C3", label="peak level v16 − v4 [dB]")
    ax3.semilogx(f, [(S[n]["slope_v16"] or np.nan) - (S[n]["slope_v4"] or np.nan) for n in NOTES], "d:", color="C2",
                 label="harmonic slope v16 − v4 [dB/oct]")
    ax3.set_ylabel("dB  /  dB per oct")
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax3.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, fontsize=7, loc="upper left")
    ax2.set_title("brightness / level change with velocity (v4 → v16)")
    fig.tight_layout()
    fig.savefig(OUT / "e2a_decay_brightness.png", dpi=120)
    plt.close(fig)


def r3(x, k=3):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return None
    return float(f"{x:.{k}g}")


def write_targets(S, ST, SM, CL):
    T = {"method": ("PA0(analysis/piano_pa0.py の analyze)と PA2(analysis/piano_decay_fit.py)と同じ測り方。全音域で破綻するところ"
                    "(高音の倍音の探索の上限、2 kHz おきの一定の線、低音の打弦の雑音の列の数、低音の弱い基本周波数)だけを、"
                    "条件が当てはまる音でだけ広げた(analysis/piano_e2a.py の冒頭)。C4〜C5 は PA0・PA2 と一致することを確かめた"),
         "script": "analysis/piano_e2a.py",
         "layers": list(LAYERS),
         "note": ("30 音 × 4 段階(v4・v8・v12・v16)。T60 は v8〜v16。C4・D#4・F#4・A4・C5 の目標は PA0(notes:)・PA2 の 16 / 13 段階の値が正で、"
                  "ここはほかの 25 音と同じ 4 段階で作り直した「音高の表のための値」"),
         "pitch_rule": ("f1 = 第 1 倍音の山(長い FFT)。山の SNR が 15 dB 未満の段階は、第 2〜12 倍音に f_n = n·f0·√(1+B n²) を当てはめて "
                        "f0·√(1+B) に延ばす(series_n2_12)。4 段階の中央値"),
         "stretch": {"cents_rel_A4": {n: r3(c, 3) for n, c in zip(NOTES, ST["cents_rel_A4"])},
                     "poly3_rel_A4_coef": [float(f"{c:.4g}") for c in ST["poly3_rel_A4"]],
                     "poly3_variable": "MIDI 番号 − 69", "excluded": ST["excluded"]},
         "outliers": {k: SM[k]["flagged"] for k in SM},
         "outlier_kinds": {k: [{"note": r["note"], "kind": r["kind"], "layers_v4_8_12_16": r["layers_v4_8_12_16"]} for r in v]
                           for k, v in CL.items()},
         "unmeasured": {k: SM[k]["unmeasured"] for k in SM},
         "validity": {"B": "倍音 4 本以上・式からのずれの RMS 3 セント未満・B > 0 の段階だけの中央値。決まらない音は null(B_raw_median は参考)",
                      "T60_late": "あとの段が録音の中で 10 dB 以上見えている音だけ(late_observed_db)。それ以外は null(T60_late_raw_s は参考)",
                      "attack_noise": "0.3 s 後の同じ測り方(方法の床)より 6 dB 以上大きい段階だけ有効。f1 < 120 Hz は 20 ms で倍音を分けられず測れない"},
         "notes": {}}
    for n in NOTES:
        d = S[n]
        pa = d["pa2"]
        T["notes"][n] = {
            "midi": note_to_midi(n), "f1_hz": r3(d["f1_hz"], 7), "f1_source": d["f1_source"],
            "f1_cents_vs_et440": r3(d["cents_et440"], 3), "f0_fit_hz": r3(d["f0_fit_hz"], 7),
            "B": r3(d["B"]), "B_determined_layers": d["B_valid_layers"], "B_raw_median": r3(d["B_any"]), "B_low_n2_12": r3(d["B_low"]), "B_fit_rms_cents": r3(d["B_fit_rms_cents"]),
            "T60_single_p1_6_s": r3(d["T60_single_s"]), "T60_first30dB_p1_6_s": r3(d["T60_first30_s"]),
            "time_to_minus30dB_s": r3(d["t30_sum_s"]),
            "T60_first30dB_per_partial_s": [r3(x) for x in d["T60_first30_per_partial_s"][:12]],
            "T60_single_per_partial_s": [r3(x) for x in d["T60_single_per_partial_s"][:12]],
            "two_stage": {k: (r3(pa[k]) if not isinstance(pa[k], list) else pa[k]) for k in
                          ("T60_early_s", "T60_late_s", "early_late_ratio", "drop_db", "beat_period_s", "beat_depth_db",
                           "two_stage_frac", "beat_frac", "three_mode_frac", "rms_db", "rms_line_db", "n_fits_p1_6",
                           "late_observed_db", "late_valid", "T60_late_raw_s")},
            "velocity": {"peak_dbfs_v4_8_12_16": d["velocity"]["peak_dbfs"],
                         "peak_range_v4_v16_db": r3(d["velocity"]["peak_range_v4_v16_db"]),
                         "centroid_hz_v4_8_12_16": d["velocity"]["centroid_hz"],
                         "centroid_ratio_v16_v4": r3(d["velocity"]["centroid_ratio_v16_v4"]),
                         "harm_centroid_ratio_v16_v4": r3(d["velocity"]["harm_centroid_ratio_v16_v4"]),
                         "slope_all_db_oct_v4_8_12_16": d["velocity"]["slope_all_db_oct"]},
            "attack_noise": {"valid_v4_8_12_16": d["velocity"]["attack_valid"], "unmeasurable_reason_v8": d["attack_unmeasurable_reason"],
                             "rel_db_v4_8_12_16": d["velocity"]["attack_res_rel_db"],
                             "centroid_hz_v4_8_12_16": d["velocity"]["attack_res_centroid_hz"],
                             "method_floor_300ms_rel_db": d["velocity"]["attack_ref300ms_rel_db"],
                             "band_limited_hz": r3(d["velocity"]["attack_band_limited_hz"], 4)},
        }
    head = (f"\n{MARK}(analysis/piano_e2a.py が書き足す。PA0・PA2 の値はそのまま。手で直さない)\n"
            "# 30 音(A0〜C8)× v4・v8・v12・v16 の音高ごとの表。C4〜C5 の目標は上の PA0・PA2 の値が正\n")
    body = yaml.safe_dump({"e2a_full_range": clean(T)}, allow_unicode=True, sort_keys=False, width=200, default_flow_style=None)
    txt = P.TARGETS.read_text()
    if MARK in txt:
        txt = txt[:txt.index(MARK)].rstrip("\n") + "\n"
    P.TARGETS.write_text(txt + head + body)


def write_pitch_map(R):
    """PA0 の 80 ファイルの行はそのまま。E2a の 100 ファイルを足す(同じ項目 + E2a の音高の決め方)。"""
    txt = P.PITCH_MAP.read_text()
    head = "".join(l + "\n" for l in txt.split("\n") if l.startswith("#") and "E2a" not in l)
    head += ("# - E2a(analysis/piano_e2a.py): 30 音 × v4・v8・v12・v16 のうち、PA0 にない 100 ファイルを足した。measured_f1_hz は、第 1 倍音の山の\n"
             "#   SNR が 15 dB 未満のとき空。そのときの音高は measured_f1_used_hz(第 2〜12 倍音からの推定、measured_f1_source)。\n")
    data = yaml.safe_load(txt)
    files = data["files"]
    sfz = P.parse_sfz(P.SFZ)
    rt = P.parse_sfz(P.SFZ_RETUNED)
    for r in sorted(R, key=lambda r: (note_to_midi(r["note"]), r["v"])):
        if r["file"] in files:
            continue
        s = sfz.get(r["file"], {})
        files[r["file"]] = {
            "file_note": r["note"], "midi": note_to_midi(r["note"]), "velocity_layer": r["v"],
            "nominal_hz_A440": round(r["nominal_hz"], 3),
            "sfz_lovel": int(s["lovel"]) if "lovel" in s else None, "sfz_hivel": int(s.get("hivel", 127)),
            "sfz_lokey": int(s["lokey"]), "sfz_hikey": int(s["hikey"]), "sfz_pitch_keycenter": int(s.get("pitch_keycenter", 60)),
            "sfz_amp_veltrack": int(s["group_amp_veltrack"]) if "group_amp_veltrack" in s else None,
            "retuned_tune_cents": float(re.sub(r"[^0-9.\-]", "", str(rt.get(r["file"], {}).get("tune", 0.0))) or 0.0),
            "measured_f0_fit_hz": round(r["f0_fit"], 3),
            "measured_f1_hz": round(r["f1_fft"], 3) if r["f1_snr_db"] >= F1_SNR_DB else None,
            "measured_f1_used_hz": round(r["f1_hz"], 3), "measured_f1_source": r["f1_source"],
            "measured_cents_f1": round(r["cents_f1_used_et440"], 2)}
    files = dict(sorted(files.items(), key=lambda kv: (kv[1]["midi"], kv[1]["velocity_layer"])))
    P.PITCH_MAP.write_text(head + yaml.safe_dump(clean({"files": files}), allow_unicode=True, sort_keys=False, width=200))


def sfz_tunes():
    rt = P.parse_sfz(P.SFZ_RETUNED)
    out = {}
    for n in NOTES:
        t = rt.get(f"{n}v8.wav", {}).get("tune")
        if t is None:     # 「tune-27」のように = の抜けた行が Retuned.sfz にある(F#7)。parse_sfz は拾わないので読み直す
            line = next((l for l in P.SFZ_RETUNED.read_text(encoding="latin-1").split("\n") if f"\\{n}v8.wav" in l), "")
            m = re.search(r"tune=?(-?\d+)", line)
            t = m.group(1) if m else None
        out[n] = float(t) if t is not None else float("nan")
    return out


def write_summary(S, ST, SM, C0, C2_, L4, sfzt, missing, elapsed, CL):
    L = []
    w = L.append
    w("E2a: ピアノの全音域の解析(Salamander、30 音 × v4・v8・v12・v16)")
    w(f"解析したファイル: {sum(len(S[n]['layers']) for n in NOTES)}(欠け: {missing or 'なし'})  時間 {elapsed:.0f} s")
    w("")
    w("== 30 音の目標値(4 段階の中央値。T60 は v8〜v16)")
    w(f"{'note':4s} {'f1[Hz]':>9s} {'src':>6s} {'cent':>6s} {'relA4':>6s} {'B':>8s} {'B_low':>8s} {'rmsc':>5s} {'t30':>6s} {'T60f30':>6s} "
      f"{'early':>6s} {'late':>6s} {'drop':>5s} {'beat':>6s} {'2stg':>4s} {'dB16-4':>6s} {'cen×':>5s} {'att8':>6s}")
    for n, rel in zip(NOTES, ST["cents_rel_A4"]):
        d = S[n]
        pa = d["pa2"]
        src = "peak" if d["f1_source"] == ["f1_peak"] else ("mix" if len(d["f1_source"]) > 1 else "ser")
        f = lambda x, fmt: (fmt % x) if x is not None and np.isfinite(x) else "-"  # noqa: E731
        w(f"{n:4s} {d['f1_hz']:9.3f} {src:>6s} {d['cents_et440']:+6.1f} {rel:+6.1f} {f(d['B'], '%8.2e'):>8s} {f(d['B_low'], '%8.2e'):>8s} "
          f"{d['B_fit_rms_cents']:5.2f} {f(d['t30_sum_s'], '%6.2f'):>6s} {f(d['T60_first30_s'], '%6.2f'):>6s} "
          f"{f(pa['T60_early_s'], '%6.2f'):>6s} {f(pa['T60_late_s'], '%6.1f'):>6s} {f(pa['drop_db'], '%5.1f'):>5s} "
          f"{f(pa['beat_period_s'], '%6.2f'):>6s} {f(pa['two_stage_frac'], '%4.2f'):>4s} "
          f"{d['velocity']['peak_range_v4_v16_db']:6.1f} {d['velocity']['centroid_ratio_v16_v4']:5.2f} {f(d['attack_rel_db_v8'], '%+6.1f'):>6s}")
    w("  src: peak = 第 1 倍音の山(4 段階とも SNR ≥ 15 dB)、ser = 第 2〜12 倍音からの推定、mix = 段階で混在")
    w("  cent = 平均律 A=440 から、relA4 = A4 を 0 にしたもの。rmsc = B の式からのずれの RMS(セント)。t30 = 第 1〜6 倍音の和が 30 dB 下がる時間")
    w("  T60f30 = はじめの 30 dB の傾きの T60(PA0、倍音 1〜6 の中央値)。early/late/drop/beat = PA2 の当てはめ(倍音 1〜6 の中央値)")
    w("  2stg = 2 段と判定された割合。dB16-4 = ピークの v16 − v4。cen× = 重心の比 v16/v4。att8 = v8 の打弦直後 20 ms の倍音以外 / 全体 [dB]")
    w("")
    w("== 低音の音高の決め方")
    w("  第 1 倍音の山の SNR(4 段階): " + ", ".join(f"{n} {S[n]['f1_snr_db']}" for n in NOTES[:9]))
    for n in NOTES[:9]:
        d = S[n]
        if d["f1_peak_hz"] and d["f1_series_hz"]:
            w(f"  {n}: 山 {d['f1_peak_hz']:.3f} Hz、第 2〜12 倍音からの推定 {d['f1_series_hz']:.3f} Hz、差 {cents(d['f1_peak_hz'], d['f1_series_hz']):+.1f} セント")
    w("")
    w("== ストレッチ(A4 = 0)")
    w("  " + ", ".join(f"{n} {c:+.1f}" for n, c in zip(NOTES, ST["cents_rel_A4"])))
    w(f"  Retuned.sfz の −tune(A4 = 0): " + ", ".join(f"{n} {-sfzt[n] - S['A4']['cents_et440']:+.0f}" for n in NOTES))
    w("")
    w("== 検収 2: C4〜C5 が PA0・PA2 と一致するか")
    w(f"  PA0: {C0['n_equal']}/{C0['n_compared']} 項目が一致。不一致: {C0['mismatch'] or 'なし'}")
    w(f"  PA2: {C2_['n_equal']}/{C2_['n_compared']} 項目が一致。不一致: {C2_['mismatch'] or 'なし'}")
    w("  4 段階だけのまとめ(他の 25 音と同じ)と 16 段階(PA0)の差: " +
      "; ".join(f"{n} f1 {v['f1_cents_diff']:+.2f} c, B ×{v['B_ratio']:.3f}, T60f30 ×{(v['T60_first30_ratio'] or float('nan')):.2f}"
                for n, v in L4.items()))
    w("")
    w("== 検収 3: 音高に対する飛び(両隣の log の平均からのずれ、log2)")
    for k, v in SM.items():
        w(f"  {k}(しきい値 {v['threshold_log2']}): 外れ {v['flagged'] or 'なし'}")
        w("    " + ", ".join(f"{r['note']} {r['dev_log2']:+.2f}" if r['dev_log2'] is not None else f"{r['note']} -" for r in v["rows"]))
    w("")
    w("== 外れた音の分類(4 段階の値と、その比。基準: 比 ≤ 2 か、強さで単調 = 録音の性質、それ以外 = 測り方)")
    for k, rows in CL.items():
        for r in rows:
            w(f"  {k:14s} {r['note']:4s} ずれ {r['dev_log2']:+.2f}  段階 {r['layers_v4_8_12_16']}  比 "
              f"{(r['max_over_min'] or float('nan')):.2f}  → {r['kind']}")
    (OUT / "summary.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


# ====================================================================== main

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-json", action="store_true")
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    items, missing = [], []
    for n in NOTES:
        vs = range(1, 17) if n in PA0_NOTES else LAYERS
        for v in vs:
            p = P.REF_DIR / f"{n}v{v}.wav"
            if not p.exists():
                missing.append(p.name)
                continue
            # PA2 の当てはめ: 25 音は 4 段階、5 音は検収 2 のため v4〜v16 すべて
            items.append((str(p), n, v, v in LAYERS or (n in PA0_NOTES and v >= 4)))
    if a.from_json:
        R = json.load(open(RES_JSON))["recordings"]
    else:
        R = []
        with Pool(a.procs) as pool:
            for r in pool.imap_unordered(analyze_file, items, chunksize=1):
                R.append(r)
                print(f"  {r['file']:10s} f1 {r['f1_hz']:9.3f} ({r['f1_source']}) B {r['B']:.2e} "
                      f"[{len(R)}/{len(items)}  {time.perf_counter() - t0:.0f} s]", flush=True)
        json.dump(clean({"recordings": R}), open(RES_JSON, "w"), default=lambda o: None)
    S = {n: note_summary([r for r in R if r["note"] == n and r["v"] in LAYERS]) for n in NOTES}
    ST = stretch_fit(S)
    SM = smoothness(S)
    R16 = sorted([r for r in R if r["note"] in PA0_NOTES], key=lambda r: (PA0_NOTES.index(r["note"]), r["v"]))
    C0 = compare_pa0([dict(r) for r in R16])
    C2_ = compare_pa2(R16)
    L4 = layer4_vs_16(S, [dict(r) for r in R16])
    sfzt = sfz_tunes()
    plot_B_stretch(S, ST, sfzt)
    plot_decay_brightness(S)
    write_targets(S, ST, SM, classify(SM, R))
    write_pitch_map(R)
    CL = classify(SM, R)
    write_summary(S, ST, SM, C0, C2_, L4, sfzt, missing, time.perf_counter() - t0, CL)
    json.dump(clean({"recordings": R, "summary": S, "stretch": ST, "smoothness": SM, "check_pa0": C0, "check_pa2": C2_,
                     "layer4_vs_16": L4, "missing": missing, "outlier_kinds": CL}), open(RES_JSON, "w"), default=lambda o: None)


if __name__ == "__main__":
    main(sys.argv[1:])
