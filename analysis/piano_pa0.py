"""PA0: ピアノの参照音(Salamander Grand Piano V3)の解析と、今の音(演奏の既定)との比較。測定専用(録音を再生に使わない)。

実行:  .venv/bin/python analysis/piano_pa0.py [--no-synth]
出力:  analysis/output/piano/            グラフ・CSV・results.json(コミットしない)
       analysis/output/piano/synth/      今の音のオフライン合成(測定用の WAV。コミットしない)
       analysis/targets/piano_targets.yaml   目標値の要約(コミットする)
       reference/piano/pitch_map.yaml        ファイル名 → 音名・強さの段階・.sfz の強さの範囲・測った基本周波数

方針:
- 解析はモノラル (L+R)/2(ハプシコードの A0 と同じ。「足した 1 つ」を 2 で割ったもの。差だけを比べるので 6 dB の違いは効かない)。
  倍音の大きさ(倍音の傾き・倍音の重心)は、左右のマイクの打ち消し(くし形)を避けるため L と R のパワー平均でも求める。
- 減衰は dB の直線あてはめ(T60 = −60 / 傾き)と、折れ線(2 段の減衰)のあてはめの両方。録音は部屋・響板を含む
  →「録音された音の目標」として扱う。
- 比べる合成の音は、物理(PianoKeyboard、ヘッドレス)で押す力ごとに押して得たイベントを、演奏の既定の音(src/audio/piano_preset.py の
  load_with_preset = piano_human_v1。src/audio/piano_unison.py の render_offline)にそのまま渡して作る。合成・物理のコードと仕様は
  変えない。鍵は押したまま(録音と同じく、離さずに減衰させる)。
  C2: PA0 を実行したときは P7 の仮の音(src/audio/piano_temp.py)で比べていた。仮の音を消したので今の音にした。もう一度実行すると、
  piano_targets.yaml の velocity_to_force_proposal(押す力 ↔ 録音の段階の案)は今の音の値で書き直される(録音の目標は変わらない)。
- ハプシコードの A0(analysis/harpsichord_a0.py)の基本の関数は import で流用する。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))          # analysis/(harpsichord_a0 を import するため)
from harpsichord_a0 import (HOP_S, band_amp, beating, cents, clean, db, detect_note_end, detect_onset,  # noqa: E402
                            et_freq, fit_B, fit_decay, load, note_to_midi, parabolic_peak,
                            partial_tracks)
import matplotlib.pyplot as plt  # noqa: E402  (harpsichord_a0 の import で Agg に設定済み)

ROOT = Path(__file__).resolve().parents[1]
REF_DIR = ROOT / "reference" / "piano" / "salamander"
SFZ = REF_DIR / "SalamanderGrandPianoV3.sfz"
SFZ_RETUNED = REF_DIR / "SalamanderGrandPianoV3Retuned.sfz"
PITCH_MAP = ROOT / "reference" / "piano" / "pitch_map.yaml"
OUT_DIR = ROOT / "analysis" / "output" / "piano"
SYN_DIR = OUT_DIR / "synth"
TARGETS = ROOT / "analysis" / "targets" / "piano_targets.yaml"

NOTES = ("C4", "D#4", "F#4", "A4", "C5")
N_VEL = 16
FORCES_GF = (60, 80, 120, 200, 400, 1000)
SYN_KEY = {"C4": 0, "D#4": 3, "F#4": 6, "A4": 9, "C5": 12}   # 13 鍵(C4〜C5)の鍵の番号
SYN_DUR_S = 12.0          # 今の音の合成の長さ(録音は 13〜16 s)
F_MAX_PARTIAL = 9000.0    # 減衰・倍音の傾きを測る倍音の上限 [Hz]
N_PARTIALS_MAX = 30
T_SPEC = 0.10             # 「打弦の 0.1 秒後」
NOISE_WIN_S = 0.020       # 打弦の直後の雑音を見る長さ
B_MAX = 5e-3              # 倍音の探索の途中で B が暴れないための上限(ハプシコードの 1e-3 ではピアノの高音で足りない)
F0_TOL_CENTS = 50.0       # ファイル名の音からのずれの許容(これを超えたら報告)
SHOW_V = (1, 4, 8, 12, 16)   # 報告の表に出す段階


# ====================================================================== .sfz とファイルの一覧

def parse_sfz(path: Path) -> dict:
    """<group> の値を引き継いだ <region> ごとの値。キーはサンプルのファイル名(例 'C4v1.wav')。"""
    txt = path.read_text(encoding="latin-1").replace("\r", "")
    group: dict = {}
    out = {}
    for line in txt.split("\n"):
        s = line.split("//")[0].strip()
        if not s:
            continue
        ops = dict(re.findall(r"(\w+)=(\S+)", s))
        if "<group>" in s:
            group = ops
        elif "<region>" in s and "sample" in ops:
            name = ops["sample"].replace("\\", "/").split("/")[-1]
            d = {**{f"group_{k}": v for k, v in group.items()}, **ops}
            out.setdefault(name, d)   # 同じサンプルが 2 回出たら最初の(音の)region を使う
    return out


def file_list() -> list[dict]:
    out = []
    for note in NOTES:
        for v in range(1, N_VEL + 1):
            p = REF_DIR / f"{note}v{v}.wav"
            out.append({"note": note, "v": v, "path": p, "label": f"{note}v{v}"})
    return out


def sfz_compare() -> dict:
    """2 つの .sfz の違い。違う値の種類と、5 音の tune(セント)。"""
    a, b = parse_sfz(SFZ), parse_sfz(SFZ_RETUNED)
    diff_keys: dict[str, int] = {}
    for name in a:
        for k in set(a[name]) | set(b.get(name, {})):
            if a[name].get(k) != b.get(name, {}).get(k):
                diff_keys[k] = diff_keys.get(k, 0) + 1
    tune = {n: float(b.get(f"{n}v1.wav", {}).get("tune", 0.0)) for n in NOTES}
    tune_all = {}
    for name, d in b.items():
        m = re.fullmatch(r"([A-G]#?\d)v\d+\.wav", name)
        if m and "tune" in d:
            tune_all[m.group(1)] = float(d["tune"])
    return {"differing_opcodes": diff_keys, "n_regions": len(a), "tune_cents_5notes": tune,
            "tune_cents_all_notes": tune_all,
            "only_in_original": sorted(set(a) - set(b)), "only_in_retuned": sorted(set(b) - set(a))}


# ====================================================================== 基本周波数(pyin)

def f0_pyin_fine(m, sr, onset_s, nominal):
    """A0 の f0_pyin と同じ区間(0.1〜1.5 s)・同じ探索範囲。違いは周波数の刻み: librosa の既定(0.1 半音 = 10 セント)では
    ±2 セントの比較に粗いので 0.01 半音(1 セント)にする。"""
    import librosa
    seg = m[int((onset_s + 0.10) * sr): int((onset_s + 1.5) * sr)]
    f0, vflag, _ = librosa.pyin(seg, fmin=nominal * 0.85, fmax=nominal * 1.12, sr=sr, frame_length=4096,
                                hop_length=256, resolution=0.01)
    good = vflag & np.isfinite(f0)
    return float(np.median(f0[good])) if good.any() else float("nan")


# ====================================================================== 倍音の探索(A0 の partial_peaks のピアノ版)

def partial_peaks(m, sr, onset_s, f0_guess, t0=0.05, t1=3.0, nmax=40):
    """長い窓の FFT で倍音の山を探す。B を少しずつ更新しながら次の倍音の位置を予測する(A0 と同じ考え方)。
    違い: B の途中の上限を 5e-3 に(ピアノは B が大きい)、探す上限を F_MAX_PARTIAL に。"""
    seg = m[int((onset_s + t0) * sr): int((onset_s + t1) * sr)]
    n_fft = 1 << int(np.ceil(np.log2(len(seg) * 8)))
    X = np.fft.rfft(seg * np.hanning(len(seg)), n=n_fft)
    mag = db(X)
    freqs = np.fft.rfftfreq(n_fft, 1 / sr)
    df = freqs[1]
    B, f0 = 0.0, f0_guess
    rows = []
    for n in range(1, nmax + 1):
        f_pred = n * f0 * np.sqrt(1 + B * n * n)
        if f_pred > F_MAX_PARTIAL + 0.5 * f0:
            break
        lo, hi = f_pred - 0.25 * f0, f_pred + 0.25 * f0
        k_lo, k_hi = int(lo / df), int(hi / df)
        k = k_lo + int(np.argmax(mag[k_lo:k_hi]))
        kp, h = parabolic_peak(mag, k)
        around = np.concatenate([mag[int((f_pred - 0.5 * f0) / df): k_lo], mag[k_hi: int((f_pred + 0.5 * f0) / df)]])
        floor = float(np.median(around)) if len(around) else -200
        ok = h - floor > 15
        rows.append({"n": n, "f": kp * df, "level_db": h, "snr_db": h - floor, "ok": bool(ok)})
        good = [r for r in rows if r["ok"]]
        if len(good) >= 4:
            f0, B, _ = fit_B(good)
            B = min(max(B, 0.0), B_MAX)
    return rows


# ====================================================================== 2 段の減衰

def two_stage(t, L, floor_db, note_end):
    """dB の折れ線(連続、折れ点 1 つ)のあてはめ。範囲は fit_decay と同じ(ピーク〜床 +10 dB または音の終わり)。
    はじめの傾き s1 とあとの傾き s2、折れ点の時刻と大きさ、直線 1 本に比べた残差の減り方を返す。"""
    sm = np.convolve(L, np.ones(9) / 9, mode="same")
    i_pk = int(np.argmax(sm[t < 0.5]))
    below = np.where(sm[i_pk:] < floor_db + 10)[0]
    i_end = i_pk + (below[0] if len(below) else len(sm) - i_pk) - 1
    if note_end is not None:
        i_end = min(i_end, int(np.searchsorted(t, note_end)) - 1)
    tt, LL = t[i_pk:i_end + 1], L[i_pk:i_end + 1]
    if len(tt) < 50 or tt[-1] - tt[0] < 1.5:
        return None
    p1 = np.polyfit(tt, LL, 1)
    rms1 = float(np.sqrt(np.mean((LL - np.polyval(p1, tt)) ** 2)))
    best = None
    for tb in np.arange(tt[0] + 0.15, tt[-1] - 0.5, 0.05):
        A = np.vstack([np.ones_like(tt), tt - tt[0], np.maximum(tt - tb, 0.0)]).T
        c, *_ = np.linalg.lstsq(A, LL, rcond=None)
        r = float(np.sqrt(np.mean((LL - A @ c) ** 2)))
        if best is None or r < best[0]:
            best = (r, tb, c, A)
    if best is None:
        return None
    r, tb, c, A = best
    s1, s2 = float(c[1]), float(c[1] + c[2])
    res = LL - A @ c
    out = {"t_break_s": float(tb), "slope1_db_s": s1, "slope2_db_s": s2,
           "T60_1_s": float(-60 / s1) if s1 < 0 else float("inf"),
           "T60_2_s": float(-60 / s2) if s2 < 0 else float("inf"),
           "drop_at_break_db": float(-(c[1] * (tb - tt[0]))),
           "rms_two_db": r, "rms_one_db": rms1, "improve_ratio": rms1 / max(r, 1e-9),
           "range_s": float(tt[-1] - tt[0])}
    # 「2 段」とみなす条件(仮置き): はじめの方が 1.5 倍以上速く、折れ線で残差が 1.3 倍以上減る
    out["is_two_stage"] = bool(s1 < 0 and s1 < 1.5 * min(s2, -1e-6) and out["improve_ratio"] > 1.3)
    out["beat"] = beating(tt, res)
    return out


# ====================================================================== 打弦の直後の雑音

def attack_residual(m, sr, onset_s, f0, B, t0=0.0, win=NOISE_WIN_S, f_top=10000.0, keep_resid=False):
    """[t0, t0+win] の区間で、倍音の周波数(B の式)の正弦波(大きさが時間で直線的に変わってよい)を最小二乗で引き、
    残り(倍音以外)の大きさとスペクトルを出す。20 ms の窓では FFT で倍音の間を分けられない(主ローブ ±100 Hz)ので、
    周波数を決めたあてはめで分ける。倍音の周波数のわずかな揺れ(打弦直後の音高の変化)も残りに入る(過大評価の側)。"""
    i0 = int((onset_s + t0) * sr)
    s = m[i0:i0 + int(win * sr)]
    tt = np.arange(len(s)) / sr
    cols = []
    n = 1
    while True:
        fn = n * f0 * math.sqrt(1 + B * n * n)
        if fn > f_top:
            break
        w = 2 * np.pi * fn * tt
        cols += [np.cos(w), np.sin(w), tt * np.cos(w), tt * np.sin(w)]
        n += 1
    A = np.vstack(cols).T
    c, *_ = np.linalg.lstsq(A, s, rcond=None)
    r = s - A @ c
    e_tot, e_res = float((s ** 2).sum()), float((r ** 2).sum())
    out = {"res_frac": e_res / max(e_tot, 1e-30), "res_rel_db": float(10 * np.log10(max(e_res, 1e-30) / max(e_tot, 1e-30))),
           "res_rms_dbfs": float(db(np.sqrt(e_res / len(s)))), "n_partials": n - 1}
    # 残りのスペクトル(オクターブ帯ごと、dBFS)と重心
    n_fft = 8192
    R = np.abs(np.fft.rfft(r * np.hanning(len(r)), n=n_fft)) ** 2
    fr = np.fft.rfftfreq(n_fft, 1 / sr)
    bands = {}
    for fc in (125, 250, 500, 1000, 2000, 4000, 8000, 16000):
        sel = (fr >= fc / np.sqrt(2)) & (fr < fc * np.sqrt(2))
        bands[str(fc)] = float(10 * np.log10(R[sel].sum() + 1e-30))
    out["res_band_db"] = bands
    out["res_centroid_hz"] = float((R * fr).sum() / (R.sum() + 1e-30))
    if keep_resid:       # PA4: グラフ用に、残りの波形と区間全体のエネルギーも返す
        out["_resid"], out["_e_tot"] = r, e_tot
    return out


def attack_multi(x, sr, onset_s, f0, B, t0):
    if x.shape[1] == 1:
        return attack_residual(x[:, 0], sr, onset_s, f0, B, t0=t0)
    parts = []
    for ch in range(x.shape[1]):
        o, _ = detect_onset(x[:, ch], sr)
        o = o if abs(o - onset_s) < 0.01 else onset_s
        parts.append(attack_residual(x[:, ch], sr, o, f0, B, t0=t0))
    e_res = sum(10 ** (q["res_rms_dbfs"] / 10) for q in parts) / len(parts)
    frac = float(np.mean([q["res_frac"] for q in parts]))
    out = {"res_frac": frac, "res_rel_db": float(10 * np.log10(frac)), "res_rms_dbfs": float(10 * np.log10(e_res)),
           "n_partials": parts[0]["n_partials"],
           "res_band_db": {k: float(10 * np.log10(np.mean([10 ** (q["res_band_db"][k] / 10) for q in parts])))
                           for k in parts[0]["res_band_db"]},
           "res_centroid_hz": float(np.mean([q["res_centroid_hz"] for q in parts])),
           "per_channel_rel_db": [q["res_rel_db"] for q in parts]}
    return out


# ====================================================================== 1 つの録音(または合成)の解析

def spectrum_at(xc, sr, onset_s):
    c = int(onset_s * sr) + int(T_SPEC * sr)
    seg = xc[c - 2048:c + 2048]
    return np.abs(np.fft.rfft(seg * np.hanning(len(seg)))), np.fft.rfftfreq(len(seg), 1 / sr)


def centroid_powavg(x, sr, onset_s):
    """左右のスペクトルのパワー平均の重心(モノラルの和は、左右の時間差による打ち消しで倍音の大きさが変わるため)。"""
    P = np.mean([spectrum_at(x[:, ch], sr, onset_s)[0] ** 2 for ch in range(x.shape[1])], axis=0)
    fr = spectrum_at(x[:, 0], sr, onset_s)[1]
    S = np.sqrt(P)
    return float((S * fr).sum() / (S.sum() + 1e-30))


def channel_features(xc, sr, onset_s, f0, B, f_list):
    """強さによる変化を見る量(1 チャンネル分)。"""
    i0 = int(onset_s * sr)
    peak = float(db(np.abs(xc[i0:]).max()))
    rms01 = float(db(np.sqrt(np.mean(xc[i0:i0 + int(0.1 * sr)] ** 2))))
    # スペクトル重心: 0.1 s 後を中心とする 4096 点(85 ms)の Hann 窓。振幅で重みづけ(A0 と同じ)
    c = i0 + int(T_SPEC * sr)
    seg = xc[c - 2048:c + 2048]
    S = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
    fr = np.fft.rfftfreq(len(seg), 1 / sr)
    cen = float((S * fr).sum() / (S.sum() + 1e-30))
    return {"peak_dbfs": peak, "rms01_dbfs": rms01, "centroid_hz": cen}


def harmonic_levels(x, sr, onset_s, f_list, f0):
    """各倍音の 0.1 s 後の大きさ(dB)。複数チャンネルならパワー平均。倍音の間の帯域の大きさ(床)も返す。"""
    Ls, Ins = [], []
    t = None
    for ch in range(x.shape[1]):
        t, Lc, Lin, _ = partial_tracks(x[:, ch], sr, onset_s, f_list, f0)
        k = int(np.argmin(np.abs(t - T_SPEC)))
        Ls.append(Lc[:, k])
        Ins.append(Lin[:, k])
    P = 10 * np.log10(np.mean([10 ** (a / 10) for a in Ls], axis=0))
    Pin = 10 * np.log10(np.mean([10 ** (a / 10) for a in Ins], axis=0))
    return P, Pin, Ls


def harmonic_slope(levels, floor, n):
    """倍音の大きさ L_n を a + s·log2(n) で当てはめた傾き s [dB/オクターブ]。床から 6 dB 以上の倍音だけ。"""
    use = levels - floor > 6
    out = {"n_used": int(use.sum())}
    for name, sel in (("all", use), ("low_n1_8", use & (n <= 8)), ("high_n8_up", use & (n >= 8))):
        if sel.sum() >= 3:
            p = np.polyfit(np.log2(n[sel]), levels[sel], 1)
            r = levels[sel] - np.polyval(p, np.log2(n[sel]))
            out[f"slope_{name}_db_oct"] = float(p[0])
            out[f"slope_{name}_res_db"] = float(r.std())
        else:
            out[f"slope_{name}_db_oct"] = None
    # 倍音の重心(倍音の振幅で重みづけした周波数。雑音の床に引っ張られない明るさの目安)
    a = 10 ** (levels[use] / 20)
    return out, a


def analyze(path: Path, note: str, keep_tracks: bool = False) -> dict:
    x, sr, info = load(path)
    m = x.mean(axis=1)
    nominal = et_freq(note_to_midi(note), 440.0)   # 探索範囲を決めるためだけに使う(目標にしない)
    onset_s, oinfo = detect_onset(m, sr)
    info.update(oinfo)
    r = {"file": path.name, "note": note, "sr": sr, "info": info, "onset_s": onset_s}

    # ---- 録音の性質: はじめの無音の長さと背景の雑音
    pre = m[: max(int(onset_s * sr) - int(0.005 * sr), 0)]
    r["pre_onset_s"] = onset_s
    # 発音の前は 10 ms 前後しかない(録音が切り詰められている)ので、2 ms 以上あれば測る(短いので目安)
    r["pre_noise_dbfs"] = float(db(np.sqrt(np.mean(pre ** 2)))) if len(pre) >= int(0.002 * sr) else None
    r["tail_last0.5s_dbfs"] = float(db(np.sqrt(np.mean(m[-int(0.5 * sr):] ** 2))))
    # 背景の雑音の上限の目安: 終わりのフェードの前(ファイルの終わりから 2.5〜1.0 s)の 12 kHz 以上の帯域の大きさ。
    # ピアノの倍音はこの帯域でほぼ消えているが、残っていればその分大きく出る(→ 上限)。全帯域の値は音が残るので使えない
    from scipy.signal import butter, sosfiltfilt
    seg = m[-int(2.5 * sr):-int(1.0 * sr)]
    hf = sosfiltfilt(butter(6, 12000, btype="high", fs=sr, output="sos"), seg)
    r["noise_hf12k_dbfs"] = float(db(np.sqrt(np.mean(hf ** 2))))
    r["level_before_fade_dbfs"] = float(db(np.sqrt(np.mean(seg ** 2))))
    # ファイルの始めと終わりのフェード(最初・最後の 1 ms の大きさ)
    h = int(0.001 * sr)
    r["first_1ms_dbfs"] = float(db(np.sqrt(np.mean(m[:h] ** 2))))
    r["last_1ms_dbfs"] = float(db(np.sqrt(np.mean(m[-h:] ** 2))))
    r["duration_s"] = len(m) / sr

    # ---- 基本周波数と非調和性
    f_py = f0_pyin_fine(m, sr, onset_s, nominal)
    f_py_early = None
    rows = partial_peaks(m, sr, onset_s, f_py if np.isfinite(f_py) else nominal)
    good = [q for q in rows if q["ok"]]
    f0, B, B_se = fit_B(good)
    # 式から 5 セント以上外れた山は、別の成分(隣の弦の山・雑音)を拾ったものとして除いてもう一度当てはめる
    for _ in range(2):
        dev_c = [1200 * np.log2(q["f"] / (q["n"] * f0 * np.sqrt(1 + B * q["n"] ** 2))) for q in good]
        keep = [q for q, d in zip(good, dev_c) if abs(d) < 5.0]
        if len(keep) == len(good) or len(keep) < 4:
            break
        for q, d in zip(good, dev_c):
            if abs(d) >= 5.0:
                q["ok"] = False      # 減衰を測るときは、この倍音は式の周波数を使う
        good = keep
        f0, B, B_se = fit_B(good)
    r.update({"f0_pyin": f_py, "f0_pyin_early": f_py_early, "f0_fit": f0, "B": B, "B_se": B_se,
              "n_partials_found": len(good),
              "f1_fft": rows[0]["f"] if rows[0]["snr_db"] > 15 else float("nan"),   # 式からの外れで除いたかどうかによらない
              "cents_pyin_et440": cents(f_py, nominal), "cents_fit_et440": cents(f0, nominal),
              "cents_f1_et440": cents(rows[0]["f"], nominal)})
    # 当てはめの誤差: 各倍音の、式からのずれ(セント)の RMS
    nn = np.array([q["n"] for q in good], float)
    ff = np.array([q["f"] for q in good], float)
    dev = 1200 * np.log2(ff / (nn * f0 * np.sqrt(1 + B * nn ** 2)))
    r["B_fit_rms_cents"] = float(np.sqrt(np.mean(dev ** 2)))
    r["B_fit_max_n"] = int(nn.max())

    # ---- 倍音ごとの減衰
    n_max = int(min(N_PARTIALS_MAX, F_MAX_PARTIAL // f0))
    n_list = np.arange(1, n_max + 1)
    f_list = []
    for n in n_list:
        q = rows[n - 1] if n <= len(rows) else None
        f_list.append(q["f"] if (q and q["ok"]) else n * f0 * np.sqrt(1 + B * n * n))
    f_list = np.array(f_list)
    t, Lm, Lin, n_win = partial_tracks(m, sr, onset_s, f_list, f0)
    Lsum = 10 * np.log10((10 ** (Lm / 10)).sum(axis=0) + 1e-24)
    note_end, _ = detect_note_end(t, Lsum)
    r["note_end_s"] = note_end
    parts = []
    for i, n in enumerate(n_list):
        floor = float(np.percentile(Lm[i], 5))
        fit = fit_decay(t, Lm[i], floor, note_end)
        ts = two_stage(t, Lm[i], floor, note_end)
        row = {"n": int(n), "f_hz": float(f_list[i]), "found": bool(rows[n - 1]["ok"]) if n <= len(rows) else False,
               "floor_db": floor}
        if fit:
            row.update({k: v for k, v in fit.items() if not k.startswith("_") and k != "beat"})
        if ts:
            row.update({f"ts_{k}": v for k, v in ts.items() if k != "beat"})
            row.update({"beat_period_s": ts["beat"]["period_s"], "beat_depth_db": ts["beat"]["depth_db"],
                        "beat_frac_var": ts["beat"]["frac_var"]})
        parts.append(row)
    r["partials"] = parts
    r["sigma_fit"] = sigma_fit([(p["f_hz"], p.get("T60_s"), p.get("r2", 0)) for p in parts])
    r["sigma_fit_early"] = sigma_fit([(p["f_hz"], p.get("ts_T60_1_s"), p.get("r2", 0)) for p in parts
                                      if p.get("ts_is_two_stage")])
    r["sigma_fit_late"] = sigma_fit([(p["f_hz"], p.get("ts_T60_2_s"), p.get("r2", 0)) for p in parts
                                     if p.get("ts_is_two_stage")])

    # ---- 強さによる変化を見る量(モノラル)と左右別
    r.update(channel_features(m, sr, onset_s, f0, B, f_list))
    r["centroid_mono_hz"] = r["centroid_hz"]
    r["centroid_hz"] = centroid_powavg(x, sr, onset_s)    # 明るさの主な値は左右のパワー平均
    if x.shape[1] == 2:
        for ch in range(2):
            for k, v in channel_features(x[:, ch], sr, onset_s, f0, B, f_list).items():
                r[f"ch{ch}_{k}"] = v
    lev, lev_floor, lev_ch = harmonic_levels(x, sr, onset_s, f_list, f0)
    hs, _ = harmonic_slope(lev, lev_floor, n_list.astype(float))
    r.update(hs)
    use = lev - lev_floor > 6
    a = 10 ** (lev[use] / 20)
    r["harm_centroid_hz"] = float((a * f_list[use]).sum() / a.sum())
    r["harm_levels_db"] = lev.tolist()
    if x.shape[1] == 2:
        for ch in range(2):
            hc, _ = harmonic_slope(lev_ch[ch], lev_floor, n_list.astype(float))
            r[f"ch{ch}_slope_all_db_oct"] = hc["slope_all_db_oct"]
        r["lr_partial_diff_db"] = (lev_ch[0] - lev_ch[1]).tolist()

    # ---- 打弦の直後の雑音(はじめの 20 ms と、比べるための 0.3 s 後の 20 ms)
    # 左右で音の届く時刻が 1〜数 ms ずれるので、モノラルの和では 20 ms の中に段ができる → チャンネルごとに
    # そのチャンネルの発音の時刻から測り、エネルギーを足し合わせる
    r["attack"] = attack_multi(x, sr, onset_s, f0, B, 0.0)
    r["attack_ref300ms"] = attack_multi(x, sr, onset_s, f0, B, 0.3)
    r["attack_mono"] = attack_residual(m, sr, onset_s, f0, B)
    if keep_tracks:
        r["_tracks"] = (t, Lm, f_list)
    return r


def sigma_fit(items):
    """減衰率 σ = ln(1000)/T60 を σ(f) = b1 + b3·f² で当てはめる(A0 と同じ形。Chaigne & Askenfelt の損失の形)と、
    べき乗 T60 = T60_1k·(f/1 kHz)^(−exp)(導波管の損失の式の形)。r² > 0.5 の倍音だけ。"""
    ok = [(f, T) for f, T, r2 in items if T and np.isfinite(T) and T > 0 and r2 > 0.5]
    if len(ok) < 4:
        return None
    ff, TT = np.array(ok).T
    ss = 6.9078 / TT
    A = np.vstack([np.ones_like(ff), ff ** 2]).T
    c, *_ = np.linalg.lstsq(A, ss, rcond=None)
    pred = A @ c
    p = np.polyfit(np.log(ff / 1000), np.log(TT), 1)
    predT = np.exp(np.polyval(p, np.log(ff / 1000)))
    return {"b1_per_s": float(c[0]), "b3_s": float(c[1]),
            "rms_rel_err": float(np.sqrt(np.mean(((ss - pred) / ss) ** 2))),
            "T60_1k_s": float(np.exp(p[1])), "exponent": float(-p[0]),
            "pow_rms_rel_err": float(np.sqrt(np.mean(((TT - predT) / TT) ** 2))), "n_used": len(ok)}


# ====================================================================== 今の音を押す力ごとに合成

def synth_all() -> tuple[list[dict], dict]:
    """5 音 × 6 段階の押す力で、物理(ヘッドレス)→ イベント → 今の音(オフライン)。WAV を SYN_DIR に書き、解析する。"""
    sys.path.insert(0, str(ROOT))
    from src.audio.piano_preset import load_with_preset
    from src.audio.piano_unison import render_offline
    from src.events.types import Event, EventKind as K
    from src.physics.piano.keyboard import PianoKeyboard
    from src.physics.piano.rack import ramp

    SYN_DIR.mkdir(parents=True, exist_ok=True)
    pt = load_with_preset(None)
    kb = PianoKeyboard(share_pose=False)
    dt = kb.dt
    fs = 48000.0
    info = {"strike_velocity_m_s": {}, "fs": fs, "duration_s": SYN_DUR_S,
            "B_design": pt.wg.B_ref, "T60_1k_design_s": pt.wg.T60_1k, "T60_exp_design": pt.wg.T60_exp}
    out = []

    def run(sec, k=None, gf=0.0):
        n = int(round(sec / dt))
        for i in range(n):
            if k is not None:
                kb.set_force(k, ramp(gf, (i + 1) * dt))
            kb.step()

    run(0.3)
    for note in NOTES:
        k = SYN_KEY[note]
        for gf in FORCES_GF:
            n0 = len(kb.ev.events)
            run(0.8, k, gf)                       # 押したまま 0.8 s(この間のイベントだけを使う = 鍵を離さない)
            evs = [e for e in kb.ev.events[n0:] if e.key_id == k]
            kb.set_force(k, 0.0)
            run(1.0)                              # 離して休止に戻す(このイベントは使わない)
            strikes = [e for e in evs if e.kind == K.HAMMER_STRIKE]
            v = float(strikes[0].data["velocity"]) if strikes else float("nan")
            info["strike_velocity_m_s"][f"{note}_{gf}gf"] = v
            t0 = min(e.t_sim for e in evs)
            evs = [Event(e.kind, e.t_sim - t0 + 0.05, e.t_wall, e.key_id, e.string_id, e.data) for e in evs]
            y = render_offline(evs, fs, SYN_DUR_S, pt)
            p = SYN_DIR / f"{note}_{gf}gf.wav"
            sf.write(p, y.astype(np.float32), int(fs), subtype="FLOAT")
            print(f"  synth {note} {gf:5d} gf  strike {v:.3f} m/s  events {[e.kind.value for e in evs]}")
            r = analyze(p, note)
            r.update({"gf": gf, "strike_m_s": v, "n_strikes": len(strikes)})
            out.append(r)
    kb.close()
    return out, info


# ====================================================================== まとめ

def med(vals):
    v = [x for x in vals if x is not None and np.isfinite(x)]
    return float(np.median(v)) if v else None


def per_note_summary(R: list[dict]) -> dict:
    """録音の 1 音(16 段階)ごとのまとめ。"""
    out = {}
    for note in NOTES:
        rs = sorted([r for r in R if r["note"] == note], key=lambda r: r["v"])
        vv = np.array([r["v"] for r in rs], float)
        f0 = np.array([r["f0_fit"] for r in rs])
        B = np.array([r["B"] for r in rs])
        d = {"files": [r["file"] for r in rs]}
        d["f0_fit_hz_median"] = float(np.median(f0))
        d["f0_fit_hz_std"] = float(np.std(f0))
        f1 = np.array([r["f1_fft"] for r in rs])
        d["f1_hz_median"] = float(np.nanmedian(f1))
        d["f1_hz_std"] = float(np.nanstd(f1))
        d["cents_fit_et440_median"] = float(np.median([r["cents_fit_et440"] for r in rs]))
        d["cents_f1_et440_median"] = float(np.median([r["cents_f1_et440"] for r in rs]))
        d["cents_pyin_et440_median"] = float(np.median([r["cents_pyin_et440"] for r in rs]))
        d["cents_fit_vs_v_slope_per_step"] = float(np.polyfit(vv, [r["cents_fit_et440"] for r in rs], 1)[0])
        d["B_median"] = float(np.median(B))
        d["B_iqr"] = [float(np.percentile(B, 25)), float(np.percentile(B, 75))]
        d["B_se_median"] = float(np.median([r["B_se"] for r in rs]))
        d["B_vs_v_corr"] = float(np.corrcoef(vv, B)[0, 1])
        d["B_fit_rms_cents_median"] = float(np.median([r["B_fit_rms_cents"] for r in rs]))
        # 倍音ごとの T60(段階の中央値)。v1〜v4 は高い倍音の SNR が低いので v5〜v16 を使う
        nmax = max(len(r["partials"]) for r in rs)
        tab = []
        for i in range(nmax):
            ps = [r["partials"][i] for r in rs if r["v"] >= 5 and i < len(r["partials"])]
            ok = [p for p in ps if p.get("r2", 0) > 0.5 and p.get("T60_s") and np.isfinite(p["T60_s"])]
            two = [p for p in ps if p.get("ts_is_two_stage")]
            row = {"n": i + 1, "f_hz": med([p["f_hz"] for p in ps]), "T60_s": med([p["T60_s"] for p in ok]),
                   "T60_first30_s": med([p.get("T60_first30_s") for p in ok]), "n_fits": len(ok),
                   "two_stage_frac": len(two) / max(len(ps), 1),
                   "T60_1_s": med([p["ts_T60_1_s"] for p in two]), "T60_2_s": med([p["ts_T60_2_s"] for p in two]),
                   "t_break_s": med([p["ts_t_break_s"] for p in two]),
                   "drop_at_break_db": med([p["ts_drop_at_break_db"] for p in two])}
            bt = [p for p in ps if p.get("beat_depth_db") and p["beat_depth_db"] > 1.0 and p.get("beat_frac_var", 0) > 0.3]
            row["beat_frac"] = len(bt) / max(len(ps), 1)
            row["beat_period_s"] = med([p["beat_period_s"] for p in bt])
            row["beat_depth_db"] = med([p["beat_depth_db"] for p in bt])
            tab.append(row)
        d["partials"] = tab
        d["sigma_fit"] = sigma_fit([(p["f_hz"], p["T60_s"], 1.0) for p in tab if p["n_fits"] >= 3])
        d["sigma_fit_early"] = sigma_fit([(p["f_hz"], p["T60_1_s"], 1.0) for p in tab if p["two_stage_frac"] >= 0.5])
        d["sigma_fit_late"] = sigma_fit([(p["f_hz"], p["T60_2_s"], 1.0) for p in tab if p["two_stage_frac"] >= 0.5])
        # 強さによる T60 の変化: 第 1〜3 倍音の T60 と段階の相関
        d["T60_vs_v"] = {}
        for n in (1, 2, 3):
            T = [(r["v"], r["partials"][n - 1].get("T60_s")) for r in rs
                 if r["partials"][n - 1].get("r2", 0) > 0.5 and np.isfinite(r["partials"][n - 1].get("T60_s") or np.nan)]
            if len(T) >= 5:
                a, b = np.array(T).T
                d["T60_vs_v"][f"p{n}"] = {"corr": float(np.corrcoef(a, b)[0, 1]), "min_s": float(b.min()),
                                          "max_s": float(b.max()), "median_s": float(np.median(b))}
        # 強さ(段階)による大きさ・明るさ・倍音の傾き
        keys = ("peak_dbfs", "rms01_dbfs", "centroid_hz", "harm_centroid_hz", "slope_all_db_oct",
                "slope_low_n1_8_db_oct", "slope_high_n8_up_db_oct")
        d["by_velocity"] = {k: [r.get(k) for r in rs] for k in keys}
        d["by_velocity"]["attack_res_rel_db"] = [r["attack"]["res_rel_db"] for r in rs]
        d["by_velocity"]["attack_res_rms_dbfs"] = [r["attack"]["res_rms_dbfs"] for r in rs]
        d["by_velocity"]["attack_res_centroid_hz"] = [r["attack"]["res_centroid_hz"] for r in rs]
        d["by_velocity"]["ref300ms_res_rel_db"] = [r["attack_ref300ms"]["res_rel_db"] for r in rs]
        pk = np.array(d["by_velocity"]["peak_dbfs"])
        rm = np.array(d["by_velocity"]["rms01_dbfs"])
        d["monotonic"] = {"peak_inversions": int((np.diff(pk) < 0).sum()), "rms01_inversions": int((np.diff(rm) < 0).sum()),
                          "peak_range_db": float(pk.max() - pk.min()), "rms01_range_db": float(rm.max() - rm.min()),
                          "peak_steps_db": np.diff(pk).round(2).tolist()}
        d["lr"] = {"peak_diff_db_max": float(max(abs(r["ch0_peak_dbfs"] - r["ch1_peak_dbfs"]) for r in rs)),
                   "centroid_ratio_max": float(max(max(r["ch0_centroid_hz"], r["ch1_centroid_hz"]) /
                                                   min(r["ch0_centroid_hz"], r["ch1_centroid_hz"]) for r in rs)),
                   "slope_diff_db_oct_max": float(max(abs(r["ch0_slope_all_db_oct"] - r["ch1_slope_all_db_oct"]) for r in rs)),
                   "partial_diff_db_abs_median": float(np.median(np.abs(np.concatenate([r["lr_partial_diff_db"] for r in rs])))),
                   "lr_corr_median": float(np.median([r["info"]["lr_corr"] for r in rs])),
                   "attack_rel_db_LR_diff_max": float(max(abs(r["attack"]["per_channel_rel_db"][0] - r["attack"]["per_channel_rel_db"][1]) for r in rs)),
                   "centroid_mono_over_powavg_median": float(np.median([r["centroid_mono_hz"] / r["centroid_hz"] for r in rs]))}
        d["recording"] = {"pre_onset_s": [round(r["pre_onset_s"], 4) for r in rs],
                          "pre_noise_dbfs_median": med([r["pre_noise_dbfs"] for r in rs]),
                          "tail_dbfs_median": med([r["tail_last0.5s_dbfs"] for r in rs]),
                          "noise_hf12k_dbfs_median": med([r["noise_hf12k_dbfs"] for r in rs]),
                          "level_before_fade_dbfs_median": med([r["level_before_fade_dbfs"] for r in rs]),
                          "first_1ms_dbfs_median": med([r["first_1ms_dbfs"] for r in rs]),
                          "last_1ms_dbfs_median": med([r["last_1ms_dbfs"] for r in rs]),
                          "clip_samples_max": int(max(max(r["info"]["clip_samples"]) for r in rs)),
                          "peak_max_abs": float(max(max(r["info"]["peak"]) for r in rs)),
                          "note_end_found": sum(1 for r in rs if r["note_end_s"] is not None),
                          "duration_s": [round(r["duration_s"], 2) for r in rs]}
        out[note] = d
    return out


def global_trends(S: dict) -> dict:
    """5 音での傾向(断定しない): B の音高への依存(log B = a + e·log2 f0)、基本周波数のずれの音高への依存。"""
    f = np.array([S[n]["f0_fit_hz_median"] for n in NOTES])
    B = np.array([S[n]["B_median"] for n in NOTES])
    c = np.array([S[n]["cents_fit_et440_median"] for n in NOTES])
    p = np.polyfit(np.log2(f), np.log2(B), 1)
    pc = np.polyfit(np.log2(f / f[0]), c, 1)
    return {"B_doubling_exponent_per_octave": float(p[0]),
            "B_fit_rms_log2": float(np.std(np.log2(B) - np.polyval(p, np.log2(f)))),
            "cents_slope_per_octave": float(pc[0]), "cents_offset_at_C4": float(pc[1]),
            "C5_over_C4_octave_cents": float(cents(f[-1], 2 * f[0])),
            "note": "5 音・1 オクターブだけの当てはめ。ストレッチ・B の傾きは傾向の参考で、断定しない"}


def synth_summary(Rs: list[dict]) -> dict:
    out = {}
    for note in NOTES:
        rs = sorted([r for r in Rs if r["note"] == note], key=lambda r: r["gf"])
        d = {"gf": [r["gf"] for r in rs], "strike_m_s": [r["strike_m_s"] for r in rs],
             "f0_fit_hz": [r["f0_fit"] for r in rs], "B": [r["B"] for r in rs],
             "cents_f1_et440": [r["cents_f1_et440"] for r in rs]}
        for k in ("peak_dbfs", "rms01_dbfs", "centroid_hz", "harm_centroid_hz", "slope_all_db_oct",
                  "slope_low_n1_8_db_oct", "slope_high_n8_up_db_oct"):
            d[k] = [r.get(k) for r in rs]
        d["attack_res_rel_db"] = [r["attack"]["res_rel_db"] for r in rs]
        r200 = next(r for r in rs if r["gf"] == 200)
        d["partials_200gf"] = [{"n": p["n"], "f_hz": p["f_hz"], "T60_s": p.get("T60_s"), "r2": p.get("r2")}
                               for p in r200["partials"]]
        d["sigma_fit_200gf"] = r200["sigma_fit"]
        out[note] = d
    return out


def mapping(S: dict, SS: dict) -> dict:
    """録音の段階 ↔ 押す力の対応の案。絶対的な大きさは録音の条件で決まるので、最も強いところ(v16 ↔ 1000 gf)を合わせ、
    そこからの差が同じになる段階を(段階の間を直線で補間して)探す。大きさ(ピーク dB、0.1 s の RMS)と明るさ(log2 重心)。"""
    out = {}
    for note in NOTES:
        bv, sv = S[note]["by_velocity"], SS[note]
        d = {}
        for key, kind in (("peak_dbfs", "db"), ("rms01_dbfs", "db"), ("centroid_hz", "log"), ("harm_centroid_hz", "log")):
            rec = np.array(bv[key], float)
            syn = np.array(sv[key], float)
            if kind == "log":
                rec, syn = 1200 * np.log2(rec), 1200 * np.log2(syn)   # セント(比の差)
            rec_rel, syn_rel = rec - rec[-1], syn - syn[-1]
            vs = []
            for y in syn_rel:
                # rec_rel は段階とともにほぼ増える。単調でないところは、累積の最大で単調にしてから補間する
                mono = np.maximum.accumulate(rec_rel)
                if y < mono[0]:
                    vs.append(f"<v1 ({y - mono[0]:+.1f})")
                else:
                    vs.append(round(float(np.interp(y, mono + np.arange(N_VEL) * 1e-6, np.arange(1, N_VEL + 1))), 1))
            d[key] = {"syn_rel_to_1000gf": syn_rel.round(2).tolist(), "rec_rel_to_v16": rec_rel.round(2).tolist(),
                      "equivalent_v": vs}
        out[note] = d
    return out


# ====================================================================== 出力(CSV・グラフ・目標・pitch_map)

def write_csvs(R, Rs):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cols = ["file", "note", "v", "gf", "strike_m_s", "onset_s", "pre_noise_dbfs", "noise_hf12k_dbfs", "first_1ms_dbfs", "last_1ms_dbfs", "centroid_mono_hz", "f0_pyin", "f0_fit", "f1_fft",
            "cents_fit_et440", "cents_f1_et440", "B", "B_se", "B_fit_rms_cents", "n_partials_found",
            "peak_dbfs", "rms01_dbfs", "centroid_hz", "harm_centroid_hz", "slope_all_db_oct", "slope_low_n1_8_db_oct",
            "slope_high_n8_up_db_oct", "ch0_peak_dbfs", "ch1_peak_dbfs", "ch0_centroid_hz", "ch1_centroid_hz",
            "ch0_slope_all_db_oct", "ch1_slope_all_db_oct", "note_end_s"]
    for name, rows in (("recordings_summary.csv", R), ("synth_summary.csv", Rs)):
        if not rows:
            continue
        with open(OUT_DIR / name, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(cols + ["attack_res_rel_db", "attack_res_rms_dbfs", "attack_res_centroid_hz", "ref300_res_rel_db"])
            for r in rows:
                w.writerow([r.get(c) for c in cols] + [r["attack"]["res_rel_db"], r["attack"]["res_rms_dbfs"],
                                                       r["attack"]["res_centroid_hz"], r["attack_ref300ms"]["res_rel_db"]])
    pc = ["n", "f_hz", "found", "T60_s", "r2", "T60_first30_s", "T60_early_s", "T60_late_s", "ts_T60_1_s", "ts_T60_2_s",
          "ts_t_break_s", "ts_drop_at_break_db", "ts_improve_ratio", "ts_is_two_stage", "beat_period_s", "beat_depth_db",
          "beat_frac_var"]
    for name, rows in (("recordings_partials.csv", R), ("synth_partials.csv", Rs)):
        if not rows:
            continue
        with open(OUT_DIR / name, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["file"] + pc)
            for r in rows:
                for p in r["partials"]:
                    w.writerow([r["file"]] + [p.get(c) for c in pc])


def plot_velocity(S, SS):
    fig, axes = plt.subplots(3, len(NOTES), figsize=(4 * len(NOTES), 10), squeeze=False)
    items = (("peak_dbfs", "peak [dBFS] (rel. to strongest)", "db"),
             ("centroid_hz", "spectral centroid @0.1 s [Hz]", "abs"),
             ("slope_all_db_oct", "harmonic slope @0.1 s [dB/oct]", "abs"))
    vv = np.arange(1, N_VEL + 1)
    for j, note in enumerate(NOTES):
        for i, (k, lab, kind) in enumerate(items):
            ax = axes[i, j]
            rec = np.array(S[note]["by_velocity"][k], float)
            yr = rec - rec[-1] if kind == "db" else rec
            ax.plot(vv, yr, "o-", color="C0", label="Salamander v1–v16 (bottom axis)")
            if k == "peak_dbfs":
                rm = np.array(S[note]["by_velocity"]["rms01_dbfs"], float)
                ax.plot(vv, rm - rm[-1], "s--", color="C0", alpha=0.5, ms=3, label="rec RMS 0–0.1 s")
            ax.set_xlabel("velocity layer v")
            if j == 0:
                ax.set_ylabel(lab)
            if SS:
                ax2 = ax.twiny()
                syn = np.array(SS[note][k], float)
                ys = syn - syn[-1] if kind == "db" else syn
                ax2.semilogx(SS[note]["gf"], ys, "^-", color="C3", label="synth (top axis, gf)")
                if k == "peak_dbfs":
                    rm = np.array(SS[note]["rms01_dbfs"], float)
                    ax2.semilogx(SS[note]["gf"], rm - rm[-1], "v--", color="C3", alpha=0.5, ms=3, label="syn RMS 0–0.1 s")
                ax2.set_xlim(50, 1200)
                ax2.set_xlabel("press force [gf]", color="C3")
                if i == 0 and j == 0:
                    h1, l1 = ax.get_legend_handles_labels()
                    h2, l2 = ax2.get_legend_handles_labels()
                    ax.legend(h1 + h2, l1 + l2, fontsize=7, loc="lower right")
            ax.grid(alpha=0.3)
            if i == 0:
                ax.set_title(note, pad=28)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "velocity_vs_level_brightness_slope.png", dpi=110)
    plt.close(fig)


def plot_t60(S, SS):
    fig, axes = plt.subplots(1, len(NOTES), figsize=(4 * len(NOTES), 4.5), squeeze=False)
    for j, note in enumerate(NOTES):
        ax = axes[0, j]
        tab = S[note]["partials"]
        f = [p["f_hz"] for p in tab]
        ax.semilogy(f, [p["T60_s"] or np.nan for p in tab], "o-", label="rec: single fit (median v5–v16)")
        ax.semilogy(f, [p["T60_1_s"] or np.nan for p in tab], "v", alpha=0.7, label="rec: 2-stage early")
        ax.semilogy(f, [p["T60_2_s"] or np.nan for p in tab], "^", alpha=0.7, label="rec: 2-stage late")
        if SS:
            sp = SS[note]["partials_200gf"]
            ax.semilogy([p["f_hz"] for p in sp], [p["T60_s"] or np.nan for p in sp], "s-", color="C3",
                        label="synth 200 gf")
        ax.set_xlabel("partial frequency [Hz]")
        ax.set_title(note)
        ax.grid(alpha=0.3, which="both")
        if j == 0:
            ax.set_ylabel("T60 [s]")
            ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "t60_per_partial.png", dpi=110)
    plt.close(fig)


def plot_B_f0(R, S, SS, sfzc):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for k, note in enumerate(NOTES):
        rs = sorted([r for r in R if r["note"] == note], key=lambda r: r["v"])
        f0 = S[note]["f0_fit_hz_median"]
        ax[0].scatter([f0] * len(rs), [r["B"] for r in rs], s=10, alpha=0.5, color=f"C{k}")
        ax[0].plot(f0, S[note]["B_median"], "o", color=f"C{k}", ms=8, label=note)
        ax[1].plot([r["v"] for r in rs], [r["B"] for r in rs], "o-", ms=3, color=f"C{k}", label=note)
        ax[2].scatter([f0] * len(rs), [r["cents_fit_et440"] for r in rs], s=10, alpha=0.4, color=f"C{k}")
        ax[2].plot(f0, S[note]["cents_fit_et440_median"], "o", color=f"C{k}", ms=8)
        ax[2].plot(f0, S[note]["cents_f1_et440_median"], "x", color=f"C{k}", ms=8)
        ax[2].plot(f0, -sfzc["tune_cents_5notes"][note], "*", color="k", ms=9)
    if SS:
        ax[0].axhline(SS["C4"]["B"][3], color="C3", ls="--", label="synth (measured, 200 gf)")
    ax[0].set_xscale("log"); ax[0].set_yscale("log")
    ax[0].set_xlabel("f0 [Hz]"); ax[0].set_ylabel("B"); ax[0].set_title("inharmonicity B (dots: v1–v16)")
    ax[0].legend(fontsize=7); ax[0].grid(alpha=0.3, which="both")
    ax[1].set_xlabel("velocity layer v"); ax[1].set_ylabel("B"); ax[1].set_title("B vs velocity"); ax[1].legend(fontsize=7)
    ax[1].grid(alpha=0.3)
    ax[2].set_xscale("log"); ax[2].axhline(0, color="gray", lw=0.8)
    ax[2].set_xlabel("f0 [Hz]"); ax[2].set_ylabel("cents vs ET A=440")
    ax[2].set_title("pitch deviation (o: f0 of B-fit, x: 1st partial, *: −tune of Retuned.sfz)")
    ax[2].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "B_and_f0_deviation.png", dpi=110)
    plt.close(fig)


def plot_c4_tracks(tracks):
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharey=True)
    for ax, (v, (t, Lm, f_list)) in zip(axes.ravel(), sorted(tracks.items())):
        for i in range(min(10, len(f_list))):
            ax.plot(t, Lm[i], lw=0.8, label=f"n={i + 1}")
        ax.set_title(f"C4 v{v}: partial levels (mono)")
        ax.set_xlabel("time from onset [s]"); ax.set_ylabel("dB")
        ax.set_ylim(-130, -10)
        ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "C4_partials_time_v4_v8_v12_v16.png", dpi=110)
    plt.close(fig)


def plot_attack(S, SS):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for k, note in enumerate(NOTES):
        ax[0].plot(range(1, N_VEL + 1), S[note]["by_velocity"]["attack_res_rms_dbfs"], "o-", ms=3, color=f"C{k}", label=note)
        ax[1].plot(range(1, N_VEL + 1), S[note]["by_velocity"]["attack_res_rel_db"], "o-", ms=3, color=f"C{k}", label=note)
        ax[1].plot(range(1, N_VEL + 1), S[note]["by_velocity"]["ref300ms_res_rel_db"], ":", color=f"C{k}")
    ax[0].set_title("attack (0–20 ms) non-harmonic residual RMS [dBFS]")
    ax[1].set_title("residual / total in 0–20 ms [dB] (dotted: same at 300 ms)")
    for a in ax:
        a.set_xlabel("velocity layer v"); a.grid(alpha=0.3); a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "attack_noise_vs_velocity.png", dpi=110)
    plt.close(fig)


def r3(x, k=4):
    if x is None:
        return None
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return float(f"{x:.{k}g}")


def write_targets(S, G, sfzc, MP, SS):
    T = {"source": {"recording": "Salamander Grand Piano V3 (Alexander Holm), Yamaha C5, AKG C414 ×2 AB、弦の約 12 cm 上",
                    "archive": "SalamanderGrandPianoV3_48khz24bit.tar.bz2", "license": "CC BY 3.0",
                    "files": "reference/piano/salamander/<note>v<1..16>.wav(reference/piano/pitch_map.yaml)",
                    "script": "analysis/piano_pa0.py",
                    "method": "モノラル (L+R)/2。倍音の大きさは L/R のパワー平均。減衰は dB の直線と折れ線の当てはめ。"
                              "値は「録音された音の目標」(部屋・響板・マイクを含む)"},
         "notes": {}, "trends_5notes": {k: (r3(v) if isinstance(v, float) else v) for k, v in G.items()},
         "retuned_sfz": {"differing_opcodes": sfzc["differing_opcodes"], "tune_cents": sfzc["tune_cents_5notes"],
                         "note": "Retuned 版は tune(セント)だけが違う。録音の補正には使わない"}}
    for note in NOTES:
        d = S[note]
        bv = d["by_velocity"]
        pt = d["partials"]
        nd = {
            "f0_hz": {"value": r3(d["f0_fit_hz_median"], 7), "std_over_v_hz": r3(d["f0_fit_hz_std"], 2),
                      "from": f"{note}v1..v16 の倍音の当てはめ f0(B の式の f0)の中央値"},
            "first_partial_hz": {"value": r3(d["f1_hz_median"], 7), "std_over_v_hz": r3(d["f1_hz_std"], 2),
                                 "from": f"{note}v1..v16 の第 1 倍音の山(0.05〜3 s の長い FFT)の中央値。耳で聞く音高に近い値として主な目標にする"},
            "first_partial_cents_vs_et440": {"value": r3(d["cents_f1_et440_median"], 3),
                                             "from": "第 1 倍音の山(長い FFT)の中央値"},
            "f0_cents_vs_et440": {"value": r3(d["cents_fit_et440_median"], 3), "pyin": r3(d["cents_pyin_et440_median"], 3)},
            "B": {"value": r3(d["B_median"], 3), "iqr": [r3(x, 3) for x in d["B_iqr"]],
                  "se_median": r3(d["B_se_median"], 2), "fit_rms_cents": r3(d["B_fit_rms_cents_median"], 3),
                  "corr_with_velocity": r3(d["B_vs_v_corr"], 2), "from": "v1..v16 の中央値。f_n = n·f0·√(1+B n²)"},
            "T60_per_partial": {
                "from": "v5..v16 の中央値(v1..v4 は高い倍音の SNR が低い)。r² > 0.5 の当てはめだけ",
                "n": [p["n"] for p in pt], "f_hz": [r3(p["f_hz"], 5) for p in pt],
                "T60_single_s": [r3(p["T60_s"], 3) for p in pt],
                "T60_first30dB_s": [r3(p["T60_first30_s"], 3) for p in pt],
                "two_stage_fraction": [round(p["two_stage_frac"], 2) for p in pt],
                "T60_early_s": [r3(p["T60_1_s"], 3) for p in pt], "T60_late_s": [r3(p["T60_2_s"], 3) for p in pt],
                "t_break_s": [r3(p["t_break_s"], 3) for p in pt], "drop_at_break_db": [r3(p["drop_at_break_db"], 3) for p in pt]},
            "T60_fit": {k: ({kk: r3(vv) for kk, vv in d[k].items()} if d[k] else None)
                        for k in ("sigma_fit", "sigma_fit_early", "sigma_fit_late")},
            "beating": {"from": "折れ線からの残差の周期的な揺れ(深さ > 1 dB、分散の 30 % 以上)。複数の弦によるもの、とは断定しない",
                        "fraction_of_layers": [round(p["beat_frac"], 2) for p in pt],
                        "period_s": [r3(p["beat_period_s"], 3) for p in pt],
                        "depth_db": [r3(p["beat_depth_db"], 3) for p in pt]},
            "velocity": {"from": "v1..v16(並びは v1 から)。大きさは録音の条件で決まるので、段階どうしの差を目標にする",
                         "peak_dbfs": [r3(x, 4) for x in bv["peak_dbfs"]],
                         "rms_0_100ms_dbfs": [r3(x, 4) for x in bv["rms01_dbfs"]],
                         "centroid_0.1s_hz": [r3(x, 4) for x in bv["centroid_hz"]],
                         "harmonic_centroid_0.1s_hz": [r3(x, 4) for x in bv["harm_centroid_hz"]],
                         "harmonic_slope_db_per_oct": [r3(x, 3) for x in bv["slope_all_db_oct"]],
                         "harmonic_slope_n1_8_db_per_oct": [r3(x, 3) for x in bv["slope_low_n1_8_db_oct"]],
                         "harmonic_slope_n8_up_db_per_oct": [r3(x, 3) for x in bv["slope_high_n8_up_db_oct"]],
                         "attack_noise_0_20ms_rel_db": [r3(x, 3) for x in bv["attack_res_rel_db"]],
                         "attack_noise_0_20ms_dbfs": [r3(x, 3) for x in bv["attack_res_rms_dbfs"]],
                         "attack_noise_centroid_hz": [r3(x, 4) for x in bv["attack_res_centroid_hz"]],
                         "method_floor_at_300ms_rel_db": [r3(x, 3) for x in bv["ref300ms_res_rel_db"]],
                         "monotonic": d["monotonic"]},
            "T60_vs_velocity": d["T60_vs_v"],
            "recording": {k: (r3(v, 3) if isinstance(v, float) else v) for k, v in d["recording"].items()},
        }
        T["notes"][note] = nd
    if MP:
        T["velocity_to_force_proposal"] = {
            "method": "v16 ↔ 1000 gf を合わせ、そこからの差が同じになる段階(段階の間は直線で補間)。'<v1' は録音の最も弱い段階より弱い",
            "forces_gf": list(FORCES_GF),
            "by_note": {n: {k: MP[n][k]["equivalent_v"] for k in ("peak_dbfs", "rms01_dbfs", "centroid_hz")} for n in NOTES}}
    TARGETS.parent.mkdir(parents=True, exist_ok=True)
    head = ("# PA0: ピアノの参照音(Salamander Grand Piano V3)から測った目標値。analysis/piano_pa0.py が書き出す(手で直さない)。\n"
            "# 値は「録音された音の目標」(部屋・響板・マイクを含む)。絶対的な音量は録音の条件で決まる → 段階どうしの差を目標にする。\n"
            "# 5 音(C4・D#4・F#4・A4・C5)だけの測定。音高による傾向(trends_5notes)は参考で、断定しない。\n")
    # PA2 が最後に書き足した項目(analysis/piano_pa2_targets.py の MARK から後ろ)は残す
    mark = "# ---- PA2:"
    old = TARGETS.read_text() if TARGETS.exists() else ""
    tail = ("\n" + old[old.index(mark):]) if mark in old else ""
    TARGETS.write_text(head + yaml.safe_dump(clean(T), allow_unicode=True, sort_keys=False, width=200) + tail)


def write_pitch_map(R, sfz):
    head = ("# Salamander Grand Piano V3 のファイル名 → 音名・強さの段階の対応表(PA0)。analysis/piano_pa0.py が書き出す。\n"
            "# - file_note: ファイル名の音名(シャープは #)。velocity_layer: ファイル名の v1〜v16。\n"
            "# - sfz_*: SalamanderGrandPianoV3.sfz の値(lovel/hivel = その段階が受け持つ MIDI の強さの範囲、lokey/hikey = 受け持つ鍵)。\n"
            "#   pitch_keycenter が無い region は sfz の既定値 60(C4 の region だけ)。\n"
            "# - retuned_tune_cents: SalamanderGrandPianoV3Retuned.sfz の tune(録音の補正には使わない)。\n"
            "# - nominal_hz_A440: 平均律 A=440(解析では f0 の探索範囲を決めるためだけに使う。目標にはしない)。\n"
            "# - measured_*: PA0 の解析で測った値(f0_fit = 倍音の当てはめの f0、f1 = 第 1 倍音の山、セントは平均律 A=440 から)。\n")
    rt = parse_sfz(SFZ_RETUNED)
    # E2a(analysis/piano_e2a.py)が足したファイルの行と、その説明の行は残す
    old = yaml.safe_load(PITCH_MAP.read_text()).get("files", {}) if PITCH_MAP.exists() else {}
    if PITCH_MAP.exists():
        head += "".join(l + "\n" for l in PITCH_MAP.read_text().split("\n") if l.startswith("# - E2a") or l.startswith("#   SNR"))
    files = {}
    for r in sorted(R, key=lambda r: (note_to_midi(r["note"]), r["v"])):
        s = sfz.get(r["file"], {})
        files[r["file"]] = {
            "file_note": r["note"], "midi": note_to_midi(r["note"]), "velocity_layer": r["v"],
            "nominal_hz_A440": round(et_freq(note_to_midi(r["note"]), 440.0), 3),
            "sfz_lovel": int(s["lovel"]) if "lovel" in s else None, "sfz_hivel": int(s.get("hivel", 127)),
            "sfz_lokey": int(s["lokey"]), "sfz_hikey": int(s["hikey"]), "sfz_pitch_keycenter": int(s.get("pitch_keycenter", 60)),
            "sfz_amp_veltrack": int(s["group_amp_veltrack"]) if "group_amp_veltrack" in s else None,
            "retuned_tune_cents": float(rt.get(r["file"], {}).get("tune", 0.0)),
            "measured_f0_fit_hz": round(r["f0_fit"], 3), "measured_f1_hz": round(r["f1_fft"], 3),
            "measured_f0_pyin_hz": round(r["f0_pyin"], 3),
            "measured_cents_f0_fit": round(r["cents_fit_et440"], 2), "measured_cents_f1": round(r["cents_f1_et440"], 2)}
    for k, v in old.items():
        files.setdefault(k, v)
    files = dict(sorted(files.items(), key=lambda kv: (kv[1]["midi"], kv[1]["velocity_layer"])))
    PITCH_MAP.write_text(head + yaml.safe_dump(clean({"files": files}), allow_unicode=True, sort_keys=False, width=200))


# ====================================================================== main

def check(R) -> list[str]:
    """自動判定の中身(tests/test_piano_pa0.py〔C1 で削除。Git の履歴に残る〕 と同じ条件)。問題の一覧を返す。"""
    bad = []
    for r in R:
        for k in ("cents_pyin_et440", "cents_fit_et440"):
            if not abs(r[k]) <= F0_TOL_CENTS:
                bad.append(f"{r['file']}: {k} = {r[k]:.1f}")
        if not r["B"] > 0:
            bad.append(f"{r['file']}: B = {r['B']}")
    return bad


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-synth", action="store_true", help="今の音の合成と比較をしない")
    a = ap.parse_args(argv)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sfz = parse_sfz(SFZ)
    sfzc = sfz_compare()
    files = file_list()
    missing = [f["path"].name for f in files if not f["path"].exists()]
    if missing:
        raise SystemExit(f"見つからないファイル: {missing}")
    R, tracks = [], {}
    for f in files:
        keep = f["note"] == "C4" and f["v"] in (4, 8, 12, 16)
        r = analyze(f["path"], f["note"], keep_tracks=keep)
        r["v"] = f["v"]
        if keep:
            tracks[f["v"]] = r.pop("_tracks")
        print(f"{f['label']:7s} f0 {r['f0_fit']:8.3f} ({r['cents_fit_et440']:+6.1f} c)  B {r['B']:.2e}  "
              f"peak {r['peak_dbfs']:6.1f}  cen {r['centroid_hz']:6.0f}  slope {r['slope_all_db_oct']:+5.1f}")
        R.append(r)
    S = per_note_summary(R)
    G = global_trends(S)
    Rs, sinfo, SS, MP = [], {}, {}, {}
    if not a.no_synth:
        print("synth (default piano sound) ...")
        Rs, sinfo = synth_all()
        SS = synth_summary(Rs)
        MP = mapping(S, SS)
    write_csvs(R, Rs)
    plot_velocity(S, SS)
    plot_t60(S, SS)
    plot_B_f0(R, S, SS, sfzc)
    plot_c4_tracks(tracks)
    plot_attack(S, SS)
    write_targets(S, G, sfzc, MP, SS)
    write_pitch_map(R, sfz)
    bad = check(R)
    res = {"per_note": S, "trends": G, "sfz": sfzc, "synth_info": sinfo, "synth": SS, "mapping": MP,
           "checks": {"n_files": len(R), "problems": bad},
           "recordings": [{k: v for k, v in r.items() if k != "partials"} for r in R]}
    (OUT_DIR / "results.json").write_text(json.dumps(clean(res), indent=1, ensure_ascii=False))
    print(f"\n{len(R)} files analyzed. problems: {bad if bad else 'none'}")
    return res


if __name__ == "__main__":
    main()
