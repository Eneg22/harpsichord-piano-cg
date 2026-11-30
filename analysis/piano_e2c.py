"""E2c: 88 鍵の低音(A0・C2)の診断と、高音の打弦の雑音の大きさの聞き比べ。合わせ込みはしない(値は変えない)。
確かめるための一時的な変更(部品を外す・雑音を下げる)は、このスクリプトの中で値を差し替えるだけ。

実行: .venv/bin/python analysis/piano_e2c.py      (約 2〜3 分)
出力: tests/output/e2c/
  e2c_spectrogram.png      A0・C2 のスペクトログラム(録音 v8 と合成 v8)
  e2c_partials.png         A0・C2・C4 の倍音ごとの大きさ(0.05〜0.3 s)・T60・周波数のずれ、ハンマーの力の波形
  low_ablation_A0.wav / low_ablation_C2.wav / high_noise.wav
  summary.txt、e2c_results.json

比べ方(録音・合成で同じ):
  強さ: 録音 v8 ↔ 合成はハンマーの速さ v8(spec/audio/piano88_fit.yaml の velocity_m_s[1] = 1.684 m/s)。
        イベントの並びは C4 を 300 gf で押した物理の表(tools/piano_strike_table.yaml。鍵の底の機構音を含む)で、速さだけ v8
  倍音の大きさ・周波数: 録音は左右のパワーの平均(CLAUDE.md: 左右の差が大きい)、合成はモノラル
  基準の倍音の式: f_n = n·f0·√(1 + B n²)、f0・B は合成が狙っている値(spec の B。A0 は B_low)。録音・合成とも、この式からのずれ
"""
from __future__ import annotations

import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))
import piano_e2a as E2  # noqa: E402
import piano_e2b as B  # noqa: E402
import piano_e2b_verify as V  # noqa: E402
from harpsichord_a0 import detect_onset, load  # noqa: E402

from src.audio import piano88 as Q  # noqa: E402
from src.audio.limiter import Limiter, LimiterParams  # noqa: E402
from src.audio.mechanism import MechanismParams  # noqa: E402
from src.audio.piano_noise import StrikeNoiseParams  # noqa: E402
from src.audio.soundboard import SoundboardParams  # noqa: E402
from src.audio.synths import make_synth  # noqa: E402
from src.render.audio_export import write_wav24  # noqa: E402

OUT = ROOT / "tests" / "output" / "e2c"
FS = B.FS
PRE = B.PRE_S
LOW = {"A0": 21, "C2": 36, "C4": 60}       # C4 は比べる基準
HIGH = {"C6": 84, "G6": 91, "C7": 96, "A7": 105}
NMAX = 30
SEG_S, GAP_S = 4.0, 1.0                    # 部品を外して聞く WAV の 1 音の長さと無音
ANALYZE_S = 5.0                            # 解析用の合成の長さ(ダンパーは下ろさない)
NOISE_STEPS_DB = (0.0, -6.0, -12.0)
HIGH_SEG_S, HIGH_GAP_S, HIGH_REL_S = 2.5, 0.5, 1.6
HEADROOM_DB = -30.0                        # リミッターなしの合成: 全体を 30 dB 下げて ±1 の切り落としを避け、あとで戻す


def log(*a):
    print(*a, flush=True)


def db(x):
    return 20.0 * np.log10(np.maximum(np.abs(x), 1e-20))


# ====================================================================== 合成

def press_events(v: float, t_release: float | None = None) -> list:
    """C4 の 300 gf の物理の表のイベント(速さは v)。t_release が None なら離さない(ダンパーは下りない)。"""
    return V.table_events(0, PRE, 1e6 if t_release is None else t_release, v=v)


def render(q, events, dur, headroom: bool = False):
    """1 鍵の値 q で合成し、(出力, 音源) を返す。headroom=True はリミッターなし・30 dB 下げて合成して戻す(±1 で切らない)。"""
    if headroom:
        q = replace(q, limiter=LimiterParams(), master_gain_db=q.master_gain_db + HEADROOM_DB)
    syn = make_synth(FS, q)
    total = int(round(dur * FS))
    out = np.zeros(total)
    pos = 0
    for ev in sorted(events, key=lambda e: e.t_sim):
        at = min(total, max(pos, int(round(ev.t_sim * FS))))
        while at > pos:
            k = min(128, at - pos)             # 実時間・動画と同じ 128 サンプルのブロック
            out[pos:pos + k] = syn.render(k)
            pos += k
        syn.handle(ev)
    while total > pos:
        k = min(128, total - pos)
        out[pos:pos + k] = syn.render(k)
        pos += k
    if headroom:
        out *= 10.0 ** (-HEADROOM_DB / 20.0)
    return out, syn


def variants(q):
    """部品を外した値(1 つずつ外す。リミッター以外はリミッターありのまま)。"""
    ns = q.ns_k[0]
    one = replace(q, ns_k=(1,), detune_k=((0.0,),), hmass_k=(q.hmass_k[0] / ns,))   # 1 本あたりのハンマーの質量は同じ
    quiet = dict(strike_noise=StrikeNoiseParams(), mech=MechanismParams())
    return [
        ("合成(今のまま)", q, False),
        ("リミッターなし", q, True),
        ("響板なし", replace(q, soundboard=SoundboardParams()), False),
        ("弦 1 本だけ(ずれなし)", one, False),
        ("打弦の雑音・機構音なし", replace(q, **quiet), False),
        ("弦だけ(弦 1 本 + 響板なし + 雑音なし)", replace(one, soundboard=SoundboardParams(), **quiet), False),
    ]


# ====================================================================== 録音

def rec_v8(note: str):
    """録音 v8: (左右の配列 [n, 2], 発音の時刻 [s])。"""
    x, sr, _ = load(B.rec_path(note, 8))
    assert sr == FS, sr
    on, _ = detect_onset(x.mean(axis=1), sr)
    return x, float(on)


# ====================================================================== 測る

def power_spec(chans, a, b, nfft_min=1 << 16):
    """区間 [a, b) サンプルの、チャンネルごとのパワーの平均(Hann、ゼロ詰め)。"""
    n = b - a
    nfft = max(nfft_min, 1 << int(math.ceil(math.log2(n * 8))))
    w = np.hanning(n)
    P = np.mean([np.abs(np.fft.rfft(c[a:b] * w, nfft)) ** 2 for c in chans], axis=0)
    return P, np.fft.rfftfreq(nfft, 1 / FS)


def peak_near(P, f, fc, half):
    """fc ± half [Hz] の中の山(放物線補間)→ (周波数, dB)。"""
    df = f[1]
    lo, hi = int((fc - half) / df), int((fc + half) / df) + 1
    k = lo + int(np.argmax(P[lo:hi]))
    L = 10 * np.log10(P[k - 1:k + 2] + 1e-40)
    d = 0.5 * (L[0] - L[2]) / (L[0] - 2 * L[1] + L[2]) if (L[0] - 2 * L[1] + L[2]) != 0 else 0.0
    return (k + d) * df, float(L[1] - 0.25 * (L[0] - L[2]) * d)


def model_f(n, f0, Bc):
    return n * f0 * math.sqrt(1.0 + Bc * n * n)


def partials(chans, onset, f0, Bc):
    """倍音 1〜NMAX: 周波数(0.05〜3 s)、大きさ(0.05〜0.3 s)、T60(包絡の直線の当てはめ)。"""
    a = int((onset + 0.05) * FS)
    Pl, fl = power_spec(chans, a, int((onset + 3.0) * FS))
    Ps, fs_ = power_spec(chans, a, int((onset + 0.3) * FS))
    # 包絡: 短い時間の FFT(窓は倍音の間隔の 8 周期ぶん以上)
    win = 1 << int(math.ceil(math.log2(max(0.08, 8.0 / f0) * FS)))
    hop = int(0.02 * FS)
    st = int(onset * FS)
    starts = np.arange(st, min(len(chans[0]), int((onset + ANALYZE_S - 0.3) * FS)) - win, hop)
    w = np.hanning(win)
    nfft = win * 2
    fr = np.fft.rfftfreq(nfft, 1 / FS)
    S = np.mean([np.abs(np.fft.rfft(np.stack([c[s:s + win] * w for s in starts]), nfft, axis=1)) ** 2 for c in chans], axis=0)
    tt = (starts + win / 2) / FS - onset
    rows = []
    for n in range(1, NMAX + 1):
        fm = model_f(n, f0, Bc)
        if fm > 0.45 * FS:
            break
        f_meas, L_long = peak_near(Pl, fl, fm, 0.3 * f0)
        # 山の確かさ: 周りの(倍音の間の)中央値との差
        df = fl[1]
        between = np.r_[Pl[int((f_meas - 0.5 * f0) / df):int((f_meas - 0.3 * f0) / df)],
                        Pl[int((f_meas + 0.3 * f0) / df):int((f_meas + 0.5 * f0) / df)]]
        snr = L_long - 10 * np.log10(np.median(between) + 1e-40)
        _, L_short = peak_near(Ps, fs_, f_meas, 0.3 * f0)
        # 包絡と T60: 山のあと、40 dB 下がるか、倍音の間の床 + 10 dB に届くまで(最大 3.5 s)を直線で
        kc = int(round(f_meas / fr[1]))
        kb = max(1, int(round(0.3 * f0 / fr[1])))
        env = 10 * np.log10(S[:, kc - kb:kc + kb + 1].max(axis=1) + 1e-40)
        flo = 10 * np.log10(S[:, int(round((f_meas + 0.5 * f0) / fr[1]))] + 1e-40)
        ok_t = tt >= 0.05
        T60 = None
        if ok_t.any():
            i0 = int(np.argmax(np.where(ok_t, env, -400)))
            Lp = env[i0]
            j = i0
            while j + 1 < len(env) and tt[j + 1] - tt[i0] <= 3.5 and env[j + 1] > Lp - 40 and env[j + 1] > flo[j + 1] + 10:
                j += 1
            if tt[j] - tt[i0] >= 0.5:
                sl = np.polyfit(tt[i0:j + 1], env[i0:j + 1], 1)[0]
                T60 = float(-60.0 / sl) if sl < 0 else float("inf")
        rows.append(dict(n=n, f_model=fm, f=float(f_meas), dev_cents=float(1200 * math.log2(f_meas / fm)),
                         snr_db=float(snr), ok=bool(snr > 15), L_short_db=L_short, T60_s=T60,
                         env=(tt.tolist(), env.tolist()) if n <= 6 else None))
    tot = 10 * np.log10(sum(10 ** (r["L_short_db"] / 10) for r in rows))
    for r in rows:
        r["rel_db"] = r["L_short_db"] - tot            # 倍音 1〜30 の和に対する大きさ [dB]
    return rows


def limiter_report(pre: np.ndarray, lim_p: LimiterParams) -> dict:
    """リミッターの前の信号 pre に、同じリミッターを 128 サンプルずつ掛けて、下げた量を測る。"""
    L = Limiter(FS, lim_p)
    y = pre.copy()
    for i in range(0, len(y), 128):
        blk = y[i:i + 128].copy()
        L.process(blk)
        y[i:i + 128] = blk
    d = L.latency_samples
    x = np.r_[np.zeros(d), pre[:len(pre) - d]]
    m = np.abs(x) > 1e-3 * np.abs(pre).max()
    g = np.ones_like(y)
    g[m] = np.abs(y[m]) / np.abs(x[m])
    g = np.minimum(g, 1.0)
    red = g < 10 ** (-0.1 / 20)                         # 0.1 dB より下げているサンプル
    ceil = 10 ** (lim_p.ceiling_db / 20)
    t_red = np.nonzero(red)[0] / FS - PRE
    return dict(pre_peak_dbfs=float(db(np.abs(pre).max())), ceiling_dbfs=lim_p.ceiling_db,
                over_ceiling_samples=int((np.abs(pre) > ceil).sum()),
                max_reduction_db=float(-db(g.min())), reduced_ms=float(red.sum() / FS * 1e3),
                reduced_from_to_s=[float(t_red.min()), float(t_red.max())] if red.any() else None,
                finite=bool(np.isfinite(pre).all()), over_1_samples=int((np.abs(pre) >= 1.0).sum()))


def hammer_report(q, vs) -> list[dict]:
    out = []
    for name, v in vs:
        _, syn = render(q, B.strike_events(v), PRE + 0.1)
        s = syn.strike_stats(0)
        tr = s["trace"]
        nz = np.nonzero(tr > 0)[0]
        out.append(dict(layer=name, v_m_s=v, contact_ms=s["contact_ms"], n_contacts=s["n_contacts"], fmax_N=s["fmax_N"],
                        rebound_v_m_s=s["hammer_v_m_s"], trace=tr.tolist(),
                        first_last_ms=[float(nz[0] / FS * 1e3), float(nz[-1] / FS * 1e3)] if len(nz) else None))
    return out


def detune_report(q, note) -> dict:
    E = Q.load_e2a()["notes"][note]
    f1 = q.f1_table[0]
    d = list(q.detune_k[0])
    pairs = []
    for i in range(len(d)):
        for j in range(i + 1, len(d)):
            dc = abs(d[j] - d[i])
            hz = f1 * (2 ** (dc / 1200) - 1)
            pairs.append(dict(strings=(i, j), cents=dc, beat_hz_n1=hz, period_s_n1=1 / hz if hz > 0 else None,
                              period_s_n6=1 / (6 * hz) if hz > 0 else None))
    ts = E.get("two_stage", {})
    return dict(n_strings=q.ns_k[0], detune_cents=d, unit="セント(src/audio/piano88.py _design: shift = f1·(2^(c/1200) − 1))",
                pairs=pairs, rec_beat_period_s=ts.get("beat_period_s"), rec_beat_frac=ts.get("beat_frac"),
                rec_beat_depth_db=ts.get("beat_depth_db"), rec_two_stage_frac=ts.get("two_stage_frac"),
                rec_T60_early_s=ts.get("T60_early_s"), rec_T60_late_raw_s=ts.get("T60_late_raw_s"),
                rec_drop_db=ts.get("drop_db"))


def design_report(syn) -> list[dict]:
    """設計した分散のフィルタの倍音(partial_f)と、狙いの式(partial_f_target)のずれ(弦 0)。"""
    d = syn.designs[0]
    n = min(NMAX, len(d.partial_f))
    return [dict(n=int(d.partial_n[i]), dev_cents=float(1200 * math.log2(d.partial_f[i] / d.partial_f_target[i])))
            for i in range(n)]


def env_beat(rows, n_list=(1, 2, 3, 4, 5, 6)):
    """倍音の包絡の、直線からの揺れ(ピーク〜ピーク dB)と、いちばん強い揺れの周期 [s](0.3〜4 s)。うなりの目安。"""
    out = {}
    for r in rows:
        if r["n"] not in n_list or r["env"] is None:
            continue
        t, e = (np.asarray(v) for v in r["env"])
        sel = (t >= 0.3) & (t <= 4.2)
        if sel.sum() < 20:
            continue
        tt, ee = t[sel], e[sel]
        res = ee - np.polyval(np.polyfit(tt, ee, 2), tt)
        F = np.abs(np.fft.rfft(res * np.hanning(len(res)), 4096))
        fr = np.fft.rfftfreq(4096, tt[1] - tt[0])
        k = 1 + int(np.argmax(F[1:]))
        out[r["n"]] = dict(ripple_db=float(res.max() - res.min()), period_s=float(1 / fr[k]))
    return out


BANDS = ((20, 125), (125, 500), (500, 1000), (1000, 2000), (2000, 4000))


def band_decay(rec, on_r, syn, on_s):
    """帯ごとの大きさ(0.1〜0.3 s と 2.0〜2.2 s、全体のピークの帯に対する dB)と、その間に下がった量 [dB]。"""
    out = []
    for name, ch, on in (("rec", rec, on_r), ("syn", syn, on_s)):
        def lv(t0, t1):
            P, f = power_spec(ch, int((on + t0) * FS), int((on + t1) * FS), nfft_min=1 << 15)
            return [10 * np.log10(P[(f >= a) & (f < b)].sum() + 1e-40) for a, b in BANDS]
        a, b = lv(0.1, 0.3), lv(2.0, 2.2)
        top = max(a)
        out.append(dict(kind=name, early_db=[v - top for v in a], late_db=[v - top for v in b],
                        drop_db=[x - y for x, y in zip(a, b)]))
    return out


# ====================================================================== 1 音の診断

def diagnose(note, m, p, v8):
    q = B.one_key(p, m)
    i = m - Q.LOWEST
    f0, Bc = p.wg.f0_table[i], p.wg.B_table[i]
    # 合成(今のまま)と、リミッターの前
    y, syn = render(q, press_events(v8), PRE + ANALYZE_S)
    pre, _ = render(q, press_events(v8), PRE + ANALYZE_S, headroom=True)
    # 弦だけ(リミッター・響板・雑音なし)も測る(部品の効きを分けるため)
    qs = replace(q, soundboard=SoundboardParams(), strike_noise=StrikeNoiseParams(), mech=MechanismParams())
    ys, _ = render(qs, press_events(v8), PRE + ANALYZE_S, headroom=True)
    x, on = rec_v8(note)
    R = dict(note=note, midi=m, f0=f0, B=Bc, f1=p.f1_table[i])
    R["rec"] = partials([x[:, 0], x[:, 1]], on, f0, Bc)
    R["syn"] = partials([y], PRE, f0, Bc)
    R["syn_string_only"] = partials([ys], PRE, f0, Bc)
    R["limiter"] = limiter_report(pre, q.limiter)
    R["out_finite"] = bool(np.isfinite(y).all())
    R["detune"] = detune_report(q, note)
    R["design"] = design_report(syn)
    R["hammer"] = hammer_report(q, [("v4", p.velocity_m_s[0]), ("v8", v8), ("v16", p.velocity_m_s[3])])
    R["beat_rec"] = env_beat(R["rec"])
    R["beat_syn"] = env_beat(R["syn"])
    R["beat_syn_string_only"] = env_beat(R["syn_string_only"])
    # 雑音・機構音の大きさ(雑音ありとなしの差 / 雑音なし)。打弦直後 20 ms と 100 ms
    yn, _ = render(replace(q, strike_noise=StrikeNoiseParams(), mech=MechanismParams()), press_events(v8), PRE + 0.3, headroom=True)
    nz = pre[:len(yn)] - yn
    a = int(PRE * FS)
    R["noise"] = {f"{w}ms": float(10 * np.log10(np.mean(nz[a:a + int(w * 48)] ** 2) / np.mean(yn[a:a + int(w * 48)] ** 2)))
                  for w in (20, 100)}
    R["bands"] = band_decay([x[:, 0], x[:, 1]], on, [y], PRE)
    R["_wave"] = dict(y=y, x=x, on=on)
    R["params"] = dict(ns=q.ns_k[0], K=q.hK_k[0], p=q.hp_k[0], mass_g=q.hmass_k[0] * 1e3, alpha=q.alpha_k[0], Z=q.Z_k[0],
                       G=q.G_k[0], K_b=q.Kb_k[0], T60_1k=q.T60_1k_k[0], fir_half=q.fir_half_k[0], disp_fit_hz=q.disp_fit_k[0],
                       level_db=q.level_db_k[0], noise_db=q.noise_db_k[0], vel_exp=q.vel_exp_k[0],
                       ap_sections=int(syn.designs[0].ap_k))
    return R


# ====================================================================== WAV

def fade(z, s=0.03):
    z = z.copy()
    n = int(s * FS)
    z[-n:] *= np.linspace(1, 0, n)
    return z


def rms1(z, t0=0.0, t1=1.0):
    return float(np.sqrt(np.mean(z[int(t0 * FS):int(t1 * FS)] ** 2)))


def ablation_wav(note, m, p, v8):
    q = B.one_key(p, m)
    x, on = rec_v8(note)
    a = max(0, int((on - PRE) * FS))
    rec = x.mean(axis=1)[a:a + int(SEG_S * FS)]          # compare.wav と同じ左右の平均
    segs, rows = [], []
    ref = None
    for name, qq, hr in variants(q):
        y, _ = render(qq, press_events(v8), SEG_S, headroom=hr)
        if ref is None:
            ref = rms1(y)
        g = ref / max(rms1(y), 1e-12)                    # 0〜1 s の RMS を「今のまま」にそろえる(音色だけを比べる)
        segs.append((name, y * g, 20 * np.log10(g), float(db(np.abs(y).max()))))
    g_rec = ref / rms1(rec)
    segs.insert(0, ("録音 v8", rec * g_rec, 20 * np.log10(g_rec), float(db(np.abs(rec).max()))))
    peak = max(np.abs(s[1]).max() for s in segs)
    norm = min(1.0, 0.89 / peak)                          # ファイル全体を 1 つの倍率で(−1 dBFS 程度に収める)
    gap = np.zeros(int(GAP_S * FS))
    out = []
    t = 0.0
    for name, z, gdb, pk in segs:
        out += [fade(z) * norm, gap]
        rows.append(dict(start_s=round(t, 2), end_s=round(t + SEG_S, 2), name=name, gain_db=round(gdb, 2),
                         own_peak_dbfs=round(pk, 2)))
        t += SEG_S + GAP_S
    y = np.concatenate(out)
    write_wav24(OUT / f"low_ablation_{note}.wav", y.astype(np.float32))
    return dict(file=f"low_ablation_{note}.wav", file_gain_db=float(20 * np.log10(norm)), rows=rows)


def high_noise_wav(p, v8):
    segs, rows = [], []
    t = 0.0
    gap = np.zeros(int(HIGH_GAP_S * FS))
    for note, m in HIGH.items():
        q = B.one_key(p, m)
        # 雑音・機構音だけ / 弦だけ(打弦直後 20 ms の比を出すため)
        ev = press_events(v8, PRE + HIGH_REL_S)
        y_str, _ = render(replace(q, strike_noise=StrikeNoiseParams(), mech=MechanismParams()), ev, HIGH_SEG_S, headroom=True)
        for st in NOISE_STEPS_DB:
            qq = replace(q, noise_mech_offset_db_k=(q.noise_mech_offset_db_k[0] + st,))
            y, _ = render(qq, ev, HIGH_SEG_S)
            yh, _ = render(qq, ev, HIGH_SEG_S, headroom=True)
            nz = yh - y_str                               # 雑音 + 機構音のぶん(同じ弦の音を引く)
            a, b = int(PRE * FS), int((PRE + 0.02) * FS)
            rel = 10 * np.log10(np.mean(nz[a:b] ** 2) / np.mean(yh[a:b] ** 2))
            ns_ = 10 * np.log10(np.mean(nz[a:b] ** 2) / np.mean(y_str[a:b] ** 2))     # 雑音 / 弦
            segs += [fade(y), gap]
            rows.append(dict(start_s=round(t, 2), end_s=round(t + HIGH_SEG_S, 2), note=note, offset_db=st,
                             noise_rel_20ms_db=round(float(rel), 1), noise_to_string_20ms_db=round(float(ns_), 1),
                             string_peak_dbfs=round(float(db(np.abs(y_str).max())), 1)))
            t += HIGH_SEG_S + HIGH_GAP_S
    y = np.concatenate(segs)
    write_wav24(OUT / "high_noise.wav", y.astype(np.float32))
    E = Q.load_e2a()["notes"]
    tgt = {n: (E[n]["attack_noise"]["rel_db_v4_8_12_16"][1] if n in E else None) for n in HIGH}
    return dict(file="high_noise.wav", rows=rows, rec_rel_db_v8=tgt)


# ====================================================================== グラフ

def plots(D):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.signal import spectrogram
    plt.rcParams["font.family"] = ["Hiragino Sans", "sans-serif"]
    # (1) スペクトログラム
    fig, ax = plt.subplots(2, 2, figsize=(13, 8), sharey="row")
    for r, note in enumerate(("A0", "C2")):
        R = D[note]
        w = R["_wave"]
        a = int(w["on"] * FS)
        sigs = [("録音 v8(左右の平均)", w["x"].mean(axis=1)[a:a + int(4.0 * FS)]), ("合成 v8(今のまま)", w["y"][int(PRE * FS):int((PRE + 4.0) * FS)])]
        nper = 8192 if note == "A0" else 4096
        fmax = 2000 if note == "A0" else 3000
        for c, (lab, z) in enumerate(sigs):
            f, t, S = spectrogram(z, FS, nperseg=nper, noverlap=nper - 512)
            L = 10 * np.log10(S + 1e-20)
            L -= L.max()
            sel = f <= fmax
            ax[r, c].pcolormesh(t, f[sel], L[sel], vmin=-80, vmax=0, cmap="magma", shading="auto")
            ax[r, c].set_title(f"{note} {lab}")
            ax[r, c].set_xlabel("時間 [s]")
        ax[r, 0].set_ylabel("周波数 [Hz]")
    fig.tight_layout()
    fig.savefig(OUT / "e2c_spectrogram.png", dpi=110)
    plt.close(fig)
    # (2) 倍音ごと
    notes = ("A0", "C2", "C4")
    fig, ax = plt.subplots(4, 3, figsize=(15, 13))
    for c, note in enumerate(notes):
        R = D[note]
        for key, lab, sty in (("rec", "録音 v8", "o-"), ("syn", "合成(今のまま)", "s-"), ("syn_string_only", "合成(弦だけ)", "^--")):
            rows = R[key]
            n = [r["n"] for r in rows]
            ok = np.array([r["ok"] for r in rows])
            rel = np.array([r["rel_db"] for r in rows])
            ax[0, c].plot(n, np.where(ok, rel, np.nan), sty, ms=4, label=lab)
            T = np.array([r["T60_s"] if r["T60_s"] and np.isfinite(r["T60_s"]) else np.nan for r in rows])
            ax[1, c].semilogy(n, np.where(ok, T, np.nan), sty, ms=4, label=lab)
            dv = np.array([r["dev_cents"] for r in rows])
            ax[2, c].plot(n, np.where(ok, dv, np.nan), sty, ms=4, label=lab)
        dz = R["design"]
        ax[2, c].plot([d["n"] for d in dz], [d["dev_cents"] for d in dz], "k:", label="分散のフィルタの設計")
        ax[0, c].set_title(f"{note}: 倍音の大きさ(0.05〜0.3 s、倍音 1〜30 の和に対する dB)")
        ax[1, c].set_title(f"{note}: 倍音ごとの T60 [s](0.05 s 後の山から最大 3.5 s・40 dB)")
        ax[2, c].set_title(f"{note}: 倍音の周波数の、式 n·f0·√(1+Bn²) からのずれ [セント]")
        ax[2, c].set_ylim(-30, 30)
        for h in R["hammer"]:
            tr = np.asarray(h["trace"])
            ax[3, c].plot(np.arange(len(tr)) / FS * 1e3, tr, label=f"{h['layer']} {h['v_m_s']:.2f} m/s: {h['contact_ms']:.2f} ms・"
                                                              f"{h['n_contacts']} 回")
        ax[3, c].set_xlim(0, 8)
        ax[3, c].set_title(f"{note}: ハンマーの力 [N](弦の和)")
        ax[3, c].set_xlabel("打弦からの時間 [ms]")
        for r in range(3):
            ax[r, c].set_xlabel("倍音の番号")
            ax[r, c].grid(alpha=0.3)
        for r in range(4):
            ax[r, c].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "e2c_partials.png", dpi=100)
    plt.close(fig)


# ====================================================================== summary

def fmt(x, k=1):
    if x is None:
        return "-"
    if isinstance(x, float) and not np.isfinite(x):
        return "inf"
    return f"{x:.{k}f}"


def summary(D, W, elapsed):
    L = ["E2c: 低音(A0・C2)の診断(analysis/piano_e2c.py)。合わせ込みなし。基準として C4", f"時間 {elapsed:.0f} s",
         "強さ: 録音 v8 ↔ ハンマーの速さ v8(1.684 m/s)、イベントは C4 300 gf の物理の表(鍵の底の機構音を含む)", ""]
    L.append("== 値(spec + fit。参考)")
    L.append("| 音 | 弦 | K | p | 質量 g | Z | G | K_b | T60_1k | FIR 半分 | 分散の段 | 合わせる上限 Hz | level dB | noise dB |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for n, R in D.items():
        a = R["params"]
        L.append(f"| {n} | {a['ns']} | {a['K']:.3g} | {a['p']:.3f} | {a['mass_g']:.2f} | {a['Z']:.2f} | {a['G']:.3g} | {a['K_b']:.3g} | "
                 f"{a['T60_1k']:.3g} | {a['fir_half']} | {a['ap_sections']} | {a['disp_fit_hz']:.0f} | {a['level_db']:.2f} | {a['noise_db']:.2f} |")
    L += ["", "== 1 リミッター(リミッターの前の信号を 30 dB 下げて作り、同じリミッターを 128 サンプルずつ掛けた)"]
    L.append("| 音 | 前のピーク dBFS | 上限を超えたサンプル | 最大の下げ dB | 0.1 dB 超えて下げた時間 ms | その時刻 s | NaN/inf なし | ±1 以上 |")
    L.append("|---|---|---|---|---|---|---|---|")
    for n, R in D.items():
        lm = R["limiter"]
        L.append(f"| {n} | {lm['pre_peak_dbfs']:.2f} | {lm['over_ceiling_samples']} | {lm['max_reduction_db']:.2f} | {lm['reduced_ms']:.1f} | "
                 f"{lm['reduced_from_to_s'] and [round(v, 3) for v in lm['reduced_from_to_s']]} | {lm['finite'] and R['out_finite']} | {lm['over_1_samples']} |")
    L += ["", "== 2 弦どうしのずれ(単位はセント。src/audio/piano88.py _design で shift = f1·(2^(c/1200) − 1))"]
    L.append("| 音 | 弦 | ずれ セント | 組 | 差 セント | うなり Hz(第 1 倍音)| 周期 s(第 1)| 周期 s(第 6)| 録音のうなり周期 s(beat_frac)| 録音 2 段の割合 / 落ち dB |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for n, R in D.items():
        d = R["detune"]
        for k, pr in enumerate(d["pairs"] or [None]):
            head = f"| {n} | {d['n_strings']} | {[round(v, 3) for v in d['detune_cents']]} |" if k == 0 else "| | | |"
            if pr is None:
                L.append(head + " - | - | - | - | - | " + f"{fmt(d['rec_beat_period_s'], 2)}({fmt(d['rec_beat_frac'], 2)})| "
                         f"{fmt(d['rec_two_stage_frac'], 2)} / {fmt(d['rec_drop_db'])} |")
            else:
                L.append(head + f" {pr['strings']} | {pr['cents']:.3f} | {pr['beat_hz_n1']:.4f} | {fmt(pr['period_s_n1'])} | "
                         f"{fmt(pr['period_s_n6'], 2)} | {fmt(d['rec_beat_period_s'], 2)}({fmt(d['rec_beat_frac'], 2)})| "
                         f"{fmt(d['rec_two_stage_frac'], 2)} / {fmt(d['rec_drop_db'])} |")
    L.append("")
    L.append("包絡の揺れ(倍音 1〜6、0.3〜4.2 s の 2 次式からの残りのピーク〜ピーク dB / いちばん強い周期 s):")
    L.append("| 音 | 倍音 | 録音 | 合成(今のまま)| 合成(弦だけ)|")
    L.append("|---|---|---|---|---|")
    for n, R in D.items():
        for h in range(1, 7):
            c = [R[k].get(h) for k in ("beat_rec", "beat_syn", "beat_syn_string_only")]
            L.append(f"| {n} | {h} | " + " | ".join("-" if x is None else f"{x['ripple_db']:.1f} / {x['period_s']:.2f}" for x in c) + " |")
    L += ["", "== 3〜5 倍音ごと(録音 v8 / 合成 今のまま / 合成 弦だけ)。山の SNR 15 dB 未満は ( ) 付き"]
    for n, R in D.items():
        L.append(f"-- {n}(f0 {R['f0']:.3f} Hz、B {R['B']:.3g})")
        L.append("| n | 大きさ dB 録/合/弦 | T60 s 録/合/弦 | ずれ セント 録/合/弦 | 設計のずれ |")
        L.append("|---|---|---|---|---|")
        dz = {d["n"]: d["dev_cents"] for d in R["design"]}
        for i in range(NMAX):
            rr = [R[k][i] if i < len(R[k]) else None for k in ("rec", "syn", "syn_string_only")]
            if rr[0] is None:
                break

            def w(r, key, k=1):
                if r is None:
                    return "-"
                s = fmt(r[key], k)
                return s if r["ok"] else f"({s})"
            L.append(f"| {i + 1} | " + " / ".join(w(r, "rel_db") for r in rr) + " | " + " / ".join(w(r, "T60_s") for r in rr)
                     + " | " + " / ".join(w(r, "dev_cents") for r in rr) + f" | {fmt(dz.get(i + 1), 2)} |")
        L.append("")
    L += ["== 3' 帯ごとの減衰(0.1〜0.3 s → 2.0〜2.2 s に下がった量 dB、録音 / 合成)。倍音 30 本より上も含む"]
    L.append("| 音 | " + " | ".join(f"{a}〜{b} Hz" for a, b in BANDS) + " |")
    L.append("|---|" + "---|" * len(BANDS))
    for n, R in D.items():
        r, s_ = R["bands"]
        L.append(f"| {n} 下がった量 | " + " | ".join(f"{x:.1f} / {y:.1f}" for x, y in zip(r["drop_db"], s_["drop_db"])) + " |")
        L.append(f"| {n} はじめの大きさ | " + " | ".join(f"{x:.1f} / {y:.1f}" for x, y in zip(r["early_db"], s_["early_db"])) + " |")
    L.append("")
    L.append("雑音・機構音 / 弦(雑音なしの合成)[dB]: " + "、".join(f"{n} 20 ms {R['noise']['20ms']:.1f}・100 ms {R['noise']['100ms']:.1f}"
                                                              for n, R in D.items()))
    L.append("")
    L += ["== 6 ハンマー(雑音・響板と関係なく、弦とのやり取りだけ)"]
    L.append("| 音 | 強さ | 速さ m/s | 接触 ms | 接触の回数 | 最大の力 N | 離れたあとの速さ m/s | 力があった区間 ms |")
    L.append("|---|---|---|---|---|---|---|---|")
    for n, R in D.items():
        for h in R["hammer"]:
            L.append(f"| {n} | {h['layer']} | {h['v_m_s']:.3f} | {h['contact_ms']:.2f} | {h['n_contacts']} | {h['fmax_N']:.1f} | "
                     f"{h['rebound_v_m_s']:.3f} | {h['first_last_ms'] and [round(v, 2) for v in h['first_last_ms']]} |")
    L += ["", "== WAV の中の順と時刻(各 4 s、間に 1 s の無音。0〜1 s の RMS を「今のまま」にそろえ、その倍率を書く)",
          "部品は 1 つずつ外す(リミッター以外はリミッターあり)。リミッターなしは ±1 で切らないよう 30 dB 下げて合成して戻した"]
    for k in ("A0", "C2"):
        w = W[k]
        L.append(f"-- {w['file']}(ファイル全体の倍率 {w['file_gain_db']:.1f} dB)")
        L.append("| 開始 s | 終わり s | 中身 | そろえた倍率 dB | 元のピーク dBFS |")
        L.append("|---|---|---|---|---|")
        for r in w["rows"]:
            L.append(f"| {r['start_s']} | {r['end_s']} | {r['name']} | {r['gain_db']} | {r['own_peak_dbfs']} |")
        L.append("")
    h = W["high"]
    L.append(f"-- {h['file']}(各 2.5 s、間に 0.5 s。{HIGH_REL_S} s で離す。弦の音は同じ。そろえなし)")
    L.append("| 開始 s | 終わり s | 音 | 雑音・機構音 dB | 打弦直後 20 ms の 雑音/全体 dB | 録音 v8 の 雑音/全体 dB | 雑音/弦 dB |")
    L.append("|---|---|---|---|---|---|---|")
    for r in h["rows"]:
        L.append(f"| {r['start_s']} | {r['end_s']} | {r['note']} | {r['offset_db']:+.0f} | {r['noise_rel_20ms_db']} | "
                 f"{fmt(h['rec_rel_db_v8'].get(r['note']))} | {r['noise_to_string_20ms_db']} |")
    L.append("(雑音/全体 は E2a と同じ定義の近似: 雑音 = 雑音ありの合成 − 雑音なしの合成。0 dB に近いほど雑音が弦より大きい)")
    (OUT / "summary.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    log("\n".join(L))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    p = Q.load_piano88_params()
    v8 = p.velocity_m_s[1]
    D = {}
    for note, m in LOW.items():
        log(f"{note} ...")
        D[note] = diagnose(note, m, p, v8)
    W = {}
    for note in ("A0", "C2"):
        W[note] = ablation_wav(note, LOW[note], p, v8)
    W["high"] = high_noise_wav(p, v8)
    plots(D)
    J = {n: {k: v for k, v in R.items() if not k.startswith("_")} for n, R in D.items()}
    for R in J.values():
        for key in ("rec", "syn", "syn_string_only"):
            for r in R[key]:
                r.pop("env", None)
        for hh in R["hammer"]:
            hh.pop("trace", None)
    json.dump(dict(notes=J, wavs=W), open(OUT / "e2c_results.json", "w"), indent=1, default=float, ensure_ascii=False)
    summary(D, W, time.time() - t0)


if __name__ == "__main__":
    main()
