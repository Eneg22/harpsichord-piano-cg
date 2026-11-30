"""E2d: 88 鍵の低音の直し(E2c の案の 1〜4)と、打弦の雑音の音域ごとの大きさ。合成は src/audio/piano88.py。

実行(段は順に。各段は前の段の fit の上で行い、spec/audio/piano88_fit.yaml を書き、tests/output/e2d/fit_after_<段>.yaml を残す):
  .venv/bin/python analysis/piano_e2d.py --stage fix1      1 A0・C2 の弦の損失(T60_1k の倍率と周波数の傾き)
  .venv/bin/python analysis/piano_e2d.py --stage fix2      2 響板の 60 Hz 未満の帯(A0 の第 1・2 倍音)
  .venv/bin/python analysis/piano_e2d.py --stage fix3      3 C2 のハンマー(目標に倍音の傾き slope_all を足す)
  .venv/bin/python analysis/piano_e2d.py --stage fix4      4 C2 の駒の G(第 1 倍音の減衰)+ 弦の損失を合わせ直す
  (直し 4 は C2 の「あとの T60」を E2b のテストの許容の外にしたので採らない。fix3 の後の fit に戻して final を回した:
   cp tests/output/e2d/fit_after_fix3.yaml spec/audio/piano88_fit.yaml)
  .venv/bin/python analysis/piano_e2d.py --stage final     音高の補正・鍵ごとの音量(E2b の pitch・level)と上限の切り詰め
  .venv/bin/python analysis/piano_e2d.py --stage check     E2a の方法の 30 dB 時間・あとの T60(A0・C2、v12。約 2 分)
  .venv/bin/python analysis/piano_e2d.py --stage out       WAV・グラフ・e2d_out.json(tests/output/e2d/)
  .venv/bin/python analysis/piano_e2d.py --stage summary   summary.txt(out と check の結果から)
試行の数: 1 つの直しにつき 20 回まで(下の Budget)。

測り方(合わせ込みの中。E2c と同じ。録音 v8 ↔ ハンマーの速さ v8、イベントは C4 300 gf の物理の表):
  倍音 1〜30 の大きさ(0.05〜0.3 s)・T60、帯ごとの減衰(0.1〜0.3 s → 2.0〜2.2 s に下がった量)
  30 dB 時間の目安: 倍音 1〜6 の包絡のパワーの和が、山から 30 dB 下がる時間(E2a の t30_sum と同じ考え方の速い近似。
    E2a の方法そのものは 1 回 約 70 s かかるので、合わせ込みの後に --stage check で確かめる)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))
import piano_e2a as E2  # noqa: E402
import piano_e2b as B  # noqa: E402
import piano_e2b_verify as V  # noqa: E402
import piano_e2c as C  # noqa: E402

from src.audio import piano88 as Q  # noqa: E402
from src.audio.mechanism import MechanismParams  # noqa: E402
from src.audio.piano_noise import StrikeNoiseParams  # noqa: E402
from src.audio.soundboard import SoundboardParams, response_db  # noqa: E402
from src.render.audio_export import write_wav24  # noqa: E402

OUT = ROOT / "tests" / "output" / "e2d"
FS = B.FS
PRE = B.PRE_S
LOW = {"A0": 21, "C2": 36}
DUR = {"A0": 12.0, "C2": 8.0}           # 合わせ込みの合成の長さ(30 dB 時間の目安が入る長さ)
MAX_TRIALS = 20
FIT_E2B = OUT / "fit_e2b.yaml"           # E2b の fit(E2d の前に写した。比べる基準)
GROUPS = {"n1": (1, 1), "n2-5": (2, 5), "n6-15": (6, 15), "n16-30": (16, 30)}
BAND_SIGMA = (3.0, 3.0, 3.0, 2.0, 2.0)  # 帯ごとの減衰の誤差の目安 [dB](1〜2 kHz・2〜4 kHz を重く: 指示の目標)


def log(*a):
    print(*a, flush=True)


def load_yaml(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def zero_noise_offset():
    return dict(noise_mech_offset_db_k=(0.0,) * Q.N88)


def params_e2b():
    """E2b の音(fit も雑音の倍率も E2b のまま)。"""
    return Q.load_piano88_params(fit=load_yaml(FIT_E2B), **zero_noise_offset())


# ====================================================================== 測る

def t30_proxy(rows):
    """倍音 1〜6 の包絡(E2c の partials の env)のパワーの和が、山から 30 dB 下がる時間 [s]。届かなければ None。"""
    envs = [r["env"] for r in rows if r["n"] <= 6 and r["env"] is not None]
    t = np.asarray(envs[0][0])
    P = np.sum([10 ** (np.asarray(e[1]) / 10) for e in envs], axis=0)
    L = 10 * np.log10(P + 1e-40)
    i0 = int(np.argmax(L))
    below = np.nonzero(L[i0:] < L[i0] - 30)[0]
    if len(below):
        return float(t[i0 + below[0]] - t[i0])
    # 長さの中で届かないとき: 後ろ半分の直線を延ばす(合わせ込みの途中で値が切れて傾きが 0 にならないように)
    sel = t >= t[i0] + 0.5 * (t[-1] - t[i0])
    sl, b = np.polyfit(t[sel], L[sel], 1)
    return float((L[i0] - 30 - b) / sl - t[i0]) if sl < 0 else 1e3


def band_levels(chans, on):
    def lv(t0, t1):
        P, f = C.power_spec(chans, int((on + t0) * FS), int((on + t1) * FS), nfft_min=1 << 15)
        return [10 * np.log10(P[(f >= a) & (f < b)].sum() + 1e-40) for a, b in C.BANDS]
    a, b = lv(0.1, 0.3), lv(2.0, 2.2)
    return dict(drop_db=[x - y for x, y in zip(a, b)], early_db=[v - max(a) for v in a])


def rel3(rows):
    """倍音ごとの大きさ(0.05〜0.3 s)を、第 3〜30 倍音の和に対する dB で(第 1・2 倍音を下げても基準が動かないように)。"""
    tot = 10 * np.log10(sum(10 ** (r["L_short_db"] / 10) for r in rows if r["n"] >= 3))
    return {r["n"]: r["L_short_db"] - tot for r in rows}


def summarize(rows, chans, on):
    return dict(rows=rows, bands=band_levels(chans, on), t30p=t30_proxy(rows), rel3=rel3(rows))


_REC = {}


def rec_metrics(note, p):
    """録音 v8 の測り(左右のパワー平均)。左右別の値も(許容の幅の目安: 左右の差)。"""
    if note not in _REC:
        x, on = C.rec_v8(note)
        i = LOW[note] - Q.LOWEST
        f0, Bc = p.wg.f0_table[i], p.wg.B_table[i]
        old = C.ANALYZE_S
        C.ANALYZE_S = DUR[note]
        try:
            R = summarize(C.partials([x[:, 0], x[:, 1]], on, f0, Bc), [x[:, 0], x[:, 1]], on)
            R["ch"] = [summarize(C.partials([x[:, c]], on, f0, Bc), [x[:, c]], on) for c in (0, 1)]
        finally:
            C.ANALYZE_S = old
        _REC[note] = R
    return _REC[note]


def syn_metrics(p, note):
    """合成 v8(リミッターなし、30 dB 下げて合成して戻す。音の形だけを比べる)。"""
    m = LOW[note]
    q = B.one_key(p, m)
    i = m - Q.LOWEST
    y, _ = C.render(q, C.press_events(p.velocity_m_s[1]), PRE + DUR[note], headroom=True)
    old = C.ANALYZE_S
    C.ANALYZE_S = DUR[note]
    try:
        R = summarize(C.partials([y], PRE, p.wg.f0_table[i], p.wg.B_table[i]), [y], PRE)
    finally:
        C.ANALYZE_S = old
    R["y"] = y
    return R


def group_T60(S, R):
    """倍音の群ごとに、log2(T60 合成 / 録音) の中央値(両方で測れた倍音だけ)。録音の倍音ごとの T60 はばらつくので中央値で比べる。"""
    out = {}
    for g, (a, b) in GROUPS.items():
        v = []
        for rs, rr in zip(S["rows"], R["rows"]):
            if a <= rs["n"] <= b and rr["ok"] and rs["ok"] and rs["T60_s"] and rr["T60_s"] and \
                    np.isfinite(rs["T60_s"]) and np.isfinite(rr["T60_s"]):
                v.append(math.log2(rs["T60_s"] / rr["T60_s"]))
        out[g] = float(np.median(v)) if v else None
    return out


def compare(S, R) -> dict:
    gt = group_T60(S, R)
    return dict(drop_err=[s - r for s, r in zip(S["bands"]["drop_db"], R["bands"]["drop_db"])],
                T60_log2=gt, t30p=S["t30p"], t30p_rec=R["t30p"],
                rel3_err={n: S["rel3"][n] - R["rel3"][n] for n in (1, 2, 3)})


# ====================================================================== 合わせ込みの道具

class Budget(Exception):
    pass


def fit_ls(fun, x0, lo, hi, step, max_trials=MAX_TRIALS):
    """最小二乗(scipy の least_squares、差分のヤコビアン)。差分の計算も含めて評価は max_trials 回まで。最良の値を返す。"""
    from scipy.optimize import least_squares
    trials = []

    def f(x):
        if len(trials) >= max_trials:
            raise Budget
        r, info = fun(np.asarray(x, float))
        r = np.asarray(r, float)
        trials.append(dict(x=[float(v) for v in x], cost=float(np.sum(r ** 2)), **info))
        log(f"  trial {len(trials)}: x {np.round(x, 4).tolist()} cost {trials[-1]['cost']:.3f}")
        return r
    try:
        least_squares(f, np.asarray(x0, float), bounds=(lo, hi), diff_step=step, x_scale=1.0, max_nfev=max_trials)
    except Budget:
        pass
    best = min(trials, key=lambda t: t["cost"])
    return best, trials


def set_decay(fit, i, G=None, T=None, E=None):
    d = fit.setdefault("decay", {})
    n = len(Q.load_spec(Q.SPEC88)[0]["decay"]["anchors_midi"])
    for key, v in (("G_log10", G), ("T60_log10", T), ("T60_exp_delta", E)):
        arr = d.setdefault(key, [0.0] * n)
        if v is not None:
            arr[i] = float(v)


def decay_residuals(S, R, note, with_n1=False):
    c = compare(S, R)
    r = [e / s for e, s in zip(c["drop_err"], BAND_SIGMA)]
    for g in ("n2-5", "n6-15", "n16-30") + (("n1",) if with_n1 else ()):
        v = c["T60_log2"][g]
        r.append(0.0 if v is None else v / (0.3 if g == "n1" else 0.5))
    tp, tr = c["t30p"] or DUR[note], c["t30p_rec"] or DUR[note]
    r.append(math.log2(tp / tr) / 0.3)
    return r, c


# ====================================================================== 1 弦の損失(A0・C2)

def _fix1_job(args):
    note, fit, with_G = args
    m = LOW[note]
    anchors = Q.load_spec(Q.SPEC88)[0]["decay"]["anchors_midi"]
    i = anchors.index(m)
    d = fit.get("decay", {})
    g0 = d.get("G_log10", [0.0] * 7)[i]
    t0 = d.get("T60_log10", [0.0] * 7)[i]
    e0 = d.get("T60_exp_delta", [0.0] * 7)[i]
    R = rec_metrics(note, Q.load_piano88_params(fit=fit))

    def fun(x):
        f = json.loads(json.dumps(fit))
        if with_G:
            set_decay(f, i, G=x[0], T=x[1], E=x[2])
        else:
            set_decay(f, i, T=x[0], E=x[1])
        S = syn_metrics(Q.load_piano88_params(fit=f), note)
        r, c = decay_residuals(S, R, note, with_n1=with_G)
        return r, dict(drop_err=[round(v, 2) for v in c["drop_err"]], T60_log2=c["T60_log2"], t30p=c["t30p"])
    if with_G:
        best, trials = fit_ls(fun, [g0, t0, e0], [-2.5, -3.0, -0.5], [1.0, 3.0, 2.5], 0.05)
    else:
        best, trials = fit_ls(fun, [t0, e0], [-3.0, -0.5], [3.0, 2.5], 0.05)
    return note, i, best, trials


def stage_fix1(fit):
    from multiprocessing import Pool
    with Pool(2) as pool:
        res = pool.map(_fix1_job, [(n, fit, False) for n in LOW])
    lg = {}
    for note, i, best, trials in res:
        set_decay(fit, i, T=best["x"][0], E=best["x"][1])
        lg[note] = dict(trials=len(trials), best=best, first=trials[0])
        log(f"fix1 {note}: {len(trials)} trials, T60 x10^{best['x'][0]:+.3f}, exp {best['x'][1]:+.3f}, cost {trials[0]['cost']:.2f} -> {best['cost']:.2f}")
    return lg


# ====================================================================== 2 響板の 60 Hz 未満の帯

def sub_response(fs, freqs_b, q, gains, s, freqs):
    """60 Hz 未満の帯だけの応答 [dB](gains は効きを掛けた後の dB)。"""
    p = SoundboardParams(enabled=True, freqs_hz=tuple(freqs_b), q=tuple(q), gains_db=tuple(g / s for g in gains), strength=s)
    return response_db(fs, p, np.asarray(freqs, float))


def stage_fix2(fit):
    """A0 の第 1・2 倍音(第 3〜30 倍音の和に対する大きさ)を録音に合わせる。帯の中心と Q は spec(A0 の第 1・2 倍音、Q 6)、
    高さ 2 つを合わせる: 合成して測った残り(合成 − 録音)を、そのまま高さから引く(1 回の合成 = 1 試行。帯が細く、
    もう一方の倍音への効きは小さいので、対角の反復で収まる)。"""
    sb = Q.load_spec(Q.SPEC88)[0]["soundboard"]
    fb, qb, glim = list(sb["sub_freqs"]), list(sb["sub_q"]), float(sb["sub_gain_limit"])
    p0 = Q.load_piano88_params(fit=fit)
    s = p0.soundboard.strength
    fC2 = p0.f1_table[LOW["C2"] - Q.LOWEST]
    R = rec_metrics("A0", p0)
    RC = rec_metrics("C2", p0)
    S0 = syn_metrics(p0, "A0")
    SC0 = syn_metrics(p0, "C2")
    g = -np.array([S0["rel3"][n] - R["rel3"][n] for n in (1, 2)])     # はじめ: 必要な下げ
    trials, best = [], None
    for it in range(MAX_TRIALS):
        g = np.clip(g, -glim, 0.0)
        f = json.loads(json.dumps(fit))
        f["soundboard_sub_db"] = [float(v) for v in g]
        p = Q.load_piano88_params(fit=f)
        S = syn_metrics(p, "A0")
        SC = syn_metrics(p, "C2")
        err = np.array([S["rel3"][n] - R["rel3"][n] for n in (1, 2)])
        resp = sub_response(FS, fb, qb, g, s, fb + [fC2, 3 * fb[0], 262.0, 523.0])
        t = dict(gain_db=g.round(3).tolist(), err_n1_n2_db=err.round(2).tolist(),
                 A0_n3_err_db=round(S["rel3"][3] - R["rel3"][3], 2),
                 C2_n1_err_db=round(SC["rel3"][1] - RC["rel3"][1], 2), C2_n1_err_db_before=round(SC0["rel3"][1] - RC["rel3"][1], 2),
                 resp_db_at=dict(zip(["A0n1", "A0n2", "C2n1", "A0n3", "262Hz", "523Hz"], [round(float(v), 4) for v in resp])))
        trials.append(t)
        log(f"  fix2 trial {it + 1}: {t}")
        cost = float(np.sum(err ** 2))
        if best is None or cost < best[0]:
            best = (cost, f["soundboard_sub_db"], t)
        if np.max(np.abs(err)) < 0.5:
            break
        g = g - err
    fit["soundboard_sub_db"] = best[1]
    return dict(trials=len(trials), best=best[2], all=trials)


# ====================================================================== 3 C2 のハンマー(倍音の傾きを足す)

def slope_meas(p, m, note, v_idx, tag):
    y = B.render88(B.meas(p), m, p.velocity_m_s[v_idx], 2.0)
    path = B.SYN / f"e2d_{tag}_{note}v{B.LAYERS[v_idx]}.wav"
    B.write_stereo(path, (y / (np.abs(y).max() + 1e-12) * 0.3).astype(np.float32))
    r = E2.analyze_file((str(path), note, B.LAYERS[v_idx], False))
    f = B.features(y)
    return r["slope_all_db_oct"], f["peak_dbfs"], f["centroid_hz"]


def stage_fix3(fit):
    note, m = "C2", LOW["C2"]
    E = Q.load_e2a()["notes"][note]["velocity"]
    rec_sl = E["slope_all_db_oct_v4_8_12_16"]
    bf = B.c4_brightness_factor(fit)
    want_c = E["centroid_ratio_v16_v4"] * bf
    want_r = E["peak_range_v4_v16_db"]
    h = fit["hammer"]
    j = h["midi"].index(m)
    x0 = [math.log(h["force_at_1mm"][j]), h["p"][j], h["vel_exp"][j]]
    F_part2 = Q.load_spec(Q.SPEC88)[0]["hammer"]["force_at_1mm"][1]

    def fun(x):
        f = json.loads(json.dumps(fit))
        f["hammer"]["force_at_1mm"][j] = float(math.exp(x[0]))
        f["hammer"]["p"][j] = float(x[1])
        f["hammer"]["vel_exp"][j] = float(x[2])
        p = Q.load_piano88_params(fit=f)
        res = [slope_meas(p, m, note, k, "fix3") for k in range(4)]
        sl = [r[0] for r in res]
        rng = res[3][1] - res[0][1]
        cr = res[3][2] / res[0][2]
        r = [(rng - want_r) / 1.0, math.log(cr / want_c) / 0.05] + [(a - b) / 1.5 for a, b in zip(sl, rec_sl)]
        return r, dict(range_db=round(rng, 2), cen_ratio=round(cr, 3), slope=[round(v, 2) for v in sl])
    best, trials = fit_ls(fun, x0, [math.log(F_part2 / 3), 1.8, -1.0], [math.log(F_part2 * 3), 4.5, 1.5], 0.03)
    h["force_at_1mm"][j] = float(math.exp(best["x"][0]))
    h["p"][j] = float(best["x"][1])
    h["vel_exp"][j] = float(best["x"][2])
    return dict(trials=len(trials), best=best, first=trials[0], target=dict(range_db=want_r, cen_ratio=want_c,
                                                                              slope_rec=rec_sl, c4_brightness_factor=bf))


# ====================================================================== 4 C2 の駒の G

def stage_fix4(fit):
    note, i, best, trials = _fix1_job(("C2", fit, True))
    set_decay(fit, i, G=best["x"][0], T=best["x"][1], E=best["x"][2])
    return dict(C2=dict(trials=len(trials), best=best, first=trials[0]))


# ====================================================================== 仕上げ(音高・鍵ごとの音量)

def _level_job0(args):
    """鍵 m の v8・v16 のピーク(リミッターなし)。雑音の音域ごとの倍率は 0 で測る(下の stage_final の説明)。"""
    m, fit = args
    p = B.meas(Q.load_piano88_params(fit=fit, **zero_noise_offset()))
    return m, (B.features(B.render88(p, m, p.velocity_m_s[1], 0.4))["peak_dbfs"] - B.MEAS_DB,
               B.features(B.render88(p, m, p.velocity_m_s[3], 0.4))["peak_dbfs"] - B.MEAS_DB)


def stage_final(fit):
    """音高の補正は E2b の pitch(2 回)と同じ。鍵ごとの音量 level は直した鍵(C4 より下)だけ合わせ直す:
      - C4 より下: E2b の level と同じ決まり(v8 のピークを録音の曲線に)。ただし雑音の音域ごとの倍率は 0 で測る。
        なぜ: ピークには打弦の雑音も入る。−12 dB にした雑音で下がったピークを弦の音量で埋めると、弦が E2b より大きくなる
        (初めの版で C6 の弦が +7 dB になり、E2b のテストの 30 dB 時間が外れた)。人間が聞いて決めたのは「E2b の弦 + 雑音 −12 dB」
      - C4〜C5: 0(13 鍵と同じ)。C5 より上: E2b の値のまま(弦を変えていない。切り詰めた後の値も)
      上限の切り詰めは E2b の master と同じ(1 音の v16 のピークが −1 dBFS を超える分。雑音の倍率を入れた実際の音で測る)。
      全体の音量 master_offset_db は E2b の値のまま(C4〜C5 の値を変えないため)。"""
    from multiprocessing import Pool
    e2b = load_yaml(FIT_E2B)
    master = float(e2b["master_offset_db"])
    t = time.time()
    fit = B.fit_pitch(fit)
    E = Q.load_e2a()
    lv = np.array(e2b["level_db_unclamped"], float)
    fit["master_offset_db"] = master
    fit["level_db"] = lv.tolist()
    low = [m for m in range(Q.LOWEST, Q.C4C5[0])]
    with Pool(8) as pool:
        res = {m: v[0] for m, v in pool.map(_level_job0, [(m, fit) for m in low + [Q.C4C5[0]]])}
    for m in low:
        want = res[Q.C4C5[0]] + float(B._peak_curve(E, [m])[0] - B._peak_curve(E, [Q.C4C5[0]])[0])
        lv[m - Q.LOWEST] += want - res[m]
    fit["level_db_unclamped"] = lv.tolist()
    fit["level_db"] = lv.tolist()
    with Pool(8) as pool:
        res = dict(pool.map(B._level_job, [(m, fit) for m in range(Q.LOWEST, Q.LOWEST + Q.N88)]))
    clamp = []
    for m, (_, pk16) in sorted(res.items()):
        over = 0.0 if Q.C4C5[0] <= m <= Q.C4C5[1] else max(0.0, pk16 + 1.0 + 0.2)
        fit["level_db"][m - Q.LOWEST] = float(lv[m - Q.LOWEST] - over)
        if m > Q.C4C5[1]:      # C5 より上は切り詰めた後の値も E2b のまま(雑音を下げてピークが下がるだけなので、上限は超えない)
            over = float(lv[m - Q.LOWEST] - e2b["level_db"][m - Q.LOWEST])
            fit["level_db"][m - Q.LOWEST] = float(e2b["level_db"][m - Q.LOWEST])
            assert pk16 - over <= -1.0 + 1e-6, (m, pk16, over)
        clamp.append(round(-over, 2))
    fit["log"]["master"] = dict(master_offset_db=master, note="E2d: E2b の値のまま", keys_clamped=sum(c < 0 for c in clamp),
                                level_clamp_db=clamp)
    d = np.array(fit["level_db"]) - np.array(e2b["level_db"])
    lg = dict(time_s=round(time.time() - t, 1), pitch=fit["log"]["pitch"],
              level_change_vs_e2b_db=dict(low_min=round(float(d[:39].min()), 2), low_max=round(float(d[:39].max()), 2),
                                          c4c5_max_abs=round(float(np.abs(d[39:52]).max()), 3),
                                          high_max_abs=round(float(np.abs(d[52:]).max()), 3)))
    return fit, lg


# ====================================================================== 確かめ(E2a の方法)

def _check_job(args):
    note, which = args
    p = params_e2b() if which == "E2b" else Q.load_piano88_params()
    return note, which, B.decay_measure(p, note, tag=f"chk{which}")


def stage_check():
    from multiprocessing import Pool
    T = B.targets()
    with Pool(4) as pool:
        res = pool.map(_check_job, [(n, w) for n in LOW for w in ("E2b", "E2d")])
    out = {}
    for note, w, r in res:
        out.setdefault(note, {})[w] = r
        out[note]["target"] = dict(t30=T[note]["t30"], late=T[note]["late"])
    return out


# ====================================================================== 出力

def stage_states():
    """step WAV の 7 つの状態の値(録音のほか)。"""
    st = [("E2b", params_e2b()),
          ("+雑音 −12 dB", Q.load_piano88_params(fit=load_yaml(FIT_E2B)))]
    for k, name in (("fix1", "+直し 1(弦の損失)"), ("fix2", "+直し 2(60 Hz 未満の帯)"), ("fix3", "+直し 3(C2 のハンマー)")):
        st.append((name, Q.load_piano88_params(fit=load_yaml(OUT / f"fit_after_{k}.yaml"))))
    st.append(("+直し 4(C2 の G。不採用の候補)", Q.load_piano88_params(fit=load_yaml(OUT / "fit_after_fix4.yaml"))))
    st.append(("E2d(直し 1〜3 + 音高・音量の仕上げ)", Q.load_piano88_params()))
    return st


def fade(z, s=0.03):
    return C.fade(z, s)


def write_step(note, states, seg=4.0, gap=1.0):
    m = LOW[note]
    x, on = C.rec_v8(note)
    a = max(0, int((on - PRE) * FS))
    rec = x.mean(axis=1)[a:a + int(seg * FS)]
    segs = []
    ref = None
    for name, p in states:
        q = B.one_key(p, m)
        y, _ = C.render(q, C.press_events(p.velocity_m_s[1]), seg)
        if ref is None:
            ref = C.rms1(y)
        g = ref / max(C.rms1(y), 1e-12)
        segs.append((name, y * g, 20 * math.log10(g)))
    g = ref / C.rms1(rec)
    segs.insert(0, ("録音 v8", rec * g, 20 * math.log10(g)))
    norm = min(1.0, 0.89 / max(np.abs(s[1]).max() for s in segs))
    out, rows, t = [], [], 0.0
    for name, z, gdb in segs:
        out += [fade(z) * norm, np.zeros(int(gap * FS))]
        rows.append(dict(start_s=round(t, 2), end_s=round(t + seg, 2), name=name, gain_db=round(gdb, 2)))
        t += seg + gap
    write_wav24(OUT / f"step_{note}.wav", np.concatenate(out).astype(np.float32))
    return dict(file=f"step_{note}.wav", file_gain_db=round(20 * math.log10(norm), 2), rows=rows)


LOW_NOISE_STEPS = (0.0, -6.0, -12.0, -18.0, None)


def low_offset_weight(m):
    """低音の雑音の倍率の重み(spec のアンカー: C3 から下 1、C3 → C4 で 1 → 0)。"""
    sn = Q.load_spec(Q.SPEC88)[0]["strike_noise"]
    xs, ys = sn["range_offset_anchors_midi"], sn["range_offset"]
    lowv = ys[0]
    return float(np.interp(m, xs[:3], ys[:3]) / lowv) if m <= xs[2] else 0.0


def write_noise_low(seg=3.0, gap=0.5, rel=2.2):
    p = Q.load_piano88_params()
    rows, out, t = [], [], 0.0
    for note in ("A0", "C2", "F#3"):
        m = B.midi_of(note)
        q = B.one_key(p, m)
        w = low_offset_weight(m)
        for L in LOW_NOISE_STEPS:
            if L is None:
                qq = replace(q, strike_noise=StrikeNoiseParams(), mech=MechanismParams())
                eff = None
            else:
                eff = L * w
                qq = replace(q, noise_mech_offset_db_k=(eff,))
            y, _ = C.render(qq, V.table_events(0, PRE, PRE + rel, v=p.velocity_m_s[1]), seg)
            out += [fade(y), np.zeros(int(gap * FS))]
            rows.append(dict(start_s=round(t, 2), end_s=round(t + seg, 2), note=note, low_db=L, applied_db=eff))
            t += seg + gap
    y = np.concatenate(out)
    write_wav24(OUT / "noise_low.wav", y.astype(np.float32))
    return dict(file="noise_low.wav", rows=rows, release_s=rel)


COMPARE_NOTES = ("A0", "C1", "D#1", "F#1", "C2", "F#2", "C3", "F#3")


def write_compare(L=3.5):
    """録音と合成の交互(音ごとに 1 つの倍率: v16 の 0〜1 s の RMS を録音と同じに。E2b の compare.wav と同じ決まり)。"""
    from harpsichord_a0 import detect_onset, load
    p = Q.load_piano88_params()
    seg, rows, t = [], [], 0.0
    gap = np.zeros(int(0.4 * FS))
    for note in COMPARE_NOTES:
        m = B.midi_of(note)
        ys, xs = {}, {}
        for v in (8, 16):
            x, sr, _ = load(B.rec_path(note, v))
            xm = x.mean(axis=1)
            on, _ = detect_onset(xm, sr)
            a = max(0, int((on - 0.02) * sr))
            xs[v] = xm[a:a + int(L * sr)]
            ys[v] = B.render88(p, m, p.velocity_m_s[B.LAYERS.index(v)], L + 0.03, hold=L - 0.3)[int(0.03 * FS):].astype(float)
        rms = lambda z: np.sqrt(np.mean(z[:int(1.0 * FS)] ** 2))     # noqa: E731
        g = rms(xs[16]) / rms(ys[16])
        for v in (8, 16):
            for kind, z in (("録音", xs[v]), ("合成", ys[v] * g)):
                seg += [z, gap]
                rows.append(dict(start_s=round(t, 2), note=note, v=v, kind=kind))
                t += len(z) / FS + 0.4
    y = np.concatenate(seg)
    y = y / max(1.0, np.abs(y).max() / 0.89)
    write_wav24(OUT / "compare.wav", y.astype(np.float32))
    return dict(file="compare.wav", rows=rows)


def write_scale(dt=0.6):
    from src.render import audio_export as A
    p = Q.load_piano88_params()
    ev = []
    keys = list(range(21, 61))
    for j, m in enumerate(keys):
        t = 0.3 + dt * j
        ev += V.table_events(m - Q.LOWEST, t, t + dt, v=p.velocity_m_s[1])
    dur = 0.3 + dt * len(keys) + 2.5
    y = A.render(ev, dur, params=p)
    A.write_wav24(OUT / "scale_low.wav", y)
    return dict(file="scale_low.wav", start_s=0.3, step_s=dt, notes="A0〜C4(40 音)", peak_dbfs=round(float(20 * np.log10(np.abs(y).max())), 2))


def plot_partials(D):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Hiragino Sans", "sans-serif"]
    fig, ax = plt.subplots(2, 2, figsize=(14, 9))
    for c, note in enumerate(LOW):
        for key, lab, sty in (("rec", "録音 v8", "o-"), ("E2b", "E2b", "s--"), ("E2d", "E2d", "^-")):
            rows = D[note][key]["rows"]
            n = np.array([r["n"] for r in rows])
            ok = np.array([r["ok"] for r in rows])
            rl = D[note][key]["rel3"]
            ax[0, c].plot(n, np.where(ok, [rl[k] for k in n], np.nan), sty, ms=4, label=lab)
            T = np.array([r["T60_s"] if r["T60_s"] and np.isfinite(r["T60_s"]) else np.nan for r in rows])
            ax[1, c].semilogy(n, np.where(ok, T, np.nan), sty, ms=4, label=lab)
        ax[0, c].set_title(f"{note}: 倍音の大きさ(0.05〜0.3 s、第 3〜30 倍音の和に対する dB)")
        ax[1, c].set_title(f"{note}: 倍音ごとの T60 [s]")
        for r in range(2):
            ax[r, c].set_xlabel("倍音の番号")
            ax[r, c].grid(alpha=0.3)
            ax[r, c].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "e2d_partials.png", dpi=100)
    plt.close(fig)


def measure_all():
    """A0・C2 の録音・E2b・E2d の測り(グラフ・表・テスト 1 で使う)。"""
    pb = params_e2b()
    pd = Q.load_piano88_params()
    D = {}
    for note in LOW:
        R = rec_metrics(note, pd)
        D[note] = dict(rec=R, E2b=syn_metrics(pb, note), E2d=syn_metrics(pd, note))
    return D


def table_low(D) -> dict:
    """E2b → E2d の変化(帯ごとの減衰の差・倍音 1〜3 の大きさの差・T60 の群の比)。左右の差(録音の測りのばらつきの目安)も。"""
    out = {}
    for note, d in D.items():
        R = d["rec"]
        o = dict(rec_drop=R["bands"]["drop_db"], rec_rel3={n: R["rel3"][n] for n in (1, 2, 3)},
                 lr_drop_diff=[abs(a - b) for a, b in zip(R["ch"][0]["bands"]["drop_db"], R["ch"][1]["bands"]["drop_db"])],
                 lr_rel3_diff={n: abs(R["ch"][0]["rel3"][n] - R["ch"][1]["rel3"][n]) for n in (1, 2, 3)},
                 t30p_rec=R["t30p"])
        for k in ("E2b", "E2d"):
            c = compare(d[k], R)
            o[k] = dict(drop=d[k]["bands"]["drop_db"], drop_err=c["drop_err"], rel3={n: d[k]["rel3"][n] for n in (1, 2, 3)},
                        rel3_err=c["rel3_err"], T60_log2=c["T60_log2"], t30p=c["t30p"])
        out[note] = o
    return out


def clean(x):
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items() if k not in ("y", "env")}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else round(float(x), 5)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.ndarray):
        return clean(x.tolist())
    return x


def stage_out():
    t0 = time.time()
    D = measure_all()
    plot_partials(D)
    T = table_low(D)
    states = stage_states()
    W = {n: write_step(n, states) for n in LOW}
    W["noise_low"] = write_noise_low()
    W["compare"] = write_compare()
    W["scale"] = write_scale()
    json.dump(clean(dict(table=T, wavs=W, rows={n: {k: D[n][k]["rows"] for k in ("rec", "E2b", "E2d")} for n in D})),
              open(OUT / "e2d_out.json", "w"), indent=1, ensure_ascii=False)
    log(f"out done in {time.time() - t0:.0f} s")
    return T, W


# ====================================================================== summary.txt

def f1(x, k=1):
    return "-" if x is None else f"{x:+.{k}f}"


def stage_summary():
    import piano_e2c as C_
    O = json.load(open(OUT / "e2d_out.json", encoding="utf-8"))
    CK = json.load(open(OUT / "e2d_check.json", encoding="utf-8")) if (OUT / "e2d_check.json").exists() else {}
    fit = B.load_fit()
    lg = fit["log"]["e2d"]
    e2b = load_yaml(FIT_E2B)
    an = Q.load_spec(Q.SPEC88)[0]["decay"]["anchors_midi"]
    L = ["E2d: 88 鍵の低音の直しと、打弦の雑音の音域ごとの大きさ(analysis/piano_e2d.py)", ""]
    L += ["== 直しごとの値(spec/audio/piano88_fit.yaml。試行は 1 つの直しにつき 20 回まで)",
          "| 直し | 音 | 値(E2b → E2d) | 試行 | 誤差の和(はじめ → 最良) |", "|---|---|---|---|---|"]
    d0, d1 = e2b["decay"], fit["decay"]
    for note in ("A0", "C2"):
        i = an.index(LOW[note])
        b = lg["fix1"][note]
        L.append(f"| 1 弦の損失 | {note} | T60_1k の倍率 log10 {d0['T60_log10'][i]:+.3f} → {b['best']['x'][0]:+.3f}、傾きの差 0 → "
                 f"{b['best']['x'][1]:+.3f}(傾き {0.55 + b['best']['x'][1]:.3f}) | {b['trials']} | {b['first']['cost']:.1f} → {b['best']['cost']:.1f} |")
    b = lg["fix2"]
    L.append(f"| 2 60 Hz 未満の帯 | A0 | 27.1 Hz {b['best']['gain_db'][0]:+.2f} dB、54.2 Hz {b['best']['gain_db'][1]:+.2f} dB(Q 6) | "
             f"{b['trials']} | 第 1・2 倍音の誤差 {b['all'][0]['err_n1_n2_db']} → {b['best']['err_n1_n2_db']} dB |")
    b = lg["fix3"]
    h0 = e2b["hammer"]
    j = h0["midi"].index(36)
    L.append(f"| 3 ハンマー | C2 | F1 {h0['force_at_1mm'][j]:.1f} → {math.exp(b['best']['x'][0]):.1f} N、p {h0['p'][j]:.3f} → "
             f"{b['best']['x'][1]:.3f}、γ {h0['vel_exp'][j]:.3f} → {b['best']['x'][2]:.3f} | {b['trials']} | "
             f"{b['first']['cost']:.1f} → {b['best']['cost']:.1f} |")
    b = lg["fix4"]["C2"]
    i = an.index(36)
    L.append(f"| 4 駒の G | C2 | G の倍率 log10 {d0['G_log10'][i]:+.3f} → {b['best']['x'][0]:+.3f}、T60_1k {lg['fix1']['C2']['best']['x'][0]:+.3f} → "
             f"{b['best']['x'][1]:+.3f}、傾きの差 → {b['best']['x'][2]:+.3f} | {b['trials']} | {b['first']['cost']:.1f} → {b['best']['cost']:.1f} |")
    b = lg["fix3"]
    L += ["", f"直し 3 の目標: 音量の差 {b['target']['range_db']} dB、明るさの比 {b['target']['cen_ratio']:.3f}、"
          f"倍音の傾き(録音 v4・v8・v12・v16){b['target']['slope_rec']} dB/oct",
          f"  はじめ: 差 {b['first']['range_db']}、比 {b['first']['cen_ratio']}、傾き {b['first']['slope']}",
          f"  最良:   差 {b['best']['range_db']}、比 {b['best']['cen_ratio']}、傾き {b['best']['slope']}"]
    p = Q.load_piano88_params()
    for note in ("A0", "C2"):
        k = LOW[note] - Q.LOWEST
        L.append(f"{note} の値(E2d): T60_1k {p.T60_1k_k[k]:.3g} s、傾き {p.T60_exp_k[k]:.3f}、G {p.G_k[k]:.3g}"
                 f"(C4 の {p.G_k[k] / p.G_k[60 - 21]:.2f} 倍)")
    L += ["", "== A0・C2: E2b → E2d(録音 v8 との差。合成 − 録音)"]
    L.append("| 音 | 量 | " + " | ".join(f"{a}〜{b_} Hz" for a, b_ in C_.BANDS) + " |")
    L.append("|---|---|" + "---|" * len(C_.BANDS))
    T = O["table"]
    for note, o in T.items():
        L.append(f"| {note} | 録音の下がった量 dB | " + " | ".join(f"{v:.1f}" for v in o["rec_drop"]) + " |")
        L.append(f"| {note} | 左右の差 dB | " + " | ".join(f"{v:.1f}" for v in o["lr_drop_diff"]) + " |")
        for k in ("E2b", "E2d"):
            L.append(f"| {note} | {k} の誤差 dB | " + " | ".join(f1(v) for v in o[k]["drop_err"]) + " |")
    L += ["", "| 音 | 倍音 | 録音 dB | 左右の差 | E2b の誤差 | E2d の誤差 |", "|---|---|---|---|---|---|"]
    for note, o in T.items():
        for n in ("1", "2", "3"):
            L.append(f"| {note} | {n} | {o['rec_rel3'][n]:.1f} | {o['lr_rel3_diff'][n]:.1f} | {f1(o['E2b']['rel3_err'][n])} | "
                     f"{f1(o['E2d']['rel3_err'][n])} |")
    L += ["(倍音の大きさは 0.05〜0.3 s、第 3〜30 倍音の和に対する dB)", "",
          "| 音 | T60 の比 log2(合成/録音)の中央値 | E2b | E2d |", "|---|---|---|---|"]
    for note, o in T.items():
        for g in GROUPS:
            L.append(f"| {note} | {g} | {f1(o['E2b']['T60_log2'][g], 2)} | {f1(o['E2d']['T60_log2'][g], 2)} |")
    L += ["", "| 音 | 30 dB 時間の目安(倍音 1〜6、v8)s | 録音 | E2b | E2d |", "|---|---|---|---|---|"]
    for note, o in T.items():
        L.append(f"| {note} | | {o['t30p_rec']:.2f} | {o['E2b']['t30p']:.2f} | {o['E2d']['t30p']:.2f} |")
    if CK:
        L += ["", "== E2a の方法(v12、録音と同じピーク。E2b のテストと同じ)", "| 音 | 量 | 目標 | E2b | E2d | 許容(log2) |",
              "|---|---|---|---|---|---|"]
        for note, c in CK.items():  # C2 の E2d は直し 3 の後(別に測った値)。直し 4(不採用)は E2d_fix4_rejected
            for k, tol in (("t30", V.TOL["t30_log2"]), ("late", V.TOL["late_log2"])):
                t = c["target"][k]
                vb, vd = c["E2b"][k], c["E2d"][k]
                L.append(f"| {note} | {k} | {t:.2f} | {vb:.2f}({math.log2(vb / t):+.2f}) | {vd:.2f}({math.log2(vd / t):+.2f}) | ±{tol} |")
    W = O["wavs"]
    L += ["", "== WAV の中の順と時刻"]
    for note in ("A0", "C2"):
        w = W[note]
        L += [f"-- {w['file']}(各 4 s、間に 1 s の無音。0〜1 s の RMS を E2b にそろえ、その倍率を書く。ファイル全体の倍率 "
              f"{w['file_gain_db']} dB。v8、C4 300 gf の物理の表のイベント、離さない)", "| 開始 s | 終わり s | 中身 | そろえた倍率 dB |", "|---|---|---|---|"]
        L += [f"| {r['start_s']} | {r['end_s']} | {r['name']} | {r['gain_db']} |" for r in w["rows"]]
    w = W["noise_low"]
    L += ["", f"-- {w['file']}(各 3 s、間に 0.5 s。{w['release_s']} s で離す。直しを全部入れた音。そろえなし)",
          "低音の倍率 = spec の C3 から下の値(下の「低音の値」)。F#3 は C3 → C4 のつなぎの中なので、その半分が掛かる(「掛けた値」)",
          "| 開始 s | 終わり s | 音 | 低音の値 dB | 掛けた値 dB |", "|---|---|---|---|---|"]
    L += [f"| {r['start_s']} | {r['end_s']} | {r['note']} | {'なし' if r['low_db'] is None else r['low_db']} | "
          f"{'雑音・機構音なし' if r['applied_db'] is None else round(r['applied_db'], 1)} |" for r in w["rows"]]
    w = W["compare"]
    L += ["", f"-- {w['file']}(各 3.5 s、間に 0.4 s。音ごとに v16 の 0〜1 s の RMS を録音にそろえた 1 つの倍率。順: 録音 v8 → 合成 v8 → 録音 v16 → 合成 v16)",
          "| 開始 s | 音 | 強さ | 中身 |", "|---|---|---|---|"]
    L += [f"| {r['start_s']} | {r['note']} | v{r['v']} | {r['kind']} |" for r in w["rows"]]
    w = W["scale"]
    L += ["", f"-- {w['file']}: {w['notes']}、{w['start_s']} s から {w['step_s']} s おき(押して {w['step_s']} s で離す)、v8、ピーク {w['peak_dbfs']} dBFS"]
    (OUT / "summary.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    log("\n".join(L))


# ====================================================================== main

def run_stage(name):
    fit = B.load_fit()
    t = time.time()
    if name == "final":
        fit, lg = stage_final(fit)
    else:
        lg = {"fix1": stage_fix1, "fix2": stage_fix2, "fix3": stage_fix3, "fix4": stage_fix4}[name](fit)
    lg = clean(lg)
    fit.setdefault("log", {}).setdefault("e2d", {})[name] = dict(lg, time_s=round(time.time() - t, 1))
    B.save_fit(fit)
    (OUT / f"fit_after_{name}.yaml").write_text(Q.FIT88.read_text(encoding="utf-8"), encoding="utf-8")
    log(f"== {name} done in {time.time() - t:.0f} s")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["fix1", "fix2", "fix3", "fix4", "final", "check", "out", "summary"], required=True)
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    if a.stage == "check":
        r = stage_check()
        json.dump(clean(r), open(OUT / "e2d_check.json", "w"), indent=1, ensure_ascii=False)
        log(json.dumps(clean(r), ensure_ascii=False))
    elif a.stage == "out":
        stage_out()
    elif a.stage == "summary":
        stage_summary()
    else:
        run_stage(a.stage)


if __name__ == "__main__":
    main()
