"""E2b の確かめ(analysis/piano_e2b.py --verify / --wavs から呼ぶ)。出力は tests/output/e2b/。

verify():
  1 音高: 88 鍵を v8 の速さで 3.2 s 鳴らし、第 1 倍音(PA0 と同じ長い FFT の山)を目標と比べる。
          C4〜C5 以外 = 3 次の曲線、C4〜C5 = PA0 の目標(13 鍵と同じ。曲線との差も出す)
  2 30 音 × v4・v8・v12・v16 を録音と同じ長さで合成し、E2a と同じ方法(piano_e2a.analyze_file + note_summary)で測る
     → B(A0〜D#1 は B_low)・30 dB 下がる時間・あとの T60・強さ(ピークの差・重心の比)を目標と比べる
  3 ダンパー: 離すと止まる鍵 / 止まらない鍵 / ペダル
  4 13 鍵(演奏モード)と 88 鍵の C4〜C5 の差(dB)
  グラフ 2 枚、summary.txt、e2b_results.json
wavs(): scale.wav・compare.wav・demo.wav(24 bit、48 kHz)
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import yaml

import piano_e2a as E2
import piano_e2b as B
from src.audio import piano88 as Q
from src.audio.waveguide import midi_name
from src.events.types import Event, EventKind as K

OUT = B.OUT
NOTES = E2.NOTES
# 許容の幅(仮置き。理由は summary.txt と tests/test_e2b_piano88.py に書く)
TOL = {"B_log2": 0.5, "t30_log2": 0.585, "late_log2": 1.0}


def log(*a):
    print(*a, flush=True)


# ====================================================================== 1 音高

def _pitch88(m):
    p = Q.load_piano88_params()
    y = B.render88(p, m, p.velocity_m_s[1], 3.2)
    f = B.measure_f1(y, p.f1_table[m - Q.LOWEST])
    return m, f


def pitch_table() -> list[dict]:
    E = Q.load_e2a()
    from src.audio.piano_unison import load_unison_params, unison_key_tables
    from src.physics.units import load_spec
    si, _ = load_spec(Q.UNISON_SPEC)
    pt = si["pitch"]
    pa0_cents = np.interp(np.arange(13), pt["measured_keys"], pt["measured_cents"])     # 13 鍵の目標(補正の前)
    with Pool(8) as pool:
        res = dict(pool.map(_pitch88, range(Q.LOWEST, Q.LOWEST + Q.N88)))
    rows = []
    for m in range(Q.LOWEST, Q.LOWEST + Q.N88):
        f_curve = float(Q.target_f1(E, [m])[0])
        in13 = Q.C4C5[0] <= m <= Q.C4C5[1]
        f_t = 440.0 * 2 ** ((m - 69) / 12) * 2 ** (pa0_cents[m - 60] / 1200) if in13 else f_curve
        rows.append(dict(midi=m, name=midi_name(m), f1=res[m], target=f_t,
                         dev_cents=1200 * math.log2(res[m] / f_t), dev_curve_cents=1200 * math.log2(res[m] / f_curve),
                         target_kind="PA0" if in13 else "curve"))
    return rows


# ====================================================================== 2 30 音 × 4 段階

def _note_job(args):
    note, v = args
    p = Q.load_piano88_params()
    m = B.midi_of(note)
    i = B.LAYERS.index(v)
    dur = B.rec_duration(note, v)
    y = B.render88(p, m, p.velocity_m_s[i], dur + B.PRE_S)       # 実際の出力(リミッターあり)
    r = B.analyze_at_rec_level(y, note, v, "verify")              # 録音と同じピークで測り、ピークは元に戻す
    r.pop("_tracks", None)
    return r


def notes_table() -> dict:
    jobs = [(n, v) for n in NOTES for v in B.LAYERS]
    jobs.sort(key=lambda j: B.midi_of(j[0]))          # 低い音(長い)から
    with Pool(8) as pool:
        R = pool.map(_note_job, jobs)
    S = {}
    for n in NOTES:
        S[n] = E2.note_summary([r for r in R if r["note"] == n])
    return S


def compare_rows(S: dict) -> list[dict]:
    E = Q.load_e2a()
    T = B.targets(E)
    sp = Q.load_spec(Q.SPEC88)[0]
    rows = []
    for n in NOTES:
        s, t = S[n], T[n]
        m = t["midi"]
        low = m <= sp["inharmonicity"]["low_B_up_to_midi"]
        Bs = s["B_low"] if low else s["B"]
        late = (s.get("pa2") or {}).get("T60_late_raw_s")
        v = s["velocity"]
        pk = v["peak_dbfs"]
        cen = v["centroid_hz"]
        rows.append(dict(
            note=n, midi=m, B_kind="B_low" if low else "B", B_syn=Bs, B_tgt=t["B"],
            B_log2=None if not Bs else math.log2(Bs / t["B"]),
            t30_syn=s["t30_sum_s"], t30_tgt=t["t30"], t30_log2=None if not s["t30_sum_s"] else math.log2(s["t30_sum_s"] / t["t30"]),
            late_syn=late, late_tgt=t["late"], late_log2=None if not late else math.log2(late / t["late"]),
            range_syn=v["peak_range_v4_v16_db"], range_tgt=t["range_db"], cen_syn=v["centroid_ratio_v16_v4"],
            cen_tgt=t["cen_ratio"], peaks=pk, cens=cen,
            louder=bool(all(np.diff([x for x in pk]) > 0)), brighter=bool(all(np.diff([x for x in cen]) > 0)),
            f1_syn=s["f1_hz"]))
    return rows


# ====================================================================== 3 ダンパー

def damper_check(keys=(21, 48, 60, 84, 90, 91, 100, 108)) -> list[dict]:
    """1 鍵(v8): 打って 0.5 s 後に damper_touch(離す)。離した後 0.2〜0.4 s の RMS を、離さない(押したまま)ときの同じ区間と比べる [dB]
    (高音は自然の減衰が速いので、押したままの音を基準にする)。
    ペダル: ペダルを踏んだまま離す(damper_touch は出ない。物理のイベントと同じ)→ 押したままと同じ。1.2 s にペダルを離す
    (damper_touch)→ その後 0.2〜0.4 s を押したままと比べる。"""
    p = Q.load_piano88_params()
    out = []
    v = p.velocity_m_s[1]
    for m in keys:
        q = B.one_key(p, m)
        st = [Event(K.DAMPER_LIFT, 0.04, 0.0, 0, 0, {}), Event(K.HAMMER_STRIKE, 0.05, 0.0, 0, 0, dict(velocity=v))]
        hold = B._render(q, st, 1.8).astype(float)
        rel = B._render(q, st + [Event(K.DAMPER_TOUCH, 0.55, 0.0, 0, 0, {})], 1.8).astype(float)
        ped = B._render(q, [Event(K.PEDAL_DOWN, 0.02, 0.0, 0, 0, {})] + st +
                        [Event(K.PEDAL_UP, 1.2, 0.0, 0, 0, {}), Event(K.DAMPER_TOUCH, 1.2, 0.0, 0, 0, {})], 1.8).astype(float)
        r = lambda y, a, b: 10 * np.log10(np.mean(y[int(a * B.FS):int(b * B.FS)] ** 2) + 1e-30)   # noqa: E731
        out.append(dict(midi=m, has_damper=bool(p.damper_k[m - Q.LOWEST]),
                        release_vs_hold_db=float(r(rel, 0.75, 0.95) - r(hold, 0.75, 0.95)),
                        pedal_held_vs_hold_db=float(r(ped, 0.75, 0.95) - r(hold, 0.75, 0.95)),
                        pedal_up_vs_hold_db=float(r(ped, 1.4, 1.6) - r(hold, 1.4, 1.6))))
    return out


# ====================================================================== 4 13 鍵と 88 鍵の C4〜C5

def c4c5_diff() -> list[dict]:
    """同じ打弦(v8・v16)を 13 鍵の音源と 88 鍵の音源で鳴らし、0.05〜1 s の RMS と、1/3 オクターブの差(最大)を比べる。"""
    from src.audio.piano_preset import load_with_preset
    base = load_with_preset(None)
    p = Q.load_piano88_params()
    out = []
    for m in (60, 64, 67, 72):
        for vi in (1, 3):
            v = p.velocity_m_s[vi]
            q13 = replace(base, wg=replace(base.wg, n_keys=1, lowest_midi=m, f0_table=(base.wg.f0_table[m - 60],),
                                           B_table=(base.wg.B_table[m - 60],)), f1_table=(base.f1_table[m - 60],))
            y13 = B._render(q13, B.strike_events(v), 1.1).astype(float)
            y88 = B.render88(p, m, v, 1.1).astype(float)
            a, b = int(0.05 * B.FS), int(1.05 * B.FS)
            d = 10 * np.log10(np.mean(y88[a:b] ** 2) / np.mean(y13[a:b] ** 2))
            fc = 1000 * 2 ** (np.arange(-18, 13) / 3)
            L13 = B.third_oct(y13, B.PRE_S, fc)
            L88 = B.third_oct(y88, B.PRE_S, fc)
            has = L13 > L13.max() - 50
            band = L88 - L13
            out.append(dict(midi=m, v_idx=vi, rms_diff_db=float(d), band_max_abs_db=float(np.max(np.abs(band[has]))),
                            band_at_max_hz=float(fc[has][int(np.argmax(np.abs(band[has])))]),
                            peak_diff_db=float(20 * np.log10(np.abs(y88).max() / np.abs(y13).max()))))
    return out


# ====================================================================== グラフ・まとめ

def plots(pitch, rows):
    import matplotlib.pyplot as plt
    E = Q.load_e2a()
    mm = np.arange(Q.LOWEST, Q.LOWEST + Q.N88)
    fig, ax = plt.subplots(3, 1, figsize=(11, 10), sharex=True)
    ax[0].plot([r["midi"] for r in pitch], [r["dev_cents"] for r in pitch], "o-", ms=3, label="synth f1 - target")
    ax[0].axhspan(-2, 2, color="g", alpha=0.15, label="±2 cents")
    ax[0].set_ylabel("f1 deviation [cents]")
    ax[0].legend()
    ax[0].set_title("E2b: synth vs target by pitch (target: e2a_full_range)")
    ax[1].semilogy(mm, Q.target_B(E, mm), "k-", label="target curve")
    ax[1].semilogy([r["midi"] for r in rows], [r["B_syn"] or np.nan for r in rows], "ro", label="synth (A0-D#1: B_low)")
    ax[1].semilogy([r["midi"] for r in rows], [E["notes"][r["note"]]["B_low_n2_12" if r["B_kind"] == "B_low" else "B"] or np.nan
                                               for r in rows], "bx", label="recording")
    ax[1].set_ylabel("B")
    ax[1].legend()
    ax[2].semilogy([r["midi"] for r in rows], [r["t30_tgt"] for r in rows], "k-", label="t30 target (curve)")
    ax[2].semilogy([r["midi"] for r in rows], [r["t30_syn"] or np.nan for r in rows], "ro", label="t30 synth")
    ax[2].semilogy([r["midi"] for r in rows], [E["notes"][r["note"]]["time_to_minus30dB_s"] for r in rows], "bx", label="t30 recording")
    ax[2].semilogy([r["midi"] for r in rows], [r["late_tgt"] for r in rows], "k--", label="late T60 target (curve)")
    ax[2].semilogy([r["midi"] for r in rows], [r["late_syn"] or np.nan for r in rows], "m^", label="late T60 synth")
    ax[2].set_ylabel("time [s]")
    ax[2].set_xlabel("MIDI note")
    ax[2].legend(fontsize=8, ncol=2)
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "e2b_pitch_B_decay.png", dpi=110)
    plt.close(fig)

    bf = (B.load_fit().get("log", {}).get("hammer", {}) or {}).get("c4_brightness_factor", 1.0)
    fig, ax = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    x = [r["midi"] for r in rows]
    ax[0].plot(x, [r["range_tgt"] for r in rows], "bx-", label="recording")
    ax[0].plot(x, [r["range_syn"] for r in rows], "ro-", label="synth")
    ax[0].set_ylabel("peak v16 - v4 [dB]")
    ax[0].legend()
    ax[0].set_title("E2b: velocity dependence (v4 -> v16)")
    ax[1].plot(x, [r["cen_tgt"] for r in rows], "bx-", label="recording")
    ax[1].plot(x, [r["cen_tgt"] * bf for r in rows], "c--", label=f"recording x {bf:.3f} (C4 synth/rec; fit target)")
    ax[1].plot(x, [r["cen_syn"] for r in rows], "ro-", label="synth")
    ax[1].set_ylabel("centroid ratio v16/v4")
    ax[1].set_xlabel("MIDI note")
    ax[1].legend()
    for a in ax:
        a.grid(alpha=0.3)
        for m in (60, 72):
            a.axvline(m, color="gray", lw=0.6)
    fig.tight_layout()
    fig.savefig(OUT / "e2b_velocity.png", dpi=110)
    plt.close(fig)


def fmt(x, k=2):
    return "-" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{k}f}"


def summary(pitch, rows, damp, diff, elapsed):
    fit = B.load_fit()
    L = ["E2b: ピアノの全音域(88 鍵)の合成の確かめ(analysis/piano_e2b.py --verify)", f"時間 {elapsed:.0f} s", ""]
    L.append("== 合わせ込みの結果(spec/audio/piano88_fit.yaml の log)")
    lg = fit.get("log", {})
    L.append(f"  強さの対応(今の C4): v4・v8・v12・v16 = {[round(v, 3) for v in fit['velocity_m_s']]} m/s")
    h = lg.get("hammer", {})
    L.append(f"  明るさの比の目標 = 録音 × {h.get('c4_brightness_factor', 1):.3f}(今の C4 の 合成/録音。C4〜C5 は変えないため)")
    L.append("  | 音 | 試行 | F1 [N] | p | γ | 音量の差 合成/目標 dB | 明るさの比 合成/目標 |")
    for n in B.REPS:
        if n in h:
            b = h[n]["best"]
            L.append(f"  | {n} | {h[n]['trials']} | {b['F1']:.1f} | {b['p']:.3f} | {b['vel_exp']:.3f} | {b['range_db']:.2f} / "
                     f"{h[n]['target_range_db']:.2f} | {b['cen_ratio']:.3f} / {h[n]['target_cen_ratio_scaled']:.3f} |")
    d = lg.get("decay", {})
    L.append("  | 音 | 試行 | G ×10^ | T60_1k ×10^ | 30 dB 時間 合成/目標 s | あとの T60 合成/目標 s |")
    for n in B.REPS:
        if n in d:
            b = d[n]["best"]
            L.append(f"  | {n} | {d[n]['trials']} | {b['G_log10']:+.3f} | {b['T60_log10']:+.3f} | {fmt(b['t30'])} / {d[n]['target_t30']:.2f} | "
                     f"{fmt(b['late'])} / {d[n]['target_late']:.2f} |")
    if "board" in lg:
        L.append(f"  響板の低い帯 {Q.load_spec(Q.SPEC88)[0]['soundboard']['low_freqs']} Hz: {[round(g, 2) for g in fit['soundboard_low_db']]} dB "
                 f"(残り {lg['board'][-1]['residual_db']} dB、{len(lg['board'])} 回)")
    if "level" in lg:
        L.append(f"  鍵ごとの音量 level_db: {lg['level']['min_db']} 〜 {lg['level']['max_db']} dB")
    L.append("")
    L.append("== 検収 1: 音高(88 鍵、v8、第 1 倍音の山)。目標: C4〜C5 = PA0(13 鍵と同じ)、ほか = 3 次の曲線")
    dev = np.array([r["dev_cents"] for r in pitch])
    bad = [r for r in pitch if abs(r["dev_cents"]) > 2]
    L.append(f"  最大 |ずれ| {np.abs(dev).max():.2f} セント、±2 セントの外: {len(bad)} 鍵 {[r['midi'] for r in bad]}")
    L.append("  C4〜C5 の、3 次の曲線との差(参考): " + ", ".join(f"{r['midi']} {r['dev_curve_cents']:+.1f}" for r in pitch
                                                if r["target_kind"] == "PA0"))
    L.append("  鍵ごと(MIDI ずれ): " + " ".join(f"{r['midi']}:{r['dev_cents']:+.2f}" for r in pitch))
    L.append("")
    L.append("== 検収 2: B・30 dB 下がる時間・あとの T60(30 音、E2a と同じ測り方。目標は曲線)。ずれは log2(合成/目標)")
    L.append(f"  許容(仮置き): B ±{TOL['B_log2']}(×{2 ** TOL['B_log2']:.2f}。曲線そのものが録音から ±0.3 = ×1.23 ずれる + 低音・高音の測りにくさ)、"
             f"30 dB 時間 ±{TOL['t30_log2']}(×1.5。録音の隣の音どうしの差がこの程度: E2a の外れのしきい値 0.8 の内側)、"
             f"あとの T60 ±{TOL['late_log2']}(×2。録音でも段階で 2 倍変わる音がある: E2a の外れの分類)")
    L.append("  | 音 | B 種類 | B 合成 | B 目標 | log2 | t30 合成 | 目標 | log2 | late 合成 | 目標 | log2 |")
    for r in rows:
        L.append(f"  | {r['note']} | {r['B_kind']} | {fmt(r['B_syn'] and r['B_syn'] * 1e4)}e-4 | {r['B_tgt'] * 1e4:.2f}e-4 | {fmt(r['B_log2'])} | "
                 f"{fmt(r['t30_syn'])} | {r['t30_tgt']:.2f} | {fmt(r['t30_log2'])} | {fmt(r['late_syn'], 1)} | {r['late_tgt']:.1f} | {fmt(r['late_log2'])} |")
    for key in ("B_log2", "t30_log2", "late_log2"):
        v = [abs(r[key]) for r in rows if r[key] is not None]
        out = [r["note"] for r in rows if r[key] is not None and abs(r[key]) > TOL[key]]
        L.append(f"  {key}: |ずれ| 中央値 {np.median(v):.2f}、最大 {max(v):.2f}、許容の外 {len(out)} 音 {out}")
    L.append("")
    L.append("== 検収 3: 強さ(30 音 × v4・v8・v12・v16)")
    L.append("  | 音 | ピーク v4,8,12,16 dBFS | 差 合成 | 差 目標 | 重心 v4,8,12,16 Hz | 比 合成 | 比 録音 | 大きく | 明るく |")
    for r in rows:
        L.append(f"  | {r['note']} | {', '.join(fmt(x, 1) for x in r['peaks'])} | {r['range_syn']:.1f} | {r['range_tgt']:.1f} | "
                 f"{', '.join(str(x) for x in r['cens'])} | {r['cen_syn']:.2f} | {r['cen_tgt']:.2f} | {'○' if r['louder'] else '×'} | "
                 f"{'○' if r['brighter'] else '×'} |")
    L.append(f"  強く押すほど大きく: {sum(r['louder'] for r in rows)}/30、明るく: {sum(r['brighter'] for r in rows)}/30")
    rep = [r for r in rows if r["note"] in B.REPS]
    L.append("  代表の音の 音量の差 − 目標: " + ", ".join(f"{r['note']} {r['range_syn'] - r['range_tgt']:+.1f} dB" for r in rep))
    L.append("")
    L.append("== 検収 4: ダンパー(v8。damper_touch の 0.2〜0.4 s 後の RMS − 押したままの同じ区間 [dB])")
    L.append("  | MIDI | ダンパー | 離す | ペダルを踏んだまま離す | ペダルを離す |")
    for r in damp:
        L.append(f"  | {r['midi']} | {'あり' if r['has_damper'] else 'なし'} | {r['release_vs_hold_db']:+.1f} | {r['pedal_held_vs_hold_db']:+.1f} | "
                 f"{r['pedal_up_vs_hold_db']:+.1f} |")
    L.append("")
    L.append("== 検収 5: 動画の 88 鍵の C4〜C5 と 13 鍵(演奏モード)の差(同じ打弦。響板の低い帯の分だけ違う)")
    L.append("  | MIDI | 強さ | RMS の差 dB | ピークの差 dB | 1/3 オクターブの最大の差 dB(周波数) |")
    for r in diff:
        L.append(f"  | {r['midi']} | v{B.LAYERS[r['v_idx']]} | {r['rms_diff_db']:+.2f} | {r['peak_diff_db']:+.2f} | "
                 f"{r['band_max_abs_db']:.2f}({r['band_at_max_hz']:.0f} Hz) |")
    (OUT / "summary.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    log("\n".join(L))


def verify():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    log("pitch ...")
    pitch = pitch_table()
    log("30 notes x 4 layers ...")
    S = notes_table()
    rows = compare_rows(S)
    log("damper ...")
    damp = damper_check()
    log("C4-C5 diff ...")
    diff = c4c5_diff()
    json.dump(dict(pitch=pitch, rows=rows, damper=damp, c4c5=diff), open(OUT / "e2b_results.json", "w"), indent=1, default=float)
    plots(pitch, rows)
    summary(pitch, rows, damp, diff, time.time() - t0)


# ====================================================================== WAV

def strike_table_events(gf: float = 300.0) -> tuple[list, list]:
    """tools/piano_strike_table.yaml(C4 を物理で押した値)の press / release のイベント(相対時刻)。"""
    T = yaml.safe_load(open(B.ROOT / "tools" / "piano_strike_table.yaml", encoding="utf-8"))
    row = min(T["forces"], key=lambda r: abs(r["force_gf"] - gf))
    return row["press"], row["release"], row["velocity_m_s"]


def table_events(key, t_strike, t_release, gf=300.0, v=None):
    press, release, v0 = strike_table_events(gf)
    v = v0 if v is None else v
    ev = []
    for e in press:
        d = {k: e[k] for k in e if k not in ("kind", "t_s")}
        if e["kind"] == "hammer_strike":
            d["velocity"] = v
        ev.append(Event(K(e["kind"]), t_strike + e["t_s"], 0.0, key, key, d))
    for e in release:
        d = {k: e[k] for k in e if k not in ("kind", "t_s")}
        ev.append(Event(K(e["kind"]), t_release + e["t_s"], 0.0, key, key, d))
    return ev


def wavs():
    from src.render import audio_export as A
    OUT.mkdir(parents=True, exist_ok=True)
    p = Q.load_piano88_params()
    v8 = p.velocity_m_s[1]
    # scale.wav: A0〜C8 の半音階、1 音 0.4 s(押したまま 0.4 s → 次)、v8 の速さ。イベントの並びは C4 の物理の表(300 gf)
    ev = []
    for i in range(Q.N88):
        t = 0.3 + 0.4 * i
        ev += table_events(i, t, t + 0.4, v=v8)
    dur = 0.3 + 0.4 * Q.N88 + 2.5
    t0 = time.time()
    y = A.render(ev, dur, params=p)
    A.write_wav24(OUT / "scale.wav", y)
    log(f"scale.wav {dur:.1f} s, peak {20 * np.log10(np.abs(y).max()):.1f} dBFS ({time.time() - t0:.0f} s)")
    # compare.wav: 録音と合成の交互(A0・C2・F#3・C6・A7 × v8・v16)。音ごとに 1 つの倍率で合成をそろえる
    #   (v16 の 0〜1 s の RMS を録音と同じに。v8 は同じ倍率 → 強さによる差はそのまま聞ける)。間に 0.4 s の無音
    from harpsichord_a0 import detect_onset, load
    seg = []
    gap = np.zeros(int(0.4 * B.FS))
    for note in B.REPS:
        m = B.midi_of(note)
        L = {"A0": 5.0, "C2": 4.0, "F#3": 3.5, "C6": 2.5, "A7": 2.0}[note]
        ys, xs = {}, {}
        for v in (8, 16):
            x, sr, _ = load(B.rec_path(note, v))
            xm = x.mean(axis=1)
            on, _ = detect_onset(xm, sr)
            a = max(0, int((on - 0.02) * sr))
            xs[v] = xm[a:a + int(L * sr)]
            ys[v] = B.render88(p, m, p.velocity_m_s[B.LAYERS.index(v)], L + 0.03, hold=L - 0.3)[int(0.03 * B.FS):].astype(float)
        rms = lambda z: np.sqrt(np.mean(z[:int(1.0 * B.FS)] ** 2))     # noqa: E731
        g = rms(xs[16]) / rms(ys[16])
        for v in (8, 16):
            seg += [xs[v], gap, ys[v] * g, gap]
    yc = np.concatenate(seg)
    yc = yc / max(1.0, np.abs(yc).max() / 0.89)
    A.write_wav24(OUT / "compare.wav", yc.astype(np.float32))
    log(f"compare.wav {len(yc) / B.FS:.1f} s: 順に A0・C2・F#3・C6・A7 × (録音 v8, 合成 v8, 録音 v16, 合成 v16)")
    # demo.wav: 試し弾き(src/render/score.py の demo_score)を 88 鍵の物理で回し、88 鍵の音で
    from src.render.record import run_physics
    from src.render.score import demo_score
    t0 = time.time()
    sc = demo_score()
    rec = run_physics(sc, fps=60.0)
    rec.save(OUT / "demo_poses.npz")
    evs, dropped = A.to_keys88(rec.events)
    y = A.render(evs, sc.length, params=p)
    A.write_wav24(OUT / "demo.wav", y)
    log(f"demo.wav {sc.length:.1f} s, {len(evs)} events ({dropped} dropped), peak {20 * np.log10(np.abs(y).max()):.1f} dBFS "
        f"({time.time() - t0:.0f} s)")
