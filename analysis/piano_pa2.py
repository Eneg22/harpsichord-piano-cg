"""PA2: 1 音 3 本の弦 + 駒(src/audio/piano_unison.py)の測定。判定しない記録を tests/output/pa2/ に書く。

  1) 5 音(C4・D#4・F#4・A4・C5)× 200 gf・1000 gf: 物理(ヘッドレス、押したまま)→ イベント → PA2 と PA1 の音(オフライン、弦の音のみ)。
     PA2 の 1 と同じ方法(PA0 の analyze → analysis/piano_decay_fit.py)で、はじめと後の T60・切り替わりの大きさ・うなりの周期と深さ。
     録音(analysis/output/piano/pa2/rec_fits.json、v4〜v16 の中央値)と並べる
  2) 倍音ごとの T60 のグラフ(PA0 の t60_per_partial.png と同じ形。録音・PA1・PA2)
  3) C4 の倍音の時間変化(PA0 の C4_partials_time と同じ形。録音 v8 と PA2 の 400 gf)。C4 の第 1・第 2 倍音の当てはめ(PA2)
  4) 強さによる変化(C4、80〜1000 gf の 7 段): 大きさの幅・明るさの比・倍音の傾き(slope_all)。PA1 と並べる
  5) 全体の音量: 13 鍵を 1000 gf・ペダルありで同時に弾いたピーク(master_gain = 0 dB の値と spec の値)
  6) 音声の計算時間(オフライン、13 鍵を同時に打つ)と、軽くする工夫の効果(鳴り終わった鍵を止める・損失 FIR の次数)
  7) 聞き比べ用の WAV: C4 を 200 gf と 1000 gf で PA1 → PA2(10 秒ずつ、ペダルあり)、和音・音階・13 鍵 1000 gf ペダルあり
録音の当てはめ(analysis/piano_pa2_targets.py)を先に実行しておくこと。
実行: .venv/bin/python analysis/piano_pa2.py [--reuse]   (8 プロセスで約 6 分。--reuse で合成と当てはめを前回の結果から)
"""
from __future__ import annotations

import json
import math
import sys
import time
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))
import piano_decay_fit as F  # noqa: E402
import piano_pa0 as P  # noqa: E402
import piano_pa1 as A  # noqa: E402
import piano_pa2_targets as RT  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

from src.audio.mechanism import MechanismParams  # noqa: E402
from src.audio.piano import PianoSynth, load_piano_params  # noqa: E402
from src.audio.piano import render_offline as render_pa1  # noqa: E402
from src.audio.piano_unison import UnisonSynth, load_unison_params  # noqa: E402
from src.audio.piano_unison import render_offline as render_pa2  # noqa: E402
from src.events.types import Event, EventKind as K  # noqa: E402

OUT = ROOT / "tests" / "output" / "pa2"
WAV = OUT / "wav"
TMP = OUT / "tmp"
FS = 48000.0
NOTES = P.NOTES
KEY = P.SYN_KEY
DUR_S = 14.0              # 録音(13〜16 s。終わりのフェードの手前まで当てはめる)に近い長さ
FORCES_MAIN = (200, 1000)
FORCES_VEL = (80, 120, 200, 300, 400, 600, 1000)
N_FIT = RT.N_FIT
BLOCK = 128


# ====================================================================== 合成 → 解析(1 本)
def synth_and_fit(item) -> dict:
    """(name, note, gf, events, which) → PA0 の analyze と、倍音ごとの 2 段の減衰 + うなりの当てはめ。"""
    name, note, gf, evs, which, fit = item
    if which == "pa2":
        y = render_pa2(evs, FS, DUR_S, load_unison_params()[0], mech=False)
    else:
        y = render_pa1(evs, FS, DUR_S, load_piano_params()[0], mech=False)
    path = TMP / f"{name}.wav"
    sf.write(path, y.astype(np.float32), int(FS), subtype="FLOAT")
    r = P.analyze(path, note, keep_tracks=True)
    t, Lm, f_list = r["_tracks"]
    out = dict(name=name, note=note, gf=gf, which=which,
               **{k: (float(r[k]) if r.get(k) is not None else None) for k in
                  ("peak_dbfs", "rms01_dbfs", "centroid_hz", "slope_all_db_oct", "slope_low_n1_8_db_oct", "cents_f1_et440", "B")},
               f_hz=[float(x) for x in f_list[:N_FIT]],
               T60_single=[p.get("T60_s") for p in r["partials"][:N_FIT]])
    if fit:
        floors = [p["floor_db"] for p in r["partials"]]
        fits = F.fit_tracks(t, Lm, floors, r["note_end_s"], N_FIT)
        rows = F.summarize_partials([fits], N_FIT)
        out.update(fits=fits, rows=rows, nv=F.note_values(rows))
        if note == "C4":
            out["tracks"] = dict(t=t.tolist(), L=[Lm[i].tolist() for i in range(min(10, len(Lm)))])
    return out


# ====================================================================== 全体の音量・計算時間・遅れ
def chord_peak(pn, evs) -> float:
    y = render_pa2(evs, FS, 3.0, replace(pn, master_gain_db=-40.0))
    return 20 * math.log10(float(np.abs(y).max())) + 40.0


def callback_time(cls, pn, v: float = 3.5, seconds: float = 2.0, repeats: int = 3) -> dict:
    """PA1 の callback_time と同じ測り方(音源のクラスを選べるようにした)。"""
    res = []
    for _ in range(repeats):
        syn = cls(FS, pn)
        for k in range(13):
            syn.handle(Event(K.DAMPER_LIFT, 0.0, 0.0, k, k, {}))
        for _ in range(20):
            syn.render(BLOCK)
        for k in range(13):
            syn.handle(Event(K.HAMMER_STRIKE, 0.0, 0.0, k, k, dict(velocity=v)))
        ts = []
        for _ in range(int(seconds * FS / BLOCK)):
            t0 = time.perf_counter()
            syn.render(BLOCK)
            ts.append(time.perf_counter() - t0)
        res.append(np.array(ts))
    blk = BLOCK / FS
    return dict(block_ms=blk * 1e3, max_pct=float(np.median([r.max() for r in res])) / blk * 100,
                hammer_blocks_max_pct=float(np.median([r[:16].max() for r in res])) / blk * 100,
                after_pct=float(np.median([r[16:].max() for r in res])) / blk * 100,
                mean_pct=float(np.median([r.mean() for r in res])) / blk * 100)


def idle_effect(pn) -> dict:
    """鳴り終わった鍵を止める効果: 13 鍵を打ってダンパーを下ろし、2 s 後の 1 ブロックの時間と、計算している鍵の数。"""
    syn = UnisonSynth(FS, pn)
    for k in range(13):
        syn.handle(Event(K.DAMPER_LIFT, 0.0, 0.0, k, k, {}))
    for k in range(13):
        syn.handle(Event(K.HAMMER_STRIKE, 0.0, 0.0, k, k, dict(velocity=1.4)))
    for _ in range(int(0.5 * FS / BLOCK)):
        syn.render(BLOCK)
    for k in range(13):
        syn.handle(Event(K.DAMPER_TOUCH, 0.0, 0.0, k, k, {}))
    n_act = []
    for i in range(int(3.0 * FS / BLOCK)):
        syn.render(BLOCK)
        n_act.append(syn.n_active)
    t_stop = next((i * BLOCK / FS for i, a in enumerate(n_act) if a == 0), None)
    ts = []
    for _ in range(200):
        t0 = time.perf_counter()
        syn.render(BLOCK)
        ts.append(time.perf_counter() - t0)
    return dict(all_stopped_after_touch_s=t_stop, idle_block_us=float(np.median(ts)) * 1e6)


def resume_check(pn) -> dict:
    """止めた鍵を打ち直したとき・ダンパーを上げたときに、切れ目やぷつっという音が出ないか: 出力のサンプル間の差の最大を、
    止めずに続けた場合と比べる(止めた鍵は −100 dB 未満なので、差はほぼ 0 のはず)。"""
    def run(stop: bool):
        syn = UnisonSynth(FS, replace(pn, mech=MechanismParams()))
        if not stop:
            syn.silent[:] = 0.0
            syn.silent_u[:] = 0.0
        evs = [(0.0, Event(K.DAMPER_LIFT, 0, 0, 0, 0, {})), (0.01, Event(K.HAMMER_STRIKE, 0, 0, 0, 0, dict(velocity=1.4))),
               (0.6, Event(K.DAMPER_TOUCH, 0, 0, 0, 0, {})), (3.0, Event(K.DAMPER_LIFT, 0, 0, 0, 0, {})),
               (3.5, Event(K.HAMMER_STRIKE, 0, 0, 0, 0, dict(velocity=1.4)))]
        y, pos, active_at = [], 0, []
        for t, ev in evs:
            n = int(t * FS) - pos
            while n > 0:
                m = min(n, BLOCK)
                y.append(syn.render(m))
                active_at.append(syn.n_active)
                pos += m
                n -= m
            syn.handle(ev)
        for _ in range(int(1.0 * FS / BLOCK)):
            y.append(syn.render(BLOCK))
        return np.concatenate(y).astype(float), active_at
    y1, act = run(True)
    y0, _ = run(False)
    i35 = int(3.5 * FS)
    return dict(stopped_before_restrike=bool(min(act[int(2.9 * FS / BLOCK):int(3.4 * FS / BLOCK)]) == 0),
                max_abs_diff_vs_no_stop=float(np.abs(y1 - y0).max()),
                peak_after_restrike=float(np.abs(y1[i35:]).max()),
                max_step_around_restrike=float(np.abs(np.diff(y1[i35 - 480:i35 + 480])).max()))


def damper_stop(pn, pedal: bool) -> dict:
    """C4 を 400 gf で押して 0.8 s で離す(物理)。damper_touch から 40 dB 下がるまでの時間(弦の音、10 ms の RMS)。"""
    evs = A.chord_events([0], 400.0, pedal=pedal, hold=0.8, rest=3.0)
    y = render_pa2(evs, FS, 4.0, pn, mech=False).astype(float)
    touch = [e.t_sim for e in evs if e.kind == K.DAMPER_TOUCH]
    h = int(0.01 * FS)
    env = np.sqrt(np.convolve(y ** 2, np.ones(h) / h, mode="same"))
    if not touch:
        # ペダルあり: 鍵が戻った(key_rest)時刻から 0.5 s で何 dB 下がるか(止まらなければ、弦の自然な減衰だけ)
        rest = [e.t_sim for e in evs if e.kind == K.KEY_REST]
        i0 = int(rest[0] * FS)
        return dict(touch=False, drop_after_0p5s_db=float(20 * np.log10(env[i0 + int(0.5 * FS)] / env[i0])))
    i0 = int(touch[0] * FS)
    ref = env[i0]
    below = np.where(env[i0:] < ref * 0.01)[0]
    return dict(touch=True, t_40db_s=float(below[0] / FS) if len(below) else None,
                drop_after_0p5s_db=float(20 * np.log10(env[i0 + int(0.5 * FS)] / ref)))


# ====================================================================== グラフ
def plot_t60(rec_S, res, path):
    fig, axes = plt.subplots(1, len(NOTES), figsize=(4.2 * len(NOTES), 4.8), squeeze=False)
    import yaml
    T0 = yaml.safe_load(P.TARGETS.read_text())["notes"]
    for j, note in enumerate(NOTES):
        ax = axes[0, j]
        rr = rec_S[note]["partials"]
        f = [r["f_hz"] for r in rr]
        t0 = T0[note]["T60_per_partial"]
        ax.semilogy(t0["f_hz"], [x or np.nan for x in t0["T60_single_s"]], "o-", color="0.6", ms=3, lw=0.8,
                    label="rec: single fit (PA0)")
        rr = [r for r in rr if r["f_hz"] is not None]
        f = [r["f_hz"] for r in rr]
        ax.semilogy(f, [r["T60_early_s"] or np.nan for r in rr], "v", color="C0", label="rec: early (PA2 fit)")
        ax.semilogy(f, [r["T60_late_s"] or np.nan for r in rr], "^", color="C0", mfc="none", label="rec: late (PA2 fit)")
        p1 = res[("pa1", note, 200)]
        ax.semilogy(p1["f_hz"], [x or np.nan for x in p1["T60_single"]], "s-", color="C2", ms=3, lw=0.8, label="PA1 200 gf (single)")
        p2 = res[("pa2", note, 200)]
        n2 = len(p2["f_hz"])
        ax.semilogy(p2["f_hz"], [r["T60_early_s"] or np.nan for r in p2["rows"][:n2]], "v-", color="C3", lw=0.8,
                    label="PA2 200 gf: early")
        ax.semilogy(p2["f_hz"], [r["T60_late_s"] or np.nan for r in p2["rows"][:n2]], "^-", color="C3", mfc="none", lw=0.8,
                    label="PA2 200 gf: late")
        ax.set_xlabel("partial frequency [Hz]")
        ax.set_title(note)
        ax.set_ylim(0.3, 200)
        ax.grid(alpha=0.3, which="both")
        if j == 0:
            ax.set_ylabel("T60 [s]")
            ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_c4_time(rec_R, p2_400, path):
    rec = next(r for r in rec_R if r["note"] == "C4" and r["v"] == 8)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), sharey=True)
    # 録音 v8: 第 1〜2 倍音だけ保存しているので、ここで 10 本を作り直す
    pth = next(f["path"] for f in P.file_list() if f["note"] == "C4" and f["v"] == 8)
    r = P.analyze(pth, "C4", keep_tracks=True)
    t, Lm, _ = r["_tracks"]
    for i in range(10):
        axes[0].plot(t, Lm[i], lw=0.8, label=f"n={i + 1}")
    axes[0].set_title("C4 recording v8: partial levels (mono)")
    tt = np.array(p2_400["tracks"]["t"])
    for i, L in enumerate(p2_400["tracks"]["L"]):
        axes[1].plot(tt, np.array(L), lw=0.8, label=f"n={i + 1}")
    axes[1].set_title("C4 PA2 400 gf: partial levels")
    for ax in axes:
        ax.set_xlabel("time from onset [s]")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("dB")
    axes[0].legend(fontsize=7, ncol=2)
    lo = min(np.percentile(Lm[:10], 2), np.percentile(np.array(p2_400["tracks"]["L"]), 2))
    hi = max(Lm[:10].max(), np.array(p2_400["tracks"]["L"]).max())
    axes[0].set_ylim(lo - 5, hi + 5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    del rec


def plot_c4_fit(p2, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    t = np.array(p2["tracks"]["t"])
    for i, ax in enumerate(axes):
        ax.plot(t, np.array(p2["tracks"]["L"][i]), color="0.3", lw=0.7, label="PA2")
        f = p2["fits"][i]
        if f:
            tt = np.linspace(0, f["range_s"], 1500)
            ax.plot(tt + f["t_peak_s"], F.curve_db(f, tt), color="C3", lw=1.0, label=f"fit K={f['k']} ({f['rms_db']:.2f} dB)")
            ax.text(0.98, 0.97, f"early {f['T60_early_s'] or float('nan'):.2f} s, late {f['T60_late_s']:.1f} s\n"
                                f"drop {f['drop_db']:.1f} dB, beat {f['beat_period_s'] or float('nan'):.2f} s / {f['beat_depth_db']:.1f} dB",
                    transform=ax.transAxes, ha="right", va="top", fontsize=7)
        ax.set_title(f"C4 PA2 {p2['gf']} gf partial {i + 1}")
        ax.set_xlabel("time from onset [s]")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_velocity(vel, rec, path):
    """PA1 の plot_overlay と同じ形(横軸 = 録音の段階、押す力は打弦の速さの対数で割り当てる)。C4 だけ。"""
    items = (("peak_dbfs", "peak [dB] (rel. to strongest)", "db"), ("centroid_hz", "centroid @0.1 s [Hz]", "abs"),
             ("slope_all_db_oct", "harmonic slope all [dB/oct]", "abs"))
    fig, axes = plt.subplots(1, len(items), figsize=(14, 4))
    rs = sorted([r for r in rec if r["note"] == "C4"], key=lambda r: r["v"])
    for ax, (k, lab, kind) in zip(axes, items):
        yr = np.array([r[k] for r in rs], float)
        if kind == "db":
            yr = yr - yr[-1]
        ax.plot(np.arange(1, 17), yr, "o-", ms=4, color="C0", label="Salamander v1–v16")
        for which, col, mk in (("pa1", "C2", "s--"), ("pa2", "C3", "^-")):
            rr = sorted([r for r in vel if r["which"] == which], key=lambda r: r["gf"])
            v80, v1k = rr[0]["v_m_s"], rr[-1]["v_m_s"]
            xs = [A.layer_of(r["v_m_s"], v80, v1k) for r in rr]
            y = np.array([r[k] for r in rr], float)
            if kind == "db":
                y = y - y[-1]
            ax.plot(xs, y, mk, color=col, label=f"{which.upper()} (80 gf=v1, 1000 gf=v16)")
        ax.set_title(f"C4: {lab}")
        ax.set_xlabel("velocity layer / press force mapped")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ====================================================================== 本体
def fmt(x, k=3):
    return "—" if x is None else f"{x:.{k}g}"


def main() -> None:
    for d in (OUT, WAV, TMP):
        d.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    pn, _ = load_unison_params()
    p1, _ = load_piano_params()
    rec_all = json.load(open(RT.FITS_JSON))
    rec_S, rec_R = rec_all["summary"], rec_all["recordings"]
    rec0 = json.load(open(P.OUT_DIR / "results.json"))["recordings"]

    print("physics ...", flush=True)
    ev_main = A.physics_events(notes=NOTES, forces=FORCES_MAIN)
    ev_c4 = A.physics_events(notes=("C4",), forces=FORCES_VEL)
    items = []
    for (note, gf), (evs, v) in ev_main.items():
        for which in ("pa2", "pa1"):
            items.append((f"{which}_{note}_{gf}", note, gf, evs, which, True))
    items.append(("pa2_C4_400", "C4", 400, ev_c4[("C4", 400)][0], "pa2", True))
    for gf in FORCES_VEL:
        for which in ("pa2", "pa1"):
            items.append((f"vel_{which}_C4_{gf}", "C4", gf, ev_c4[("C4", gf)][0], which, False))
    print(f"synth + fit ({len(items)} renders) ...", flush=True)
    cache = TMP / "fits.pkl"
    if "--reuse" in sys.argv and cache.exists():      # 合成と当てはめをやり直さない(グラフ・表だけ作り直すとき)
        import pickle
        out = pickle.load(open(cache, "rb"))
    else:
        with Pool(8) as pool:
            out = pool.map(synth_and_fit, items)
        import pickle
        pickle.dump(out, open(cache, "wb"))
    res = {}
    vel = []
    for it, o in zip(items, out):
        if it[0].startswith("vel_"):
            o["v_m_s"] = ev_c4[("C4", it[2])][1]
            vel.append(o)
        else:
            res[(o["which"], o["note"], o["gf"])] = o
    plot_t60(rec_S, res, OUT / "pa2_t60_per_partial.png")
    plot_c4_time(rec_R, res[("pa2", "C4", 400)], OUT / "pa2_C4_partials_time_rec_v8_vs_pa2_400gf.png")
    plot_c4_fit(res[("pa2", "C4", 400)], OUT / "pa2_C4_fit_n1_n2_400gf.png")
    plot_velocity(vel, rec0, OUT / "pa2_velocity_C4.png")

    # 聞き比べの WAV(機構音あり、ペダルあり、10 s ずつ): C4 200 gf PA1 → PA2、1000 gf PA1 → PA2
    print("wav ...", flush=True)
    seq = []
    for gf in (200, 1000):
        evs = A.chord_events([0], float(gf), pedal=True, hold=0.6, rest=0.5)
        a1 = render_pa1(evs, FS, 10.0, p1)
        a2 = render_pa2(evs, FS, 10.0, pn)
        sf.write(WAV / f"C4_{gf}gf_pedal_pa2.wav", a2, int(FS), subtype="FLOAT")
        seq += [a1, a2]
    sf.write(WAV / "compare_C4_200gf_pa1_pa2_1000gf_pa1_pa2.wav", np.concatenate(seq), int(FS), subtype="FLOAT")
    chord = A.chord_events([0, 4, 7, 12], 200.0, pedal=False, hold=2.0, rest=1.0)
    sf.write(WAV / "chord_C_E_G_C5_200gf_hold2s.wav", render_pa2(chord, FS, 4.0, pn), int(FS), subtype="FLOAT")
    chord_p = A.chord_events([0, 4, 7, 12], 400.0, pedal=True, hold=0.6, rest=0.5)
    sf.write(WAV / "chord_C_E_G_C5_400gf_pedal.wav", render_pa2(chord_p, FS, 10.0, pn), int(FS), subtype="FLOAT")
    white = [0, 2, 4, 5, 7, 9, 11, 12]
    sf.write(WAV / "scale_C4_C5_200gf.wav", render_pa2(A.scale_events(white, 200.0), FS, 5.0, pn), int(FS), subtype="FLOAT")
    sf.write(WAV / "scale_C4_C5_1000gf.wav", render_pa2(A.scale_events(white, 1000.0), FS, 5.0, pn), int(FS), subtype="FLOAT")
    big = A.chord_events(list(range(13)), 1000.0, pedal=True)
    peak0 = chord_peak(pn, big)
    peak_spec = peak0 + pn.master_gain_db
    sf.write(WAV / "chord_13keys_1000gf_pedal.wav", render_pa2(big, FS, 6.0, pn), int(FS), subtype="FLOAT")

    print("timing ...", flush=True)
    cb2 = callback_time(UnisonSynth, pn)
    cb2_32 = callback_time(UnisonSynth, replace(pn, wg=replace(pn.wg, fir_half=32)))
    cb1 = callback_time(PianoSynth, p1)
    idle = idle_effect(pn)
    resume = resume_check(pn)
    dmp = damper_stop(pn, pedal=False)
    dmp_p = damper_stop(pn, pedal=True)
    lag = A.strike_to_sound_samples(p1)
    syn = UnisonSynth(FS, replace(pn, mech=MechanismParams()))
    syn.handle(Event(K.DAMPER_LIFT, 0.0, 0.0, 0, 0, {}))
    syn.render(64)
    syn.handle(Event(K.HAMMER_STRIKE, 0.0, 0.0, 0, 0, dict(velocity=0.5)))
    yl = syn.render(512)
    lag2 = int(np.nonzero(np.abs(yl) > 0)[0][0])
    dr = syn.design_report()

    # ---- まとめ
    L = [f"PA2 summary ({time.strftime('%Y-%m-%d %H:%M')}), fs {FS:.0f} Hz. 弦の音(機構音なし)。録音 = v4..v16 の中央値"]
    L.append(f"spec: detune {pn.detune_cents} c, G {pn.G:.3g} s/kg, K_b {pn.K_b:.3g} N/m, string T60_1k {pn.wg.T60_1k} s, "
             f"exp {pn.wg.T60_exp}, hf knee {pn.wg.T60_hf_knee} Hz exp {pn.wg.T60_hf_exp}, M_H {pn.hammer_mass * 1e3:.2f} g")
    L.append("")
    L.append("音の代表値(第 1〜6 倍音の中央値): early T60 [s] / late T60 [s] / ratio / drop [dB] / beat period [s] / beat depth [dB]")
    hdr = f"  {'note':4s} {'src':10s} {'early':>7s} {'late':>7s} {'ratio':>7s} {'drop':>7s} {'beat':>7s} {'depth':>7s} {'fit_rms':>7s}"
    L.append(hdr)
    for note in NOTES:
        rows = [("rec", rec_S[note]["note"])]
        for which in ("pa1", "pa2"):
            for gf in FORCES_MAIN:
                rows.append((f"{which} {gf}", res[(which, note, gf)]["nv"]))
        for lab, nv in rows:
            L.append(f"  {note:4s} {lab:10s} {fmt(nv['T60_early_s']):>7s} {fmt(nv['T60_late_s']):>7s} "
                     f"{fmt(nv['early_late_ratio']):>7s} {fmt(nv['drop_db']):>7s} {fmt(nv['beat_period_s']):>7s} "
                     f"{fmt(nv['beat_depth_db']):>7s} {fmt(nv['rms_db']):>7s}")
    L.append("")
    L.append("基本周波数(第 1 倍音、PA0 の目標との差 [セント])と B / 目標(200 gf):")
    import yaml
    T0 = yaml.safe_load(P.TARGETS.read_text())["notes"]
    for note in NOTES:
        r = res[("pa2", note, 200)]
        L.append(f"  {note:3s} f1 {r['cents_f1_et440'] - T0[note]['first_partial_cents_vs_et440']['value']:+.3f} c, "
                 f"B ratio {r['B'] / T0[note]['B']['value']:.4f}")
    L.append("")
    L.append("強さによる変化(C4、80 → 1000 gf): PA1 | PA2")
    for which in ("pa1", "pa2"):
        rr = sorted([r for r in vel if r["which"] == which], key=lambda r: r["gf"])
        s = [r["slope_all_db_oct"] for r in rr]
        L.append(f"  {which}: peak range {rr[-1]['peak_dbfs'] - rr[0]['peak_dbfs']:.2f} dB, centroid ratio "
                 f"{rr[-1]['centroid_hz'] / rr[0]['centroid_hz']:.3f}, slope_all {' '.join(f'{x:.1f}' for x in s)} "
                 f"(monotonic {all(b > a for a, b in zip(s, s[1:]))}), n1-8 {rr[0]['slope_low_n1_8_db_oct']:.1f} -> "
                 f"{rr[-1]['slope_low_n1_8_db_oct']:.1f}")
    L.append("")
    L.append(f"全体の音量: 13 keys 1000 gf pedal: peak at master 0 dB = {peak0:.2f} dBFS -> spec master {pn.master_gain_db} dB "
             f"-> {peak_spec:.2f} dBFS (master for -3 dBFS = {-3.0 - peak0:.1f} dB)")
    L.append(f"callback offline 13 keys (block {cb2['block_ms']:.2f} ms): PA2 max {cb2['max_pct']:.1f} % "
             f"(hammer blocks {cb2['hammer_blocks_max_pct']:.1f} %, after {cb2['after_pct']:.1f} %, mean {cb2['mean_pct']:.1f} %); "
             f"PA2 with FIR half 32: max {cb2_32['max_pct']:.1f} %, mean {cb2_32['mean_pct']:.1f} %; "
             f"PA1: max {cb1['max_pct']:.1f} %, mean {cb1['mean_pct']:.1f} %")
    L.append(f"idle: 13 keys damped -> all stopped {fmt(idle['all_stopped_after_touch_s'])} s after damper_touch; "
             f"idle block {idle['idle_block_us']:.1f} us")
    L.append(f"resume: stopped before restrike {resume['stopped_before_restrike']}, max |diff| vs never stopping "
             f"{resume['max_abs_diff_vs_no_stop']:.2e}, max sample step around restrike {resume['max_step_around_restrike']:.3e} "
             f"(peak after restrike {resume['peak_after_restrike']:.3f})")
    L.append(f"damper (C4 400 gf, release): no pedal -> 40 dB down {fmt(dmp.get('t_40db_s'))} s after damper_touch; "
             f"pedal -> touch {dmp_p['touch']}, drop over 0.5 s after key_rest {fmt(dmp_p.get('drop_after_0p5s_db'))} dB")
    L.append(f"strike -> first nonzero output inside the synth: PA2 {lag2} samples (PA1 {lag})")
    errs = [d["T60_err_med"] for d in dr]
    L.append(f"loss FIR (half {pn.wg.fir_half}): design T60 error median over strings {np.median(errs) * 100:.2f} %, "
             f"max over partials and strings {max(d['T60_err_max'] for d in dr) * 100:.1f} %")
    L.append(f"elapsed {time.perf_counter() - t_all:.0f} s")
    (OUT / "pa2_summary.txt").write_text("\n".join(L) + "\n")

    def strip(o):
        return {k: v for k, v in o.items() if k not in ("tracks",)}
    json.dump(dict(results={f"{k[0]}_{k[1]}_{k[2]}": strip(v) for k, v in res.items()}, vel=vel, peak0=peak0,
                   peak_spec=peak_spec, callback=cb2, callback_fir32=cb2_32, callback_pa1=cb1, idle=idle, resume=resume,
                   damper=dmp, damper_pedal=dmp_p, lag_samples=lag2),
              open(OUT / "pa2_results.json", "w"), indent=1, default=lambda o: None)
    print("\n".join(L))


if __name__ == "__main__":
    main()
