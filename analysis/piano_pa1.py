"""PA1: ハンマーと弦のやり取り(src/audio/piano.py)の測定。判定しない記録を tests/output/pa1/ に書く。

  1) 5 音(C4・D#4・F#4・A4・C5)× 押す力 7 段(80〜1000 gf): 物理(ヘッドレス)→ イベント → PA1 の音と P7 の仮の音(オフライン)。
     PA0 と同じ解析(analysis/piano_pa0.py の analyze)で、大きさ・明るさ・倍音の傾き・基本周波数・B を測る。
     測るのは弦の音(機構音なし)。聞き比べ用の WAV は機構音あり
  2) 録音(PA0 の results.json の v1〜v16)と重ねたグラフ。横軸 = 録音の段階 v。押す力は 80 gf = v1、1000 gf = v16 とし、
     そのあいだは打弦の速さの対数で直線に割り当てる(仮の対応)
  3) ハンマーの力の時間波形(C4、80 / 200 / 1000 gf)、接触の時間・最大の力・接触の回数
  4) 全体の音量: 13 鍵を 1000 gf で同時に(ペダルあり)弾いたときのピーク(master_gain = 0 dB の値と、spec の値)
  5) 音声の計算時間(オフライン): 13 鍵を同時に打ったときの、128 フレームの render の最大時間 / ブロックの長さ
  6) 和音・音階・押す力ごとの WAV、仮の音との聞き比べ(同じ押す力を「仮の音 → PA1」の順に並べる)

実行: .venv/bin/python analysis/piano_pa1.py   (約 3〜4 分)
"""
from __future__ import annotations

import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))
import piano_pa0 as P  # noqa: E402

from src.audio.mechanism import MechanismParams  # noqa: E402
from src.audio.piano import PianoSynth, load_piano_params  # noqa: E402
from src.audio.piano import render_offline as render_new  # noqa: E402
from src.audio.piano_temp import load_piano_temp_params  # noqa: E402
from src.audio.piano_temp import render_offline as render_temp  # noqa: E402
from src.events.types import Event, EventKind as K  # noqa: E402

OUT = ROOT / "tests" / "output" / "pa1"
WAV = OUT / "wav"
FS = 48000.0
FORCES_GF = (80, 120, 200, 300, 400, 600, 1000)
NOTES = P.NOTES
KEY = P.SYN_KEY
DUR_S = 6.0          # 解析用の合成の長さ(0.1 s 後の値と基本周波数・B を測るには十分)
TRACE_GF = (80, 200, 1000)
BLOCK = 128


# ====================================================================== 物理 → イベント
def physics_events(notes=NOTES, forces=FORCES_GF, hold: float = 0.8, rest: float = 1.0) -> dict:
    """鍵ごと・押す力ごとに押したまま hold 秒(このあいだのイベントだけ使う)→ 離して rest 秒。PA0 の synth_all と同じ。
    戻り値: {(note, gf): (events(t = 0.05 s から), 打弦の速さ)}"""
    from src.physics.piano.keyboard import PianoKeyboard
    from src.physics.piano.rack import ramp
    kb = PianoKeyboard(share_pose=False)
    dt = kb.dt

    def run(sec, k=None, gf=0.0):
        for i in range(int(round(sec / dt))):
            if k is not None:
                kb.set_force(k, ramp(gf, (i + 1) * dt))
            kb.step()

    out = {}
    try:
        run(0.3)
        for note in notes:
            k = KEY[note]
            for gf in forces:
                n0 = len(kb.ev.events)
                run(hold, k, gf)
                evs = [e for e in kb.ev.events[n0:] if e.key_id == k]
                kb.set_force(k, 0.0)
                run(rest)
                st = [e for e in evs if e.kind == K.HAMMER_STRIKE]
                v = float(st[0].data["velocity"]) if st else float("nan")
                t0 = min(e.t_sim for e in evs)
                out[(note, gf)] = ([Event(e.kind, e.t_sim - t0 + 0.05, e.t_wall, e.key_id, e.string_id, e.data)
                                    for e in evs], v)
    finally:
        kb.close()
    return out


def chord_events(keys, gf: float, pedal: bool, hold: float = 0.6, rest: float = 1.4) -> list[Event]:
    """鍵 keys を同時に押す → 離す(ペダルは最初から踏む/踏まない)。P7 のテスト 6b と同じ作り方。"""
    from src.physics.piano.keyboard import PianoKeyboard
    from src.physics.piano.rack import ramp
    kb = PianoKeyboard(share_pose=False)
    dt = kb.dt
    try:
        # PA2 で直した: 記録の開始をペダルを踏む前にする(前は 300 ステップ後からで、ペダルで出る damper_lift が捨てられ、
        # 「ペダルあり」でも音源のダンパーが下りたままだった)。押し始めの時刻は t = 0.05 + 0.3 s になる
        n0 = len(kb.ev.events)
        kb.set_pedal(pedal)
        for _ in range(300):
            kb.step()
        for i in range(int(round((hold + rest) / dt))):
            for k in keys:
                kb.set_force(k, ramp(gf, (i + 1) * dt) if i * dt < hold else 0.0)
            kb.step()
        evs = list(kb.ev.events[n0:])
    finally:
        kb.close()
    t0 = min(e.t_sim for e in evs)
    return [Event(e.kind, e.t_sim - t0 + 0.05, e.t_wall, e.key_id, e.string_id, e.data) for e in evs]


def scale_events(keys, gf: float, step_s: float = 0.4, hold: float = 0.35) -> list[Event]:
    """鍵 keys を順に押す(step_s おき、hold 秒押す)。"""
    from src.physics.piano.keyboard import PianoKeyboard
    from src.physics.piano.rack import ramp
    kb = PianoKeyboard(share_pose=False)
    dt = kb.dt
    try:
        for _ in range(300):
            kb.step()
        n0 = len(kb.ev.events)
        n_tot = int(round((len(keys) * step_s + 1.0) / dt))
        for i in range(n_tot):
            t = i * dt
            for j, k in enumerate(keys):
                t_on = j * step_s
                kb.set_force(k, ramp(gf, t - t_on + dt) if t_on <= t < t_on + hold else 0.0)
            kb.step()
        evs = list(kb.ev.events[n0:])
    finally:
        kb.close()
    t0 = min(e.t_sim for e in evs)
    return [Event(e.kind, e.t_sim - t0 + 0.05, e.t_wall, e.key_id, e.string_id, e.data) for e in evs]


# ====================================================================== 合成と解析
def analyze_y(y: np.ndarray, note: str, path: Path) -> dict:
    sf.write(path, y.astype(np.float32), int(FS), subtype="FLOAT")
    r = P.analyze(path, note)
    keys = ("peak_dbfs", "rms01_dbfs", "centroid_hz", "slope_all_db_oct", "slope_low_n1_8_db_oct", "f1_fft",
            "cents_f1_et440", "B", "B_fit_rms_cents", "f0_fit")
    return {k: (float(r[k]) if r.get(k) is not None else None) for k in keys}


def measure(ev_map: dict, pn, pt) -> list[dict]:
    """5 音 × 7 段: PA1 の音と仮の音を合成して解析(弦の音のみ)。PA1 は打弦の記録(接触の時間など)も取る。"""
    rows = []
    tmp = OUT / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    for (note, gf), (evs, v) in ev_map.items():
        keep = []
        y = render_new(evs, FS, DUR_S, pn, mech=False, synth_out=keep)
        st = keep[0].strike_stats(KEY[note])
        rn = analyze_y(y, note, tmp / "new.wav")
        rt = analyze_y(render_temp(evs, FS, DUR_S, pt, mech=False), note, tmp / "temp.wav")
        rows.append(dict(note=note, gf=gf, v_m_s=v, new=rn, temp=rt, contact_ms=st["contact_ms"], fmax_N=st["fmax_N"],
                         n_contacts=st["n_contacts"], rebound_m_s=st["hammer_v_m_s"],
                         trace=st["trace"].tolist() if gf in TRACE_GF and note == "C4" else None))
        print(f"  {note:3s} {gf:5d} gf v {v:.3f}: new peak {rn['peak_dbfs']:6.1f} cent {rn['centroid_hz']:6.0f} "
              f"slope {rn['slope_all_db_oct']:6.1f} n1-8 {rn['slope_low_n1_8_db_oct']:6.1f} | contact {st['contact_ms']:.2f} ms "
              f"Fmax {st['fmax_N']:.1f} N x{st['n_contacts']} | temp peak {rt['peak_dbfs']:6.1f} cent {rt['centroid_hz']:6.0f}",
              flush=True)
    return rows


def layer_of(v: float, v80: float, v1000: float) -> float:
    """押す力 → 録音の段階(仮): 80 gf = v1、1000 gf = v16、そのあいだは打弦の速さの対数で直線。"""
    return 1.0 + 15.0 * math.log(v / v80) / math.log(v1000 / v80)


# ====================================================================== 全体の音量・計算時間
def chord_peak(pn, evs) -> float:
    """master_gain = 0 dB で 13 鍵の和音を合成したピーク [dBFS](±1 で切られないよう 40 dB 下げて合成し、戻す)。"""
    y = render_new(evs, FS, 2.5, replace(pn, master_gain_db=-40.0))
    return 20 * math.log10(float(np.abs(y).max())) + 40.0


def callback_time(pn, v: float = 3.5, seconds: float = 2.0, repeats: int = 3) -> dict:
    """13 鍵を同時に打ち(最初のブロックの頭で 13 本)、128 フレームずつ render する時間(オフライン、このプロセスで)。
    最大 / 平均をブロックの長さ(128/48000 = 2.67 ms)で割る。最初の数ブロックはハンマーのやり取りが重なる"""
    res = []
    for _ in range(repeats):
        syn = PianoSynth(FS, pn)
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
    first = np.array([r[:16].max() for r in res])   # 最初の 16 ブロック(43 ms: ハンマーが弦に触れている間を含む)
    allmax = np.array([r.max() for r in res])
    mean = np.array([r.mean() for r in res])
    return dict(block_ms=blk * 1e3, max_ms=float(np.median(allmax)) * 1e3, max_pct=float(np.median(allmax)) / blk * 100,
                hammer_blocks_max_pct=float(np.median(first)) / blk * 100, mean_pct=float(np.median(mean)) / blk * 100)


def strike_to_sound_samples(pn) -> int:
    """hammer_strike(ブロックの頭で反映)から、出力が 0 でなくなるまでのサンプル数(音源の中の遅れ)。"""
    syn = PianoSynth(FS, replace(pn, mech=MechanismParams()))
    syn.handle(Event(K.DAMPER_LIFT, 0.0, 0.0, 0, 0, {}))
    syn.render(64)
    syn.handle(Event(K.HAMMER_STRIKE, 0.0, 0.0, 0, 0, dict(velocity=0.5)))
    y = syn.render(512)
    nz = np.nonzero(np.abs(y) > 0)[0]
    return int(nz[0]) if len(nz) else -1


# ====================================================================== グラフ
def plot_overlay(rows, rec, path: Path):
    items = (("peak_dbfs", "peak [dB] (rel. to strongest)", "db"),
             ("rms01_dbfs", "RMS 0–0.1 s [dB] (rel. to strongest)", "db"),
             ("centroid_hz", "spectral centroid @0.1 s [Hz]", "abs"),
             ("slope_all_db_oct", "harmonic slope @0.1 s, all partials [dB/oct]", "abs"),
             ("slope_low_n1_8_db_oct", "harmonic slope @0.1 s, n1–8 [dB/oct]", "abs"))
    fig, axes = plt.subplots(len(items), len(NOTES), figsize=(4 * len(NOTES), 3.0 * len(items)), squeeze=False)
    vv = np.arange(1, 17)
    for j, note in enumerate(NOTES):
        rr = sorted([r for r in rows if r["note"] == note], key=lambda r: r["gf"])
        v80 = [r["v_m_s"] for r in rr if r["gf"] == 80][0]
        v1k = [r["v_m_s"] for r in rr if r["gf"] == 1000][0]
        xs = np.array([layer_of(r["v_m_s"], v80, v1k) for r in rr])
        rs = sorted([r for r in rec if r["note"] == note], key=lambda r: r["v"])
        for i, (k, lab, kind) in enumerate(items):
            ax = axes[i, j]
            yr = np.array([r[k] for r in rs], float)
            yn = np.array([r["new"][k] for r in rr], float)
            yt = np.array([r["temp"][k] for r in rr], float)
            if kind == "db":
                yr, yn, yt = yr - yr[-1], yn - yn[-1], yt - yt[-1]
            ax.plot(vv, yr, "o-", color="C0", ms=4, label="Salamander v1–v16")
            ax.plot(xs, yn, "^-", color="C3", label="PA1 hammer (80 gf=v1, 1000 gf=v16)")
            ax.plot(xs, yt, "s--", color="0.5", ms=4, label="P7 temp")
            ax.grid(alpha=0.3)
            ax.set_xlim(0.5, 16.5)
            if j == 0:
                ax.set_ylabel(lab, fontsize=8)
            if i == len(items) - 1:
                ax.set_xlabel("velocity layer v / press force mapped (log strike speed)")
            if i == 0:
                ax.set_title(note)
                if j == 0:
                    ax.legend(fontsize=7, loc="lower right")
            if i == 0 and j == 0:
                for r, x in zip(rr, xs):
                    ax.annotate(f"{r['gf']}", (x, yn[list(xs).index(x)]), fontsize=6, color="C3",
                                xytext=(0, 4), textcoords="offset points", ha="center")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_traces(rows, path: Path):
    fig, ax = plt.subplots(figsize=(7, 3.5))
    for r in rows:
        if r["trace"] is None:
            continue
        tr = np.array(r["trace"])
        t = np.arange(len(tr)) / FS * 1e3
        ax.plot(t, tr, label=f"{r['gf']} gf ({r['v_m_s']:.2f} m/s): contact {r['contact_ms']:.2f} ms, "
                             f"max {r['fmax_N']:.1f} N, x{r['n_contacts']}")
    ax.set_xlim(0, 6)
    ax.set_xlabel("time from hammer_strike [ms]")
    ax.set_ylabel("hammer force [N]")
    ax.set_title("C4 hammer force (PA1)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ====================================================================== 本体
def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    WAV.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    pn, _ = load_piano_params()
    pt, _ = load_piano_temp_params()
    print("physics (5 notes x 7 forces) ...", flush=True)
    ev_map = physics_events()
    print("synth + analysis ...", flush=True)
    rows = measure(ev_map, pn, pt)
    rec = json.load(open(P.OUT_DIR / "results.json"))["recordings"]
    targets = P.yaml.safe_load(open(P.TARGETS))["notes"] if hasattr(P, "yaml") else None
    plot_overlay(rows, rec, OUT / "pa1_velocity_vs_level_brightness_slope.png")
    plot_traces([r for r in rows if r["trace"] is not None], OUT / "pa1_hammer_force_C4.png")

    # 聞き比べ: C4 の押す力ごと(機構音あり)。単独の WAV と「仮の音 → PA1」を並べた WAV
    seq = []
    for gf in FORCES_GF:
        evs, v = ev_map[("C4", gf)]
        yn = render_new(evs, FS, 3.0, pn)
        yt = render_temp(evs, FS, 3.0, pt)
        sf.write(WAV / f"C4_{gf}gf_pa1.wav", yn, int(FS), subtype="FLOAT")
        seq += [yt, yn]
    sf.write(WAV / "compare_C4_temp_then_pa1_80_to_1000gf.wav", np.concatenate(seq), int(FS), subtype="FLOAT")
    # 和音・音階(200 gf)
    chord = chord_events([0, 4, 7, 12], 200.0, pedal=False)
    sf.write(WAV / "chord_C_E_G_C5_200gf.wav", render_new(chord, FS, 3.0, pn), int(FS), subtype="FLOAT")
    sf.write(WAV / "chord_C_E_G_C5_200gf_temp.wav", render_temp(chord, FS, 3.0, pt), int(FS), subtype="FLOAT")
    white = [0, 2, 4, 5, 7, 9, 11, 12]
    sc = scale_events(white, 200.0)
    sf.write(WAV / "scale_C4_C5_200gf.wav", render_new(sc, FS, 5.0, pn), int(FS), subtype="FLOAT")
    sc2 = scale_events(white, 1000.0)
    sf.write(WAV / "scale_C4_C5_1000gf.wav", render_new(sc2, FS, 5.0, pn), int(FS), subtype="FLOAT")
    # 全体の音量
    big = chord_events(list(range(13)), 1000.0, pedal=True)
    peak0 = chord_peak(pn, big)
    peak_spec = peak0 + pn.master_gain_db
    sf.write(WAV / "chord_13keys_1000gf_pedal.wav", render_new(big, FS, 2.5, pn), int(FS), subtype="FLOAT")
    # 計算時間・遅れ
    cb = callback_time(pn)
    lag = strike_to_sound_samples(pn)

    # ---- まとめ
    L = [f"PA1 summary ({time.strftime('%Y-%m-%d %H:%M')}), fs {FS:.0f} Hz. 弦の音(機構音なし)を PA0 の analyze で測った値"]
    L.append(f"spec: M_H {pn.hammer_mass * 1e3:.2f} g, K {pn.K:.3g}, p {pn.p}, alpha {pn.alpha}, Z {pn.Z:.3f} kg/s")
    L.append("")
    hdr = ("note", "gf", "v_m_s", "peak", "rms01", "cent", "slope_all", "slope_n1_8", "contact_ms", "Fmax_N", "n_cont",
           "rebound", "f1_cents", "B", "| temp peak", "cent", "slope_all", "slope_n1_8")
    L.append(" ".join(f"{h:>10s}" for h in hdr))
    for r in rows:
        n, t = r["new"], r["temp"]
        L.append(" ".join(f"{x:>10}" for x in (
            r["note"], r["gf"], f"{r['v_m_s']:.3f}", f"{n['peak_dbfs']:.1f}", f"{n['rms01_dbfs']:.1f}",
            f"{n['centroid_hz']:.0f}", f"{n['slope_all_db_oct']:.1f}", f"{n['slope_low_n1_8_db_oct']:.1f}",
            f"{r['contact_ms']:.2f}", f"{r['fmax_N']:.1f}", r["n_contacts"], f"{r['rebound_m_s']:.2f}",
            f"{n['cents_f1_et440']:.2f}", f"{n['B']:.3e}", f"| {t['peak_dbfs']:.1f}", f"{t['centroid_hz']:.0f}",
            f"{t['slope_all_db_oct']:.1f}", f"{t['slope_low_n1_8_db_oct']:.1f}")))
    L.append("")
    L.append("ranges 80 -> 1000 gf (PA1 | temp | recording v1 -> v16):")
    for note in NOTES:
        rr = {r["gf"]: r for r in rows if r["note"] == note}
        rs = sorted([r for r in rec if r["note"] == note], key=lambda r: r["v"])
        a, b = rr[80], rr[1000]
        L.append(f"  {note:3s} peak range {b['new']['peak_dbfs'] - a['new']['peak_dbfs']:5.1f} | "
                 f"{b['temp']['peak_dbfs'] - a['temp']['peak_dbfs']:5.1f} | {rs[-1]['peak_dbfs'] - rs[0]['peak_dbfs']:5.1f} dB;  "
                 f"centroid ratio {b['new']['centroid_hz'] / a['new']['centroid_hz']:.2f} | "
                 f"{b['temp']['centroid_hz'] / a['temp']['centroid_hz']:.2f} | {rs[-1]['centroid_hz'] / rs[0]['centroid_hz']:.2f};  "
                 f"slope_all {a['new']['slope_all_db_oct']:.1f}->{b['new']['slope_all_db_oct']:.1f} | "
                 f"{a['temp']['slope_all_db_oct']:.1f}->{b['temp']['slope_all_db_oct']:.1f} | "
                 f"{rs[0]['slope_all_db_oct']:.1f}->{rs[-1]['slope_all_db_oct']:.1f};  "
                 f"n1-8 {a['new']['slope_low_n1_8_db_oct']:.1f}->{b['new']['slope_low_n1_8_db_oct']:.1f} | "
                 f"{rs[0]['slope_low_n1_8_db_oct']:.1f}->{rs[-1]['slope_low_n1_8_db_oct']:.1f}")
    if targets:
        L.append("")
        L.append("f1 and B vs PA0 targets (all forces):")
        for note in NOTES:
            tg = targets[note]
            rr = [r for r in rows if r["note"] == note]
            dc = [r["new"]["cents_f1_et440"] - tg["first_partial_cents_vs_et440"]["value"] for r in rr]
            Bt = [i for i, k in enumerate(NOTES) if k == note][0]
            Bv = [r["new"]["B"] for r in rr]
            Bref = pn.wg.B_table[KEY[note]]
            L.append(f"  {note:3s} f1 - target: {min(dc):+.2f}..{max(dc):+.2f} c;  B {min(Bv):.3e}..{max(Bv):.3e} "
                     f"(spec {Bref:.3e}, PA0 all-v median {tg['B']['value']:.3e}); ratio "
                     f"{min(Bv) / Bref:.3f}..{max(Bv) / Bref:.3f}")
            del Bt
    L.append("")
    L.append(f"全体の音量: 13 keys 1000 gf pedal: peak at master 0 dB = {peak0:.2f} dBFS -> spec master {pn.master_gain_db} dB "
             f"-> {peak_spec:.2f} dBFS (master for -3 dBFS = {-3.0 - peak0:.1f} dB)")
    L.append(f"callback (offline, 13 keys struck at once, block {cb['block_ms']:.2f} ms): max {cb['max_ms']:.3f} ms = "
             f"{cb['max_pct']:.1f} % of block; first 16 blocks (hammer contact) max {cb['hammer_blocks_max_pct']:.1f} %; "
             f"mean {cb['mean_pct']:.1f} %")
    L.append(f"strike -> first nonzero output inside the synth: {lag} samples")
    L.append(f"elapsed {time.perf_counter() - t_all:.0f} s")
    (OUT / "pa1_summary.txt").write_text("\n".join(L) + "\n")
    json.dump(dict(rows=rows, peak0=peak0, peak_spec=peak_spec, callback=cb, lag_samples=lag),
              open(OUT / "pa1_results.json", "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
