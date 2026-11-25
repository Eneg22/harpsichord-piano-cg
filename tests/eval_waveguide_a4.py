"""A4: 機構音と 4' の弦(試作)のオフライン評価と、聞き比べ用の WAV。

実行:  .venv/bin/python tests/eval_waveguide_a4.py
音の元: ヘッドレスの物理(tests/a4_physics.py。GUI と同じ組み立てと検出)で 1 鍵を押して離したイベント列を、
  鍵番号だけ替えて各音に使う。押す力 ×1 = 50 gf(spec の input.press_force)、×4 = 200 gf。

出力:
  tests/output/a4_eval.csv … 13 音 × (A5 = 機構音なし / A4 標準)の音高・T60・うなり・明るさ
  聞き比べ(44.1 kHz モノラル 24 bit、発音の 0.1 s 前から 4 s。押して 2.5 s 保持して離す = 離す音も入る):
    a4_{C4,E4,C5}_1_none.wav    … 機構音なし(A5)
    a4_{C4,E4,C5}_2_weak.wav    … 機構音 弱め(−6 dB)
    a4_{C4,E4,C5}_3_std.wav     … 機構音 標準(既定)
    a4_{C4,E4,C5}_4_std_x4.wav  … 標準、押す力 ×4(音量の倍率は 3_std と同じ。強く押した分だけ機構音が大きい)
    a4_{C4,E4,C5}_5_ref.wav     … 参照音
    1〜3 と 5 は最初の 1 s の RMS を −24 dBFS にそろえた。4 は 3 と同じ倍率。
    a4ft_{C4,E4,C5}_{1_none,2_m18,3_m12,4_m6,5_ref}.wav … 4' なし / 4' −18 / −12 / −6 dB / 参照音(機構音は標準。音量はそろえた)
    a4_repeat_C4.wav … C4 を ×1 で 4 回、×4 で 4 回(音量はそろえない)
"""
from __future__ import annotations

import csv
import sys
import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import a3_measure as am  # noqa: E402
import a4_physics as ph  # noqa: E402
import diag_4ft as d4  # noqa: E402
import diag_a4 as da  # noqa: E402
import eval_waveguide_a1 as e1  # noqa: E402
import eval_waveguide_a3 as e3  # noqa: E402
from analysis import harpsichord_a0 as a0  # noqa: E402
from src.audio.waveguide import A5_OVERRIDE, load_waveguide_params, midi_name, render_offline  # noqa: E402
from src.events.types import EventKind  # noqa: E402

warnings.filterwarnings("ignore")
FS = e1.FS
OUT = ROOT / "tests" / "output"
EVAL_DIR = OUT / "a4_eval"
PRE = 0.2                     # 最初の pluck の時刻(発音検出のための無音)
LISTEN = e1.LISTEN_NOTES
REF = e3.REF
BR_LO, BR_HI = e3.BR_LO, e3.BR_HI
_p = load_waveguide_params()[0]
MECH = {"none": dict(A5_OVERRIDE), "weak": dict(mech=replace(_p.mech, strength_db=-6.0)), "std": {}}
FOUR = {"1_none": None, "2_m18": -18.0, "3_m12": -12.0, "4_m6": -6.0}


def physics(force_scale: float, hold: float):
    """物理のイベント列。最初の pluck が PRE になるようにずらす。"""
    evs, total = ph.press_events(force_scale, t_press=0.1, hold=hold, tail=1.5)
    t_pl = [e.t_sim for e in evs if e.kind == EventKind.PLUCK][0]
    sh = PRE - t_pl
    return [replace(e, t_sim=e.t_sim + sh) for e in evs if e.t_sim + sh >= 0], total + sh


def render(evs, key, p, dur):
    return render_offline([replace(e, key_id=key) for e in evs], FS, dur, p)


def with_floor(y):
    rng = np.random.default_rng(1)
    return y + np.abs(y).max() * 10 ** (e1.NOISE_REL_DB / 20) * rng.standard_normal(len(y)).astype(np.float32)


def listen_gain(y, onset_s):
    i0 = int(round((onset_s - e1.LISTEN_PRE_S) * FS))
    a = int(e1.LISTEN_PRE_S * FS)
    seg = y[i0:].astype(float)
    return 10 ** (e1.LISTEN_RMS_DB / 20) / np.sqrt(np.mean(seg[a:a + FS] ** 2))


def cut(y, onset_s, g):
    """発音の 0.1 s 前から 4 s。倍率 g。最後をフェード。"""
    n = int(round((e1.LISTEN_PRE_S + e1.LISTEN_LEN_S) * FS))
    i0 = int(round((onset_s - e1.LISTEN_PRE_S) * FS))
    seg = np.pad(y[i0:i0 + n].astype(float), (0, max(0, n - len(y[i0:i0 + n]))))
    seg *= g
    f = int(e1.FADE_S * FS)
    seg[-f:] *= np.linspace(1, 0, f)
    return np.clip(seg, -1, 1)


def thump_row(path, name, f0, tag):
    r, _ = da.analyze(path, name, f0)
    return dict(note=name, src=tag, rel=r["rel_db"], cen=r["centroid"], dur=r["dur20_ms"], tpk=r["t_peak_ms"],
                bands=r["band_db"])


def main():
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    ev1, T1 = physics(1.0, 2.5)
    ev4, _ = physics(4.0, 2.5)
    ev_long, T_long = physics(1.0, 5.8)
    t_ev = {e.kind.value: e.t_sim - PRE for e in ev1}
    print("物理 ×1 のイベント(pluck からの時刻 ms):",
          {k: round(v * 1e3, 1) for k, v in t_ev.items()})
    sp = {f"x{s}": {e.kind.value: round(e.data["speed_mm_s"]) for e in evs if "speed_mm_s" in e.data}
          for s, evs in ((1, ev1), (4, ev4))}
    print("当たる速さ mm/s:", sp)

    # ---- 聞き比べ(機構音)と、機構音の診断の比較
    thump = []
    names = []
    dur = PRE + 4.5
    for note, k in LISTEN.items():
        p0 = load_waveguide_params()[0]
        ys = {v: render(ev1, k, load_waveguide_params(**MECH[v])[0], dur) for v in MECH}
        ys["std_x4"] = render(ev4, k, p0, dur)
        for v, y in ys.items():
            path = EVAL_DIR / f"{note}_{v}.wav"
            sf.write(path, with_floor(y), FS, subtype="FLOAT")
            thump.append(thump_row(path, note, p0.f0(k), v))
        g_std = listen_gain(ys["std"], PRE)
        for i, v in enumerate(("none", "weak", "std", "std_x4")):
            g = g_std if v == "std_x4" else listen_gain(ys[v], PRE)
            fn = f"a4_{note}_{i + 1}_{v}.wav"
            sf.write(OUT / fn, cut(ys[v], PRE, g), FS, subtype="PCM_24")
            names.append(fn)
        x, sr, _ = a0.load(a0.REF_DIR / REF[note][0])
        mm = x.mean(axis=1)
        onset, _ = a0.detect_onset(mm, sr)
        fn = f"a4_{note}_5_ref.wav"
        sf.write(OUT / fn, e1.fit_listen(mm, onset), FS, subtype="PCM_24")
        names.append(fn)
        thump.append(thump_row(a0.REF_DIR / REF[note][0], note, p0.f0(k), "ref"))
        # 4'
        for tag, db in FOUR.items():
            p = replace(p0, four_ft_db=db)
            y = render(ev1, k, p, dur)
            fn = f"a4ft_{note}_{tag}.wav"
            sf.write(OUT / fn, cut(y, PRE, listen_gain(y, PRE)), FS, subtype="PCM_24")
            names.append(fn)
        sf.write(OUT / f"a4ft_{note}_5_ref.wav", e1.fit_listen(mm, onset), FS, subtype="PCM_24")
        names.append(f"a4ft_{note}_5_ref.wav")
        print(f"  {note} WAV done", flush=True)

    # 連打(×1 を 4 回、×4 を 4 回)
    evr = []
    for i, s in enumerate((1.0,) * 4 + (4.0,) * 4):
        e, _ = physics(s, 0.35)
        evr += [replace(x, t_sim=x.t_sim + 0.8 * i) for x in e]
    sf.write(OUT / "a4_repeat_C4.wav", render(evr, 0, load_waveguide_params()[0], 0.8 * 8 + 1.0), FS, subtype="PCM_24")
    names.append("a4_repeat_C4.wav")

    print("\n### 表 1: 機構音の診断(0〜60 ms の 1 kHz 未満・倍音の外。tests/diag_a4.py と同じ測り方)")
    print("| 音 | 方式 | 大きさ dB(倍音全体に対して) | 重心 Hz | −20 dB まで ms | 山の時刻 ms | 帯域 dB: 20–63 / 63–125 / 125–250 / 250–500 / 500–1k |")
    print("|---|---|---|---|---|---|---|")
    for r in thump:
        print(f"| {r['note']} | {r['src']} | {r['rel']:.1f} | {r['cen']:.0f} | {r['dur']:.0f} | {r['tpk']:+.0f} | "
              + " / ".join(f"{b:.0f}" for b in r["bands"]) + " |")

    # ---- 4' の偶数倍音の強さ(参照音と同じ測り方)と明るさ
    print("\n### 表 2: 4' の弦 — 偶数倍音の強さ(偶数と奇数の上乗せの差の半分 dB。0.03–0.33 s / 0.5–1.0 s)と明るさ")
    print("| 音 | 4' なし | −18 dB | −12 dB | −6 dB | 参照音 |")
    print("|---|---|---|---|---|---|")
    for note, k in LISTEN.items():
        cells = []
        for tag, db in FOUR.items():
            p = replace(load_waveguide_params()[0], four_ft_db=db)
            y = render(ev_long, k, p, PRE + 3.0)
            path = EVAL_DIR / f"{note}_4ft_{tag}.wav"
            sf.write(path, with_floor(y), FS, subtype="FLOAT")
            ex = d4.even_excess(path, p.f0(k))
            m, _ = am.measure_file(path, note, p.f0(k))
            cells.append(f"{ex[0]:+.1f} / {ex[1]:+.1f}, {m.centroid['0.1s_hz']:.0f} Hz")
        rp = a0.REF_DIR / REF[note][0]
        ex = d4.even_excess(rp, a0.et_freq(60 + k, 440.0))
        m, _ = am.measure_file(rp, note, a0.et_freq(60 + k, 440.0))
        cells.append(f"{ex[0]:+.1f} / {ex[1]:+.1f}, {m.centroid['0.1s_hz']:.0f} Hz")
        print(f"| {note} | " + " | ".join(cells) + " |")

    # ---- 13 音: 崩していないこと(押して 5.8 s 保持)
    rows = []
    for k in range(13):
        name = midi_name(60 + k)
        for v in ("none", "std"):
            p, _ = load_waveguide_params(**MECH[v])
            y = render(ev_long, k, p, min(T_long, PRE + 6.2))
            path = EVAL_DIR / f"{name.replace('#', 's')}_13_{v}.wav"
            sf.write(path, with_floor(y), FS, subtype="FLOAT")
            m, r = am.measure_file(path, name, p.f0(k))
            row = e3.row_of(v, name, m, r, p.f0(k), p.T60)
            row["peak"] = float(np.abs(y).max())
            rows.append(row)
    with open(OUT / "a4_eval.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("\n### 表 3: 13 音(物理 ×1 のイベントで、押して 5.8 s 保持)— 崩していないことの確認")
    print("| 音 | f0 セント なし→標準 | T60 比 第3〜20 | うなり 深さ中央値 dB | 重心 0.1 s Hz | ±20% | ピーク |")
    print("|---|---|---|---|---|---|---|")
    by = {(r["note"], r["source"]): r for r in rows}
    for k in range(13):
        nm = midi_name(60 + k)
        a, b = by[(nm, "none")], by[(nm, "std")]
        c = b["centroid_0.1s_hz"]
        print(f"| {nm} | {a['cents_fit']:+.2f} → {b['cents_fit']:+.2f} | {a['T60_ratio_p3_20_med']:.3f} → "
              f"{b['T60_ratio_p3_20_med']:.3f} | {a['beat_depth_med_db']:.1f} → {b['beat_depth_med_db']:.1f} | "
              f"{a['centroid_0.1s_hz']:.0f} → {c:.0f} | {'OK' if BR_LO <= c <= BR_HI else 'NG'} | "
              f"{a['peak']:.3f} → {b['peak']:.3f} |")
    print("\nWAV:", ", ".join(names))


if __name__ == "__main__":
    main()
