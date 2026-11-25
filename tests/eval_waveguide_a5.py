"""A5: 響板のオフライン評価と、聞き比べ用の WAV(A3 の最終版の WAV もここで書く)。

実行:  .venv/bin/python tests/eval_waveguide_a5.py
出力:  tests/output/a5_eval.csv        … 13 音 × (A3 の最終版 / 響板あり 標準)、C4・E4・C5 の弱め、参照音 5 音
       tests/output/a5_eval/*.png      … 包絡の比較(C4・E4・C5)
       tests/output/a5_*.wav, a3_final_*.wav … 聞き比べ用(下の一覧)

測り方:
  包絡の差 = 発音後 0.03〜0.33 s の倍音の強さ(tests/a5_envelope.py。各音の倍音の合計を 0 dB)を周波数で並べ、
    参照音の包絡(log f で直線補間)との差から中央値を引いたものの、中央絶対偏差 [dB]。
    参照音のない 8 音は、MIDI 番号が最も近い鍵盤の参照音(C4 D4 E4 G4 C5)と比べる(目安。* を付ける)。
  帯域・傾き・重心・倍音の間の雑音: tests/a3_measure.py(A3 と同じ)。
  音高・T60・うなり: tests/eval_waveguide_a2.py の summarize()(A2 と同じ)。T60 の比は A3 以降の目標 T60(f) に対して。

聞き比べ用 WAV(44.1 kHz モノラル 24 bit、発音の 0.1 s 前から 4 s、最初の 1 s の RMS を −24 dBFS にそろえた):
  a3_final_{C4,E4,C5}.wav     … A3 の最終版(こすれ音 (b)、響板なし)
  a5_{C4,E4,C5}_1_a3.wav      … A3 の最終版(上と同じ音。並べて聞くため)
  a5_{C4,E4,C5}_2_sb_weak.wav … 響板あり 弱め(共鳴の高さ × 0.5)
  a5_{C4,E4,C5}_3_sb_std.wav  … 響板あり 標準(既定)
  a5_{C4,E4,C5}_4_ref.wav     … 参照音(人間の評価用。楽器の音としては使わない)
  そのほか(音量はそろえない): a5_chord13.wav、a5_damper_C4.wav、a5_scale_C4_C5.wav
"""
from __future__ import annotations

import csv
import sys
import warnings
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import a3_measure as am  # noqa: E402
import a5_envelope as ae  # noqa: E402
import eval_waveguide_a1 as e1  # noqa: E402
import eval_waveguide_a3 as e3  # noqa: E402
from analysis import harpsichord_a0 as a0  # noqa: E402
from src.audio.waveguide import A3_OVERRIDE, load_waveguide_params, midi_name, render_offline  # noqa: E402
from src.events.types import EventKind  # noqa: E402

warnings.filterwarnings("ignore")
FS = e1.FS
OUT = ROOT / "tests" / "output"
EVAL_DIR = OUT / "a5_eval"
_sb = load_waveguide_params()[0].soundboard
VARIANTS = {"a3": dict(A3_OVERRIDE), "sb_weak": dict(soundboard=replace(_sb, strength=0.5)), "sb_std": {}}
LABEL = {"a3": "1_a3", "sb_weak": "2_sb_weak", "sb_std": "3_sb_std"}
LISTEN = e1.LISTEN_NOTES
REF = e3.REF
BR_LO, BR_HI = e3.BR_LO, e3.BR_HI


def env_diff(env: ae.Envelope, ref: ae.Envelope) -> float:
    s = env.ok & (env.f >= ref.f[ref.ok].min()) & (env.f <= ref.f[ref.ok].max())
    Lr = np.interp(np.log2(env.f[s]), np.log2(ref.f[ref.ok]), ref.L[ref.ok])
    d = env.L[s] - Lr
    d = d - np.median(d)
    return float(np.median(np.abs(d)))


def nearest_ref(name: str) -> str:
    m = a0.note_to_midi(name)
    return min(REF, key=lambda r: abs(a0.note_to_midi(r) - m))


def analyze(key: int, variant: str, ref_env: dict):
    p, _ = load_waveguide_params(**VARIANTS[variant])
    name = midi_name(p.lowest_midi + key)
    y = e1.render_note(key, p, 6.0)
    rng = np.random.default_rng(1)
    floor = np.abs(y).max() * 10 ** (e1.NOISE_REL_DB / 20)
    path = EVAL_DIR / f"{name.replace('#', 's')}_{variant}.wav"
    sf.write(path, y + floor * rng.standard_normal(len(y)).astype(np.float32), FS, subtype="FLOAT")
    m, r = am.measure_file(path, name, p.f0(key))
    row = e3.row_of(variant, name, m, r, p.f0(key), p.T60)
    row["peak"] = float(np.abs(y).max())
    env = ae.envelope_file(path, name, p.f0(key))
    rn = name if name in REF else nearest_ref(name)
    row["env_ref"] = rn
    row["env_diff_db"] = env_diff(env, ref_env[rn])
    return row, m, env


def evaluate():
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    rows, ms, envs = [], {}, {}
    ref_env = {}
    for note, (fn, k) in REF.items():
        nominal = a0.et_freq(60 + k, 440.0)
        ref_env[note] = ae.envelope_file(a0.REF_DIR / fn, note, nominal)
        m, r = am.measure_file(a0.REF_DIR / fn, note, nominal)
        row = e3.row_of("ref", note, m, r, nominal, load_waveguide_params()[0].T60)
        row.update(peak=np.nan, env_ref=note, env_diff_db=0.0)
        rows.append(row)
        ms[(note, "ref")], envs[(note, "ref")] = m, ref_env[note]
    for k in range(13):
        name = midi_name(60 + k)
        for v in (VARIANTS if name in LISTEN else ("a3", "sb_std")):
            row, m, env = analyze(k, v, ref_env)
            rows.append(row)
            ms[(name, v)], envs[(name, v)] = m, env
        print(f"  {name} done", flush=True)
    with open(OUT / "a5_eval.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows, ms, envs


def fmt(x, f=".1f"):
    return "—" if x is None or not np.isfinite(x) else format(x, f)


def print_tables(rows):
    ref = {r["note"]: r for r in rows if r["source"] == "ref"}
    order = {"a3": 1, "sb_weak": 2, "sb_std": 3}
    syn = sorted([r for r in rows if r["source"] != "ref"], key=lambda r: (a0.note_to_midi(r["note"]), order[r["source"]]))
    T = "0-50ms"
    print("\n### 表 1: 包絡・明るさ・帯域(差 = 合成 − 参照音。参照音のない音は最も近い参照音と比べる *)")
    print("| 音 | 方式 | 包絡の差 dB | 重心 0.1 s Hz | ±20% | 帯域の差 0–50 ms: <1k / 1–2k / 2–4k / 4–8k / 8–16k "
          "| 帯域の差 0.1 s: <1k / 1–2k / 2–4k / 4–8k / 8–16k | 傾きの差 dB/oct |")
    print("|---|---|---|---|---|---|---|---|")
    for r in syn:
        t = ref[r["env_ref"]]
        star = "" if r["note"] in ref else f" *({r['env_ref']})"
        b0 = [r[f"band_{b}_{T}"] - t[f"band_{b}_{T}"] for b in am.BAND_NAMES]
        b1 = [r[f"band_{b}_0.1s"] - t[f"band_{b}_0.1s"] for b in am.BAND_NAMES]
        c = r["centroid_0.1s_hz"]
        print(f"| {r['note']}{star} | {r['source']} | {fmt(r['env_diff_db'])} | {fmt(c, '.0f')} | "
              f"{'OK' if BR_LO <= c <= BR_HI else 'NG'} | " + " / ".join(fmt(x, "+.1f") for x in b0) + " | "
              + " / ".join(fmt(x, "+.1f") for x in b1) + f" | {fmt(r[f'slope_{T}'] - t[f'slope_{T}'], '+.1f')} |")
    print("\n### 表 2: 崩していないことの確認")
    print("| 音 | 方式 | f0 セント | T60 比 第3〜20 | うなり 深さ中央値 dB | 周期 s | 1–10 kHz の倍音の間 0–50 ms dB | ピーク |")
    print("|---|---|---|---|---|---|---|---|")
    for r in syn:
        print(f"| {r['note']} | {r['source']} | {fmt(r['cents_fit'], '+.2f')} | {fmt(r['T60_ratio_p3_20_med'], '.3f')} | "
              f"{fmt(r['beat_depth_med_db'])} | {fmt(r['beat_period_min_s'], '.2f')}–{fmt(r['beat_period_max_s'], '.2f')} | "
              f"{fmt(r['inharm_1-10k_0-50ms_db'])} | {fmt(r['peak'], '.3f')} |")
    for v in ("a3", "sb_std"):
        rs = [r for r in syn if r["source"] == v]
        bd = np.array([[r[f"band_{b}_{T}"] - ref[r["env_ref"]][f"band_{b}_{T}"] for b in am.BAND_NAMES] for r in rs])
        bd1 = np.array([[r[f"band_{b}_0.1s"] - ref[r["env_ref"]][f"band_{b}_0.1s"] for b in am.BAND_NAMES] for r in rs])
        c = [r["centroid_0.1s_hz"] for r in rs]
        own = [r["env_diff_db"] for r in rs if r["note"] in ref]
        print(f"\n{v}: 包絡の差 {min(r['env_diff_db'] for r in rs):.1f}〜{max(r['env_diff_db'] for r in rs):.1f} dB "
              f"(参照音のある 5 音の平均 {np.mean(own):.2f}), 重心 {min(c):.0f}〜{max(c):.0f} Hz "
              f"({sum(BR_LO <= x <= BR_HI for x in c)}/13), 帯域の差の平均 0–50 ms " + " / ".join(f"{x:+.1f}" for x in bd.mean(0))
              + " 0.1 s " + " / ".join(f"{x:+.1f}" for x in bd1.mean(0))
              + f" (RMS {np.sqrt(np.mean(np.concatenate([bd, bd1]) ** 2)):.2f}), f0 {min(r['cents_fit'] for r in rs):+.2f}〜"
              f"{max(r['cents_fit'] for r in rs):+.2f}, T60 比 {min(r['T60_ratio_p3_20_med'] for r in rs):.3f}〜"
              f"{max(r['T60_ratio_p3_20_med'] for r in rs):.3f}, うなり {min(r['beat_depth_med_db'] for r in rs):.1f}〜"
              f"{max(r['beat_depth_med_db'] for r in rs):.1f} dB, ピーク最大 {max(r['peak'] for r in rs):.3f}")


def plots(envs):
    for note in LISTEN:
        fig, ax = plt.subplots(figsize=(10, 4.2))
        for src, sty in (("ref", "o-"), ("a3", "s:"), ("sb_std", "^-")):
            e = envs[(note, src)]
            ax.semilogx(e.f[e.ok], e.L[e.ok], sty, ms=3, lw=1, label={"ref": "reference", "a3": "A3 final", "sb_std": "A5"}[src])
        ax.set_title(f"{note}: partial levels 0.03-0.33 s (0 dB = total)")
        ax.set_xlabel("frequency Hz")
        ax.set_ylabel("dB")
        ax.grid(alpha=.3, which="both")
        ax.legend()
        fig.tight_layout()
        fig.savefig(EVAL_DIR / f"{note}_envelope.png", dpi=110)
        plt.close(fig)


def write_listening():
    e1.LISTEN_LEN_S = 4.0
    names = []
    for note, k in LISTEN.items():
        for v in VARIANTS:
            p, _ = load_waveguide_params(**VARIANTS[v])
            y = e1.fit_listen(e1.render_note(k, p, 4.2), e1.PRE_S)
            fn = f"a5_{note}_{LABEL[v]}.wav"
            sf.write(OUT / fn, y, FS, subtype="PCM_24")
            names.append(fn)
            if v == "a3":
                sf.write(OUT / f"a3_final_{note}.wav", y, FS, subtype="PCM_24")
                names.append(f"a3_final_{note}.wav")
        x, sr, _ = a0.load(a0.REF_DIR / REF[note][0])
        mm = x.mean(axis=1)
        onset, _ = a0.detect_onset(mm, sr)
        fn = f"a5_{note}_4_ref.wav"
        sf.write(OUT / fn, e1.fit_listen(mm, onset), FS, subtype="PCM_24")
        names.append(fn)
    return names


def write_demos():
    res = {}
    p, _ = load_waveguide_params()
    e = e1.damper_events()
    y = render_offline(e, FS, 3.8, p)
    sf.write(OUT / "a5_damper_C4.wav", y, FS, subtype="PCM_24")
    env = np.sqrt(np.convolve(y.astype(float) ** 2, np.ones(220) / 220, mode="same"))
    i = int(1.1 * FS)
    below = np.nonzero(env[i:int(1.6 * FS) - 500] < env[i - 441] * 1e-3)[0]
    res["damper_to_minus60_ms"] = float(below[0] / FS * 1e3) if len(below) else None
    touches = [x.t_sim for x in e if x.kind == EventKind.DAMPER_TOUCH]
    res["click_db"] = e1.click_metric(y, touches, p.damper_ramp)
    e = []
    for k in range(13):
        t = 0.1 + 1.0 * k
        e += e1.pluck_events(t, k) + [e1.ev(EventKind.DAMPER_TOUCH, t + 0.95, k)]
    sf.write(OUT / "a5_scale_C4_C5.wav", render_offline(e, FS, 0.1 + 13.0 + 0.3, p), FS, subtype="PCM_24")
    e = []
    for k in range(13):
        e += e1.pluck_events(0.1, k) + [e1.ev(EventKind.DAMPER_TOUCH, 4.1, k)]
    y = render_offline(e, FS, 4.5, p)
    sf.write(OUT / "a5_chord13.wav", y, FS, subtype="PCM_24")
    res["chord13_peak"] = float(np.abs(y).max())
    return res


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, ms, envs = evaluate()
    plots(envs)
    names = write_listening()
    demos = write_demos()
    print("\nWAV:", ", ".join(names))
    print_tables(rows)
    print("demos:", {k: (np.round(v, 1).tolist() if isinstance(v, list) else v) for k, v in demos.items()})


if __name__ == "__main__":
    main()
