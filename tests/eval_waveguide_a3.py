"""A3: 弾き始めの音と高い倍音のオフライン評価と、聞き比べ用の WAV。

実行:  .venv/bin/python tests/eval_waveguide_a3.py
出力:  tests/output/a3_eval.csv          … 13 音 × (A2 / A3 既定)、C4・E4・C5 の 4 通り、参照音 5 音の測定値
       tests/output/a3_eval/*.png        … グラフ(倍音の強さ、帯域の差、重心の時間変化)
       tests/output/a3_*.wav             … 聞き比べ用(下の一覧)

測り方: tests/a3_measure.py(A0 の analyze() + 倍音ごとの強さ・帯域・倍音の間の雑音・第 60 倍音までの T60)。
  合成音は A1/A2 と同じく 44.1 kHz、ダンパーなし、長さ 6 s、ピーク −75 dB の白色雑音を足して測る。
  参照音のない 8 音(C#4 など)は、参照音 5 音の中央値と比べる(目安)。
  A2 の項目(音高・うなり・T60)は tests/eval_waveguide_a2.py の summarize() で測る(同じ A0 の解析)。

聞き比べ用 WAV(44.1 kHz モノラル 24 bit、発音の 0.1 s 前から 4 s、最初の 1 s の RMS を −24 dBFS にそろえた):
  a3_{C4,E4,C5}_1_a2.wav       … A2 のまま
  a3_{C4,E4,C5}_2_tilt.wav     … 倍音の傾きを合わせたもの(フィルタで作る励振 + 鋭いパルス + 高い倍音の T60 の補正)
  a3_{C4,E4,C5}_3_tilt_a.wav   … それにこすれ音 (a) 弦の外(既定)
  a3_{C4,E4,C5}_4_tilt_b.wav   … それにこすれ音 (b) 弦の中
  a3_{C4,E4,C5}_5_ref.wav      … 参照音(人間の評価用。楽器の音としては使わない)
  そのほか(音量はそろえない): a3_chord13.wav(13 音同時、4 s 後にダンパー)、a3_damper_C4.wav(A1 と同じイベント)、
  a3_scale_C4_C5.wav(13 音を 1 s ずつ順に)
"""
from __future__ import annotations

import csv
import sys
import warnings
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
import eval_waveguide_a1 as e1  # noqa: E402
import eval_waveguide_a2 as e2  # noqa: E402
from analysis import harpsichord_a0 as a0  # noqa: E402
from src.audio.waveguide import A2_OVERRIDE, A3_OVERRIDE, midi_name, render_offline  # noqa: E402
from src.audio.waveguide import load_waveguide_params as _load  # noqa: E402
from src.events.types import EventKind  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)


def load_waveguide_params(**kw):
    """A5 以降も A3 の評価は響板なしで行う。"""
    return _load(**{**A3_OVERRIDE, **kw})

FS = e1.FS
OUT = ROOT / "tests" / "output"
EVAL_DIR = OUT / "a3_eval"
VARIANTS = {"a2": dict(A2_OVERRIDE), "tilt": dict(noise_mode="off"), "tilt_a": {},
            "tilt_b": dict(noise_mode="in", noise_level=1.0)}
# (b) の強さ 1.0: 0.3〜2.0 を試した中で、倍音の間の雑音(1〜10 kHz)が (a) に最も近づく値。2.0 にしても増えない
# (雑音の大部分がループの共振で倍音になり、倍音の間に残らないため)
LABEL = {"a2": "1_a2", "tilt": "2_tilt", "tilt_a": "3_tilt_a", "tilt_b": "4_tilt_b"}
LISTEN = e1.LISTEN_NOTES     # C4, E4, C5
REF = {"C4": ("381476__pjcohen__harpsichord_c3.wav", 0), "D4": ("381511__pjcohen__harpsichord_d3.wav", 2),
       "E4": ("381514__pjcohen__harpsichord_e3.wav", 4), "G4": ("381507__pjcohen__harpsichord_g3.wav", 7),
       "C5": ("381477__pjcohen__harpsichord_c4.wav", 12)}   # pitch_map.yaml の sounding_note で対応させた
BR_LO, BR_HI = 4800 * 0.8, 4800 * 1.2


def row_of(src: str, note: str, m: am.Measure, r, f0_nominal: float, T60_fn) -> dict:
    s2 = e2.summarize(r, f0_nominal, T60_fn)
    a = m.a0_attack
    out = {"source": src, "note": note}
    for t in am.TIMES:
        out[f"slope_{t}"] = m.slope[t]["all"]
        out[f"slope_lo_{t}"] = m.slope[t]["lo"]
        out[f"slope_hi_{t}"] = m.slope[t]["hi"]
        for b, v in zip(am.BAND_NAMES, m.bands[t]):
            out[f"band_{b}_{t}"] = v
        out[f"hnr_1-4k_{t}"] = m.hnr[t]["1-4k"]
        out[f"hnr_4-16k_{t}"] = m.hnr[t]["4-16k"]
    for t, v in m.inharm_hf.items():
        out[f"inharm_1-10k_{t}_db"] = 10 * np.log10(v)
    out["inharm_1-10k_ratio_0_300"] = m.inharm_hf["0-50ms"] / m.inharm_hf["300ms"]
    out["a0_inharm_frac_0"] = a["attack_inharmonic_energy_frac"]
    out["a0_inharm_ratio_0_300"] = a["attack_inharmonic_energy_frac"] / a["t300ms_inharmonic_energy_frac"]
    for k in ("0.05s_hz", "0.1s_hz", "0.2s_hz", "0.5s_hz", "1.0s_hz"):
        out[f"centroid_{k}"] = m.centroid.get(k, np.nan)
    for b, (v, c) in m.decay_ratio.items():
        out[f"T60_law_ratio_n{b}"] = v
    out.update({k: s2[k] for k in ("cents_fit", "beat_depth_med_db", "beat_period_min_s", "beat_period_max_s",
                                   "stage_p1", "T60_ratio_p3_20_med")})
    return out


def analyze_synth(key: int, variant: str) -> tuple[dict, am.Measure]:
    p, _ = load_waveguide_params(**VARIANTS[variant])
    name = midi_name(p.lowest_midi + key)
    y = e1.render_note(key, p, 6.0)
    rng = np.random.default_rng(1)
    floor = np.abs(y).max() * 10 ** (e1.NOISE_REL_DB / 20)   # A1/A2 と同じ: 録音の雑音の床の代わり
    path = EVAL_DIR / f"{name.replace('#', 's')}_{variant}.wav"
    sf.write(path, y + floor * rng.standard_normal(len(y)).astype(np.float32), FS, subtype="FLOAT")
    m, r = am.measure_file(path, name, p.f0(key))
    row = row_of(variant, name, m, r, p.f0(key), p.T60)
    row["peak"] = float(np.abs(y).max())
    return row, m


def analyze_ref(note: str) -> tuple[dict, am.Measure]:
    fn, k = REF[note]
    p, _ = load_waveguide_params()
    nominal = a0.et_freq(60 + k, 440.0)
    m, r = am.measure_file(a0.REF_DIR / fn, note, nominal)
    row = row_of("ref", note, m, r, nominal, p.T60)
    row["peak"] = np.nan
    return row, m


def evaluate():
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    rows, ms = [], {}
    for note in REF:
        r, m = analyze_ref(note)
        rows.append(r)
        ms[(note, "ref")] = m
    for k in range(13):
        name = midi_name(60 + k)
        vs = VARIANTS if name in LISTEN else ("a2", "tilt_a")
        for v in vs:
            r, m = analyze_synth(k, v)
            rows.append(r)
            ms[(name, v)] = m
        print(f"  {name} done", flush=True)
    with open(OUT / "a3_eval.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows, ms


# ---------------------------------------------------------------- 表

def fmt(x, f=".1f"):
    return "—" if x is None or not np.isfinite(x) else format(x, f)


def print_tables(rows: list[dict]) -> None:
    ref = {r["note"]: r for r in rows if r["source"] == "ref"}
    keys = [k for k in rows[0] if k not in ("source", "note", "peak")]
    med = {k: float(np.nanmedian([r[k] for r in ref.values()])) for k in keys}

    def target(note):
        return ref.get(note, med)

    order = {"ref": 0, "a2": 1, "tilt": 2, "tilt_a": 3, "tilt_b": 4}
    syn = sorted([r for r in rows if r["source"] != "ref"], key=lambda r: (a0.note_to_midi(r["note"]), order[r["source"]]))
    T = "0-50ms"
    print("\n### 表 1: 弾いた直後(0〜50 ms)の倍音の傾きと帯域(差 = 合成 − 参照音。参照音のない音は 5 音の中央値と比較 *)")
    print("| 音 | 方式 | 傾き dB/oct (差) | 傾き 0.1 s (差) | 帯域の差 dB 0–50 ms: <1k / 1–2k / 2–4k / 4–8k / 8–16k "
          "| 帯域の差 0.1 s: 4–8k / 8–16k | 重心 0.1 s Hz | ±20% |")
    print("|---|---|---|---|---|---|---|---|")
    for r in syn:
        t = target(r["note"])
        star = "" if r["note"] in ref else " *"
        bd = [r[f"band_{b}_{T}"] - t[f"band_{b}_{T}"] for b in am.BAND_NAMES]
        b1 = [r[f"band_{b}_0.1s"] - t[f"band_{b}_0.1s"] for b in ("4-8k", "8-16k")]
        c = r["centroid_0.1s_hz"]
        print(f"| {r['note']}{star} | {r['source']} | {fmt(r[f'slope_{T}'])} ({fmt(r[f'slope_{T}'] - t[f'slope_{T}'], '+.1f')}) | "
              f"{fmt(r['slope_0.1s'])} ({fmt(r['slope_0.1s'] - t['slope_0.1s'], '+.1f')}) | "
              + " / ".join(fmt(x, "+.1f") for x in bd) + " | " + " / ".join(fmt(x, "+.1f") for x in b1)
              + f" | {fmt(c, '.0f')} | {'OK' if BR_LO <= c <= BR_HI else 'NG'} |")
    for r in sorted(ref.values(), key=lambda r: a0.note_to_midi(r["note"])):
        print(f"| {r['note']} | 参照音 | {fmt(r[f'slope_{T}'])} | {fmt(r['slope_0.1s'])} | (値) "
              + " / ".join(fmt(r[f"band_{b}_{T}"]) for b in am.BAND_NAMES) + " | (値) "
              + " / ".join(fmt(r[f"band_{b}_0.1s"]) for b in ("4-8k", "8-16k")) + f" | {fmt(r['centroid_0.1s_hz'], '.0f')} | |")

    print("\n### 表 2: 倍音の間の雑音")
    print("| 音 | 方式 | 1–10 kHz の倍音の間 dB: 0–50 ms / 0.1 s / 300 ms | 同 0–50 ms / 300 ms の比 | 倍音対雑音 1–4k dB: 0–50 ms / 0.1 s "
          "| 4–16k: 0–50 ms / 0.1 s | A0 の割合(全帯域)0–50 ms (300 ms との比) |")
    print("|---|---|---|---|---|---|---|")
    for r in syn + sorted(ref.values(), key=lambda r: a0.note_to_midi(r["note"])):
        print(f"| {r['note']} | {r['source'] if r['source'] != 'ref' else '参照音'} | "
              f"{fmt(r['inharm_1-10k_0-50ms_db'])} / {fmt(r['inharm_1-10k_0.1s_db'])} / {fmt(r['inharm_1-10k_300ms_db'])} | "
              f"{fmt(r['inharm_1-10k_ratio_0_300'], '.0f')} | {fmt(r['hnr_1-4k_0-50ms'])} / {fmt(r['hnr_1-4k_0.1s'])} | "
              f"{fmt(r['hnr_4-16k_0-50ms'])} / {fmt(r['hnr_4-16k_0.1s'])} | "
              f"{fmt(r['a0_inharm_frac_0'], '.3f')} ({fmt(r['a0_inharm_ratio_0_300'], '.0f')}) |")

    print("\n### 表 3: 崩していないことの確認(音高・T60・うなり)と高い倍音の T60")
    print("| 音 | 方式 | f0 セント | T60 比 第3〜20(目標 = 各方式の T60(f)) | T60 / A0 の法則: n21–30 / n31–45 / n46–60 "
          "| うなり 深さ中央値 dB | 周期 s | ピーク |")
    print("|---|---|---|---|---|---|---|---|")
    for r in syn + sorted(ref.values(), key=lambda r: a0.note_to_midi(r["note"])):
        print(f"| {r['note']} | {r['source'] if r['source'] != 'ref' else '参照音'} | {fmt(r['cents_fit'], '+.2f')} | "
              f"{fmt(r['T60_ratio_p3_20_med'], '.3f')} | {fmt(r['T60_law_ratio_n21-30'], '.2f')} / "
              f"{fmt(r['T60_law_ratio_n31-45'], '.2f')} / {fmt(r['T60_law_ratio_n46-60'], '.2f')} | "
              f"{fmt(r['beat_depth_med_db'])} | {fmt(r['beat_period_min_s'], '.2f')}–{fmt(r['beat_period_max_s'], '.2f')} | "
              f"{fmt(r['peak'], '.3f')} |")

    # まとめ(13 音、A3 既定)
    for v in ("a2", "tilt_a"):
        rs = [r for r in syn if r["source"] == v]
        sd = [r[f"slope_{T}"] - target(r["note"])[f"slope_{T}"] for r in rs]
        bd = np.array([[r[f"band_{b}_{T}"] - target(r["note"])[f"band_{b}_{T}"] for b in am.BAND_NAMES] for r in rs])
        c = [r["centroid_0.1s_hz"] for r in rs]
        print(f"\n{v}: 13 音の傾きの差 {min(sd):+.1f}〜{max(sd):+.1f} dB/oct(平均 {np.mean(sd):+.1f}), 帯域の差の平均 "
              + " / ".join(f"{x:+.1f}" for x in bd.mean(0)) + f" dB, 重心 0.1 s {min(c):.0f}〜{max(c):.0f} Hz "
              f"({sum(BR_LO <= x <= BR_HI for x in c)}/13 が ±20%), f0 {min(r['cents_fit'] for r in rs):+.2f}〜"
              f"{max(r['cents_fit'] for r in rs):+.2f} セント, T60 比(第3〜20) {min(r['T60_ratio_p3_20_med'] for r in rs):.3f}〜"
              f"{max(r['T60_ratio_p3_20_med'] for r in rs):.3f}, うなり深さ {min(r['beat_depth_med_db'] for r in rs):.1f}〜"
              f"{max(r['beat_depth_med_db'] for r in rs):.1f} dB")


# ---------------------------------------------------------------- グラフ

def plots(ms: dict) -> None:
    for note in LISTEN:
        fig, axs = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
        for ax, t in zip(axs, am.TIMES):
            for src, sty in (("ref", "o-"), ("a2", "s-"), ("tilt_a", "^-")):
                m = ms[(note, src)]
                ax.plot(m.n, m.levels[t], sty, ms=3, lw=1, label={"ref": "reference", "a2": "A2", "tilt_a": "A3"}[src])
            ax.set_xscale("log", base=2)
            ax.set_title(f"{note} {t}")
            ax.set_xlabel("partial n")
            ax.grid(alpha=.3)
        axs[0].set_ylabel("dB re. partials 1-5 (0-50 ms)")
        axs[0].legend()
        fig.tight_layout()
        fig.savefig(EVAL_DIR / f"{note}_levels.png", dpi=110)
        plt.close(fig)
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
    for ax, t in zip(axs, ("0-50ms", "0.1s")):
        for i, (note, v) in enumerate([(n, v) for n in LISTEN for v in ("a2", "tilt_a")]):
            d = np.array(ms[(note, v)].bands[t]) - np.array(ms[(note, "ref")].bands[t])
            ax.bar(np.arange(5) + 0.13 * i, d, 0.13, label=f"{note} {'A2' if v == 'a2' else 'A3'}",
                   color=f"C{i // 2}", alpha=0.45 if v == "a2" else 1.0)
        ax.set_xticks(np.arange(5) + 0.33, am.BAND_NAMES)
        ax.axhline(0, color="k", lw=.8)
        ax.set_title(f"band energy: synth - reference, {t}")
        ax.grid(alpha=.3)
    axs[0].set_ylabel("dB")
    axs[0].legend(fontsize=7, ncol=3)
    fig.tight_layout()
    fig.savefig(EVAL_DIR / "bands.png", dpi=110)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    tq = (0.05, 0.1, 0.2, 0.5, 1.0)
    for i, note in enumerate(LISTEN):
        for src, sty in (("ref", "o-"), ("a2", "s:"), ("tilt_a", "^--")):
            c = ms[(note, src)].centroid
            ax.plot(tq, [c.get(f"{t}s_hz", np.nan) for t in tq], sty, color=f"C{i}", label=f"{note} {src}")
    ax.axhspan(BR_LO, BR_HI, color="0.9")
    ax.set_xscale("log")
    ax.set_xlabel("time after onset s")
    ax.set_ylabel("spectral centroid Hz")
    ax.legend(fontsize=7, ncol=3)
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(EVAL_DIR / "centroid.png", dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------- 聞き比べ用

def write_listening() -> list[str]:
    e1.LISTEN_LEN_S = 4.0
    names = []
    for note, k in LISTEN.items():
        for v in VARIANTS:
            p, _ = load_waveguide_params(**VARIANTS[v])
            y = e1.render_note(k, p, 4.2)
            fn = f"a3_{note}_{LABEL[v]}.wav"
            sf.write(OUT / fn, e1.fit_listen(y, e1.PRE_S), FS, subtype="PCM_24")
            names.append(fn)
        x, sr, _ = a0.load(a0.REF_DIR / REF[note][0])
        mm = x.mean(axis=1)
        onset, _ = a0.detect_onset(mm, sr)
        fn = f"a3_{note}_5_ref.wav"
        sf.write(OUT / fn, e1.fit_listen(mm, onset), FS, subtype="PCM_24")
        names.append(fn)
    return names


def write_demos() -> dict:
    res = {}
    p, _ = load_waveguide_params()
    e = e1.damper_events()
    y = render_offline(e, FS, 3.8, p)
    sf.write(OUT / "a3_damper_C4.wav", y, FS, subtype="PCM_24")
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
    sf.write(OUT / "a3_scale_C4_C5.wav", render_offline(e, FS, 0.1 + 13.0 + 0.3, p), FS, subtype="PCM_24")
    e = []
    for k in range(13):
        e += e1.pluck_events(0.1, k) + [e1.ev(EventKind.DAMPER_TOUCH, 4.1, k)]
    y = render_offline(e, FS, 4.5, p)
    sf.write(OUT / "a3_chord13.wav", y, FS, subtype="PCM_24")
    res["chord13_peak"] = float(np.abs(y).max())
    return res


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows, ms = evaluate()
    plots(ms)
    names = write_listening()
    demos = write_demos()
    print("\nWAV:", ", ".join(names))
    print_tables(rows)
    print("demos:", {k: (np.round(v, 1).tolist() if isinstance(v, list) else v) for k, v in demos.items()})


if __name__ == "__main__":
    main()
