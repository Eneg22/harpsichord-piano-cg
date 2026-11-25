"""A3 の診断: 参照音と A2 の合成音(C4・E4・C5 ほか)の、弾き始めのスペクトルと高い倍音の減衰を比べる。

実行:  .venv/bin/python tests/diag_a3.py [--all-synth] [--set key=value ...]
       (合成を変える前の診断。合成は A2 の音。測り方は tests/a3_measure.py)
出力:  tests/output/a3_diag/{note}_levels.png   … 倍音ごとの強さ(0〜50 ms / 0.1 s / 0.5 s)参照音と合成
       tests/output/a3_diag/decay_high.png      … 倍音ごとの T60 と A0 の法則(第 60 倍音まで)
       tests/output/a3_diag/bands.png           … 帯域ごとのエネルギーの差
       標準出力に表(Markdown)
"""
from __future__ import annotations

import argparse
import sys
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
from analysis import harpsichord_a0 as a0  # noqa: E402
from src.audio.waveguide import A2_OVERRIDE, load_waveguide_params  # noqa: E402

OUT = ROOT / "tests" / "output" / "a3_diag"
REF = {"C4": ("381476__pjcohen__harpsichord_c3.wav", 0), "D4": ("381511__pjcohen__harpsichord_d3.wav", 2),
       "E4": ("381514__pjcohen__harpsichord_e3.wav", 4), "G4": ("381507__pjcohen__harpsichord_g3.wav", 7),
       "C5": ("381477__pjcohen__harpsichord_c4.wav", 12)}
SYN_NOTES = ("C4", "E4", "C5")


def synth_file(key: int, name: str, tag: str, override: dict) -> tuple[Path, float]:
    p, _ = load_waveguide_params(**override)
    y = e1.render_note(key, p, 6.0)
    rng = np.random.default_rng(1)
    floor = np.abs(y).max() * 10 ** (e1.NOISE_REL_DB / 20)   # A1/A2 と同じ: 録音の雑音の床の代わり
    path = OUT / f"{name}_{tag}.wav"
    sf.write(path, y + floor * rng.standard_normal(len(y)).astype(np.float32), e1.FS, subtype="FLOAT")
    return path, p.f0(key)


def f(x, fmt=".1f"):
    return "—" if x is None or not np.isfinite(x) else format(x, fmt)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all-synth", action="store_true", help="合成も参照音の 5 音すべてで測る")
    ap.add_argument("--set", nargs="*", default=[], help="A2 の音からの差し替え(例: exc_method=modal leak_coef=0.25)")
    args = ap.parse_args()
    override = dict(A2_OVERRIDE)   # 診断は A2 の音が基準(--set で差し替え)
    for kv in args.set:
        k, v = kv.split("=")
        try:
            override[k] = float(v)
        except ValueError:
            override[k] = v
    OUT.mkdir(parents=True, exist_ok=True)
    ref, syn = {}, {}
    for note, (fn, k) in REF.items():
        ref[note], _ = am.measure_file(a0.REF_DIR / fn, note, a0.et_freq(60 + k, 440.0))
    for note in (REF if args.all_synth else SYN_NOTES):
        path, f0 = synth_file(REF[note][1], note, "a2", override)
        syn[note], _ = am.measure_file(path, note, f0)

    # ---- 表 1: 傾き
    print("\n## 倍音の強さの傾き [dB/オクターブ](n=1〜60 全体 / n=1〜10 / n=11〜60)")
    print("| 音 | 元 | " + " | ".join(am.TIMES) + " |")
    print("|---|---|" + "---|" * len(am.TIMES))
    for note in REF:
        for src, d in (("ref", ref), ("A2", syn)):
            if note not in d:
                continue
            s = d[note].slope
            print(f"| {note} | {src} | " + " | ".join(f"{f(s[t]['all'])} ({f(s[t]['lo'])} / {f(s[t]['hi'])})"
                                               for t in am.TIMES) + " |")
    # ---- 表 2: 帯域
    print("\n## 帯域ごとのエネルギー [dB, 0〜16 kHz の合計に対して]、A2 − 参照音")
    print("| 音 | 時刻 | " + " | ".join(f"ref {b}" for b in am.BAND_NAMES) + " | " +
          " | ".join(f"差 {b}" for b in am.BAND_NAMES) + " |")
    print("|---|---|" + "---|" * (2 * len(am.BANDS)))
    for note in syn:
        for t in am.TIMES:
            rb, sb = np.array(ref[note].bands[t]), np.array(syn[note].bands[t])
            print(f"| {note} | {t} | " + " | ".join(f(v) for v in rb) + " | " + " | ".join(f(v, "+.1f") for v in sb - rb) + " |")
    # ---- 表 3: 雑音
    print("\n## 倍音の間の雑音")
    print("| 音 | 元 | A0 倍音外の割合 0–50ms / 300ms (比) | 倍音対雑音 dB 1–4k: 0–50ms / 0.1s / 0.5s | 4–16k: 0–50ms / 0.1s / 0.5s | 重心 0.05 / 0.1 / 0.5 s Hz |")
    print("|---|---|---|---|---|---|")
    for note in REF:
        for src, d in (("ref", ref), ("A2", syn)):
            if note not in d:
                continue
            m = d[note]
            a = m.a0_attack
            q = a["attack_inharmonic_energy_frac"], a["t300ms_inharmonic_energy_frac"]
            c = m.centroid
            print(f"| {note} | {src} | {q[0]:.4f} / {q[1]:.5f} ({q[0] / q[1]:.0f}) | "
                  + " / ".join(f(m.hnr[t]['1-4k']) for t in am.TIMES) + " | "
                  + " / ".join(f(m.hnr[t]['4-16k']) for t in am.TIMES) + " | "
                  + " / ".join(f(c.get(k, np.nan), ".0f") for k in ("0.05s_hz", "0.1s_hz", "0.5s_hz")) + " |")
    # ---- 表 4: 減衰
    print("\n## T60 / A0 の法則 T60(f)(倍音番号の区間ごとの中央値, 測れた倍音の数)")
    print("| 音 | 元 | " + " | ".join(f"n {lo}–{hi}" for lo, hi in am.DECAY_BINS) + " |")
    print("|---|---|" + "---|" * len(am.DECAY_BINS))
    for note in REF:
        for src, d in (("ref", ref), ("A2", syn)):
            if note not in d:
                continue
            print(f"| {note} | {src} | " + " | ".join(f"{f(v, '.2f')} ({c})" for v, c in d[note].decay_ratio.values()) + " |")

    # ---- グラフ
    for note in syn:
        fig, axs = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
        for ax, t in zip(axs, am.TIMES):
            ax.plot(ref[note].n, ref[note].levels[t], "o-", ms=3, label="reference")
            ax.plot(syn[note].n, syn[note].levels[t], "s-", ms=3, label="A2 synth")
            ax.set_xscale("log", base=2)
            ax.set_title(f"{note} {t}")
            ax.set_xlabel("partial n")
            ax.grid(alpha=.3)
        axs[0].set_ylabel("dB re. partials 1-5 (0-50 ms)")
        axs[0].legend()
        fig.tight_layout()
        fig.savefig(OUT / f"{note}_levels.png", dpi=110)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 5))
    for note, m in ref.items():
        ax.loglog(m.f, m.decay_T60, "o", ms=3, label=f"ref {note}")
    for note, m in syn.items():
        ax.loglog(m.f, m.decay_T60, "x", ms=4, label=f"A2 {note}")
    ff = np.geomspace(250, 16000)
    ax.loglog(ff, am.T60_law(ff), "k--", label="A0 law 5.73 (f/1k)^-0.75")
    ax.set_xlabel("partial frequency Hz")
    ax.set_ylabel("T60 s")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=.3, which="both")
    fig.tight_layout()
    fig.savefig(OUT / "decay_high.png", dpi=110)
    plt.close(fig)
    fig, axs = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    for ax, t in zip(axs, am.TIMES):
        for i, note in enumerate(syn):
            ax.bar(np.arange(5) + 0.25 * i, np.array(syn[note].bands[t]) - np.array(ref[note].bands[t]), 0.25, label=note)
        ax.set_xticks(np.arange(5) + 0.25, am.BAND_NAMES)
        ax.axhline(0, color="k", lw=.8)
        ax.set_title(f"A2 − reference, {t}")
        ax.grid(alpha=.3)
    axs[0].set_ylabel("band energy difference dB")
    axs[0].legend()
    fig.tight_layout()
    fig.savefig(OUT / "bands.png", dpi=110)
    plt.close(fig)
    print(f"\nグラフ: {OUT}")


if __name__ == "__main__":
    main()
