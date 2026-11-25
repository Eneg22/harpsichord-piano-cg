"""A5 の診断: 参照音のスペクトル包絡から全音に共通する山と谷(響板・胴の共鳴の候補)を求め、合成音と比べる。

実行:  .venv/bin/python tests/diag_a5.py [--a3] [--set key=value ...]
       (合成は既定の音。--a3 で A3 の最終版 = 響板なし。測り方は tests/a5_envelope.py)
出力:  tests/output/a5_diag/common_shape.png … 共通の形 R(f):参照音 11 音 / 低い 6 音 / 高い 5 音 / 合成 13 音
       tests/output/a5_diag/difference.png   … 参照音 − 合成(鍵盤の範囲の 5 音、倍音ごとの差を周波数で集めたもの)
       tests/output/a5_diag/a5_diag.json     … 響板フィルタのあてはめに使う値
       標準出力に表(Markdown)
"""
from __future__ import annotations

import argparse
import json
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

import a5_envelope as ae  # noqa: E402
import eval_waveguide_a1 as e1  # noqa: E402
from analysis import harpsichord_a0 as a0  # noqa: E402
from src.audio.waveguide import A3_OVERRIDE, load_waveguide_params, midi_name  # noqa: E402

warnings.filterwarnings("ignore")
OUT = ROOT / "tests" / "output" / "a5_diag"
KEYBOARD = ("C4", "D4", "E4", "G4", "C5")


def ref_envelopes() -> dict:
    pm = a0.load_pitch_map()
    out = {}
    for fn, e in pm.items():
        out[e["sounding_note"]] = ae.envelope_file(a0.REF_DIR / fn, e["sounding_note"], float(e["nominal_hz_A440"]))
    return dict(sorted(out.items(), key=lambda kv: a0.note_to_midi(kv[0])))


def synth_envelopes(override: dict, tag: str = "syn", out_dir: Path = OUT) -> dict:
    p, _ = load_waveguide_params(**override)
    out = {}
    for k in range(p.n_keys):
        name = midi_name(p.lowest_midi + k)
        y = e1.render_note(k, p, 1.0)
        rng = np.random.default_rng(1)
        y = y + np.abs(y).max() * 10 ** (e1.NOISE_REL_DB / 20) * rng.standard_normal(len(y)).astype(np.float32)
        path = out_dir / f"{name.replace('#', 's')}_{tag}.wav"
        sf.write(path, y, e1.FS, subtype="FLOAT")
        out[name] = ae.envelope_file(path, name, p.f0(k))
    return out


def difference(ref: dict, syn: dict, notes=KEYBOARD):
    """参照音 − 合成 を倍音ごとに取り(同じ音・同じ倍音番号)、周波数の区間で集める(中央値)。"""
    edges = ae.bin_edges()
    centers = np.sqrt(edges[:-1] * edges[1:])
    ff, dd = [], []
    for nt in notes:
        r, s = ref[nt], syn[nt]
        m = min(len(r.n), len(s.n))
        ok = r.ok[:m] & s.ok[:m]
        ff += list(r.f[:m][ok])
        dd += list((r.L[:m] - s.L[:m])[ok])
    ff, dd = np.array(ff), np.array(dd)
    med = np.full(len(centers), np.nan)
    cnt = np.zeros(len(centers), int)
    for k, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        s = (ff >= lo) & (ff < hi)
        cnt[k] = s.sum()
        if s.sum() >= 2:
            med[k] = np.median(dd[s])
    return centers, med, cnt, ff, dd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", nargs="*", default=[], help="合成のパラメータの差し替え(例: noise_level=0.3)")
    ap.add_argument("--a3", action="store_true", help="合成を A3 の最終版(響板なし)にする。響板のあてはめの入力を作るとき")
    args = ap.parse_args()
    override = dict(A3_OVERRIDE) if args.a3 else {}
    for kv in args.set:
        k, v = kv.split("=")
        override[k] = {"True": True, "False": False}.get(v, v)
        try:
            override[k] = float(v)
        except ValueError:
            pass
    OUT.mkdir(parents=True, exist_ok=True)
    ref = ref_envelopes()
    syn = synth_envelopes(override)
    allr = list(ref.values())
    c, R_all, used, rms = ae.common_shape(allr)
    _, R_lo, _, _ = ae.common_shape([ref[n] for n in ("C2", "C3", "C4", "D4", "E4", "G4")])
    _, R_hi, _, _ = ae.common_shape([ref[n] for n in ("C5", "D5", "E5", "G5", "C6")])
    _, R_kb, _, _ = ae.common_shape([ref[n] for n in KEYBOARD])
    _, R_syn, used_s, rms_s = ae.common_shape(list(syn.values()))
    cd, D, cnt, ff, dd = difference(ref, syn)

    print(f"\n参照音 11 音: 観測 {int(used.sum())} 倍音、残差の RMS {rms:.1f} dB / 合成 13 音: {int(used_s.sum())} 倍音、{rms_s:.1f} dB")
    # 比べるときは、どの曲線も 600 Hz〜15 kHz で直線を引いてそろえる(範囲が違うと直線の分が違うため)
    LO, HI = 600.0, 15000.0
    Rd = {k: ae.detrend(c, v, LO, HI) for k, v in (("all", R_all), ("lo", R_lo), ("hi", R_hi), ("kb", R_kb), ("syn", R_syn))}
    print("\n## 参照音の共通の形 R(f) の山と谷(11 音。卓越度 ≥ 1.5 dB)。右の列は同じ区間の値"
          f"(どれも {LO:.0f} Hz〜{HI / 1000:.0f} kHz で直線を引いてそろえた)")
    print("| 種類 | 周波数 Hz | R dB(11 音) | 卓越度 dB | 低い 6 音(C2–G4) | 高い 5 音(C5–C6) | 鍵盤 5 音 | 合成 13 音 | 参照 − 合成(鍵盤 5 音の倍音ごと) |")
    print("|---|---|---|---|---|---|---|---|---|")
    ex = ae.extrema(c, R_all)
    for kind, f, v, prom in ex:
        k = int(np.argmin(np.abs(c - f)))
        g = lambda a: "—" if not np.isfinite(a[k]) else f"{a[k]:+.1f}"
        print(f"| {kind} | {f:.0f} | {v:+.1f} | {prom:.1f} | {g(Rd['lo'])} | {g(Rd['hi'])} | {g(Rd['kb'])} | {g(Rd['syn'])} | {g(D)} |")
    print("\n## 鍵盤 5 音の第 1〜6 倍音: 参照音 − 合成 [dB](0 dB = 各音の倍音のパワーの合計)")
    print("| 音 | n=1 | 2 | 3 | 4 | 5 | 6 |")
    print("|---|---|---|---|---|---|---|")
    for nt in KEYBOARD:
        print(f"| {nt} | " + " | ".join(f"{ref[nt].L[i] - syn[nt].L[i]:+.1f}" for i in range(6)) + " |")
    print("\n## 参照 − 合成(鍵盤 5 音、倍音ごとの差の中央値。1/6 オクターブ)")
    print("| 区間の中心 Hz | " + " | ".join(f"{x:.0f}" for x in cd[(cd > 240) & (cd < 16500)]) + " |")
    print("|---|" + "---|" * int(((cd > 240) & (cd < 16500)).sum()))
    sel = (cd > 240) & (cd < 16500)
    print("| 差 dB | " + " | ".join("—" if not np.isfinite(x) else f"{x:+.1f}" for x in D[sel]) + " |")
    print("| 倍音の数 | " + " | ".join(str(x) for x in cnt[sel]) + " |")
    json.dump({"centers_hz": c.tolist(), "R_ref_all": np.nan_to_num(R_all, nan=0).tolist(),
               "R_syn": np.nan_to_num(R_syn, nan=0).tolist(), "D": [None if not np.isfinite(x) else float(x) for x in D],
               "D_count": cnt.tolist(), "diff_f": ff.tolist(), "diff_db": dd.tolist(), "extrema": ex},
              open(OUT / "a5_diag.json", "w"), indent=1)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.semilogx(c, R_all, "k-", lw=2, label="reference, 11 notes (C2-C6)")
    ax.semilogx(c, Rd["lo"], "-", alpha=.6, label="reference, low 6 (C2-G4), detrended 600-15k")
    ax.semilogx(c, Rd["hi"], "-", alpha=.6, label="reference, high 5 (C5-C6), detrended")
    ax.semilogx(c, Rd["syn"], "r--", lw=1.5, label="synth, 13 notes, detrended")
    for kind, f, v, prom in ex:
        ax.annotate(f"{f:.0f}", (f, v), textcoords="offset points", xytext=(0, 6 if kind == "山" else -12), ha="center", fontsize=7)
    ax.set_xlabel("frequency Hz")
    ax.set_ylabel("common shape R(f) dB")
    ax.grid(alpha=.3, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "common_shape.png", dpi=110)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.semilogx(ff, dd, ".", ms=3, alpha=.3, label="per partial (5 notes)")
    ax.semilogx(cd, D, "k-o", ms=3, label="median per 1/6 octave")
    ax.axhline(0, color="k", lw=.8)
    ax.set_xlim(200, 17000)
    ax.set_ylim(-25, 25)
    ax.set_xlabel("frequency Hz")
    ax.set_ylabel("reference - synth dB")
    ax.grid(alpha=.3, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "difference.png", dpi=110)
    plt.close(fig)
    print(f"\nグラフ: {OUT}")


if __name__ == "__main__":
    main()
