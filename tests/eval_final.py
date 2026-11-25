"""人間の聴感調整(human_v1)を spec に反映した既定の音の評価と、聞き比べ用の WAV。

実行:  .venv/bin/python tests/eval_final.py
イベント: 物理の押す力 ×1 と同じ順番と時刻(tools/tone_tuner.py の events() と同じ。値は tests/a4_physics.py で測った)。
  13 音の測定は押して 5.8 s 保持(T60・うなりを測るため)。

測るもの(13 音。参照音のある 5 音は参照音も):
  f0 のずれ・T60 比(第 3〜20 倍音、8' の法則 T60(f) に対して)・うなりの深さ・明るさ(0.1 s)… tests/a3_measure.py(A2〜A5 と同じ)
  偶数 − 奇数・第 1〜3 倍音・帯域ごとのエネルギー … tools/tone_tuner.py の measure()(人間がツールで見た数値と同じ)
  明るさ 4800 Hz ±20% は参考値(CLAUDE.md)。判定せず、値と範囲の内外だけを書く。
  「8' のみ」= 既定から 4' を外した音(--synth 8ft)。4' の弦が偶数倍音に重なると T60 比・うなりが 8' の法則からずれるので、
  弦の 8' の部分が崩れていないことを分けて確かめる。

出力: tests/output/final_eval.csv と、聞き比べ(44.1 kHz モノラル 24 bit)
  final_{C4,E4,G4,C5}.wav     … 既定の音(押して 2.5 s 保持して離す。発音の 0.1 s 前から 4 s)
  final_{C4,E4,G4,C5}_ref.wav … 参照音。どちらも最初の 1 s の RMS を −24 dBFS にそろえた
  final_scale.wav             … C4〜C5 の 13 音の音階(各音 0.5 s。0.45 s でダンパーで止め、離す音も鳴る)。音量はそろえない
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
sys.path.insert(0, str(ROOT / "tools"))

import a3_measure as am  # noqa: E402
import eval_waveguide_a1 as e1  # noqa: E402
import eval_waveguide_a3 as e3  # noqa: E402
import tone_tuner as tt  # noqa: E402
from analysis import harpsichord_a0 as a0  # noqa: E402
from src.audio.waveguide import NO_4FT_OVERRIDE, load_waveguide_params, midi_name, render_offline  # noqa: E402
from src.events.types import Event, EventKind  # noqa: E402

warnings.filterwarnings("ignore")
FS = e1.FS
OUT = ROOT / "tests" / "output"
EVAL_DIR = OUT / "final_eval"
PRE = 0.2
LISTEN = {"C4": 0, "E4": 4, "G4": 7, "C5": 12}
REF = e3.REF
BR_LO, BR_HI = e3.BR_LO, e3.BR_HI


def press(t: float, key: int, hold: float) -> list[Event]:
    """1 回の打鍵(pluck の時刻 t、押したまま hold 秒)。順番と時刻は物理 ×1 と同じ。"""
    def e(kind, dt, **d):
        return Event(kind, t + dt, 0.0, key, 0, d)
    return [e(EventKind.DAMPER_LIFT, -0.019), e(EventKind.PLUCK, 0.0),
            e(EventKind.KEY_BOTTOM, 0.008, speed_mm_s=408.0), e(EventKind.JACK_RAIL, 0.009, speed_mm_s=321.0),
            e(EventKind.DAMPER_TOUCH, hold), e(EventKind.KEY_REST, hold + 0.001, speed_mm_s=82.0)]


def with_floor(y):
    rng = np.random.default_rng(1)
    return y + np.abs(y).max() * 10 ** (e1.NOISE_REL_DB / 20) * rng.standard_normal(len(y)).astype(np.float32)


def row_for(path, name, f0_nom, p, src, mono_or_stereo, sr, B):
    m, r = am.measure_file(path, name, f0_nom)
    row = e3.row_of(src, name, m, r, f0_nom, p.T60)
    t = tt.measure(mono_or_stereo, sr, f0_nom, B if B is not None else 0.0)
    row.update(eo_db=t["eo"], low3_db=t["low3"], cent_pow_hz=t["cent_pow"],
               **{f"band{i}_db": b for i, b in enumerate(t["bands"])})
    return row


def main():
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    p_def, _ = load_waveguide_params()
    p_8, _ = load_waveguide_params(**NO_4FT_OVERRIDE)
    rows = []
    # ---- 13 音
    for k in range(13):
        name = midi_name(60 + k)
        for src, p in (("final", p_def), ("8ft", p_8)):
            y = render_offline(press(PRE, k, 5.8), FS, PRE + 6.2, p)
            path = EVAL_DIR / f"{name.replace('#', 's')}_{src}.wav"
            yf = with_floor(y)
            sf.write(path, yf, FS, subtype="FLOAT")
            row = row_for(path, name, p.f0(k), p, src, yf.astype(float), FS, p.B(p.f0(k)))
            row["peak"] = float(np.abs(y).max())
            rows.append(row)
        print(f"  {name} done", flush=True)
    # ---- 参照音(5 音)
    for note, (fn, k) in REF.items():
        x, sr, _ = a0.load(a0.REF_DIR / fn)
        m = x.mean(axis=1)
        onset, _ = a0.detect_onset(m, sr)
        f0p, _, _ = a0.f0_pyin(m, sr, onset, a0.et_freq(60 + k, 440.0))
        prow, _ = a0.partial_peaks(m, sr, onset, f0p)
        f0, B, _ = a0.fit_B([r for r in prow if r["ok"]])
        row = row_for(a0.REF_DIR / fn, note, a0.et_freq(60 + k, 440.0), p_def, "ref", x, sr, None)
        t = tt.measure(x, sr, f0, B)          # 参照音は測った f0・B で倍音の位置を決める(ツールと同じ)
        row.update(eo_db=t["eo"], low3_db=t["low3"], cent_pow_hz=t["cent_pow"],
                   **{f"band{i}_db": b for i, b in enumerate(t["bands"])})
        row["peak"] = np.nan
        rows.append(row)
    with open(OUT / "final_eval.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    by = {(r["note"], r["source"]): r for r in rows}
    print("\n### 表 1: 13 音(既定の音 = 8' + 4'。括弧は 8' のみ)")
    print("| 音 | f0 セント | T60 比 第3〜20 | うなり 深さ dB | 明るさ 0.1 s Hz | 4800±20% | 偶数−奇数 dB | 第1〜3倍音 dB | ピーク |")
    print("|---|---|---|---|---|---|---|---|---|")
    for k in range(13):
        nm = midi_name(60 + k)
        a, b = by[(nm, "final")], by[(nm, "8ft")]
        c = a["centroid_0.1s_hz"]
        print(f"| {nm} | {a['cents_fit']:+.2f} ({b['cents_fit']:+.2f}) | {a['T60_ratio_p3_20_med']:.3f} "
              f"({b['T60_ratio_p3_20_med']:.3f}) | {a['beat_depth_med_db']:.1f} ({b['beat_depth_med_db']:.1f}) | "
              f"{c:.0f} ({b['centroid_0.1s_hz']:.0f}) | {'内' if BR_LO <= c <= BR_HI else '外'} | {a['eo_db']:+.1f} "
              f"({b['eo_db']:+.1f}) | {a['low3_db']:+.1f} | {a['peak']:.3f} |")
    print("\n### 表 2: 参照音との比較(参照音のある 5 音)")
    print("| 音 | 明るさ Hz 合成 / 参照 | 偶数−奇数 dB 合成 / 参照 | 第1〜3倍音 dB 合成 / 参照 | 帯域の差 dB(合成 − 参照): <0.5k / 0.5–1k / 1–2k / 2–4k / 4–8k / 8–16k |")
    print("|---|---|---|---|---|")
    diffs = []
    for note in REF:
        a, r = by[(note, "final")], by[(note, "ref")]
        d = [a[f"band{i}_db"] - r[f"band{i}_db"] for i in range(6)]
        diffs.append(d)
        print(f"| {note} | {a['centroid_0.1s_hz']:.0f} / {r['centroid_0.1s_hz']:.0f} | {a['eo_db']:+.1f} / {r['eo_db']:+.1f} | "
              f"{a['low3_db']:+.1f} / {r['low3_db']:+.1f} | " + " / ".join(f"{x:+.1f}" for x in d) + " |")
    d = np.array(diffs)
    print("| 平均 | | | | " + " / ".join(f"{x:+.1f}" for x in d.mean(0)) + f" (RMS {np.sqrt((d ** 2).mean()):.2f}) |")
    fin = [r for r in rows if r["source"] == "final"]
    c = [r["centroid_0.1s_hz"] for r in fin]
    print(f"\n既定の音: 明るさ {min(c):.0f}〜{max(c):.0f} Hz(4800 ±20% の内 {sum(BR_LO <= x <= BR_HI for x in c)}/13。参考値)、"
          f"f0 {min(r['cents_fit'] for r in fin):+.2f}〜{max(r['cents_fit'] for r in fin):+.2f} セント、"
          f"ピーク最大 {max(r['peak'] for r in fin):.3f}")

    # ---- 聞き比べ
    names = []
    for note, k in LISTEN.items():
        y = render_offline(press(PRE, k, 2.5), FS, PRE + 4.3, p_def)
        sf.write(OUT / f"final_{note}.wav", e1.fit_listen(y, PRE), FS, subtype="PCM_24")
        x, sr, _ = a0.load(a0.REF_DIR / REF[note][0])
        mm = x.mean(axis=1)
        onset, _ = a0.detect_onset(mm, sr)
        sf.write(OUT / f"final_{note}_ref.wav", e1.fit_listen(mm, onset), FS, subtype="PCM_24")
        names += [f"final_{note}.wav", f"final_{note}_ref.wav"]
    ev = []
    for k in range(13):
        ev += press(PRE + 0.5 * k, k, 0.45)
    y = render_offline(ev, FS, PRE + 0.5 * 13 + 0.8, p_def)
    sf.write(OUT / "final_scale.wav", y, FS, subtype="PCM_24")
    names.append("final_scale.wav")
    ev = []
    for k in range(13):
        ev += press(PRE, k, 3.0)
    y = render_offline(ev, FS, PRE + 3.5, p_def)
    print(f"13 音同時(同じサンプルで弾く)のピーク {np.abs(y).max():.3f}")
    print("WAV:", ", ".join(names))


if __name__ == "__main__":
    main()
