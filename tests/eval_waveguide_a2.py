"""A2: うなりと 2 段の減衰のオフライン評価と、聞き比べ用の WAV。

実行:  .venv/bin/python tests/eval_waveguide_a2.py
出力:  tests/output/a2_eval.csv     … 13 音 × (A1 / A2 標準) と、C4・E4・C5 の強さ違い、参照音 5 音の測定値
       tests/output/a2_*.wav        … 聞き比べ用(下の一覧)
       tests/output/a2_eval/        … 解析に使った合成音(float WAV)

測り方: A1 の評価(tests/eval_waveguide_a1.py)と同じ。A0 の analyze() に合成音のファイルを渡す。
  fs 44.1 kHz、ダンパーなし、長さ 6 s、ピーク −75 dB の白色雑音を足す(録音の雑音の床の代わり。A1 と同じ理由)。
  うなり   = A0 の beating():倍音ごとの dB 包絡の直線からの残差に正弦波をあてはめた周期と深さ(山谷 = 2·振幅)。
             「低い倍音」= 第 1〜5 倍音。深さの中央値と、周期の範囲を出す。
  2 段減衰 = A0 の T60_early(ピークから 1 s)と T60_late(それ以降)の比 late/early。2 以上を「あり」とする(仮の判定)。
  f0       = 倍音のあてはめの f0(A0 の f0_fit)と平均律の差 [セント]。
  T60 の比 = 測った T60 / A1 の目標 T60(f)。第 3〜20 倍音の中央値(第 1・2 倍音は 2 段減衰で意図的に変えるので分ける)。
参照音も同じ解析にかける(C4, D4, E4, G4, C5。鍵盤の範囲にある 5 音)。

聞き比べ用 WAV(44.1 kHz モノラル 24 bit、発音の 0.1 s 前から 6 s、最後 50 ms でフェード、最初の 1 s の RMS を −24 dBFS):
  a2_{C4,E4,C5}_a1.wav      … A1 のまま(うなりなし)
  a2_{C4,E4,C5}_weak.wav    … うなり弱め(mix × 0.55)
  a2_{C4,E4,C5}_std.wav     … うなり標準(既定)
  a2_{C4,E4,C5}_strong.wav  … うなり強め(mix × 1.5)
  a2_ref_{C4,E4,C5}.wav     … 参照音(人間の評価用。楽器の音としては使わない)
  そのほか(音量はそろえない): a2_scale_C4_C5.wav(13 音を 1 s ずつ順に)、a2_chord13.wav(13 音同時、4 s 後にダンパー)、
  a2_damper_C4.wav(pluck → 1 s 後に damper_touch、短い押し、180 ms 周期の連打。A1 と同じイベント)
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import eval_waveguide_a1 as e1  # noqa: E402  (A1 と同じ鳴らし方・聞き比べの整え方を使う)
from analysis import harpsichord_a0 as a0  # noqa: E402
from src.audio.waveguide import midi_name, polarizations, render_offline  # noqa: E402

load_waveguide_params = e1.load_waveguide_params   # A3 以降も A2 の評価は A2 の音で行う
from src.events.types import EventKind  # noqa: E402

FS = e1.FS
OUT = ROOT / "tests" / "output"
EVAL_DIR = OUT / "a2_eval"
EVAL_LEN_S = 6.0
LISTEN_LEN_S = 6.0        # うなりの周期は長い(最大約 7 s)ので、参照音の長さ(約 6 s)いっぱいにする
LOW = 5                   # 「低い倍音」= 第 1〜5 倍音
TWO_STAGE_RATIO = 2.0     # T60_late / T60_early がこれ以上で 2 段減衰「あり」(仮の判定)
VARIANTS = {"a1": dict(beat_enabled=False), "weak": dict(mix_scale=0.55), "std": {}, "strong": dict(mix_scale=1.5)}
LISTEN_NOTES = e1.LISTEN_NOTES           # C4, E4, C5
REF_NOTES = {"C4": "381476__pjcohen__harpsichord_c3.wav", "D4": "381511__pjcohen__harpsichord_d3.wav",
             "E4": "381514__pjcohen__harpsichord_e3.wav", "G4": "381507__pjcohen__harpsichord_g3.wav",
             "C5": "381477__pjcohen__harpsichord_c4.wav"}   # pitch_map.yaml の sounding_note で対応させた


def summarize(r, f0_nominal: float, T60_fn) -> dict:
    """A0 の analyze() の結果から、A2 の表の値を作る。"""
    P = r.partials

    def g(q, k):
        v = q.get(k)
        return float(v) if v is not None and np.isfinite(v) else np.nan

    low = [q for q in P[:LOW] if q.get("beat_period_s")]
    depth = np.array([g(q, "beat_depth_db") for q in low])
    period = np.array([g(q, "beat_period_s") for q in low])
    stage = [g(P[i], "T60_late_s") / g(P[i], "T60_early_s") if len(P) > i else np.nan for i in (0, 1)]
    ratio = []
    for q in P[2:20]:
        T = q.get("T60_s")
        ok = T is not None and np.isfinite(T) and T > 0 and q.get("r2", 0) > 0.8
        ratio.append(T / float(T60_fn(q["f_hz"])) if ok else np.nan)
    p12 = [g(q, "T60_s") / float(T60_fn(q["f_hz"])) for q in P[:2]]
    return {"cents_fit": a0.cents(r.f0_fit, f0_nominal),
            "beat_depth_med_db": float(np.nanmedian(depth)) if len(depth) else np.nan,
            "beat_depth_min_db": float(np.nanmin(depth)) if len(depth) else np.nan,
            "beat_depth_max_db": float(np.nanmax(depth)) if len(depth) else np.nan,
            "beat_period_min_s": float(np.nanmin(period)) if len(period) else np.nan,
            "beat_period_max_s": float(np.nanmax(period)) if len(period) else np.nan,
            "beat_periods_s": " ".join(f"{x:.2f}" for x in period),
            "beat_depths_db": " ".join(f"{x:.1f}" for x in depth),
            "stage_p1": stage[0], "stage_p2": stage[1],
            "T60_early_p1": g(P[0], "T60_early_s"), "T60_late_p1": g(P[0], "T60_late_s"),
            "T60_ratio_p1": p12[0], "T60_ratio_p2": p12[1],
            "T60_ratio_p3_20_med": float(np.nanmedian(ratio))}


def analyze_synth(key: int, variant: str) -> dict:
    p, _ = load_waveguide_params(**VARIANTS[variant])
    name = midi_name(p.lowest_midi + key)
    y = e1.render_note(key, p, EVAL_LEN_S)
    path = EVAL_DIR / f"{name.replace('#', 's')}_{variant}.wav"
    rng = np.random.default_rng(1)
    floor = np.abs(y).max() * 10 ** (e1.NOISE_REL_DB / 20)
    sf.write(path, y + floor * rng.standard_normal(len(y)).astype(np.float32), FS, subtype="FLOAT")
    r, _ = a0.analyze(path, {"sounding_note": name, "nominal_hz_A440": p.f0(key)})
    pol = polarizations(key, p)
    design = {"beat_hz": abs(pol[-1].shift_hz - pol[0].shift_hz), "mix": pol[-1].weight / pol[0].weight,
              "fast_T60_s": pol[0].extra_T60 or np.nan} if len(pol) == 2 else {"beat_hz": 0.0, "mix": 0.0, "fast_T60_s": np.nan}
    return {"source": variant, "note": name, **design, "peak": float(np.abs(y).max()),
            **summarize(r, p.f0(key), p.T60)}


def analyze_ref(note: str) -> dict:
    p, _ = load_waveguide_params()
    entry = a0.load_pitch_map()[REF_NOTES[note]]
    r, _ = a0.analyze(a0.REF_DIR / REF_NOTES[note], entry)
    return {"source": "ref", "note": note, "beat_hz": np.nan, "mix": np.nan, "fast_T60_s": np.nan, "peak": np.nan,
            **summarize(r, float(entry["nominal_hz_A440"]), p.T60)}


def evaluate() -> list[dict]:
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for k in range(13):
        for v in ("a1", "std"):
            rows.append(analyze_synth(k, v))
    for note, k in LISTEN_NOTES.items():
        for v in ("weak", "strong"):
            rows.append(analyze_synth(k, v))
    for note in REF_NOTES:
        rows.append(analyze_ref(note))
    with open(OUT / "a2_eval.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


# ---------------------------------------------------------------- 聞き比べ用

def write_listening() -> list[str]:
    e1.LISTEN_LEN_S = LISTEN_LEN_S    # A1 の整え方(fit_listen)をそのまま使い、長さだけ変える
    names = []
    for note, k in LISTEN_NOTES.items():
        for v in VARIANTS:
            p, _ = load_waveguide_params(**VARIANTS[v])
            y = e1.render_note(k, p, LISTEN_LEN_S + 0.2)
            fn = f"a2_{note}_{v}.wav"
            sf.write(OUT / fn, e1.fit_listen(y, e1.PRE_S), FS, subtype="PCM_24")
            names.append(fn)
        x, sr, _ = a0.load(a0.REF_DIR / e1.REF_FILES[note])
        m = x.mean(axis=1)
        onset, _ = a0.detect_onset(m, sr)
        fn = f"a2_ref_{note}.wav"
        sf.write(OUT / fn, e1.fit_listen(m, onset), FS, subtype="PCM_24")
        names.append(fn)
    return names


def write_demos() -> dict:
    res = {}
    p, _ = load_waveguide_params()
    e = e1.damper_events()
    y = render_offline(e, FS, 3.8, p)
    sf.write(OUT / "a2_damper_C4.wav", y, FS, subtype="PCM_24")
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
    sf.write(OUT / "a2_scale_C4_C5.wav", render_offline(e, FS, 0.1 + 13.0 + 0.3, p), FS, subtype="PCM_24")
    e = []
    for k in range(13):
        e += e1.pluck_events(0.1, k) + [e1.ev(EventKind.DAMPER_TOUCH, 4.1, k)]
    y = render_offline(e, FS, 4.5, p)
    sf.write(OUT / "a2_chord13.wav", y, FS, subtype="PCM_24")
    res["chord13_peak"] = float(np.abs(y).max())
    return res


def print_tables(rows: list[dict], demos: dict) -> None:
    def f(x, fmt):
        return "—" if x is None or not np.isfinite(x) else format(x, fmt)

    def stage(x):
        return "—" if not np.isfinite(x) else f"{'あり' if x >= TWO_STAGE_RATIO else 'なし'} ({x:.1f})"

    print("\n| 音 | 元 | beat Hz | mix | うなり 深さ 中央値 [最小,最大] dB | 周期 範囲 s | 2段 第1 (late/early) | 2段 第2 "
          "| f0 セント | T60比 第1 / 第2 | T60比 第3〜20 中央値 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    order = {"ref": 0, "a1": 1, "weak": 2, "std": 3, "strong": 4}
    for r in sorted(rows, key=lambda r: (a0.note_to_midi(r["note"]), order[r["source"]])):
        print(f"| {r['note']} | {r['source']} | {f(r['beat_hz'], '.2f')} | {f(r['mix'], '.2f')} | "
              f"{f(r['beat_depth_med_db'], '.1f')} [{f(r['beat_depth_min_db'], '.1f')}, {f(r['beat_depth_max_db'], '.1f')}] | "
              f"{f(r['beat_period_min_s'], '.2f')}–{f(r['beat_period_max_s'], '.2f')} | {stage(r['stage_p1'])} | "
              f"{stage(r['stage_p2'])} | {f(r['cents_fit'], '+.2f')} | {f(r['T60_ratio_p1'], '.2f')} / "
              f"{f(r['T60_ratio_p2'], '.2f')} | {f(r['T60_ratio_p3_20_med'], '.3f')} |")
    std = [r for r in rows if r["source"] == "std"]
    a1 = [r for r in rows if r["source"] == "a1"]
    print(f"\nA2 標準 13 音: 深さ中央値 {min(r['beat_depth_med_db'] for r in std):.1f}〜"
          f"{max(r['beat_depth_med_db'] for r in std):.1f} dB, 周期 {min(r['beat_period_min_s'] for r in std):.2f}〜"
          f"{max(r['beat_period_max_s'] for r in std):.2f} s, 第1倍音 2段あり {sum(r['stage_p1'] >= TWO_STAGE_RATIO for r in std)}/13, "
          f"第2倍音 {sum(r['stage_p2'] >= TWO_STAGE_RATIO for r in std)}/13, f0 {min(r['cents_fit'] for r in std):+.2f}〜"
          f"{max(r['cents_fit'] for r in std):+.2f} セント, T60比(第3〜20) {min(r['T60_ratio_p3_20_med'] for r in std):.3f}〜"
          f"{max(r['T60_ratio_p3_20_med'] for r in std):.3f}(A1: {min(r['T60_ratio_p3_20_med'] for r in a1):.3f}〜"
          f"{max(r['T60_ratio_p3_20_med'] for r in a1):.3f})")
    print("\n倍音ごと(第1〜5)の周期 s / 深さ dB:")
    for r in sorted(rows, key=lambda r: (a0.note_to_midi(r["note"]), order[r["source"]])):
        if r["source"] in ("std", "ref"):
            print(f"  {r['note']:4s} {r['source']:4s} 周期 [{r['beat_periods_s']}]  深さ [{r['beat_depths_db']}]")
    print("demos:", {k: (np.round(v, 1).tolist() if isinstance(v, list) else v) for k, v in demos.items()})


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = evaluate()
    names = write_listening()
    demos = write_demos()
    print("\nWAV:", ", ".join(names))
    print_tables(rows, demos)


if __name__ == "__main__":
    main()
