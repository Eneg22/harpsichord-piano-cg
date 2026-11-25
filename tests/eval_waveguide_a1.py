"""A1: 導波管の弦のオフライン評価と、聞き比べ用の WAV。

実行:  .venv/bin/python tests/eval_waveguide_a1.py
出力:  tests/output/a1_eval.csv            … 13 音 × β 3 通り × 分散 on/off の測定値
       tests/output/a1_design_partials.csv … 設計上の倍音ごとの T60 と目標の比(フィルタの応答から)
       tests/output/a1_*.wav               … 聞き比べ用(下の一覧)
       tests/output/a1_eval/               … 解析に使った合成音(float WAV)

測り方: A0 と同じ analysis/harpsichord_a0.py の analyze() に合成音のファイルを渡す(参照音と同じ手順で測る)。
  fs は参照音と同じ 44.1 kHz。ダンパーは使わない(減衰を最後まで測るため)。
  解析の前に、ピークから NOISE_REL_DB の白色雑音(固定シード)を足す(録音の雑音の床の代わり)。
  なぜ: 合成音には床がなく、A0 の減衰のあてはめ(ピークから床 +10 dB まで)が 170〜190 dB の範囲を使ってしまう。
  その下の方では強い倍音の窓の漏れが弱い倍音の帯域に乗って減衰が平らになり、T60 を長く測った(C5 の第 20 倍音で 1.8 倍)。
  参照音の床はピークから約 −73〜−78 dB(A0 の pre_floor_db)なので、それに合わせた。
  T60 の比 = 測った T60 / 目標 T60(f)(f は測った倍音の周波数)。明るさ = 発音後 0.1 s のスペクトル重心。

聞き比べ用 WAV(すべて 44.1 kHz モノラル 24 bit、発音の 0.1 s 前から 4 s、最後 50 ms でフェード、
  最初の 1 s の RMS を −24 dBFS にそろえた):
  a1_{C4,E4,C5}_beta{008,012,020}_B{on,off}.wav … 合成
  a1_ref_{C4,E4,C5}.wav                         … 参照音(実際の音高で対応させたファイル)。人間の評価用。楽器の音には使わない
  そのほか(音量はそろえない。合成のそのままの音量):
  a1_damper_C4.wav       … pluck → damper_touch(1 s 後)、短い押し、180 ms 周期の連打
  a1_damper_C4_toy.wav   … 同じイベントを H5 の仮の音で
  a1_damper_C4_noramp.wav… 比較用: ダンパーの切り替えを 0 ms にしたもの(クリック音の検出の確かめ)
  a1_scale_C4_C5.wav     … 13 音を順に
  a1_chord13.wav         … 13 音を同時に(3 s 後にダンパー)
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis import harpsichord_a0 as a0  # noqa: E402
from src.audio import toy_synth  # noqa: E402
from src.audio.waveguide import A2_OVERRIDE, design_string, render_offline  # noqa: E402
from src.audio.waveguide import load_waveguide_params as _load  # noqa: E402
from src.events.types import Event, EventKind  # noqa: E402


def load_waveguide_params(**kw):
    """A3 以降も A1 の評価は A1/A2 の励振で行う(A3 の追加を外す)。"""
    return _load(**{**A2_OVERRIDE, **kw})

FS = 44100
OUT = ROOT / "tests" / "output"
EVAL_DIR = OUT / "a1_eval"
BETAS = (0.08, 0.12, 0.20)
MAIN_BETA = 0.12
PRE_S = 0.2          # 発音の前の無音(A0 の発音検出が無音の床を必要とするため)
EVAL_LEN_S = 6.0     # 参照音の長さ(約 6 s)に合わせた
LISTEN_PRE_S, LISTEN_LEN_S, FADE_S = 0.1, 4.0, 0.05
LISTEN_RMS_DB = -24.0
BRIGHT_TARGET, BRIGHT_TOL = 4800.0, 0.20   # 確認用の目安(合成の設定値ではない)
NOISE_REL_DB = -75.0   # 解析用に足す雑音の床(ピーク比)。上の説明
LISTEN_NOTES = {"C4": 0, "E4": 4, "C5": 12}
REF_FILES = {"C4": "381476__pjcohen__harpsichord_c3.wav", "E4": "381514__pjcohen__harpsichord_e3.wav",
             "C5": "381477__pjcohen__harpsichord_c4.wav"}   # pitch_map.yaml の sounding_note で対応させた


def ev(kind: EventKind, t: float, key: int = 0) -> Event:
    return Event(kind, t, 0.0, key, 0)


def pluck_events(t: float, key: int) -> list[Event]:
    # 物理と同じ順番: damper_lift の少しあとに pluck
    return [ev(EventKind.DAMPER_LIFT, t - 0.02, key), ev(EventKind.PLUCK, t, key)]


def render_note(key: int, p, dur: float) -> np.ndarray:
    return render_offline(pluck_events(PRE_S, key), FS, PRE_S + dur, p)


# ---------------------------------------------------------------- 測定

def measure(path: Path, name: str, f0: float, p) -> dict:
    r, _ = a0.analyze(path, {"sounding_note": name, "nominal_hz_A440": f0})
    ratios = []
    for q in r.partials:
        T = q.get("T60_s")
        ok = T is not None and np.isfinite(T) and T > 0 and q.get("r2", 0) > 0.8
        ratios.append(T / float(p.T60(q["f_hz"])) if ok else np.nan)
    ratios = np.array(ratios)
    c01 = r.centroid["at"].get("0.1s_hz", np.nan)
    return {"f0_fit_hz": r.f0_fit, "cents_fit": a0.cents(r.f0_fit, f0), "cents_pyin": a0.cents(r.f0_pyin, f0),
            "B_meas": r.B, "B_se": r.B_se, "T60_ratio": ratios,
            "T60_ratio_median": float(np.nanmedian(ratios)), "T60_ratio_min": float(np.nanmin(ratios)),
            "T60_ratio_max": float(np.nanmax(ratios)), "centroid_0.1s_hz": c01,
            "bright_ok": bool(abs(c01 / BRIGHT_TARGET - 1) <= BRIGHT_TOL), "note_end_s": r.note_end_s}


def evaluate() -> list[dict]:
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for disp in (True, False):
        for beta in BETAS:
            p, _ = load_waveguide_params(beta=beta, dispersion=disp)
            for k in range(p.n_keys):
                d = design_string(FS, k, p)
                y = render_note(k, p, EVAL_LEN_S)
                path = EVAL_DIR / f"{d.name.replace('#', 's')}_beta{beta:.2f}_B{'on' if disp else 'off'}.wav"
                rng = np.random.default_rng(1)
                floor = np.abs(y).max() * 10 ** (NOISE_REL_DB / 20)
                sf.write(path, y + floor * rng.standard_normal(len(y)).astype(np.float32), FS, subtype="FLOAT")
                m = measure(path, d.name, d.f0, p)
                row = {"note": d.name, "beta": beta, "dispersion": disp, "f0_target_hz": d.f0,
                       "B_target": p.B(d.f0), "B_design": d.B, "sections": d.ap_k, "peak": float(np.abs(y).max()), **m}
                rows.append(row)
                print(f"{d.name:4s} beta {beta:.2f} B {'on ' if disp else 'off'}  cents {m['cents_fit']:+.2f} "
                      f"(pyin {m['cents_pyin']:+.2f})  B {m['B_meas']:.2e}  T60 ratio {m['T60_ratio_median']:.3f} "
                      f"[{m['T60_ratio_min']:.2f}, {m['T60_ratio_max']:.2f}]  centroid {m['centroid_0.1s_hz']:.0f}")
    with open(OUT / "a1_eval.csv", "w", newline="") as fh:
        keys = [k for k in rows[0] if k != "T60_ratio"] + [f"T60_ratio_p{i + 1}" for i in range(20)]
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            out = {k: v for k, v in r.items() if k != "T60_ratio"}
            out.update({f"T60_ratio_p{i + 1}": (r["T60_ratio"][i] if i < len(r["T60_ratio"]) else "") for i in range(20)})
            w.writerow(out)
    return rows


def design_table() -> None:
    """設計上(フィルタの応答から計算)の倍音ごとの T60 と目標の比。"""
    p, _ = load_waveguide_params()
    with open(OUT / "a1_design_partials.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["note", "n", "f_hz", "T60_target_s", "T60_design_s", "ratio", "cents_vs_target_partial"])
        for k in range(p.n_keys):
            d = design_string(FS, k, p)
            for n, f, ft, Td, Tt in zip(d.partial_n, d.partial_f, d.partial_f_target, d.partial_T60, d.partial_T60_target):
                w.writerow([d.name, int(n), f"{f:.2f}", f"{Tt:.3f}", f"{Td:.3f}", f"{Td / Tt:.4f}",
                            f"{1200 * np.log2(f / ft):.3f}"])
            r = d.partial_T60 / d.partial_T60_target
            print(f"design {d.name:4s}: N {d.n_int}, Thiran d {d.d_frac:.3f}, dispersion {d.ap_k} x a={d.ap_a:.3f}, "
                  f"FIR max gain {d.max_gain:.5f}, T60 ratio p1-5 {np.round(r[:5], 3)}, "
                  f"all partials [{r.min():.3f}, {r.max():.3f}]")


# ---------------------------------------------------------------- 聞き比べ用

def fit_listen(y: np.ndarray, onset_s: float) -> np.ndarray:
    """発音の LISTEN_PRE_S 前から LISTEN_LEN_S。最初の 1 s の RMS をそろえ、最後をフェードする。"""
    i0 = max(0, int(round((onset_s - LISTEN_PRE_S) * FS)))
    seg = y[i0:i0 + int(round((LISTEN_PRE_S + LISTEN_LEN_S) * FS))].astype(float)
    seg = np.pad(seg, (0, int(round((LISTEN_PRE_S + LISTEN_LEN_S) * FS)) - len(seg)))
    a = int(LISTEN_PRE_S * FS)
    rms = np.sqrt(np.mean(seg[a:a + FS] ** 2))
    seg *= 10 ** (LISTEN_RMS_DB / 20) / rms
    nf = int(FADE_S * FS)
    seg[-nf:] *= np.linspace(1, 0, nf)
    return seg


def write_listening() -> list[str]:
    names = []
    for note, k in LISTEN_NOTES.items():
        for beta in BETAS:
            for disp in (True, False):
                p, _ = load_waveguide_params(beta=beta, dispersion=disp)
                y = render_note(k, p, LISTEN_LEN_S + 0.2)
                fn = f"a1_{note}_beta{int(round(beta * 100)):03d}_B{'on' if disp else 'off'}.wav"
                sf.write(OUT / fn, fit_listen(y, PRE_S), FS, subtype="PCM_24")
                names.append(fn)
        # 参照音: モノラル (L+R)/2(A0 の解析と同じ)。発音の位置は A0 と同じ検出で求める
        x, sr, _ = a0.load(a0.REF_DIR / REF_FILES[note])
        assert sr == FS
        m = x.mean(axis=1)
        onset, _ = a0.detect_onset(m, sr)
        fn = f"a1_ref_{note}.wav"
        sf.write(OUT / fn, fit_listen(m, onset), FS, subtype="PCM_24")
        names.append(fn)
    return names


def damper_events() -> list[Event]:
    e = pluck_events(0.1, 0) + [ev(EventKind.DAMPER_TOUCH, 1.1)]            # ふつうの音の長さ
    e += pluck_events(1.6, 0) + [ev(EventKind.DAMPER_TOUCH, 1.75)]          # 短い押し
    for i in range(6):                                                       # 180 ms 周期の連打(H4 の限界)
        t = 2.4 + 0.18 * i
        e += pluck_events(t, 0) + [ev(EventKind.DAMPER_TOUCH, t + 0.09)]
    return e


def click_metric(y: np.ndarray, t_touch: list[float], ramp_s: float) -> list[float]:
    """damper_touch の前後で 6 kHz 以上の成分の RMS の比(後 [t+ramp, t+ramp+10 ms] / 前 [t−10 ms, t])[dB]。

    クリック音(振幅の段)は広帯域なので、高い成分が増える(> 0 dB)。滑らかに消えれば減る(< 0 dB)。
    ramp_s のあとを見るのは、切り替えの途中(損失を増やしている最中)ではなく、その直後を見るため。
    """
    from scipy.signal import butter, sosfilt
    hp = sosfilt(butter(4, 6000, "highpass", fs=FS, output="sos"), y.astype(float))
    out = []
    for t in t_touch:
        i = int(t * FS)
        w = int(0.010 * FS)
        r = int(ramp_s * FS)
        before = np.sqrt(np.mean(hp[i - w:i] ** 2))
        after = np.sqrt(np.mean(hp[i:i + r + w] ** 2))   # 切り替えの間を含む(段がここに出る)
        out.append(float(20 * np.log10(after / before)))
    return out


def write_demos() -> dict:
    res = {}
    p, _ = load_waveguide_params()
    e = damper_events()
    dur = 3.8
    y = render_offline(e, FS, dur, p)
    sf.write(OUT / "a1_damper_C4.wav", y, FS, subtype="PCM_24")
    touches = [x.t_sim for x in e if x.kind == EventKind.DAMPER_TOUCH]
    res["click_db"] = click_metric(y, touches, p.damper_ramp)
    # ダンパー後の減衰: 1 回目の damper_touch(1.1 s)から −60 dB になるまで
    env = np.sqrt(np.convolve(y.astype(float) ** 2, np.ones(220) / 220, mode="same"))
    i = int(1.1 * FS)
    ref = env[i - 441]
    below = np.nonzero(env[i:int(1.6 * FS) - 500] < ref * 1e-3)[0]
    res["damper_to_minus60_ms"] = float(below[0] / FS * 1e3) if len(below) else None
    p0, _ = load_waveguide_params(damper_ramp=0.0)
    y0 = render_offline(e, FS, dur, p0)
    sf.write(OUT / "a1_damper_C4_noramp.wav", y0, FS, subtype="PCM_24")
    res["click_db_noramp"] = click_metric(y0, touches, 0.0)
    vp, _ = toy_synth.load_voice_params()
    sf.write(OUT / "a1_damper_C4_toy.wav", toy_synth.render_offline(e, FS, dur, vp), FS, subtype="PCM_24")
    # 13 音を順に
    e = []
    for k in range(p.n_keys):
        t = 0.1 + 0.4 * k
        e += pluck_events(t, k) + [ev(EventKind.DAMPER_TOUCH, t + 0.35, k)]
    sf.write(OUT / "a1_scale_C4_C5.wav", render_offline(e, FS, 0.1 + 0.4 * 13 + 0.3, p), FS, subtype="PCM_24")
    # 13 音を同時に
    e = []
    for k in range(p.n_keys):
        e += pluck_events(0.1, k) + [ev(EventKind.DAMPER_TOUCH, 3.1, k)]
    y = render_offline(e, FS, 3.5, p)
    sf.write(OUT / "a1_chord13.wav", y, FS, subtype="PCM_24")
    res["chord13_peak"] = float(np.abs(y).max())
    return res


def print_summary(rows: list[dict], demos: dict) -> None:
    main = [r for r in rows if r["beta"] == MAIN_BETA and r["dispersion"]]
    print(f"\n| 音 | f0 目標 Hz | f0 ずれ (fit / pyin) セント | B 目標 | B 測定 (比) | T60 比 中央値 [最小, 最大] (第1〜20倍音) "
          f"| 第1倍音の T60 比 | 明るさ 0.1 s Hz | ±20% |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in main:
        print(f"| {r['note']} | {r['f0_target_hz']:.2f} | {r['cents_fit']:+.2f} / {r['cents_pyin']:+.2f} | "
              f"{r['B_target']:.2e} | {r['B_meas']:.2e} ({r['B_meas'] / r['B_target']:.2f}) | "
              f"{r['T60_ratio_median']:.3f} [{r['T60_ratio_min']:.2f}, {r['T60_ratio_max']:.2f}] | "
              f"{r['T60_ratio'][0]:.2f} | {r['centroid_0.1s_hz']:.0f} | {'OK' if r['bright_ok'] else 'NG'} |")
    print("\n明るさ(0.1 s のスペクトル重心 Hz、分散あり)")
    print("| 音 | " + " | ".join(f"β={b}" for b in BETAS) + " |")
    print("|---|" + "---|" * len(BETAS))
    for k in range(13):
        cells = []
        for b in BETAS:
            r = [x for x in rows if x["beta"] == b and x["dispersion"]][k]
            cells.append(f"{r['centroid_0.1s_hz']:.0f}{'' if r['bright_ok'] else ' ×'}")
        print(f"| {main[k]['note']} | " + " | ".join(cells) + " |")
    off = [r for r in rows if r["beta"] == MAIN_BETA and not r["dispersion"]]
    print("\n分散なし(β=0.12): f0 ずれ(fit)セント, B 測定")
    print(" ".join(f"{r['note']}:{r['cents_fit']:+.2f}/{r['B_meas']:.1e}" for r in off))
    allc = np.array([r["cents_fit"] for r in rows])
    print(f"全 78 条件の f0 ずれ(fit): {allc.min():+.2f} 〜 {allc.max():+.2f} セント")
    print(f"全 78 条件のピーク最大 {max(r['peak'] for r in rows):.3f}、解析が音の終わりを検出した数 "
          f"{sum(r['note_end_s'] is not None for r in rows)}")
    print("demos:", {k: (np.round(v, 1).tolist() if isinstance(v, list) else v) for k, v in demos.items()})


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    design_table()
    rows = evaluate()
    names = write_listening()
    demos = write_demos()
    print("\nWAV:", ", ".join(names))
    print_summary(rows, demos)


if __name__ == "__main__":
    main()
