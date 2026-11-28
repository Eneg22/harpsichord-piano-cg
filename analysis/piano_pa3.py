"""PA3: 響板と胴(spec/audio/piano.yaml の soundboard)の値の決め方と測定。判定しない記録を tests/output/pa3/ に書く。

響板の「色」の決め方(指示):
  録音(PA0、Salamander)と PA2 の合成の、同じ音・同じ強さでの「0.1 秒後の 1/3 オクターブのスペクトル」の差を、
  5 音(C4・D#4・F#4・A4・C5)で平均したもの。
  - 録音: v7・v8・v9 の 3 段(「v8 前後」)の dB の平均。左右のパワー平均(PA0 と同じ。左右の差が大きいため)
  - 合成: 400 gf の打弦の速さ 2.148 m/s(PA0 の対応 velocity_to_force_proposal で、大きさから C4 の 400 gf ≈ v8.3)。
    hammer_strike を直接与える(物理は使わない。弦の音だけ、機構音なし)
  - スペクトル: 発音の 0.1 s 後を中心とする 4096 点の Hann 窓(PA0 の spectrum_at と同じ)。1/3 オクターブの帯
    (中心 1 kHz·2^(n/3))の中のパワーの平均を dB にする
  - 帯の選び方: その音の倍音(f_n = n·f0·√(1+B·n²))が 1 つも入らない帯は使わない。
    録音のその帯は部屋の雑音・打弦の雑音・胴の低い響き(PA4 の領分)で、合成はほぼ無音(−40〜−90 dB)。
    線形のフィルタでは埋められない(持ち上げると倍音の裾と雑音を持ち上げるだけ)ため
  - 大きさのそろえ方: 録音と合成の絶対的な大きさは関係がないので、音ごとに「差の 100 Hz〜5 kHz の平均」を引く(形だけを比べる)
  - 差の大きさ(検収 1 の値)= 100 Hz〜5 kHz の帯の |差| の平均
作り方: 平均の差(色)を、1/3 オクターブおきのピーキング形の 2 次 IIR(ハプシコード A5 と同じ src/audio/soundboard.py)の
  縦続で表す。高さは「合成 → 測り直し → 残りを足す」をくり返して決める(--fit)。
  そのあと spec の strength(高さに掛ける倍率)を、C4 の 80 → 1000 gf の明るさの比が 1.6 に余裕を残す値にした
  (当てはめたままでは比が 1.49 に縮む。spec の soundboard.strength のコメント)。--fit は strength を掛ける前の高さを出す。

実行:  .venv/bin/python analysis/piano_pa3.py --fit   値を決めて表示する(spec に写す)。約 1 分
       .venv/bin/python analysis/piano_pa3.py         spec の値で測定・グラフ・WAV・summary.txt(物理を使う。約 2 分)
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))
import piano_pa0 as P  # noqa: E402
import piano_pa1 as A  # noqa: E402
from harpsichord_a0 import detect_onset, load  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

from src.audio.soundboard import SoundboardParams, response_db  # noqa: E402
from src.audio.piano_unison import UnisonSynth, load_unison_params, render_offline  # noqa: E402
from src.events.types import Event, EventKind as K  # noqa: E402

OUT = ROOT / "tests" / "output" / "pa3"
FS = 48000.0
NOTES = P.NOTES
KEY = P.SYN_KEY
REC_V = (7, 8, 9)                 # 「v8 前後」
V_V8 = 2.148                      # 400 gf の打弦の速さ [m/s](物理。PA1 の pa1_summary.txt)
T_SPEC = 0.10
NFFT = 4096
F_TEST = (100.0, 5000.0)          # 検収 1 の範囲
FC_ALL = 1000.0 * 2.0 ** (np.arange(-10, 11) / 3.0)    # 99 Hz〜10 kHz の 1/3 オクターブの中心
TEST_SEL = (FC_ALL >= F_TEST[0] * 0.99) & (FC_ALL <= F_TEST[1] * 1.01)
GAIN_LIMIT_DB = 15.0              # 山の高さの上限
GAIN_MIN_DB = -15.0               # 谷の深さの下限


# ====================================================================== スペクトル
def band_spectrum(x: np.ndarray, sr: float, onset_s: float, fc: np.ndarray = FC_ALL) -> np.ndarray:
    """0.1 s 後の 1/3 オクターブの帯のパワーの平均 [dB]。x は (n, ch)。複数チャンネルならパワー平均。"""
    c = int(onset_s * sr) + int(T_SPEC * sr)
    w = np.hanning(NFFT)
    Pw = np.mean([np.abs(np.fft.rfft(x[c - NFFT // 2:c + NFFT // 2, ch] * w)) ** 2 for ch in range(x.shape[1])], axis=0)
    fr = np.fft.rfftfreq(NFFT, 1.0 / sr)
    lo, hi = fc * 2.0 ** (-1 / 6), fc * 2.0 ** (1 / 6)
    return np.array([10 * np.log10(Pw[(fr >= a) & (fr < b)].mean() + 1e-30) for a, b in zip(lo, hi)])


def partial_mask(pn, k: int, fc: np.ndarray = FC_ALL) -> np.ndarray:
    """その鍵の倍音が 1 つ以上入る帯なら True。"""
    f0, B = pn.wg.f0_table[k], pn.wg.B_table[k]
    n = np.arange(1, 80)
    fn = n * f0 * np.sqrt(1.0 + B * n * n)
    lo, hi = fc * 2.0 ** (-1 / 6), fc * 2.0 ** (1 / 6)
    return np.array([bool(np.any((fn >= a) & (fn < b))) for a, b in zip(lo, hi)])


def rec_spectrum(note: str) -> np.ndarray:
    Rs = []
    for v in REC_V:
        x, sr, _ = load(P.REF_DIR / f"{note}v{v}.wav")
        Rs.append(band_spectrum(x, sr, detect_onset(x.mean(axis=1), sr)[0]))
    return np.mean(Rs, axis=0)


def strike_events(k: int, v: float) -> list[Event]:
    return [Event(K.DAMPER_LIFT, 0.04, 0.0, k, k, {}), Event(K.HAMMER_STRIKE, 0.05, 0.0, k, k, dict(velocity=v))]


def syn_spectrum(pn, note: str, v: float = V_V8) -> np.ndarray:
    k = KEY[note]
    y = render_offline(strike_events(k, v), FS, 0.5, pn, mech=False).astype(float)[:, None]
    return band_spectrum(y, FS, detect_onset(y[:, 0], FS)[0])


def shape_diff(R: np.ndarray, S: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """録音 − 合成 [dB](倍音のない帯は nan)。100 Hz〜5 kHz の平均を 0 にそろえる(形だけ)。"""
    d = np.where(mask, R - S, np.nan)
    return d - np.nanmean(d[TEST_SEL])


def spectral_error(d: np.ndarray) -> float:
    """検収 1 の値: 100 Hz〜5 kHz の |差| の平均 [dB]。"""
    return float(np.nanmean(np.abs(d[TEST_SEL])))


def compare(pn, rec: dict | None = None) -> dict:
    """5 音の録音・合成のスペクトルと差。"""
    rec = rec or {n: rec_spectrum(n) for n in NOTES}
    out = {}
    for note in NOTES:
        S = syn_spectrum(pn, note)
        d = shape_diff(rec[note], S, partial_mask(pn, KEY[note]))
        out[note] = dict(R=rec[note], S=S, d=d, err=spectral_error(d))
    return out


def color(cmp: dict) -> np.ndarray:
    """5 音の差の平均(響板と胴の色)。どの音にも倍音のない帯は nan。"""
    D = np.array([cmp[n]["d"] for n in NOTES])
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmean(D, axis=0)


# ====================================================================== 当てはめ
Q_EQ = 2.0                 # 250 Hz〜5 kHz の 1/3 オクターブおきのピーキングの鋭さ(1/3 オクターブ幅は Q 4.3。
                           # 隣と重ねて滑らかに。Q 3・4.3 では高さが +/− に交互に振れ、中心の間で応答が波打った)
TOP_HZ, TOP_Q = 12000.0, 0.7   # 5 kHz より上: 広い谷 1 つ(録音の 6〜10 kHz は PA2 より 13〜19 dB 弱い)。
                               # 制御点は 10 kHz。1/3 オクターブの山を 10 kHz まで並べると、その上(10〜20 kHz)が 0 dB に戻る
TOP_CTRL_HZ = 10079.4
F_EQ_MAX = 5100.0          # ピーキングを置く上限
SMOOTH_W = 0.25            # 目標を [0.25, 0.5, 0.25] で隣の帯とならす(5 音の平均でも帯ごとのばらつきが大きいため)


def smooth3(t: np.ndarray, w: float = SMOOTH_W) -> np.ndarray:
    tp = np.concatenate([[t[0]], t, [t[-1]]])
    return np.convolve(tp, np.array([w, 1 - 2 * w, w]), "valid")


def fit_gains(freqs, qs, ctrl, target, iters: int = 80) -> np.ndarray:
    """ピーキングの縦続の応答(制御点 ctrl での dB)が target になる高さ。応答は高さにほぼ比例して足し合わさるので、
    残りを足すくり返しで解く(隣の山の重なりの分を直す)。"""
    g = np.asarray(target, float).copy()
    for _ in range(iters):
        sp = SoundboardParams(enabled=True, freqs_hz=tuple(freqs), q=tuple(qs), gains_db=tuple(g))
        r = response_db(FS, sp, np.asarray(ctrl))
        g = np.clip(g + 0.7 * (target - r), GAIN_MIN_DB, GAIN_LIMIT_DB)
    return g


def layout(centers: np.ndarray):
    """(フィルタの中心, Q, 制御点, 目標の帯の番号)。250 Hz〜5 kHz は 1/3 オクターブおき、その上は広い谷 1 つ。"""
    low = [i for i, c in enumerate(centers) if c <= F_EQ_MAX]
    top = int(np.argmin(np.abs(centers - TOP_CTRL_HZ)))
    freqs = [float(centers[i]) for i in low] + [TOP_HZ]
    qs = [Q_EQ] * len(low) + [TOP_Q]
    ctrl = [float(centers[i]) for i in low] + [float(centers[top])]
    return freqs, qs, ctrl, low + [top]


def board_of(freqs, qs, gains, out_db=0.0) -> SoundboardParams:
    return SoundboardParams(enabled=True, freqs_hz=tuple(float(round(c, 1)) for c in freqs),
                            q=tuple(float(q) for q in qs), gains_db=tuple(float(round(g, 2)) for g in gains),
                            output_gain_db=out_db)


def fit(rounds: int = 3) -> dict:
    """PA2 → 色(ならす)→ 縦続の高さ。そのあと PA3 で測り直し、残りの色(ならす)を目標に足して当てはめ直す(rounds 回)。"""
    pn2, _ = load_unison_params(pa2=True)
    rec = {n: rec_spectrum(n) for n in NOTES}
    c2 = compare(pn2, rec)
    col = color(c2)
    use = ~np.isnan(col)
    centers = FC_ALL[use]
    freqs, qs, ctrl, idx = layout(centers)
    target = smooth3(col[use])
    log = [dict(round=0, err={n: round(c2[n]["err"], 2) for n in NOTES})]
    gains = fit_gains(freqs, qs, ctrl, target[idx])
    for r in range(1, rounds + 1):
        pn3 = replace(pn2, soundboard=board_of(freqs, qs, gains))
        c3 = compare(pn3, rec)
        res = color(c3)[use]
        log.append(dict(round=r, err={n: round(c3[n]["err"], 2) for n in NOTES},
                        mean_err=round(float(np.mean([c3[n]["err"] for n in NOTES])), 3),
                        resid_color=round(float(np.nanmean(np.abs(res))), 3)))
        print(log[-1], flush=True)
        target = target + smooth3(np.nan_to_num(res))
        gains = fit_gains(freqs, qs, ctrl, target[idx])
    return dict(freqs=freqs, qs=qs, gains=gains, centers=centers, color=col[use], log=log)


# ====================================================================== 測定
def chord_peak0(pn, evs) -> float:
    """master_gain = 0 dB にしたときのピーク [dBFS](クリップしないよう −40 dB で合成して戻す)。"""
    y = render_offline(evs, FS, 3.0, replace(pn, master_gain_db=-40.0))
    return 20 * math.log10(float(np.abs(y).max())) + 40.0


def callback_time(pn, v: float = 3.5, seconds: float = 2.0, repeats: int = 3, block: int = 128) -> dict:
    """13 鍵を同時に打ったときの render(128 フレーム)の時間(PA2 の callback_time と同じ測り方)。"""
    res = []
    for _ in range(repeats):
        syn = UnisonSynth(FS, pn)
        for k in range(13):
            syn.handle(Event(K.DAMPER_LIFT, 0.0, 0.0, k, k, {}))
        for _ in range(20):
            syn.render(block)
        for k in range(13):
            syn.handle(Event(K.HAMMER_STRIKE, 0.0, 0.0, k, k, dict(velocity=v)))
        ts = []
        for _ in range(int(seconds * FS / block)):
            t0 = time.perf_counter()
            syn.render(block)
            ts.append(time.perf_counter() - t0)
        res.append(np.array(ts))
    blk = block / FS
    return dict(block_ms=blk * 1e3, max_pct=float(np.median([r.max() for r in res])) / blk * 100,
                mean_pct=float(np.median([r.mean() for r in res])) / blk * 100)


def velocity_pair(pn, ev=None) -> dict:
    """C4 の 80 gf と 1000 gf(物理のヘッドレス → イベント)。PA0 の analyze の peak と重心。"""
    ev = ev or A.physics_events(notes=("C4",), forces=(80, 1000))
    OUT.mkdir(parents=True, exist_ok=True)
    out = {}
    for gf in (80, 1000):
        evs, v = ev[("C4", gf)]
        y = render_offline(evs, FS, A.DUR_S, pn, mech=False)
        out[gf] = dict(v=v, **A.analyze_y(y, "C4", OUT / f"tmp_C4_{gf}gf.wav"))
    out["level_range_db"] = out[1000]["peak_dbfs"] - out[80]["peak_dbfs"]
    out["brightness_ratio"] = out[1000]["centroid_hz"] / out[80]["centroid_hz"]
    return out


def plot(c2: dict, c3: dict, pn3, path: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5))
    for ax, note in zip(axes.flat, NOTES):
        R = c2[note]["R"]
        m = partial_mask(pn3, KEY[note])
        for c, lab, col, ls in ((c2, "PA2", "C1", "--"), (c3, "PA3", "C2", "-")):
            S = c[note]["S"]
            off = np.nanmean(np.where(m, R - S, np.nan)[TEST_SEL])     # 録音に大きさをそろえる(形だけ比べる)
            ax.semilogx(FC_ALL, np.where(m, S + off, np.nan), ls, color=col, marker="o", ms=3,
                        label=f"{lab} (err {c[note]['err']:.1f} dB)")
        ax.semilogx(FC_ALL, R, "-", color="0.2", lw=1.0, alpha=0.35)
        ax.semilogx(FC_ALL, np.where(m, R, np.nan), "-", color="0.2", marker="s", ms=3, label="rec v7-v9")
        ax.axvspan(FC_ALL[0] * 0.8, F_TEST[0], color="0.9")
        ax.axvspan(F_TEST[1], FC_ALL[-1] * 1.2, color="0.9")
        ax.set_title(f"{note}: 0.1 s after onset, 1/3 oct (partial bands only)")
        ax.set_xlabel("frequency [Hz]")
        ax.set_ylabel("dB")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8)
    ax = axes.flat[5]
    ax.semilogx(FC_ALL, color(c2), "o", color="C1", label="color = rec - PA2 (5-note mean)")
    ax.semilogx(FC_ALL, color(c3), "x", color="C2", label="residual = rec - PA3")
    f = np.geomspace(60, 12000, 400)
    ax.semilogx(f, response_db(FS, pn3.soundboard, f) - pn3.soundboard.output_gain_db, "-", color="C0",
                label="soundboard filter response (x strength)")
    ax.axhline(0, color="0.5", lw=0.8)
    ax.set_title("soundboard / body color")
    ax.set_xlabel("frequency [Hz]")
    ax.set_ylabel("dB")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", action="store_true", help="響板の値を決めて表示する(spec に写す)")
    args = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    if args.fit:
        r = fit()
        print("freqs_hz:", [round(float(c), 1) for c in r["freqs"]])
        print("q_coef:", [float(q) for q in r["qs"]])
        print("gains_db:", [round(float(g), 2) for g in r["gains"]])
        print("color bands:", [round(float(c)) for c in r["centers"]])
        print("color_db:", [round(float(c), 2) for c in r["color"]])
        for row in r["log"]:
            print(row)
        return

    pn2, _ = load_unison_params(pa2=True)
    pn3, _ = load_unison_params()
    lines = [f"PA3 summary ({time.strftime('%Y-%m-%d %H:%M')}), fs {FS:.0f} Hz",
             f"比較: 録音 v{REC_V[0]}〜v{REC_V[-1]} の dB 平均 / 合成 {V_V8} m/s(400 gf)。0.1 s 後、1/3 オクターブ、倍音の入る帯だけ、"
             f"音ごとに 100 Hz〜5 kHz の平均をそろえる", ""]
    rec = {n: rec_spectrum(n) for n in NOTES}
    c2, c3 = compare(pn2, rec), compare(pn3, rec)
    lines.append("1) スペクトルの差(100 Hz〜5 kHz の |録音 − 合成| の平均 [dB])")
    lines.append(f"  {'note':>5s} {'PA2':>7s} {'PA3':>7s}")
    for n in NOTES:
        lines.append(f"  {n:>5s} {c2[n]['err']:7.2f} {c3[n]['err']:7.2f}")
    lines.append(f"  {'平均':>4s} {np.mean([c2[n]['err'] for n in NOTES]):7.2f} {np.mean([c3[n]['err'] for n in NOTES]):7.2f}")
    lines.append("")
    lines.append("  帯ごとの色(録音 − PA2、5 音平均)/ 残り(録音 − PA3)/ 響板の応答 [dB]")
    resp = response_db(FS, pn3.soundboard, FC_ALL) - pn3.soundboard.output_gain_db
    for f, a, b, h in zip(FC_ALL, color(c2), color(c3), resp):
        lines.append(f"  {f:7.0f} Hz  {a:7.2f} {b:7.2f} {h:7.2f}")
    plot(c2, c3, pn3, OUT / "pa3_spectra.png")

    # 2) 強さ
    ev = A.physics_events(notes=("C4",), forces=(80, 200, 1000))
    vp2, vp3 = velocity_pair(pn2, ev), velocity_pair(pn3, ev)
    lines += ["", "2) 強さ(C4、80 gf と 1000 gf、物理のヘッドレス、弦の音のみ)"]
    for lab, vp in (("PA2", vp2), ("PA3", vp3)):
        lines.append(f"  {lab}: 大きさの差 {vp['level_range_db']:.1f} dB、明るさの比 {vp['brightness_ratio']:.2f}"
                     f"(重心 {vp[80]['centroid_hz']:.0f} → {vp[1000]['centroid_hz']:.0f} Hz)、"
                     f"slope_all {vp[80]['slope_all_db_oct']:.1f} → {vp[1000]['slope_all_db_oct']:.1f} dB/oct")

    # 3) 全体の音量
    evs13 = A.chord_events(list(range(13)), 1000.0, pedal=True)
    p0_3 = chord_peak0(pn3, evs13)
    p0_2 = chord_peak0(pn2, evs13)
    lines += ["", "3) 全体の音量(13 鍵、1000 gf、ペダルあり)",
              f"  PA2: master 0 dB で {p0_2:+.2f} dBFS → spec の {pn2.master_gain_db} dB で {p0_2 + pn2.master_gain_db:+.2f} dBFS",
              f"  PA3: master 0 dB で {p0_3:+.2f} dBFS → spec の {pn3.master_gain_db} dB で {p0_3 + pn3.master_gain_db:+.2f} dBFS"
              f"(−3 dBFS にする値 {-3.0 - p0_3:.2f} dB)"]

    # 4) 計算時間
    cb2, cb3 = callback_time(pn2), callback_time(pn3)
    lines += ["", "4) 音声の計算時間(13 鍵同時、128 フレーム = 2.67 ms、オフライン、3 回の中央値)",
              f"  PA2: 最大 {cb2['max_pct']:.1f} %、平均 {cb2['mean_pct']:.1f} %",
              f"  PA3: 最大 {cb3['max_pct']:.1f} %、平均 {cb3['mean_pct']:.1f} %"]

    # 5) WAV
    ev_c4 = A.chord_events([0], 200.0, pedal=True)
    y2 = render_offline(ev_c4, FS, 6.0, pn2)
    y3 = render_offline(ev_c4, FS, 6.0, pn3)
    sf.write(OUT / "C4_200gf_pedal_PA2_then_PA3.wav", np.concatenate([y2, y3]), int(FS))
    ev_ch = A.chord_events([0, 4, 7, 12], 400.0, pedal=True)
    yc = render_offline(ev_ch, FS, 6.0, pn3)
    sf.write(OUT / "chord_CEGC5_400gf_pedal_PA3.wav", yc, int(FS))

    def rms_db(y):
        return 20 * math.log10(float(np.sqrt(np.mean(y.astype(float) ** 2))) + 1e-30)
    lines += ["", "5) WAV(機構音は PA2 と同じ P6 の仮の音、響板は通さない)",
              f"  C4_200gf_pedal_PA2_then_PA3.wav: 6 s ずつ。ピーク PA2 {20 * math.log10(np.abs(y2).max()):.1f} / "
              f"PA3 {20 * math.log10(np.abs(y3).max()):.1f} dBFS、RMS PA2 {rms_db(y2):.1f} / PA3 {rms_db(y3):.1f} dBFS",
              f"  chord_CEGC5_400gf_pedal_PA3.wav: ピーク {20 * math.log10(np.abs(yc).max()):.1f} dBFS"]
    for f in OUT.glob("tmp_*.wav"):
        f.unlink()
    txt = "\n".join(lines) + "\n"
    (OUT / "summary.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
