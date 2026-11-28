"""PA4: 打弦の雑音(spec/audio/piano.yaml の strike_noise、src/audio/piano_noise.py)と、響板を通る機構音(mechanism)の
値の決め方と測定。判定しない記録を tests/output/pa4/ に書く。録音は測定専用(合成に使わない)。

打弦直後の雑音の測り方(PA0 と同じ。analysis/piano_pa0.py の attack_residual):
  発音から 20 ms の区間で、倍音の周波数(B の式)の正弦波(大きさが時間で直線的に変わってよい)を最小二乗で引いた残り。
  「比」= 残りのエネルギー / 区間全体のエネルギー [dB]。合成はモノラル(録音は左右ごとに測ってエネルギーを足す)。
  合成は、物理(ヘッドレス)で押したイベント(hammer_strike・key_bottom など)を音源にそのまま渡す(機構音も入る)。

値の決め方(--fit):
  C4・400 gf(録音の v8 相当: PA0 の velocity_to_force_proposal)のイベントで、弦の音(響板の前)、打弦の雑音、機構音を
  別々に作って足し、響板を通して測る(すべて線形なので、足してから通すのと同じ)。
  目標の形(録音 C4 v8 の、オクターブ帯ごとの残り。500 Hz 帯に対する dB)と、目標の比(−11.6 dB)に近づくよう、
  帯の高さ(gains)と全体(level)をくり返し直す。4 k・8 k 帯は直さない(弦の音そのものの残りで決まり、雑音では下がらない)。
  鍵の底の音(mechanism)の大きさは --fit の前に決めた値(spec のコメント)を使う。

実行:  .venv/bin/python analysis/piano_pa4.py --fit   値を決めて表示する(spec に写す)。約 1 分
       .venv/bin/python analysis/piano_pa4.py         spec の値で測定・グラフ・WAV・summary.txt(物理を使う。約 2〜3 分)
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
import piano_pa3 as Q  # noqa: E402
from harpsichord_a0 import detect_onset, load  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import yaml  # noqa: E402

from src.audio.mechanism import MechanismSource  # noqa: E402
from src.audio.piano_noise import StrikeNoiseSource  # noqa: E402
from src.audio.piano_unison import load_unison_params, render_offline  # noqa: E402
from src.audio.soundboard import Soundboard, SoundboardParams  # noqa: E402
from src.events.types import EventKind as K  # noqa: E402

OUT = ROOT / "tests" / "output" / "pa4"
FS = 48000.0
FORCES = (80, 200, 400, 1000)
GF_V8 = 400                       # 録音 v8 に当たる押す力(大きさで。PA0 の velocity_to_force_proposal)
BANDS = (125, 250, 500, 1000, 2000, 4000, 8000)
N_FIXED_HIGH = 2                  # 上の 2 帯(4 k・8 k)は直さない
FIT_ITERS = 25


# ====================================================================== 測る
def targets() -> dict:
    return yaml.safe_load(P.TARGETS.read_text())


def rec_attack(note: str = "C4", v: int = 8) -> dict:
    """録音の打弦直後の雑音(PA0 の analyze と同じ値)。"""
    return P.analyze(P.REF_DIR / f"{note}v{v}.wav", note)["attack"]


def syn_attack(y: np.ndarray, note: str = "C4", path: Path | None = None) -> dict:
    """合成の打弦直後の雑音(PA0 の analyze をそのまま使う: f0・B もその音から測る)。"""
    OUT.mkdir(parents=True, exist_ok=True)
    path = path or OUT / "tmp_attack.wav"
    sf.write(path, y.astype(np.float32), int(FS), subtype="FLOAT")
    r = P.analyze(path, note)
    return dict(r["attack"], f0=r.get("f0_fit"), B=r.get("B"))


def band_shape(a: dict) -> np.ndarray:
    """オクターブ帯の残り [dB](500 Hz 帯 = 0)。"""
    b = np.array([a["res_band_db"][str(f)] for f in BANDS])
    return b - b[BANDS.index(500)]


# ====================================================================== 合わせ込み(--fit)
def source_signal(src, evs, n: int) -> np.ndarray:
    """board_sources の 1 つ(handle / render_into)だけをイベントで鳴らす。"""
    out = np.zeros(n)
    pos = 0
    for e in sorted(evs, key=lambda e: e.t_sim):
        at = min(n, int(round(e.t_sim * FS)))
        if at > pos:
            b = np.zeros(at - pos)
            src.render_into(b)
            out[pos:at] = b
            pos = at
        src.handle(e)
    b = np.zeros(n - pos)
    src.render_into(b)
    out[pos:] = b
    return out


def fit(ev=None) -> dict:
    pn, _ = load_unison_params()
    tg = targets()["notes"]["C4"]["velocity"]
    rec = rec_attack("C4", 8)
    shape_t = band_shape(rec)
    rel_t = float(tg["attack_noise_0_20ms_rel_db"][7])
    ev = ev or A.physics_events(notes=("C4",), forces=(GF_V8,))
    evs, _ = ev[("C4", GF_V8)]
    n = int(0.5 * FS)
    pn0 = replace(pn, soundboard=SoundboardParams())
    holder = []
    master = 10.0 ** (pn.master_gain_db / 20.0)
    xs = render_offline(evs, FS, 0.5, pn0, mech=False, synth_out=holder).astype(float) / master   # 弦の音(響板の前)
    rms = holder[0].ref_rms
    xk = source_signal(MechanismSource(FS, pn.mech, 13, 60, rms), evs, n)
    f0, B = pn.wg.f0_table[0], pn.wg.B_table[0]

    def measure(sp):
        xn = source_signal(StrikeNoiseSource(FS, sp, 13, 60, rms), evs, n)
        x = (xs + xn + xk) * master
        Soundboard(FS, pn.soundboard).process(x)
        return P.attack_residual(x, FS, detect_onset(x, FS)[0], f0, B)

    g = shape_t.copy()
    lev = pn.strike_noise.level_db
    log = []
    for it in range(FIT_ITERS):
        sp = replace(pn.strike_noise, gains_db=tuple(g), level_db=lev)
        a = measure(sp)
        M = np.array([a["res_band_db"][str(f)] for f in BANDS])
        Mref = 10 * np.log10((10 ** (M / 10)).sum()) - 10 * np.log10((10 ** (shape_t / 10)).sum())
        u = (Mref + shape_t) - M
        u -= u[BANDS.index(500)]
        u[len(BANDS) - N_FIXED_HIGH:] = 0.0
        g = np.clip(g + 0.7 * u, -40.0, 20.0)
        g -= g[BANDS.index(500)]
        lev += 0.8 * (rel_t - a["res_rel_db"])
        log.append((it, round(a["res_rel_db"], 2), round(lev, 2), (band_shape(a) - shape_t).round(1).tolist()))
        print(log[-1], flush=True)
    kb_only = measure(replace(pn.strike_noise, level_db=-300.0))
    xs_only = (xs * master).copy()
    Soundboard(FS, pn.soundboard).process(xs_only)
    st_only = P.attack_residual(xs_only, FS, detect_onset(xs_only, FS)[0], f0, B)
    return dict(gains=[round(float(x), 2) for x in g], level=round(float(lev), 2), log=log,
                rel_string_kb=kb_only["res_rel_db"], rel_string=st_only["res_rel_db"])


# ====================================================================== グラフ
def resid_spectrum(r: np.ndarray, e_tot: float, n_fft: int = 8192):
    """残りのスペクトル [dB](20 ms の区間全体のエネルギーに対する。1/6 オクターブでならす)。"""
    R = np.abs(np.fft.rfft(r * np.hanning(len(r)), n=n_fft)) ** 2
    fr = np.fft.rfftfreq(n_fft, 1 / FS)
    R = R / max(e_tot, 1e-30)
    fc = np.geomspace(60, 16000, 140)
    out = np.array([R[(fr >= c * 2 ** (-1 / 12)) & (fr < c * 2 ** (1 / 12))].mean() for c in fc])
    return fc, 10 * np.log10(out + 1e-30)


def rec_resid_spectrum(note="C4", v=8):
    x, sr, _ = load(P.REF_DIR / f"{note}v{v}.wav")
    r = P.analyze(P.REF_DIR / f"{note}v{v}.wav", note)
    f0, B = r["f0_fit"], r["B"]
    om, _ = detect_onset(x.mean(axis=1), sr)
    Ps = []
    for ch in range(x.shape[1]):
        o, _ = detect_onset(x[:, ch], sr)
        o = o if abs(o - om) < 0.01 else om
        a = P.attack_residual(x[:, ch], sr, o, f0, B, keep_resid=True)
        fc, s = resid_spectrum(a["_resid"], a["_e_tot"])
        Ps.append(10 ** (s / 10))
    return fc, 10 * np.log10(np.mean(Ps, axis=0))


def syn_resid_spectrum(y, note="C4"):
    y = y.astype(float)
    a0 = syn_attack(y, note)
    a = P.attack_residual(y, FS, detect_onset(y, FS)[0], a0["f0"], a0["B"], keep_resid=True)
    return resid_spectrum(a["_resid"], a["_e_tot"])


def plot_spectra(curves, path: Path):
    fig, ax = plt.subplots(figsize=(9, 5))
    for (lab, fc, s, col) in curves:
        ax.semilogx(fc, s, color=col, label=lab)
    ax.set_xlabel("frequency [Hz]")
    ax.set_ylabel("residual power density [dB re total energy in 0-20 ms]")
    ax.set_title("C4: non-harmonic residual in the first 20 ms after onset (1/6-oct smoothed)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ====================================================================== 本体
def low_bands_at_100ms(pn_list, ev400, labels):
    """PA3 の backlog「倍音のない帯の響き」: C4・400 gf の 0.1 s 後の 1/3 オクターブで、250 Hz 未満の帯の大きさ。
    大きさは PA3 と同じく、倍音の入る帯(100 Hz〜5 kHz)の平均で録音にそろえる。"""
    rec = Q.rec_spectrum("C4")
    evs, _ = ev400
    m = Q.partial_mask(pn_list[0], 0)
    low = Q.FC_ALL < 250 * 2 ** (-1 / 6)
    out = {"bands_hz": [round(float(f)) for f in Q.FC_ALL[low]], "rec": rec[low].round(1).tolist()}
    for pn, lab in zip(pn_list, labels):
        y = render_offline(evs, FS, 0.5, pn).astype(float)[:, None]
        S = Q.band_spectrum(y, FS, detect_onset(y[:, 0], FS)[0])
        off = np.nanmean(np.where(m, rec - S, np.nan)[Q.TEST_SEL])
        out[lab] = (S[low] + off).round(1).tolist()
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", action="store_true", help="打弦の雑音の値を決めて表示する(spec に写す)")
    args = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    if args.fit:
        r = fit()
        print("gains_db:", r["gains"])
        print("level_db:", r["level"])
        print(f"弦だけの比 {r['rel_string']:.2f} dB、弦 + 鍵の底 {r['rel_string_kb']:.2f} dB")
        return

    pn3, _ = load_unison_params(pa3=True)
    pn4, _ = load_unison_params()
    tg = targets()["notes"]["C4"]["velocity"]
    lines = [f"PA4 summary ({time.strftime('%Y-%m-%d %H:%M')}), fs {FS:.0f} Hz",
             "打弦直後 20 ms の倍音以外の部分(PA0 と同じ測り方)。合成は C4、物理(ヘッドレス)のイベント、機構音あり", ""]

    # 1) 比と大きさ
    ev = A.physics_events(notes=("C4",), forces=FORCES)
    res = {}
    ys = {}
    for lab, pn in (("PA3", pn3), ("PA4", pn4)):
        for gf in FORCES:
            evs, v = ev[("C4", gf)]
            y = render_offline(evs, FS, 3.0, pn)
            ys[(lab, gf)] = y
            res[(lab, gf)] = syn_attack(y)
    rec8 = rec_attack("C4", 8)
    lines.append("1) 比 [dB](残り / 全体)・残りの大きさ [dBFS]・残りの重心 [Hz]")
    lines.append(f"  録音 C4: v1 {tg['attack_noise_0_20ms_rel_db'][0]:.1f}、v4 {tg['attack_noise_0_20ms_rel_db'][3]:.1f}、"
                 f"v8 {tg['attack_noise_0_20ms_rel_db'][7]:.1f}、v16 {tg['attack_noise_0_20ms_rel_db'][15]:.1f} dB"
                 f"(v8 の重心 {rec8['res_centroid_hz']:.0f} Hz)")
    lines.append(f"  {'gf':>5s} {'v m/s':>6s} | {'PA3 比':>7s} {'大きさ':>7s} {'重心':>5s} | {'PA4 比':>7s} {'大きさ':>7s} {'重心':>5s}")
    for gf in FORCES:
        a3, a4 = res[("PA3", gf)], res[("PA4", gf)]
        lines.append(f"  {gf:5d} {ev[('C4', gf)][1]:6.3f} | {a3['res_rel_db']:7.2f} {a3['res_rms_dbfs']:7.1f} "
                     f"{a3['res_centroid_hz']:5.0f} | {a4['res_rel_db']:7.2f} {a4['res_rms_dbfs']:7.1f} {a4['res_centroid_hz']:5.0f}")
    lines.append(f"  検収 1: PA4 400 gf の比 − 録音 v8 = {res[('PA4', 400)]['res_rel_db'] - tg['attack_noise_0_20ms_rel_db'][7]:+.2f} dB"
                 "(±3 dB 以内)")
    lines.append(f"  検収 2: PA4 の残りの大きさ 80 → 1000 gf: {res[('PA4', 80)]['res_rms_dbfs']:.1f} → "
                 f"{res[('PA4', 1000)]['res_rms_dbfs']:.1f} dBFS")
    lines.append("  オクターブ帯の形(500 Hz 帯 = 0 dB): " + " ".join(f"{b}" for b in BANDS))
    lines.append("    録音 v8      " + " ".join(f"{x:6.1f}" for x in band_shape(rec8)))
    for lab in ("PA3", "PA4"):
        for gf in (200, 400, 1000):
            lines.append(f"    {lab} {gf:4d} gf " + " ".join(f"{x:6.1f}" for x in band_shape(res[(lab, gf)])))
    a16 = rec_attack("C4", 16)
    lines.append("    録音 v16     " + " ".join(f"{x:6.1f}" for x in band_shape(a16)))

    # グラフ
    fc, sr8 = rec_resid_spectrum("C4", 8)
    _, s3 = syn_resid_spectrum(ys[("PA3", 400)])
    _, s4 = syn_resid_spectrum(ys[("PA4", 400)])
    plot_spectra([("recording C4 v8", fc, sr8, "0.2"), ("PA3 400 gf", fc, s3, "C1"), ("PA4 400 gf", fc, s4, "C2")],
                 OUT / "pa4_attack_residual_spectrum.png")

    # 2) 250 Hz 未満の帯(0.1 s 後)
    lb = low_bands_at_100ms([pn3, pn4], ev[("C4", 400)], ["PA3", "PA4"])
    lines += ["", "2) 倍音のない帯(250 Hz 未満)の 0.1 s 後の大きさ [dB](C4・400 gf、録音 v7〜v9、倍音の帯で大きさをそろえた)",
              "  帯 [Hz] " + " ".join(f"{b:6d}" for b in lb["bands_hz"])]
    for lab in ("rec", "PA3", "PA4"):
        lines.append(f"  {lab:>6s}  " + " ".join(f"{x:6.1f}" for x in lb[lab]))

    # 3) 全体の音量
    evs13 = A.chord_events(list(range(13)), 1000.0, pedal=True)
    p0_4 = Q.chord_peak0(pn4, evs13)
    p0_3 = Q.chord_peak0(pn3, evs13)
    lines += ["", "3) 全体の音量(13 鍵、1000 gf、ペダルあり)",
              f"  PA3: master 0 dB で {p0_3:+.2f} dBFS → spec の {pn3.master_gain_db} dB で {p0_3 + pn3.master_gain_db:+.2f} dBFS",
              f"  PA4: master 0 dB で {p0_4:+.2f} dBFS → spec の {pn4.master_gain_db} dB で {p0_4 + pn4.master_gain_db:+.2f} dBFS"
              f"(−3 dBFS にする値 {-3.0 - p0_4:.2f} dB)"]

    # 4) 計算時間
    cb3, cb4 = Q.callback_time(pn3), Q.callback_time(pn4)
    lines += ["", "4) 音声の計算時間(13 鍵同時に打つ、128 フレーム = 2.67 ms、オフライン、3 回の中央値)",
              f"  PA3: 最大 {cb3['max_pct']:.1f} %、平均 {cb3['mean_pct']:.1f} %",
              f"  PA4: 最大 {cb4['max_pct']:.1f} %、平均 {cb4['mean_pct']:.1f} %"]

    # 5) WAV
    seg = []
    for gf in (200, 1000):
        evc = A.chord_events([0], float(gf), pedal=False, hold=1.5, rest=1.5)
        for pn in (pn3, pn4):
            seg.append(render_offline(evc, FS, 3.0, pn))
    sf.write(OUT / "C4_200gf_1000gf_PA3_then_PA4.wav", np.concatenate(seg), int(FS))
    evs_sc = A.scale_events(list(range(13)), 400.0)
    ysc = render_offline(evs_sc, FS, 13 * 0.4 + 1.5, pn4)
    sf.write(OUT / "scale_C4_C5_400gf_PA4.wav", ysc, int(FS))
    lines += ["", "5) WAV",
              "  C4_200gf_1000gf_PA3_then_PA4.wav: 200 gf PA3 → 200 gf PA4 → 1000 gf PA3 → 1000 gf PA4(3 s ずつ、"
              "1.5 s 押して離す、ペダルなし)。ピーク " + " / ".join(f"{20 * math.log10(np.abs(y).max()):.1f}" for y in seg) + " dBFS",
              f"  scale_C4_C5_400gf_PA4.wav: ピーク {20 * math.log10(np.abs(ysc).max()):.1f} dBFS"]
    for f in OUT.glob("tmp_*.wav"):
        f.unlink()
    txt = "\n".join(lines) + "\n"
    (OUT / "summary.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
