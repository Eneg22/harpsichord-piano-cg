"""E2b: ピアノの全音域(88 鍵)の合成の合わせ込みと確かめ。合成は src/audio/piano88.py。録音は測定にだけ使う(compare.wav を除き再生しない)。

実行:
  .venv/bin/python analysis/piano_e2b.py --fit all       合わせ込み(下の 1〜7 の順)→ spec/audio/piano88_fit.yaml を書く
  .venv/bin/python analysis/piano_e2b.py --fit hammer    1 段だけやり直す(velocity / hammer / decay / board / pitch / level)
  .venv/bin/python analysis/piano_e2b.py --verify        30 音 × v4・v8・v12・v16 を合成して E2a と同じ方法で測る → tests/output/e2b/
                                                          (グラフ 2 枚、summary.txt、e2b_results.json。8 プロセスで約 15 分)
  .venv/bin/python analysis/piano_e2b.py --wavs          scale.wav・compare.wav・demo.wav(demo は 88 鍵の物理を回す。約 3 分)

合わせ込みの順(各段は前の段の結果の上で行う。試行は段ごとに 20 回まで。届かなければ最良の値):
  1 velocity: 録音の v4・v8・v12 に対応するハンマーの速さ。今の C4(13 鍵の既定の音)のピークが、録音の C4 と同じだけ
              v16(1000 gf = 3.529 m/s)から下がる速さ(決定: 今の C4 の対応を全鍵に使う)
  2 hammer:   代表の音(A0・C2・F#3・C6・A7)のハンマーのアンカー(1 mm の力 F1 と p)を、その音の「v4 → v16 の音量の差」と
              「明るさの比(0.1 s 後の重心 v16/v4)」に合わせる(2 変数のニュートン法、差分のヤコビアン)
  3 decay:    代表の音の駒の G と弦の T60_1k の倍率(log10)を、「30 dB 下がる時間」(第 1〜6 倍音の和)と「あとの T60」の
              なめらかな曲線(E2a の外れの音を除いた log の 3 次式)に合わせる(v12、E2a の analyze_file で測る)
  4 board:    響板の低い帯(63・125・200 Hz)の高さを、C2・C3 の v8 の 0.1 s 後の 1/3 オクターブの「録音 − 合成」に合わせる
  5 pitch:    C4〜C5 以外の 75 鍵の第 1 倍音を測り、目標(3 次の曲線)との差を補正に足す(2 回)
  6 level:    鍵ごとの出力の倍率: 合成の v8 のピーク(リミッターなし)が、録音の v8 のピークの曲線と同じだけ C4〜C5 の端から変わるように
  7 master:   88 鍵の全体の音量(C4〜C5 の音階の LUFS を 13 鍵と同じに + 1 音の v16 が上限を超える分)
  実際の順(--fit all): velocity → hammer → board → hammer → decay → pitch → level → master(下の ALL の説明)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))
import piano_e2a as E2  # noqa: E402
import piano_pa0 as P  # noqa: E402

from src.audio import piano88 as Q  # noqa: E402
from src.events.types import Event, EventKind as K  # noqa: E402

FS = 48000.0
OUT = ROOT / "tests" / "output" / "e2b"
SYN = OUT / "synth"
REF = ROOT / "reference" / "piano" / "salamander"
REPS = ("A0", "C2", "F#3", "C6", "A7")
LAYERS = (4, 8, 12, 16)
MAX_TRIALS = 20
PRE_S = 0.05             # 合成の前の無音(録音の発音の前と同じくらい)
T30_EXCLUDE = ("C2", "D#2", "A2", "C4", "D#5")      # e2a_full_range.outliers.t30_sum_s
LATE_EXCLUDE = ("F#5", "A5", "C6")                  # e2a_full_range.outliers.T60_late


def log(*a):
    print(*a, flush=True)


def midi_of(note: str) -> int:
    return int(E2.note_to_midi(note))


# ====================================================================== 合わせ込みの結果(spec/audio/piano88_fit.yaml)

def load_fit() -> dict:
    return Q._fit_values()


HEADER = """# E2b: analysis/piano_e2b.py --fit が書く(手で書き換えない。手で決める値は spec/audio/piano88.yaml)。
# 値はすべて合わせ込みの結果(assumed: 模型の値ではなく「録音された音に近づける値」)。中身:
#   velocity_m_s: 録音の v4・v8・v12・v16 ↔ ハンマーの速さ [m/s](今の C4 の対応)
#   hammer: 代表の音のアンカー(midi・force_at_1mm [N]・p・mass_per_string [kg])
#   decay: アンカー(spec の decay.anchors_midi)ごとの駒の G・弦の T60_1k の log10 の倍率(C4〜C5 は 0)
#   soundboard_low_db: 響板の低い帯(spec の soundboard.low_freqs)の高さ(効きを掛けた後の dB)
#   pitch_correction_cents: 鍵ごとの音高の補正(駒のばねで下がる分など。C4〜C5 は 0 = 13 鍵の値をそのまま使う)
#   level_db: 鍵ごとの弦の出力の倍率(C4〜C5 は 0)
#   log: 段ごとの合わせ込みの記録(試行の数・最良の誤差)
"""


def save_fit(fit: dict) -> None:
    def clean_(x):
        if isinstance(x, dict):
            return {k: clean_(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [clean_(v) for v in x]
        if isinstance(x, (np.floating, float)):
            return round(float(x), 6)
        if isinstance(x, np.integer):
            return int(x)
        return x
    Q.FIT88.write_text(HEADER + yaml.safe_dump(clean_(fit), allow_unicode=True, sort_keys=False, width=200),
                       encoding="utf-8")


# ====================================================================== 1 鍵の音源と合成

def one_key(p: Q.Piano88Params, m: int) -> Q.Piano88Params:
    """88 鍵の値から 1 鍵(MIDI m)だけの値を切り出す(設計が 1 鍵ぶんで済む。雑音・機構音の種も 88 鍵と同じ)。"""
    i = m - Q.LOWEST
    sl = lambda t: (t[i],)        # noqa: E731
    names = ("f1_table", "ns_k", "detune_k", "hK_k", "hp_k", "hmass_k", "alpha_k", "Z_k", "G_k", "Kb_k", "T60_1k_k", "T60_exp_k",
             "fir_half_k", "disp_fit_k", "damper_k", "level_db_k", "noise_db_k", "vel_exp_k", "noise_mech_offset_db_k")
    wg = replace(p.wg, lowest_midi=m, n_keys=1, f0_table=sl(p.wg.f0_table), B_table=sl(p.wg.B_table))
    return replace(p, wg=wg, **{n: sl(getattr(p, n)) for n in names})


def strike_events(v: float, key: int = 0, hold: float | None = None) -> list[Event]:
    ev = [Event(K.DAMPER_LIFT, PRE_S - 0.01, 0.0, key, key, {}), Event(K.HAMMER_STRIKE, PRE_S, 0.0, key, key, dict(velocity=v))]
    if hold is not None:
        ev.append(Event(K.DAMPER_TOUCH, PRE_S + hold, 0.0, key, key, {}))
    return ev


def render88(p, m, v, dur, hold=None) -> np.ndarray:
    """1 鍵の音(打弦の雑音・響板・出力の倍率・リミッターを含む。鍵の底などの機構音はイベントがないので鳴らない)。"""
    q = one_key(p, m)
    return _render(q, strike_events(v, 0, hold), dur)


def _render(params, events, dur):
    from src.audio.synths import make_synth
    syn = make_synth(FS, params)
    total = int(round(dur * FS))
    out = np.zeros(total, np.float32)
    pos = 0
    for ev in sorted(events, key=lambda e: e.t_sim):
        at = min(total, max(pos, int(round(ev.t_sim * FS))))
        while at > pos:
            k = min(4096, at - pos)
            out[pos:pos + k] = syn.render(k)
            pos += k
        syn.handle(ev)
    while total > pos:
        k = min(4096, total - pos)
        out[pos:pos + k] = syn.render(k)
        pos += k
    return out


MEAS_DB = -30.0     # 合わせ込みの測定では全体の音量を 30 dB 下げ、リミッターを外す(下の meas)


def meas(p):
    """合わせ込みの測定用の値: リミッターなし、全体の音量 −30 dB。
    なぜ: 鍵ごとの音量(level)を決める前・途中では、強い音が出力のリミッターや音源の最後の ±1 の切り落とし(UnisonSynth.render)
    に当たり、強さによる差・減衰の形が変わる(2 回目の合わせ込みで音量の差が 7 dB に縮んだ)。合わせ込みで使うのは
    音どうしの比(dB の差・時間・周波数)だけなので、全体を下げて測る。絶対の大きさは master の段で決める。"""
    from src.audio.limiter import LimiterParams
    return replace(p, limiter=LimiterParams(), master_gain_db=p.master_gain_db + MEAS_DB)


def features(y) -> dict:
    """PA0 の channel_features(ピーク、0.1 s 後の重心)。発音の時刻は打弦の時刻(合成なので分かっている)。"""
    return P.channel_features(y.astype(float), FS, PRE_S, 0.0, 0.0, None)


def write_stereo(path: Path, y: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.stack([y, y], axis=1).astype(np.float32), int(FS), subtype="FLOAT")


def rec_path(note: str, v: int) -> Path:
    return REF / f"{note}v{v}.wav"


def rec_duration(note: str, v: int = 12) -> float:
    return float(sf.info(str(rec_path(note, v))).duration)


# ====================================================================== 目標

def targets(E=None) -> dict:
    """代表の音・30 音の目標(強さは各音の値、減衰はなめらかな曲線)。"""
    E = E or Q.load_e2a()
    out = {}
    for n, d in E["notes"].items():
        m = d["midi"]
        out[n] = dict(midi=m, range_db=d["velocity"]["peak_range_v4_v16_db"],
                      cen_ratio=d["velocity"]["centroid_ratio_v16_v4"],
                      t30=float(Q.smooth_curve(E, "time_to_minus30dB_s", [m], exclude=T30_EXCLUDE)[0]),
                      late=float(Q.smooth_curve(E, "two_stage.T60_late_s", [m], exclude=LATE_EXCLUDE)[0]),
                      f1=float(Q.target_f1(E, [m])[0]), B=float(Q.target_B(E, [m])[0]),
                      peak_v8=d["velocity"]["peak_dbfs_v4_8_12_16"][1])
    return out


# ====================================================================== 1 velocity

def fit_velocity(fit: dict) -> dict:
    from src.audio.piano_preset import load_with_preset
    base = load_with_preset(None)
    one = replace(base, wg=replace(base.wg, n_keys=1))
    E = Q.load_e2a()
    pk = E["notes"]["C4"]["velocity"]["peak_dbfs_v4_8_12_16"]
    v16 = float(Q.load_spec(Q.SPEC88)[0]["velocity"]["v16"])
    grid = np.exp(np.linspace(np.log(0.3), np.log(v16), 40))
    peaks = np.array([features(_render(one, strike_events(v), 0.4))["peak_dbfs"] for v in grid])
    drop = peaks[-1] - peaks
    want = [pk[3] - x for x in pk[:3]]
    order = np.argsort(drop)
    vs = [float(np.exp(np.interp(w, drop[order], np.log(grid[order])))) for w in want]
    fit["velocity_m_s"] = vs + [v16]
    fit.setdefault("log", {})["velocity"] = dict(rec_C4_drop_from_v16_db=[round(w, 2) for w in want],
                                                 note="C4(13 鍵の既定の音)のピークの下がり方を 40 点で測り、補間")
    log("velocity:", [round(x, 3) for x in fit["velocity_m_s"]], "drops", [round(w, 2) for w in want])
    return fit


# ====================================================================== 2 hammer

def strength(p, m, vel) -> tuple[float, float, list]:
    """(v4 → v16 のピークの差 [dB], 重心の比 v16/v4, 特徴)。リミッターは外す(鍵ごとの音量 level を決める前は、強い音が
    リミッターの上限に当たって差が縮むため。level を決めた後の確かめ(--verify)はリミッターを含む書き出しと同じ音で測る)。"""
    p = meas(p)
    f = [features(render88(p, m, v, 0.4)) for v in (vel[0], vel[3])]
    return f[1]["peak_dbfs"] - f[0]["peak_dbfs"], f[1]["centroid_hz"] / f[0]["centroid_hz"], f


def c4_brightness_factor(fit) -> float:
    """今の C4(13 鍵の値。88 鍵でも同じ)の明るさの比 ÷ 録音の C4 の比。C4〜C5 は変えないので、ほかの鍵もこの倍率を掛けた比を
    目標にする(録音の比そのものに合わせると、C4〜C5 との間に明るさの変わり方の継ぎ目ができる)。"""
    p = Q.load_piano88_params(fit=fit)
    _, c, _ = strength(p, 60, fit["velocity_m_s"])
    return c / Q.load_e2a()["notes"]["C4"]["velocity"]["centroid_ratio_v16_v4"]


def _hammer_job(args):
    """代表の音 1 つ: (a) 明るさの比 ← F1 と p(格子 3 × 4 → p の割線法)、(b) 音量の差 ← 励振の倍率の指数 γ。試行は 20 回まで。"""
    note, fit, bf = args
    m = midi_of(note)
    tg = targets()[note]
    sp = Q.load_spec(Q.SPEC88)[0]["hammer"]
    i = sp["anchors_midi"].index(m)
    F0, p0 = sp["force_at_1mm"][i], sp["p"][i]
    vel = fit["velocity_m_s"]
    want_c = tg["cen_ratio"] * bf
    want_r = tg["range_db"]
    trials = []

    def ev(F1, pp, g):
        f = json.loads(json.dumps(fit))
        h = f.setdefault("hammer", {})
        h.update(midi=[m], force_at_1mm=[float(F1)], p=[float(pp)], vel_exp=[float(g)])
        r, c, _ = strength(Q.load_piano88_params(fit=f), m, vel)
        cost = ((r - want_r) / 1.0) ** 2 + (math.log(c / want_c) / 0.05) ** 2
        trials.append(dict(F1=float(F1), p=float(pp), vel_exp=float(g), range_db=float(r), cen_ratio=float(c), cost=float(cost)))
        return r, c
    # (a) 明るさ(γ = 0)。F1 は Part II の直線から大きく離さない(3 倍まで)
    grid = []
    for fF in (0.3, 1.0, 3.0):
        for pp in (p0 - 0.3, p0, p0 + 0.4, p0 + 0.8):
            r, c = ev(F0 * fF, pp, 0.0)
            grid.append((abs(math.log(c / want_c)) + 0.02 * abs(math.log10(fF)), F0 * fF, pp, c))
    _, F1, pb, cb = min(grid)
    pa, ca = pb + 0.2, None
    for _ in range(3):                          # p だけの割線法
        r, c = ev(F1, pa, 0.0)
        ca = c
        if abs(math.log(ca / want_c)) < 0.01 or abs(math.log(ca / cb)) < 1e-4:
            break
        pn = pa + (math.log(want_c) - math.log(ca)) * (pa - pb) / (math.log(ca) - math.log(cb))
        pb, cb, pa = pa, ca, float(np.clip(pn, 1.8, 4.5))
    best_c = min([t for t in trials], key=lambda t: abs(math.log(t["cen_ratio"] / want_c)))
    F1, pp = best_c["F1"], best_c["p"]
    # (b) 音量の差 ← γ(弦の波と打弦の雑音に (v/v8)^γ。v4 → v16 で 20·γ·log10(v16/v4) dB 増える)
    span = 20 * math.log10(vel[3] / vel[0])
    g = (want_r - best_c["range_db"]) / span
    while len(trials) < MAX_TRIALS:
        r, c = ev(F1, pp, g)
        if abs(r - want_r) < 0.2:
            break
        g += (want_r - r) / span
    best = min([t for t in trials if t["F1"] == F1 and t["p"] == pp], key=lambda t: t["cost"])
    return note, m, best, trials, dict(tg, cen_target_scaled=want_c)


def fit_hammer(fit: dict) -> dict:
    fit.pop("hammer", None)
    bf = c4_brightness_factor(fit)
    log(f"C4 brightness factor (synth / rec) = {bf:.3f}")
    with Pool(len(REPS)) as pool:
        res = pool.map(_hammer_job, [(n, fit, bf) for n in REPS])
    h = {"midi": [], "force_at_1mm": [], "p": [], "vel_exp": []}
    logs = {"c4_brightness_factor": bf}
    for note, m, best, trials, tg in res:
        h["midi"].append(m)
        h["force_at_1mm"].append(best["F1"])
        h["p"].append(best["p"])
        h["vel_exp"].append(best["vel_exp"])
        logs[note] = dict(trials=len(trials), best=best, target_range_db=tg["range_db"], target_cen_ratio_rec=tg["cen_ratio"],
                          target_cen_ratio_scaled=tg["cen_target_scaled"])
        log(f"hammer {note}: {len(trials)} trials, F1 {best['F1']:.1f} N p {best['p']:.3f} gamma {best['vel_exp']:.3f} -> "
            f"range {best['range_db']:.2f} (target {tg['range_db']:.2f}) cen x{best['cen_ratio']:.3f} "
            f"(target {tg['cen_target_scaled']:.3f} = rec {tg['cen_ratio']:.2f} x {bf:.3f})")
    fit["hammer"] = h
    fit.setdefault("log", {})["hammer"] = logs
    return fit


# ====================================================================== 3 decay

def rec_peak_db(note: str, v: int) -> float:
    x, _ = sf.read(str(rec_path(note, v)))
    return float(20 * np.log10(np.abs(x).max()))


def analyze_at_rec_level(y, note, v, tag) -> dict:
    """合成の音を、同じ音・同じ段階の録音と同じピークにそろえてから E2a の analyze_file で測る。
    なぜ: その測り方の 30 dB 下がる時間は、音の絶対の大きさで変わる(C6 v12 で、全体を 0 → −30 dB にすると 1.29 → 0.46 s、
    F#3 で 7.8 → 1.9 s。あとの T60・B は変わらない。原因は測り方の中の絶対の値のしきい値と思われるが特定していない)。
    録音と同じ大きさで測れば、録音と同じ条件で比べられる。ピーク(peak_dbfs)は元の大きさに戻して返す(強さの表で使うため)。"""
    y = np.asarray(y, float)
    pk = float(20 * np.log10(np.abs(y).max() + 1e-12))
    g = rec_peak_db(note, v) - pk
    path = SYN / f"{tag}_{note}v{v}.wav"
    write_stereo(path, (y * 10 ** (g / 20)).astype(np.float32))
    r = E2.analyze_file((str(path), note, v, True))
    for k in list(r):
        if k.endswith("peak_dbfs") and isinstance(r[k], (int, float)):
            r[k] = r[k] - g
    r["rec_level_gain_db"] = g
    return r


def decay_measure(p, note, v_idx=2, tag="fit") -> dict:
    m = midi_of(note)
    dur = rec_duration(note, LAYERS[v_idx])
    y = render88(meas(p), m, p.velocity_m_s[v_idx], dur + PRE_S)
    r = analyze_at_rec_level(y, note, LAYERS[v_idx], tag)
    return dict(t30=r["t30_sum_s"], late=E2._late6(r))


def _decay_job(args):
    note, fit = args
    m = midi_of(note)
    tg = targets()[note]
    sp = Q.load_spec(Q.SPEC88)[0]["decay"]
    i = sp["anchors_midi"].index(m)
    fd = fit.get("decay", {})
    x = np.array([fd.get("G_log10", [0.0] * 7)[i], fd.get("T60_log10", [0.0] * 7)[i]], float)
    want = np.log10([tg["t30"], tg["late"]])
    trials = []

    def ev(xx):
        f = json.loads(json.dumps(fit))
        d = f.setdefault("decay", {})
        G = d.setdefault("G_log10", [0.0] * 7)
        T = d.setdefault("T60_log10", [0.0] * 7)
        G[i], T[i] = float(xx[0]), float(xx[1])
        r = decay_measure(Q.load_piano88_params(fit=f), note, tag=f"fit{len(trials)}")
        # 測れない(None)は「短すぎて 2 段の当てはめができない」(A7 の最初の値でそうなった)→ 短い値 0.01 s とみなす
        g = np.log10([r["t30"] or 1e-2, r["late"] or 1e-2])
        trials.append(dict(G_log10=float(xx[0]), T60_log10=float(xx[1]), t30=r["t30"], late=r["late"],
                           cost=float(np.sum(((g - want) / 0.04) ** 2))))     # 0.04 = 約 10 %
        return g
    g = ev(x)
    # 対角の割線法: t30 ← G(はじめの段)、あと ← T60_1k。初めの傾きは「倍率の log10 = 測る値の log10」に −1 / +1
    slope = np.array([-0.8, 0.9])
    while len(trials) < 10:
        step = np.clip((want - g) / slope, -0.6, 0.6)
        xn = x + step
        gn = ev(xn)
        with np.errstate(divide="ignore", invalid="ignore"):
            s = (gn - g) / np.where(np.abs(step) > 1e-6, step, np.nan)
        slope = np.where(np.isfinite(s) & (np.abs(s) > 0.1) & (np.sign(s) == np.sign(slope)), s, slope)
        x, g = xn, gn
        if trials[-1]["cost"] < 1.0:
            break
    best = min(trials, key=lambda t: t["cost"])
    return note, i, best, trials, tg


def fit_decay(fit: dict) -> dict:
    with Pool(len(REPS)) as pool:
        res = pool.map(_decay_job, [(n, fit) for n in REPS])
    d = fit.setdefault("decay", {})
    G = d.setdefault("G_log10", [0.0] * 7)
    T = d.setdefault("T60_log10", [0.0] * 7)
    logs = {}
    for note, i, best, trials, tg in res:
        G[i], T[i] = best["G_log10"], best["T60_log10"]
        logs[note] = dict(trials=len(trials), best=best, target_t30=tg["t30"], target_late=tg["late"])
        log(f"decay {note}: {len(trials)} trials, G x10^{best['G_log10']:+.3f} T60 x10^{best['T60_log10']:+.3f} -> "
            f"t30 {best['t30']} (target {tg['t30']:.2f}) late {best['late']} (target {tg['late']:.2f})")
    fit.setdefault("log", {})["decay"] = logs
    return fit


# ====================================================================== 4 board

def third_oct(x, onset_s, fcs):
    """0.1 s 後の 4096 点(PA0 の spectrum_at)のパワーを 1/3 オクターブで足した dB。"""
    S, fr = P.spectrum_at(x, FS, onset_s)
    out = []
    for fc in fcs:
        sel = (fr >= fc * 2 ** (-1 / 6)) & (fr < fc * 2 ** (1 / 6))
        out.append(10 * np.log10((S[sel] ** 2).sum() + 1e-30))
    return np.array(out)


BOARD_FC = np.array([63.0, 80.0, 100.0, 125.0, 160.0, 200.0, 250.0, 315.0, 400.0, 500.0, 630.0, 800.0, 1000.0])


def board_diff(p) -> dict:
    """C2・C3 の v8: 「録音 − 合成」の 1/3 オクターブの差(100 Hz〜1 kHz の帯の平均を 0 にした形)。倍音のない帯は NaN。"""
    from harpsichord_a0 import detect_onset, load
    out = {}
    for note in ("C2", "C3"):
        x, sr, _ = load(rec_path(note, 8))
        on, _ = detect_onset(x.mean(axis=1), sr)
        Lr = 10 * np.log10(np.mean([10 ** (third_oct(x[:, c], on, BOARD_FC) / 10) for c in range(x.shape[1])], axis=0))
        y = render88(meas(p), midi_of(note), p.velocity_m_s[1], 0.4).astype(float)
        Ls = third_oct(y, PRE_S, BOARD_FC)
        d = Lr - Ls
        f1 = targets()[note]["f1"]
        has = np.array([any(fc * 2 ** (-1 / 6) <= n * f1 < fc * 2 ** (1 / 6) for n in range(1, 40)) for fc in BOARD_FC])
        d = np.where(has, d, np.nan)
        mid = (BOARD_FC >= 100) & (BOARD_FC <= 1000)
        out[note] = d - np.nanmean(d[mid])
    return out


def fit_board(fit: dict) -> dict:
    sp = Q.load_spec(Q.SPEC88)[0]["soundboard"]
    fcs = np.array(sp["low_freqs"])
    lim = float(sp["low_gain_limit"])
    g = np.array(fit.get("soundboard_low_db", [0.0] * len(fcs)), float)
    hist = []
    for it in range(6):
        fit["soundboard_low_db"] = g.tolist()
        D = board_diff(Q.load_piano88_params(fit=fit))
        dd = np.nanmean([D["C2"], D["C3"]], axis=0)
        # 低い帯の中心での差(その 1/3 オクターブの値)
        at = np.array([dd[int(np.argmin(np.abs(BOARD_FC - f)))] for f in fcs])
        hist.append(dict(gains=g.round(2).tolist(), residual_db=[None if not np.isfinite(a) else round(float(a), 2) for a in at]))
        log(f"board it{it}: gains {g.round(2)} residual {np.round(at, 2)}")
        if np.nanmax(np.abs(at)) < 0.5:
            break
        g = np.clip(g + np.nan_to_num(at) * 0.8, -lim, lim)
    fit["soundboard_low_db"] = g.tolist()
    fit.setdefault("log", {})["board"] = hist
    return fit


# ====================================================================== 5 pitch

def measure_f1(y, f_guess) -> float:
    """PA0 と同じ第 1 倍音の山(0.05〜3 s の長い FFT、Hann、8 倍の 0 詰め、放物線の補間、f_guess ± 0.25 f0 で探す)。
    E2a の partial_peaks と違い、2 kHz おきの一定の線を消さない(録音の電気の雑音。合成にはない。消すと B6 の第 1 倍音
    約 1.99 kHz が ±15 Hz の中に入り、測り損ねた)。"""
    from harpsichord_a0 import db, parabolic_peak
    seg = y[int((PRE_S + 0.05) * FS): int((PRE_S + 3.0) * FS)].astype(float)
    n_fft = 1 << int(np.ceil(np.log2(len(seg) * 8)))
    mag = db(np.fft.rfft(seg * np.hanning(len(seg)), n=n_fft))
    df = FS / n_fft
    k_lo, k_hi = int(0.75 * f_guess / df), int(1.25 * f_guess / df)
    k = k_lo + int(np.argmax(mag[k_lo:k_hi]))
    kp, _ = parabolic_peak(mag, k)
    return float(kp * df)


def _pitch_job(args):
    m, fit = args
    p = Q.load_piano88_params(fit=fit)
    f_t = float(Q.target_f1(Q.load_e2a(), [m])[0])
    y = render88(meas(p), m, p.velocity_m_s[1], 3.2)
    f = measure_f1(y, p.f1_table[m - Q.LOWEST])
    return m, 1200 * math.log2(f / f_t)


def keys_outside():
    return [m for m in range(Q.LOWEST, Q.LOWEST + Q.N88) if not Q.C4C5[0] <= m <= Q.C4C5[1]]


def fit_pitch(fit: dict, iters: int = 2) -> dict:
    corr = np.array(fit.get("pitch_correction_cents", [0.0] * Q.N88), float)
    hist = []
    for it in range(iters):
        fit["pitch_correction_cents"] = corr.tolist()
        with Pool(8) as pool:
            res = pool.map(_pitch_job, [(m, fit) for m in keys_outside()])
        dev = {m: d for m, d in res}
        for m, d in dev.items():
            corr[m - Q.LOWEST] -= d
        mx = max(abs(d) for d in dev.values())
        hist.append(dict(max_abs_dev_cents=round(mx, 3)))
        log(f"pitch it{it}: max |dev| {mx:.2f} cents")
    fit["pitch_correction_cents"] = corr.tolist()
    fit.setdefault("log", {})["pitch"] = hist
    return fit


# ====================================================================== 6 level

def _level_job(args):
    """鍵 m の v8 のピーク(リミッターなし = 音そのものの大きさ。リミッターは全体の音量を決めた後の出力の安全網)と v16 のピーク。"""
    m, fit = args
    p = meas(Q.load_piano88_params(fit=fit))
    return m, (features(render88(p, m, p.velocity_m_s[1], 0.4))["peak_dbfs"] - MEAS_DB,
               features(render88(p, m, p.velocity_m_s[3], 0.4))["peak_dbfs"] - MEAS_DB)


def fit_level(fit: dict) -> dict:
    E = Q.load_e2a()
    # master の段で下げる前の値から始める(master が上限を超える鍵だけ下げる。下げた値から合わせ直すと二重に下がる)
    lv = np.array(fit.get("level_db_unclamped", fit.get("level_db", [0.0] * Q.N88)), float)
    fit["level_db"] = lv.tolist()
    fit["master_offset_db"] = 0.0
    with Pool(8) as pool:
        res = {m: v[0] for m, v in pool.map(_level_job, [(m, fit) for m in range(Q.LOWEST, Q.LOWEST + Q.N88)])}
    curve = lambda mm: _peak_curve(E, mm)  # noqa: E731
    for m in keys_outside():
        e = int(np.clip(m, *Q.C4C5))
        want = res[e] + float(curve([m])[0] - curve([e])[0])
        lv[m - Q.LOWEST] += want - res[m]
    fit["level_db"] = lv.tolist()
    fit["level_db_unclamped"] = lv.tolist()
    fit.setdefault("log", {})["level"] = dict(min_db=round(float(lv.min()), 2), max_db=round(float(lv.max()), 2))
    log(f"level: {lv.min():.2f} .. {lv.max():.2f} dB")
    return fit


def _peak_curve(E, mm):
    """録音の v8 のピーク [dBFS] の 3 次式(30 音)。"""
    m, _, names = Q.note_value(E, "midi")
    v = np.array([E["notes"][n]["velocity"]["peak_dbfs_v4_8_12_16"][1] for n in names], float)
    c = np.polyfit(m, v, 3)
    return np.polyval(c, np.clip(np.asarray(mm, float), m.min(), m.max()))


def scale_lufs(params, keys13) -> float:
    """C4〜C5 の音階(1 音 0.5 s、200 gf の速さ 1.364 m/s、ペダルなし。PA6 の音階と同じ並び)の integrated loudness。
    keys13: 音源の鍵の番号(13 鍵の音源は 0〜12、88 鍵は 39〜51)。"""
    from src.audio.loudness import integrated_loudness
    ev = []
    for i, k in enumerate(keys13):
        t = 0.1 + 0.5 * i
        ev += [Event(K.DAMPER_LIFT, t - 0.01, 0.0, k, k, {}), Event(K.HAMMER_STRIKE, t, 0.0, k, k, dict(velocity=1.364)),
               Event(K.DAMPER_TOUCH, t + 0.5, 0.0, k, k, {})]
    y = _render(params, ev, 0.1 + 0.5 * 13 + 1.5)
    return float(integrated_loudness(y.astype(float), FS))


def fit_master(fit: dict) -> dict:
    """88 鍵の全体の音量: C4〜C5 の音階の大きさを 13 鍵(演奏モードの −24 LUFS の決め方)と同じにする(響板の低い帯で大きくなった分を戻す)。
    そのうえで、C4〜C5 の外で 1 音の v16 のピーク(リミッターなし)が上限 −1 dBFS を超える鍵は、超える分だけその鍵の level_db を下げる。
    なぜ: 録音の v8 のピークの曲線どおりだと、低音・高音は C4 より最大 約 9 dB 大きく、1 音でリミッターと ±1 の切り落としに当たる。
    当たると強さの差が縮み、30 dB 下がる時間が 2〜4 倍に延びた(C6 v12 で 0.43 → 1.28 s)。全体を下げると C4〜C5 が演奏モードより
    小さくなるので、超える鍵だけを下げる(その鍵は録音の音量の曲線より小さい。値は log の level_clamp_db)。"""
    from src.audio.limiter import LimiterParams
    from src.audio.piano_preset import load_with_preset
    fit["master_offset_db"] = 0.0
    fit.setdefault("log", {}).pop("master", None)
    lv = list(fit.get("level_db_unclamped", fit.get("level_db", [0.0] * Q.N88)))
    fit["level_db_unclamped"] = lv
    fit["level_db"] = list(lv)
    base = load_with_preset(None)
    p = Q.load_piano88_params(fit=fit)
    l13 = scale_lufs(replace(base, limiter=LimiterParams()), list(range(13)))
    l88 = scale_lufs(replace(p, limiter=LimiterParams()), list(range(39, 52)))
    d = l13 - l88
    fit["master_offset_db"] = d
    with Pool(8) as pool:
        res = dict(pool.map(_level_job, [(m, fit) for m in range(Q.LOWEST, Q.LOWEST + Q.N88)]))
    clamp = []
    for m, (_, pk16) in sorted(res.items()):
        i = m - Q.LOWEST
        over = max(0.0, pk16 + 1.0 + 0.2)        # 0.2 dB の余裕(全体の量子化・2 回目の測りのずれ)
        if Q.C4C5[0] <= m <= Q.C4C5[1]:
            over = 0.0                            # C4〜C5 は 13 鍵と同じ(超える分は演奏モードと同じくリミッターで抑える)
        fit["level_db"][i] = float(lv[i] - over)
        clamp.append(round(-over, 2))
    n = sum(1 for c in clamp if c < 0)
    fit["log"]["master"] = dict(lufs_13keys=round(l13, 2), lufs_88keys_before=round(l88, 2),
                                master_offset_db=round(d, 2), keys_clamped=n, level_clamp_db=clamp)
    log(f"master: LUFS 13 keys {l13:.2f}, 88 keys {l88:.2f} -> {d:+.2f} dB; clamped {n} keys, max {min(clamp):+.2f} dB")
    return fit


STAGES = {"velocity": fit_velocity, "hammer": fit_hammer, "decay": fit_decay, "board": fit_board,
          "pitch": fit_pitch, "level": fit_level, "master": fit_master}
# --fit all の順: 響板の低い帯は倍音の大きさの釣り合いを変え、強さと減衰の測り方に効くので、ハンマーの後・減衰の前に入れ、
# ハンマーをもう一度合わせる(初めの版は響板を最後にしたため、低音の 30 dB 時間が 2 倍にずれた)
ALL = ("velocity", "hammer", "board", "hammer", "decay", "pitch", "level", "master")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", choices=list(STAGES) + ["all"])
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--wavs", action="store_true")
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    if a.fit:
        for name in (ALL if a.fit == "all" else [a.fit]):
            t = time.time()
            fit = STAGES[name](load_fit())
            fit.setdefault("log", {}).setdefault("time_s", {})[name] = round(time.time() - t, 1)
            save_fit(fit)
            log(f"== {name} done in {time.time() - t:.0f} s -> {Q.FIT88}")
    if a.verify:
        import piano_e2b_verify as V
        V.verify()
    if a.wavs:
        import piano_e2b_verify as V
        V.wavs()


if __name__ == "__main__":
    main()
