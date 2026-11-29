"""P7: ピアノ 13 鍵(C4〜C5)。spec/piano/keyboard.yaml、src/physics/piano/keyboard.py。

自動判定:
  1) 13 鍵それぞれ、押す → 離すを 20 回(200 gf): 毎回 hammer_strike・damper_lift・damper_touch・key_bottom・key_rest が 1 回ずつ、
     key_id が正しい(ほかの鍵のイベントなし)
  2) 13 鍵を同時に押す → 離すを 20 回: 全鍵で 1) と同じ
  3) ペダルを踏んだまま 13 鍵を押す → 離す: damper_touch 0 回。ペダルを離すと 13 鍵とも 1 回。レールの高さは 13 鍵で同じ
  4) 1 鍵だけ押したとき、隣の鍵の動きが P0 と同じ程度(最大 1e-5 rad 未満)
  5) 打弦の速さ(200 gf)が 13 鍵で同じ(±1 %)、1 鍵の組み立て(P6)とも ±1 %
  6) 基本周波数(既定の音)が 13 鍵とも目標(PA0 で録音から測った第 1 倍音。spec の pitch → f1_table)の ±2 セント
  6b) 13 鍵を 1000 gf で同時に(ペダルあり)弾いた既定の音のピークが −1 dBFS 以下(PA6 のリミッターの上限)
  C2: 6・6b・音源の数(smoke)は P7 の仮の音(src/audio/piano_temp.py。削除)で確かめていた。既定の音
    (src/audio/piano_preset.py の load_with_preset = piano_human_v1)に変えた。変えた中身:
    6) 目標: 平均律 A=440 → 録音から測った第 1 倍音(仮の音は平均律で作っていた。既定の音は録音に合わせてある)
    6b) 判定: 0 dBFS 未満(全体の音量を 20 dB 下げて合成し戻す)→ −1 dBFS 以下(既定の音はリミッターを通るので、そのまま合成)
    smoke: 音源が 13 鍵 × 1 本 → 13 鍵 × 3 本(1 音 3 本の弦)
  7) 物理の 1 ステップ(ヘッドレス、13 鍵を全部同時に押す): 平均 ≤ 600 µs、p99 ≤ 900 µs(3 回の中央値。P0 と同じ測り方)
  8) 実時間 60 秒(13 鍵、ばらばらの打鍵): P7 の 0 で決めた基準(最大の遅れ ≤ 25 ms、遅れたステップ ≤ 0.5 %、最後に遅れが残らない)
速く回すとき: pytest tests/test_piano_keyboard_p7.py -k "not realtime"
記録(判定しない)は tests/p7_record.py〔C1 で削除。Git の履歴に残る〕。
"""
from __future__ import annotations

import math
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pybullet as p
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.audio.limiter import LimiterParams  # noqa: E402
from src.audio.mechanism import MechanismParams  # noqa: E402
from src.audio.piano_noise import StrikeNoiseParams  # noqa: E402
from src.audio.piano_preset import load_with_preset  # noqa: E402
from src.audio.piano_unison import UnisonSynth, render_offline  # noqa: E402
from src.events.types import Event, EventKind as K  # noqa: E402
from src.physics.piano.action import build_action  # noqa: E402
from src.physics.piano.keyboard import PianoKeyboard  # noqa: E402
from src.physics.piano.rack import make_script, ramp, run_script  # noqa: E402

OUT = Path(__file__).resolve().parent / "output" / "p7"
FIVE = (K.HAMMER_STRIKE, K.DAMPER_LIFT, K.DAMPER_TOUCH, K.KEY_BOTTOM, K.KEY_REST)
PRESS_GF, HOLD, REST, REPS = 200.0, 0.3, 0.4, 20
TARGET_MEAN_US, TARGET_P99_US = 600.0, 900.0
RT_MAX_LAG_MS, RT_LATE_PCT = 25.0, 0.5     # P7 の 0 で決めた実時間の基準
FS = 48000.0
F0_TOL_CENTS = 2.0


def press_cycles(kbd: PianoKeyboard, keys, reps: int, gf: float = PRESS_GF, hold: float = HOLD, rest: float = REST):
    """keys を同時に reps 回 押す → 離す。戻り: 各回の (始め, 終わり) の時刻。"""
    nh, nr = int(round(hold / kbd.dt)), int(round(rest / kbd.dt))
    wins = []
    for _ in range(reps):
        t0 = kbd.t
        for i in range(nh + nr):
            f = ramp(gf, (i + 1) * kbd.dt) if i < nh else 0.0
            for k in keys:
                kbd.set_force(k, f)
            kbd.step()
        wins.append((t0 - 1e-9, kbd.t + 1e-9))
    return wins


def counts(kbd: PianoKeyboard, k: int, t0: float, t1: float) -> tuple:
    return tuple(kbd.ev.count(kd, k, t0, t1) for kd in FIVE)


@pytest.fixture(scope="module")
def kbd():
    kb = PianoKeyboard(share_pose=False)
    yield kb
    kb.close()


# ====================================================================== 1) 1 鍵ずつ 20 回
@pytest.mark.slow
def test_each_key_20_presses_events_once(kbd):
    bad = []
    for k in range(kbd.n):
        for j, (t0, t1) in enumerate(press_cycles(kbd, [k], REPS)):
            c = counts(kbd, k, t0, t1)
            others = sum(kbd.ev.count(kd, i, t0, t1) for i in range(kbd.n) if i != k for kd in FIVE)
            if c != (1,) * 5 or others:
                bad.append((kbd.note_name(k), j, c, others))
    assert not bad, f"{[x.value for x in FIVE]}: {bad[:10]}"


# ====================================================================== 2) 13 鍵を同時に 20 回
@pytest.mark.slow
def test_chord_13_keys_20_presses_events_once(kbd):
    bad = []
    for j, (t0, t1) in enumerate(press_cycles(kbd, range(kbd.n), REPS)):
        for k in range(kbd.n):
            c = counts(kbd, k, t0, t1)
            if c != (1,) * 5:
                bad.append((kbd.note_name(k), j, c))
    assert not bad, f"{[x.value for x in FIVE]}: {bad[:10]}"


# ====================================================================== 3) ペダル
def test_pedal_held_chord(kbd):
    def run(sec):
        for _ in range(int(round(sec / kbd.dt))):
            kbd.step()

    t0 = kbd.t
    kbd.set_pedal(True)
    run(0.2)
    rails = kbd.rail_heights()
    press_cycles(kbd, range(kbd.n), 3, hold=0.3, rest=0.5)
    t1 = kbd.t
    touch_held = [kbd.ev.count(K.DAMPER_TOUCH, k, t0, t1) for k in range(kbd.n)]
    strikes = [kbd.ev.count(K.HAMMER_STRIKE, k, t0, t1) for k in range(kbd.n)]
    kbd.set_pedal(False)
    run(0.5)
    touch_after = [kbd.ev.count(K.DAMPER_TOUCH, k, t1, kbd.t + 1e-9) for k in range(kbd.n)]
    assert max(rails) == min(rails), rails                       # レールは 1 本(13 鍵で同じ高さ)
    assert strikes == [3] * kbd.n, strikes
    assert touch_held == [0] * kbd.n, touch_held
    assert touch_after == [1] * kbd.n, touch_after
    assert kbd.ev.count(K.PEDAL_DOWN, None, t0, kbd.t + 1) == 1 and kbd.ev.count(K.PEDAL_UP, None, t0, kbd.t + 1) == 1


# ====================================================================== 4) 隣の鍵が動かない
@pytest.mark.smoke
@pytest.mark.parametrize("key,spread", [(0, True), (6, True), (12, True), (6, False)])
def test_neighbours_stay_still(key, spread):
    """新しく組んだ 13 鍵で(休止の鍵も、眠る前の 80 ms は動いて計算される)、1 鍵だけ 3 回押す。
    spread=False: 鍵盤の並び(13.71 mm 間隔。1 プロセスの GUI と同じ)でも確かめる。"""
    kb = PianoKeyboard(share_pose=False, spread=spread)
    try:
        rest = [np.array(a.pose_angles()[:6]) for a in kb.acts]
        dev = np.zeros(kb.n)
        nh, nr = int(HOLD / kb.dt), int(REST / kb.dt)
        for _ in range(3):
            for i in range(nh + nr):
                kb.set_force(key, ramp(PRESS_GF, (i + 1) * kb.dt) if i < nh else 0.0)
                kb.step()
                for j in range(kb.n):
                    if j != key:
                        dev[j] = max(dev[j], float(np.abs(np.array(kb.acts[j].pose_angles()[:6]) - rest[j]).max()))
        n_other = sum(len(a.log.strikes) for j, a in enumerate(kb.acts) if j != key)
    finally:
        kb.close()
    print(f"key {key} spread {spread}: neighbours max |dq| {dev.max():.2e} rad")
    assert dev.max() < 1e-5, dev
    assert n_other == 0


# ====================================================================== 5) 打弦の速さが 13 鍵で同じ
def single_key_speed(gf: float = PRESS_GF) -> float:
    cid = p.connect(p.DIRECT)
    try:
        act, _ = build_action(cid, stage="p5", visuals=False)
        act.settle()
        for i in range(int(HOLD / act.dt)):
            act.set_front_force(ramp(gf, (i + 1) * act.dt))
            act.step()
        return act.log.strikes[0].speed
    finally:
        p.disconnect(cid)


def test_strike_speed_same_on_13_keys():
    kb = PianoKeyboard(share_pose=False)
    try:
        v = []
        for k in range(kb.n):
            n0 = len(kb.acts[k].log.strikes)
            press_cycles(kb, [k], 1)
            v.append(kb.acts[k].log.strikes[n0].speed)
    finally:
        kb.close()
    v = np.array(v)
    v1 = single_key_speed()
    print("strike speed [m/s]:", np.round(v, 4), "single key:", round(v1, 4))
    assert (np.abs(v / v.mean() - 1) < 0.01).all(), v
    assert abs(v.mean() / v1 - 1) < 0.01, (v.mean(), v1)


# ====================================================================== 6) 基本周波数
def first_partial_hz(y: np.ndarray, t0: float, t1: float, f_guess: float) -> float:
    """第 1 倍音: Hann 窓 + 16 倍のゼロ詰め + 対数振幅の放物線補間(P6 のテストと同じ)。"""
    seg = y[int(t0 * FS):int(t1 * FS)].astype(float)
    nfft = 16 * len(seg)
    X = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), nfft))
    f = np.fft.rfftfreq(nfft, 1 / FS)
    i = int(np.argmax(np.where((f > f_guess * 0.95) & (f < f_guess * 1.05), X, 0)))
    a, b, c = np.log(X[i - 1:i + 2])
    return float(f[i] + 0.5 * (a - c) / (a - 2 * b + c) * (f[1] - f[0]))


def measure_f0_all() -> list[tuple[float, float]]:
    """(目標の第 1 倍音, 測った第 1 倍音) [Hz] を 13 鍵。弦の音だけ(機構音・打弦の雑音・リミッターなし)。"""
    pt = replace(load_with_preset(None), mech=MechanismParams(), strike_noise=StrikeNoiseParams(), limiter=LimiterParams())
    out = []
    for k in range(pt.wg.n_keys):
        evs = [Event(K.DAMPER_LIFT, 0.0, 0.0, k, k, {}), Event(K.HAMMER_STRIKE, 0.01, 0.0, k, k, dict(velocity=2.2))]
        y = render_offline(evs, FS, 4.0, pt)
        ft = pt.f1_table[k]
        out.append((ft, first_partial_hz(y, 0.5, 4.0, ft)))
    return out


def test_fundamental_13_keys_target():
    """C2: 前の名前は test_fundamental_13_keys_equal_temperament(仮の音を平均律 A=440 と比べていた)。"""
    rows = measure_f0_all()
    assert len(rows) == 13
    cents = [1200 * math.log2(f / ft) for ft, f in rows]
    print("f0 error [cents]:", np.round(cents, 3))
    assert max(abs(c) for c in cents) <= F0_TOL_CENTS, cents


@pytest.mark.smoke
def test_synth_has_13_keys_of_3_strings():
    """既定の音の音源が 13 鍵 × 3 本の弦(C2: 前の名前は test_synth_has_13_strings。仮の音の 13 鍵 × 1 本を確かめていた)。"""
    syn = UnisonSynth(FS, load_with_preset(None))
    assert syn.n_keys == 13 and syn.NS == 3 and len(syn.designs) == 39


# ====================================================================== 6b) 和音の音割れ(P7 の仕上げ)
def test_chord_1000gf_pedal_peak_below_limiter_ceiling():
    """13 鍵を 1000 gf で同時に押す → 離す(ペダルあり)を既定の音でオフラインで合成し、ピークが −1 dBFS 以下
    (PA6 のリミッターの上限)。C2: 前の名前は test_chord_1000gf_pedal_peak_below_0dbfs(仮の音、リミッターなし、0 dBFS 未満)。"""
    kb = PianoKeyboard(share_pose=False)
    try:
        kb.set_pedal(True)
        for _ in range(200):
            kb.step()
        w = press_cycles(kb, range(kb.n), 1, gf=1000.0, hold=0.6, rest=1.4)
        evs = [e for e in kb.ev.events if w[0][0] - 0.3 <= e.t_sim < w[0][1]]
    finally:
        kb.close()
    pt = load_with_preset(None)
    t0 = min(e.t_sim for e in evs)
    evs = [Event(e.kind, e.t_sim - t0 + 0.05, e.t_wall, e.key_id, e.string_id, e.data) for e in evs]
    so: list = []
    y = render_offline(evs, FS, 2.5, pt, synth_out=so)
    peak_db = 20 * math.log10(float(np.abs(y).max()))
    print(f"13 keys 1000 gf pedal: peak {peak_db:.2f} dBFS (master {pt.master_gain_db:+.1f} dB, "
          f"limiter −{so[0].limiter.max_reduction_db:.1f} dB)")
    assert sum(e.kind == K.HAMMER_STRIKE for e in evs) == 13
    assert peak_db <= pt.limiter.ceiling_db + 1e-6


# ====================================================================== 7) 1 ステップの時間
@pytest.mark.realtime
def test_13_keys_step_time_chord():
    kb = PianoKeyboard(share_pose=True)
    runs = []
    try:
        run_script(kb, make_script("all", 13, 0.3), 0.3)   # 慣らし
        for seed in (3, 4, 5):
            st = run_script(kb, make_script("all", 13, 3.0, seed=seed), 3.0)
            tot = np.array([s.forces + s.step + s.events + s.pose for s in st]) * 1e6
            runs.append((float(tot.mean()), float(np.percentile(tot, 99))))
    finally:
        kb.close()
    mean, p99 = float(np.median([r[0] for r in runs])), float(np.median([r[1] for r in runs]))
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "step_time_13keys.txt", "a") as fh:
        fh.write(f"{time.strftime('%H:%M:%S')} keyboard chord median of 3: mean {mean:6.1f} us  p99 {p99:6.1f} us  "
                 f"runs {[(round(a), round(b)) for a, b in runs]}\n")
    print(f"13 keys chord: mean {mean:.1f} us, p99 {p99:.1f} us")
    assert mean <= TARGET_MEAN_US and p99 <= TARGET_P99_US, (mean, p99)


# ====================================================================== 8) 実時間 60 秒
def realtime_run(kb, seconds: float, seed: int = 7) -> dict:
    """物理のプロセスと同じ待ち方(wait_until)。遅れ = 1 ステップの計算が終わった時刻 − 予定の時刻(負は 0)。"""
    from src.physics.realtime import wait_until
    sc = make_script("random", kb.n, seconds, seed=seed)
    n_steps = int(round(seconds / kb.dt))
    lag = np.zeros(n_steps)
    n_ev = 0
    t_start = time.perf_counter()
    for k in range(n_steps):
        t = k * kb.dt
        for i in range(kb.n):
            kb.set_force(i, sc.force_at(i, t))
        evs, _ = kb.step()
        n_ev += len(evs)
        target = t_start + (k + 1) * kb.dt
        lag[k] = max(0.0, time.perf_counter() - target)
        wait_until(target)
    wall = time.perf_counter() - t_start
    return dict(max_lag_ms=float(lag.max() * 1e3), late=int((lag > 0).sum()), late_pct=float((lag > 0).mean() * 100),
                end_lag_ms=float(lag[-100:].max() * 1e3), wall_over_ms=(wall - seconds) * 1e3, n_ev=n_ev)


@pytest.mark.realtime
def test_realtime_keyboard_60s():
    kb = PianoKeyboard(share_pose=True)
    try:
        r = realtime_run(kb, 60.0)
    finally:
        kb.close()
    msg = (f"realtime piano keyboard 60 s: max lag {r['max_lag_ms']:.2f} ms, steps late {r['late']} "
           f"({r['late_pct']:.3f} %), lag in last 100 steps {r['end_lag_ms']:.2f} ms, wall over {r['wall_over_ms']:.2f} ms, "
           f"events {r['n_ev']}")
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "realtime_keyboard_60s.txt", "a") as fh:
        fh.write(f"{time.strftime('%H:%M:%S')} {msg}\n")
    print(msg)
    assert r["n_ev"] > 500
    assert r["max_lag_ms"] <= RT_MAX_LAG_MS, msg
    assert r["late_pct"] <= RT_LATE_PCT, msg
    assert r["end_lag_ms"] == 0.0 and r["wall_over_ms"] < 2.0, msg
