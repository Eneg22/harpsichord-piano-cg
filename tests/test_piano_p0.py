"""P0: 物理の余裕の確保(ピアノ)。動きを変えずに 1 ステップを軽くしたことを確かめる。

  1) 変わってはいけないもの(1 鍵): 対策の前のコードで測った基準(tests/data/p0_baseline.json)と比べる(p0_invariants.py)
  2) 並べた鍵(PianoRack)の 1 本は、1 鍵の PianoAction と同じに動く。押した鍵の隣の休止している鍵は動かない
  3) 押す → 離すを繰り返しても、毎回 各イベントが 1 回ずつ(1 鍵 100 回、13 本で各 30 回)
  4) 13 本で 1 ステップ 平均 ≤ 600 µs、99 パーセンタイル ≤ 900 µs(全部同時・ばらばら)
  5) 13 本を 60 秒、実時間で動かす(DIRECT、ばらばらの打鍵)。P7 の 0 で基準を変えた: 最大の遅れ ≤ 25 ms、遅れたステップ ≤ 0.5 %、
     最後に遅れが残らない(元は「遅れ 0 ms」。ハプシコード 13 鍵でも同じ程度に止められるので、macOS の割り込みとみなした。
     比べた結果は tests/p7_realtime_compare.py〔C1 で削除。Git の履歴に残る〕 → tests/output/p7/realtime_compare.txt)

重い(全部で 数分)。速く回すときは  pytest tests/test_piano_p0.py -k "not realtime"
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pybullet as p
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p0_invariants as INV  # noqa: E402
from src.events.types import EventKind as K  # noqa: E402
from src.input.commands import GF  # noqa: E402
from src.physics.piano.action import SLEEP_STEPS, build_action  # noqa: E402
from src.physics.piano.rack import PianoRack, make_script, run_script  # noqa: E402

OUT = Path(__file__).resolve().parent / "output" / "p0"
TARGET_MEAN_US, TARGET_P99_US = 600.0, 900.0
RT_MAX_LAG_MS, RT_LATE_PCT = 25.0, 0.5   # P7 の 0 で決めた実時間の基準
PER_PRESS = (K.HAMMER_STRIKE, K.DAMPER_LIFT, K.DAMPER_TOUCH, K.KEY_BOTTOM, K.KEY_REST)
KEY_BOTTOM_MIN_GF = 100   # 80 gf 以下は、鍵がフロントのフェルトにやっと届くか届かない(対策の前のコードでも 60 gf は 0 回、
                          #   80 gf は最大の沈み 9.92 mm で境目)。そこでは key_bottom は 0 か 1 回でよい


def _ok(c, gf):
    want = (1, 1, 1, 1, 1)
    if gf < KEY_BOTTOM_MIN_GF:
        return c[:3] == want[:3] and c[4] == 1 and c[3] <= 1
    return c == want


# ====================================================================== 1) 変わってはいけないもの
@pytest.mark.slow
def test_invariants_match_baseline():
    base = json.loads(INV.BASELINE.read_text())
    rows = INV.compare(INV.measure(), base)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "invariants.txt").write_text(INV.table(rows) + "\n")
    bad = [r for r in rows if not r[5]]
    assert not bad, INV.table(bad)


# ====================================================================== 2) 並べても 1 鍵と同じ
def _single_trajectory(script, seconds):
    cid = p.connect(p.DIRECT)
    try:
        act, _ = build_action(cid, stage="p5", visuals=False)
        act.settle()
        q = []
        for k in range(int(round(seconds / act.dt))):
            act.set_front_force(script.force_at(0, k * act.dt))
            act.step()
            q.append(act.pose_angles()[:6])
        return np.array(q), [(s.t, s.speed) for s in act.log.strikes]
    finally:
        p.disconnect(cid)


@pytest.mark.smoke
def test_rack_key_matches_single_key_and_neighbours_stay():
    """13 本のうち鍵 0 だけ押す。鍵 0 の動きは 1 鍵と同じ、鍵 1〜12 は休止の姿勢から動かない。"""
    seconds = 3.0
    sc = make_script("one", 13, seconds)
    rack = PianoRack(13, share_pose=False)
    try:
        rest = [np.array(a.pose_angles()[:6]) for a in rack.acts]
        q0, dev = [], np.zeros(13)
        for k in range(int(round(seconds / rack.dt))):
            for i in range(13):
                rack.set_force(i, sc.force_at(i, k * rack.dt))
            rack.step()
            q0.append(rack.acts[0].pose_angles()[:6])
            for i in range(1, 13):
                dev[i] = max(dev[i], float(np.abs(np.array(rack.acts[i].pose_angles()[:6]) - rest[i]).max()))
        strikes_rack = [(s.t, s.speed) for s in rack.acts[0].log.strikes]
        n_other = sum(len(a.log.strikes) for a in rack.acts[1:])
    finally:
        rack.close()
    q1, strikes_single = _single_trajectory(sc, seconds)
    diff = float(np.abs(np.array(q0) - q1).max())
    print(f"rack key 0 vs single: max |dq| {diff:.2e} rad; neighbours max |dq| {dev.max():.2e} rad")
    assert len(strikes_rack) == len(strikes_single) > 0
    for (ta, va), (tb, vb) in zip(strikes_rack, strikes_single):
        assert abs(ta - tb) < 1.5e-3 and abs(va - vb) / vb < 0.02
    assert diff < 1e-3, diff                   # 1 mrad(ハンマーの頭で 約 0.13 mm)
    assert dev.max() < 1e-5, dev               # 休止している隣の鍵: 10 µrad 未満
    assert n_other == 0


# ====================================================================== 3) 毎回 各イベント 1 回
def _per_press_counts(ev, key, windows):
    out = []
    for t0, t1 in windows:
        out.append(tuple(ev.count(kd, key, t0, t1) for kd in PER_PRESS))
    return out


@pytest.mark.slow
def test_single_key_100_presses_events_once_each():
    """1 鍵、押す力を 60〜1000 gf で変えながら 100 回(押す 0.3 s、離す 0.4 s。離している間に眠る)。"""
    from src.events.piano_events import PianoEventLayer
    cid = p.connect(p.DIRECT)
    try:
        act, _ = build_action(cid, stage="p5", visuals=False)
        act.settle()
        ev = PianoEventLayer(1)
        ev.update(0.0, [act.event_sample()])
        forces = (60, 80, 120, 200, 400, 700, 1000)
        hold, rest = 0.3, 0.4
        nh, nr = int(round(hold / act.dt)), int(round(rest / act.dt))
        windows = []
        for j in range(100):
            gf = forces[j % len(forces)]
            t0 = act.t
            for i in range(nh + nr):
                act.set_front_force(gf * GF * min(1.0, (i + 1) * act.dt / 0.01) if i < nh else 0.0)
                act.step()
                ev.update(act.t, [act.event_sample()])
            windows.append((t0, act.t + 1e-9))
        n_sleep = act.n_sleep
    finally:
        p.disconnect(cid)
    counts = _per_press_counts(ev, 0, windows)
    bad = [(j, forces[j % len(forces)], c) for j, c in enumerate(counts) if not _ok(c, forces[j % len(forces)])]
    assert not bad, f"{[k.value for k in PER_PRESS]}: {bad[:10]}"
    assert n_sleep >= 100   # 離している間に毎回眠った(眠る → 起きるを 100 回通った)
    assert rest > (SLEEP_STEPS + 50) * 1e-3


@pytest.mark.slow
def test_rack_13_keys_events_once_each():
    """13 本、鍵ごとに押す力と時刻をずらして 30 回ずつ(鍵 i は 7·i ms 遅れて、60〜1000 gf)。"""
    n, reps, hold, period = 13, 30, 0.3, 0.75
    rack = PianoRack(n, share_pose=False)
    try:
        forces = np.geomspace(60, 1000, n)
        pres = [[(0.05 + 0.007 * i + r * period, 0.05 + 0.007 * i + r * period + hold, float(forces[i]))
                 for r in range(reps)] for i in range(n)]
        from src.physics.piano.rack import Script
        run_script(rack, Script(n, pres), reps * period + 0.2)
        bad = []
        for i in range(n):
            wins = [(t0 - 1e-9, t0 + period - 1e-9) for t0, _, _ in pres[i]]
            for j, c in enumerate(_per_press_counts(rack.ev, i, wins)):
                if not _ok(c, forces[i]):
                    bad.append((i, round(forces[i]), j, c))
    finally:
        rack.close()
    assert not bad, f"{[k.value for k in PER_PRESS]}: {bad[:10]}"


# ====================================================================== 4) 13 本の 1 ステップの時間
@pytest.mark.realtime
@pytest.mark.parametrize("kind", ["all", "random"])
def test_13_keys_step_time_target(kind):
    # 3 秒 × 3 回の中央値(ほかのアプリの割り込みで、1 回の 99 パーセンタイルが数百 µs ぶれるため。各回の値も記録する)
    rack = PianoRack(13)
    runs = []
    try:
        run_script(rack, make_script(kind, 13, 0.3), 0.3)          # 慣らし
        for seed in (3, 4, 5):
            st = run_script(rack, make_script(kind, 13, 3.0, seed=seed), 3.0)
            tot = np.array([s.forces + s.step + s.events + s.pose for s in st]) * 1e6
            runs.append((float(tot.mean()), float(np.percentile(tot, 99))))
    finally:
        rack.close()
    mean, p99 = float(np.median([r[0] for r in runs])), float(np.median([r[1] for r in runs]))
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "target_13keys.txt", "a") as fh:
        fh.write(f"{time.strftime('%H:%M:%S')} {kind:6s} median of 3: mean {mean:6.1f} us  p99 {p99:6.1f} us  "
                 f"runs {[(round(a), round(b)) for a, b in runs]}\n")
    print(f"13 keys {kind}: mean {mean:.1f} us, p99 {p99:.1f} us")
    assert mean <= TARGET_MEAN_US and p99 <= TARGET_P99_US, (mean, p99)


# ====================================================================== 5) 実時間 60 秒
@pytest.mark.realtime
def test_realtime_13_keys_60s_lag_zero():
    """物理のプロセスと同じ待ち方(wait_until)で 13 本を 60 秒。遅れ = 1 ステップの計算が終わった時刻 − そのステップの予定の時刻。
    P7 の 0 の基準: 最大の遅れ ≤ 25 ms、遅れたステップ ≤ 0.5 %、最後に遅れが残っていないこと(元は最大 1 ms 未満)。"""
    from src.physics.realtime import wait_until
    seconds = 60.0
    rack = PianoRack(13)
    try:
        sc = make_script("random", 13, seconds, seed=7)
        n_steps = int(round(seconds / rack.dt))
        lag = np.zeros(n_steps)
        n_ev = 0
        t_start = time.perf_counter()
        for k in range(n_steps):
            t = k * rack.dt
            for i in range(13):
                rack.set_force(i, sc.force_at(i, t))
            evs, _ = rack.step()
            n_ev += len(evs)
            target = t_start + (k + 1) * rack.dt
            lag[k] = max(0.0, time.perf_counter() - target)
            wait_until(target)
        wall = time.perf_counter() - t_start
    finally:
        rack.close()
    OUT.mkdir(parents=True, exist_ok=True)
    late_pct = float((lag > 0).mean() * 100)
    msg = (f"realtime 13 keys {seconds:.0f} s: wall {wall:.3f} s, max lag {lag.max() * 1e3:.3f} ms, "
           f"steps late {int((lag > 0).sum())} ({late_pct:.3f} %), lag in last 100 steps {lag[-100:].max() * 1e3:.3f} ms, "
           f"events {n_ev}")
    (OUT / "realtime_60s.txt").write_text(msg + "\n")
    print(msg)
    assert n_ev > 500
    assert lag.max() * 1e3 <= RT_MAX_LAG_MS, msg
    assert late_pct <= RT_LATE_PCT, msg
    assert lag[-100:].max() == 0.0, msg                 # 最後に遅れが残っていない
    assert wall - seconds < 1e-3 + 1e-3, msg
    assert math.isfinite(lag.mean())
