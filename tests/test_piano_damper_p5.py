"""P5 ヘッドレステスト: ピアノのダンパーとサステインペダル(1鍵、C4)。

pytest:    .venv/bin/python -m pytest tests/test_piano_damper_p5.py -s
単体実行:  .venv/bin/python tests/test_piano_damper_p5.py      (数値の要約・CSV・グラフ。数分)
出力:      tests/output/p5/
  p5_summary.txt     要約(幾何・DW/UW・ダンパーが離れる位置・押す力ごとの値と P4b の比較・100 回・ペダル・跳ね返り・計算時間)
  p5_forces.csv      押す力ごと(P5 ペダルなし / P5 ペダルあり / P4b): 打弦の時刻・速さ、ダンパーが離れた時刻と打弦との差、
                     離したあと弦に戻るまでの時間、跳ね返り(戻ったあともう一度離れた回数・高さ)、頭の持ち上がりの最大
  p5_weight.csv      ごくゆっくり押して戻す(位置で押す。ペダルなし / あり): 沈みと指の力
  p5_cycles.csv      ペダルなしで押す→離すを 100 回(120 gf と 400 gf): 1 回ごとの値
  p5_bounce.csv      ダンパーが弦に戻ったときの跳ね返り(すべての押下。P6 のしきい値の材料)
  p5_step_time.csv   1 ステップの計算時間(P5 と P4b)
  p5.png             グラフ

自動判定(P5 の指示):
  ペダルを踏んだ状態の DW 50 ± 5 gf。ペダルなしで押す→離すを 100 回(120 gf と 400 gf): 毎回、打弦より前にダンパーが弦から離れ、
  離したあと弦に戻る、打弦は毎回 1 回。ペダルを踏んだまま押す→離すを 10 回: ダンパーは一度も弦に戻らない、ペダルを離すと戻る。
  ダンパーがある状態でも、打弦の速さが押す力に対して単調に増える。貫通・暴れなし。
判定しない(記録): 戻ったときの跳ね返り、ペダルあり・なしの DW / UW と押す力と沈みのグラフ、打弦の速さの P4b との比較。
"""
from __future__ import annotations

import csv
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pybullet as p
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.physics.piano.action import PianoAction, build_action, slow_press  # noqa: E402
from src.physics.piano.damper import DamperLog, rigid_summary  # noqa: E402
from src.physics.units import GRAVITY_STD  # noqa: E402
from test_piano_action_p2 import measure_dw, measure_uw, step_time, to_rest  # noqa: E402
import test_piano_action_p4b as p4b  # noqa: E402

OUT = Path(__file__).resolve().parent / "output" / "p5"
GF = GRAVITY_STD * 1e-3

FORCES_GF = (60, 80, 120, 200, 400, 1000, 2000, 3000)     # 単調性の判定に使う力
REPORT_GF = (60, 120, 400, 1000, 3000)                    # 指示の押す力(表とグラフ)
CYCLE_FORCES_GF = (120, 400)
N_CYCLES = 100
N_PEDAL_CYCLES = 10

DW_TARGET, DW_TOL = 50.0, 5.0
MAX_HEAD_PEN_M = 1.0e-3       # 頭の弦への食い込みの上限(重さだけなら 約 0.03 mm)
MAX_DAMPER_OMEGA = 30.0       # ダンパーの角速度の上限 [rad/s](頭で 約 3.6 m/s)
STOP_MARGIN_M = 1.0e-3        # 頭の持ち上がりの上限 = ストップレール + これ


def make(stage: str = "p5") -> tuple[int, PianoAction]:
    cid = p.connect(p.DIRECT)
    act, _ = build_action(cid, stage=stage)
    act.settle()
    return cid, act


def set_pedal(act: PianoAction, on: bool, settle_s: float = 0.2) -> None:
    """ペダルを踏む / 離して、レールが動ききってダンパーが落ち着くまで進める。"""
    act.set_pedal(on)
    act.set_front_force(0.0)
    for _ in range(int(settle_s / act.dt)):
        act.step()


# ====================================================================== 押す → 離す(P4b の press_release + ダンパーの記録)
@dataclass
class DPress:
    force_gf: float
    pedal: bool
    base: p4b.Press
    t_lift: float | None = None          # 最初に頭が弦から離れた時刻(押し始めから)[s]
    lift_dip: float | None = None        # そのときの鍵の前端の沈み [m]
    lift_hammer_gap: float | None = None # そのときのハンマーと弦の距離 [m]
    t_touch: float | None = None         # 離したあと、最初に弦に触れた時刻(離した時刻から)[s]
    touch_speed: float | None = None     # 当たる直前の頭の速さ [m/s](下向きが負)
    n_lift: int = 0
    n_touch: int = 0
    n_bounce: int = 0                    # 離したあと、弦に戻ってからもう一度離れた回数
    bounce_height: float = 0.0           # その跳ね返りの高さの最大 [m]
    bounce_air: float = 0.0              # 跳ね返って弦から離れていた時間の合計 [s]
    max_lift: float = 0.0                # 頭の持ち上がりの最大 [m]
    max_side: float = 0.0                # そのときの弦に沿うずれ [m](負 = 奥へ)
    max_pen: float = 0.0
    max_omega: float = 0.0
    end_on_string: bool = False
    touch_during_pedal: int = 0          # ペダル中に弦に触れた回数

    @property
    def strike(self):
        return self.base.first

    @property
    def lift_before_strike(self) -> bool:
        s = self.strike
        return s is not None and self.t_lift is not None and self.t_lift < s.t

    @property
    def lead_ms(self) -> float | None:
        """打弦の何 ms 前にダンパーが離れたか。"""
        s = self.strike
        return None if s is None or self.t_lift is None else (s.t - self.t_lift) * 1e3


def press_release(act: PianoAction, force_gf: float, hold: float = p4b.HOLD_S, rest: float = p4b.REST_S,
                  ramp: float = 0.01) -> DPress:
    d = act.damper
    d.log = DamperLog()
    t0 = act.t
    track = dict(max_lift=0.0, side=0.0, pen=0.0, om=0.0, after_touch=False, min_pen=0.0, air=0, bounce_air=0)
    orig = act.step

    def step():
        s = orig()
        dx, dy = d.head_offset()
        if dy > track["max_lift"]:
            track["max_lift"], track["side"] = dy, dx
        track["pen"] = max(track["pen"], d.head_pen)
        track["om"] = max(track["om"], abs(d.state()[1]))
        if act.t - t0 > hold and track["after_touch"] and d.head_pen <= 0:
            track["min_pen"] = min(track["min_pen"], d.head_pen)
            track["bounce_air"] += 1
        if act.t - t0 > hold and d.on_string:
            track["after_touch"] = True
        return s

    act.step = step
    try:
        base = p4b.press_release(act, force_gf, hold, rest, ramp)
    finally:
        del act.step
    r = DPress(force_gf, d.pedal, base)
    lifts, touches = d.log.of("lift"), d.log.of("touch")
    r.n_lift, r.n_touch = len(lifts), len(touches)
    if lifts:
        e = lifts[0]
        r.t_lift, r.lift_dip, r.lift_hammer_gap = e.t - t0, e.key_dip, e.hammer_gap
    after = [e for e in touches if e.t - t0 > hold]
    if after:
        r.t_touch, r.touch_speed = after[0].t - t0 - hold, after[0].head_speed
        r.n_bounce = sum(1 for e in lifts if e.t > after[0].t)
    r.bounce_height = max(0.0, -track["min_pen"])
    r.bounce_air = track["bounce_air"] * act.dt
    r.max_lift, r.max_side = track["max_lift"], track["side"]
    r.max_pen, r.max_omega = track["pen"], track["om"]
    r.end_on_string = d.on_string
    r.touch_during_pedal = r.n_touch if d.pedal else 0
    return r


def run_forces(act: PianoAction, forces=FORCES_GF) -> list[DPress]:
    out = []
    for f in forces:
        to_rest(act)
        out.append(press_release(act, f))
    return out


def run_cycles(act: PianoAction, force_gf: float, n: int = N_CYCLES) -> list[DPress]:
    pk = act.ap.pk
    to_rest(act)
    return [press_release(act, force_gf, pk.hold, pk.rest, ramp=pk.press_ramp) for _ in range(n)]


def check_damper_motion(res: list[DPress], act: PianoAction) -> None:
    stop = act.ap.dmp.spec["stop_rail"]["head_lift"]
    assert max(r.max_pen for r in res) < MAX_HEAD_PEN_M
    assert max(r.max_omega for r in res) < MAX_DAMPER_OMEGA
    assert max(r.max_lift for r in res) < stop + STOP_MARGIN_M


def slow_lift(act: PianoAction) -> tuple[float, float, float] | None:
    """ごくゆっくり(2 mm/s)押したとき、頭が弦から離れた (沈み, ハンマーと弦の距離, 時刻) と、最下点の頭の持ち上がり。"""
    to_rest(act)
    act.damper.log = DamperLog()
    sp = slow_press(act, record_every=10 ** 9)
    lifts = act.damper.log.of("lift")
    dx, dy = act.damper.head_offset()
    return sp, (lifts[0] if lifts else None), (dx, dy)


# ====================================================================== pytest
@pytest.fixture(scope="module")
def act():
    cid, a = make()
    yield a
    p.disconnect(cid)


def test_dw_with_pedal(act):
    """ペダルを踏んだ状態の DW 50 ± 5 gf(ダンパーは鍵に載らない)。"""
    set_pedal(act, True)
    try:
        dw = measure_dw(act)
        uw = measure_uw(act)
    finally:
        set_pedal(act, False)
    print(f"pedal down: DW {dw:.1f} gf, UW {uw:.1f} gf")
    assert abs(dw - DW_TARGET) <= DW_TOL
    assert uw > 0


@pytest.fixture(scope="module")
def sweep(act):
    set_pedal(act, False)
    return run_forces(act)


def test_speed_increases_with_force(sweep):
    for r in sweep:
        s = r.strike
        print(f"{r.force_gf:5.0f} gf: strikes {r.base.n}, v {s.speed if s else float('nan'):.3f} m/s, "
              f"damper lift {'-' if r.t_lift is None else f'{r.t_lift * 1e3:.0f} ms'} (lead {r.lead_ms} ms)")
    v = [r.strike.speed for r in sweep]
    assert all(r.base.n == 1 for r in sweep)
    assert all(b > a for a, b in zip(v, v[1:]))


def test_damper_lifts_before_strike_and_returns(sweep, act):
    for r in sweep:
        assert r.lift_before_strike
        assert r.t_touch is not None and r.end_on_string
    check_damper_motion(sweep, act)
    p4b.check_motion([r.base for r in sweep])


@pytest.fixture(scope="module")
def cycles(act):
    set_pedal(act, False)
    return {f: run_cycles(act, f) for f in CYCLE_FORCES_GF}


@pytest.mark.slow
@pytest.mark.parametrize("force_gf", CYCLE_FORCES_GF)
def test_100_cycles_no_pedal(cycles, act, force_gf):
    """ペダルなしで押す→離すを 100 回: 毎回 打弦 1 回、打弦より前にダンパーが離れる、離したあと弦に戻る、鍵が戻る。"""
    res = cycles[force_gf]
    bad = [i for i, r in enumerate(res)
           if not (r.base.n == 1 and r.lift_before_strike and r.t_touch is not None and r.end_on_string
                   and r.base.t_return is not None)]
    print(f"{force_gf} gf: one strike {sum(r.base.n == 1 for r in res)}/{len(res)}, lift before strike "
          f"{sum(r.lift_before_strike for r in res)}, back on string {sum(r.end_on_string for r in res)}, "
          f"bounces {sum(r.n_bounce for r in res)}; bad {bad[:10]}")
    check_damper_motion(res, act)
    p4b.check_motion([r.base for r in res])
    assert not bad


def test_pedal_holds_dampers(act):
    """ペダルを踏んだまま押す→離すを 10 回: ダンパーは一度も弦に戻らない。ペダルを離すと戻る。"""
    set_pedal(act, True)
    to_rest(act)
    res = [press_release(act, 120.0) for _ in range(N_PEDAL_CYCLES)]
    touches = sum(r.n_touch for r in res)
    strikes = [r.base.n for r in res]
    act.damper.log = DamperLog()
    set_pedal(act, False, settle_s=0.5)
    back = act.damper.log.count("touch")
    print(f"pedal: touches during pedal {touches}, strikes {strikes}; after pedal up: touch {back}, "
          f"on string {act.damper.on_string}")
    assert touches == 0 and all(not r.end_on_string for r in res)
    assert all(n == 1 for n in strikes)
    assert back >= 1 and act.damper.on_string


def test_speed_increases_with_force_pedal(act):
    set_pedal(act, True)
    try:
        res = run_forces(act)
    finally:
        set_pedal(act, False)
    v = [r.strike.speed for r in res]
    print("pedal: " + ", ".join(f"{r.force_gf:.0f} gf {r.strike.speed:.3f}" for r in res))
    assert all(r.base.n == 1 for r in res)
    assert all(b > a for a, b in zip(v, v[1:]))
    assert all(r.n_touch == 0 for r in res)


# ====================================================================== 単体実行: 出力
def write_outputs() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    cid, act = make()
    ap = act.ap
    dp = ap.dmp
    rs = rigid_summary(dp, abs(ap.sim.gravity))
    # --- 重さ(ペダルなし / あり)
    weights = {}
    for pedal in (False, True):
        set_pedal(act, pedal)
        dw, uw = measure_dw(act), measure_uw(act)
        to_rest(act)
        sp = slow_press(act, up=True, record_every=10)
        weights[pedal] = (dw, uw, sp)
    set_pedal(act, False)
    sp_l, lift_e, bottom_off = slow_lift(act)
    # --- 押す力ごと
    res = {False: run_forces(act, REPORT_GF)}
    set_pedal(act, True)
    res[True] = run_forces(act, REPORT_GF)
    set_pedal(act, False)
    cycles = {f: run_cycles(act, f) for f in CYCLE_FORCES_GF}
    set_pedal(act, True)
    to_rest(act)
    ped = [press_release(act, 120.0) for _ in range(N_PEDAL_CYCLES)]
    act.damper.log = DamperLog()
    t_up = act.t
    set_pedal(act, False, settle_s=0.5)
    ped_back = (act.damper.log.of("touch"), act.damper.on_string, t_up)
    t5 = step_time(act)
    p.disconnect(cid)

    cid, a4 = p4b.make()
    res4 = p4b.run_forces(a4, REPORT_GF)
    t4 = step_time(a4)
    p.disconnect(cid)

    fmt = lambda x, k=1e3, f=".2f": "" if x is None else format(x * k, f)
    with open(OUT / "p5_forces.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["stage", "pedal", "force_gf", "t_strike_ms", "v_strike_m_s", "strikes", "t_damper_lift_ms", "lift_lead_ms",
                    "lift_key_dip_mm", "lift_hammer_gap_mm", "max_head_lift_mm", "side_at_max_mm", "t_touch_after_release_ms",
                    "touch_speed_mm_s", "bounces", "bounce_height_mm", "bounce_air_ms", "touches_during_pedal"])
        for pedal in (False, True):
            for r in res[pedal]:
                s = r.strike
                w.writerow(["p5", int(pedal), r.force_gf, fmt(s.t if s else None, f=".1f"), fmt(s.speed if s else None, 1, ".3f"),
                            r.base.n, fmt(r.t_lift, f=".1f"), "" if r.lead_ms is None else f"{r.lead_ms:.1f}",
                            fmt(r.lift_dip), fmt(r.lift_hammer_gap), fmt(r.max_lift), fmt(r.max_side),
                            fmt(r.t_touch, f=".1f"), fmt(r.touch_speed, f=".0f"), r.n_bounce, fmt(r.bounce_height, f=".3f"),
                            fmt(r.bounce_air, f=".0f"), r.touch_during_pedal])
        for r in res4:
            s = r.first
            w.writerow(["p4b", "", r.force_gf, fmt(s.t if s else None, f=".1f"), fmt(s.speed if s else None, 1, ".3f"), r.n]
                       + [""] * 12)
    with open(OUT / "p5_weight.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["pedal", "t_s", "target_dip_mm", "dip_mm", "finger_gf", "head_gap_mm"])
        for pedal, (_, _, sp) in weights.items():
            for t, tg, d, f, g, *_ in sp.rows:
                w.writerow([int(pedal), f"{t:.3f}", f"{tg * 1e3:.3f}", f"{d * 1e3:.3f}", f"{f / GF:.2f}", f"{g * 1e3:.2f}"])
    with open(OUT / "p5_cycles.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["force_gf", "i", "strikes", "v_strike_m_s", "lift_lead_ms", "t_touch_after_release_ms", "bounces",
                    "bounce_height_mm", "end_on_string", "n_bottom", "n_rest"])
        for f, rr in cycles.items():
            for i, r in enumerate(rr):
                s = r.strike
                w.writerow([f, i, r.base.n, fmt(s.speed if s else None, 1, ".3f"),
                            "" if r.lead_ms is None else f"{r.lead_ms:.1f}", fmt(r.t_touch, f=".1f"), r.n_bounce,
                            fmt(r.bounce_height, f=".3f"), int(r.end_on_string), r.base.n_bottom, r.base.n_rest])
    allr = [("force", r) for r in res[False]] + [(f"cycle{f}", r) for f, rr in cycles.items() for r in rr]
    with open(OUT / "p5_bounce.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["set", "force_gf", "touch_speed_mm_s", "bounces", "bounce_height_mm", "bounce_air_ms"])
        for name, r in allr:
            w.writerow([name, r.force_gf, fmt(r.touch_speed, f=".0f"), r.n_bounce, fmt(r.bounce_height, f=".4f"),
                        fmt(r.bounce_air, f=".0f")])
    with open(OUT / "p5_step_time.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["stage", "inputs_us_median", "step_us_median", "log_us_median", "total_us_median", "total_us_p99"])
        for name, tt in (("p5", t5), ("p4b", t4)):
            tot = tt.sum(axis=1)
            w.writerow([name] + [f"{np.median(tt[:, k]):.1f}" for k in range(3)]
                       + [f"{np.median(tot):.1f}", f"{np.percentile(tot, 99):.1f}"])

    # ---- 要約
    L = ["P5: damper and sustain pedal (C4, 1 key)", "", "== geometry (rigid)"]
    L.append(f"underlever pivot X {dp.pivot[0] * 1e3:.1f} Y {dp.pivot[1] * 1e3:.2f} mm; underside Y {dp.underside_y * 1e3:.2f} mm "
             f"(set so the key-tail felt touches at dip {dp.lift_start_dip * 1e3:.1f} mm)")
    L.append(f"arms from pivot: key {dp.key_line_p[0] * 1e3:.0f}, head {dp.head_c[0] * 1e3:.0f}, rail {dp.rail_p[0] * 1e3:.0f}, "
             f"stop {dp.stop_p[0] * 1e3:.0f} mm; inertia {dp.inertia_pivot:.3e} kg m2, mass {dp.mass * 1e3:.1f} g")
    L.append(f"effective mass: head {rs['m_eff_head'] * 1e3:.1f} g, key tail {rs['m_eff_key'] * 1e3:.1f} g, "
             f"rail {rs['m_eff_rail'] * 1e3:.1f} g")
    L.append(f"damper weight: on string {rs['force_on_string'] / GF:.1f} gf, at key tail {rs['force_at_key_tail'] / GF:.1f} gf")
    L.append(f"key at bottom (10 mm): head lift {rs['head_lift_bottom'] * 1e3:.2f} mm, along string {rs['head_side_bottom'] * 1e3:+.2f} mm, "
             f"tilt {math.degrees(rs['tilt_bottom']):.2f} deg")
    L.append(f"pedal: head lift {rs['head_lift_pedal'] * 1e3:.2f} mm, along string {rs['head_side_pedal'] * 1e3:+.2f} mm, "
             f"tilt {math.degrees(rs['tilt_pedal']):.2f} deg; rail travel {rs['rail_travel'] * 1e3:.2f} mm")
    L.append("")
    L.append("== weight")
    for pedal, (dw, uw, sp) in weights.items():
        n = len(sp.rows) // 2
        seg = []
        for lo, hi in ((2e-3, 4e-3), (6e-3, 9e-3)):
            dn = [f for t, tg, d, f, *_ in sp.rows[:n] if lo <= d < hi]
            up = [f for t, tg, d, f, *_ in sp.rows[n:] if lo <= d < hi]
            seg.append(f"dip {lo * 1e3:.0f}-{hi * 1e3:.0f} mm down {np.median(dn) / GF:.1f} / up {np.median(up) / GF:.1f} gf")
        L.append(f"pedal {'down' if pedal else 'up  '}: DW {dw:.1f} gf, UW(bottom) {uw:.1f} gf; slow 2 mm/s: " + "; ".join(seg))
    L.append("")
    L.append("== damper lift (slow press 2 mm/s, pedal up)")
    if lift_e is not None:
        L.append(f"head leaves string at key dip {lift_e.key_dip * 1e3:.2f} mm, hammer {lift_e.hammer_gap * 1e3:.1f} mm from string "
                 f"(blow distance {ap.geo.blow_distance * 1e3:.1f} mm)")
    L.append(f"at key bottom: head lift {bottom_off[1] * 1e3:.2f} mm, along string {bottom_off[0] * 1e3:+.2f} mm")
    L.append("")
    L.append("== per force (P5 pedal up | P5 pedal down | P4b)")
    L.append("force | t_ms  v_m/s  n lift_ms lead_ms dip_mm gap_mm maxlift touch_ms v_touch bounce h_mm | t_ms v_m/s n | t_ms v_m/s n")
    for r0, r1, r4 in zip(res[False], res[True], res4):
        s0, s1, s4 = r0.strike, r1.strike, r4.first
        L.append(f"{r0.force_gf:5.0f} | {fmt(s0.t, f='4.0f')} {s0.speed:6.3f} {r0.base.n:2d} {fmt(r0.t_lift, f='6.0f')} "
                 f"{r0.lead_ms:7.0f} {fmt(r0.lift_dip):>6} {fmt(r0.lift_hammer_gap, f='6.1f')} {fmt(r0.max_lift):>7} "
                 f"{fmt(r0.t_touch, f='7.0f')} {fmt(r0.touch_speed, f='6.0f')} {r0.n_bounce:5d} {fmt(r0.bounce_height, f='.3f'):>5} | "
                 f"{fmt(s1.t, f='4.0f')} {s1.speed:5.3f} {r1.base.n} | {fmt(s4.t, f='4.0f')} {s4.speed:5.3f} {r4.n}")
    L.append("")
    L.append("== 100 cycles (pedal up)")
    for f, rr in cycles.items():
        tt = [r.t_touch for r in rr if r.t_touch is not None]
        L.append(f"{f} gf: one strike {sum(r.base.n == 1 for r in rr)}/{len(rr)}, lift before strike {sum(r.lift_before_strike for r in rr)}, "
                 f"back on string {sum(r.end_on_string for r in rr)}, presses with a bounce {sum(r.n_bounce > 0 for r in rr)} "
                 f"(max height {max(r.bounce_height for r in rr) * 1e3:.3f} mm); touch after release "
                 f"{min(tt) * 1e3:.0f}-{max(tt) * 1e3:.0f} ms; lead {min(r.lead_ms for r in rr):.0f}-{max(r.lead_ms for r in rr):.0f} ms")
    L.append("")
    L.append(f"== pedal held, 10 presses at 120 gf: touches {sum(r.n_touch for r in ped)}, strikes {[r.base.n for r in ped]}; "
             f"after pedal up: touch {len(ped_back[0])} "
             f"({'-' if not ped_back[0] else f'{(ped_back[0][0].t - ped_back[2]) * 1e3:.0f} ms'} after), on string {ped_back[1]}")
    L.append("")
    L.append("== step time [us] (median: inputs / stepSimulation / log / total; p99 total)")
    for name, tt in (("p5", t5), ("p4b", t4)):
        L.append(f"{name}: " + " / ".join(f"{np.median(tt[:, k]):.1f}" for k in range(3))
                 + f" / {np.median(tt.sum(axis=1)):.1f}; p99 {np.percentile(tt.sum(axis=1), 99):.1f}")
    L.append(f"\n(total {time.perf_counter() - t_start:.0f} s)")
    (OUT / "p5_summary.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    plot(weights, res, res4, cycles)


def plot(weights, res, res4, cycles) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    a = ax[0, 0]
    for pedal, (dw, uw, sp) in weights.items():
        n = len(sp.rows) // 2
        lab = "pedal down" if pedal else "pedal up"
        a.plot([r[2] * 1e3 for r in sp.rows[:n]], [r[3] / GF for r in sp.rows[:n]], label=f"{lab}: press")
        a.plot([r[2] * 1e3 for r in sp.rows[n:]], [r[3] / GF for r in sp.rows[n:]], label=f"{lab}: return", ls="--")
    a.set_xlabel("key dip [mm]"), a.set_ylabel("finger force [gf]"), a.set_ylim(0, 120), a.legend(fontsize=8), a.grid(alpha=.3)
    a.set_title("slow press 2 mm/s (position-controlled)")
    a = ax[0, 1]
    for rr, name in ((res[False], "P5 pedal up"), (res[True], "P5 pedal down")):
        a.plot([r.force_gf for r in rr], [r.strike.speed for r in rr], "o-", label=name)
    a.plot([r.force_gf for r in res4], [r.first.speed for r in res4], "s--", label="P4b")
    a.set_xscale("log"), a.set_xlabel("press force [gf]"), a.set_ylabel("hammer speed at strike [m/s]"), a.legend(), a.grid(alpha=.3)
    a = ax[1, 0]
    rr = res[False]
    a.plot([r.force_gf for r in rr], [r.lead_ms for r in rr], "o-", label="strike - damper lift")
    a.plot([r.force_gf for r in rr], [r.t_touch * 1e3 for r in rr], "s-", label="release -> damper on string")
    a.set_xscale("log"), a.set_xlabel("press force [gf]"), a.set_ylabel("time [ms]"), a.legend(), a.grid(alpha=.3)
    a = ax[1, 1]
    for f, c in cycles.items():
        a.plot([r.bounce_height * 1e3 for r in c], ".", label=f"{f} gf (100 cycles)")
    a.plot([r.bounce_height * 1e3 for r in res[False]], "kx", label="per force (60..3000 gf)")
    a.set_xlabel("press #"), a.set_ylabel("damper bounce height after return [mm]"), a.legend(fontsize=8), a.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(OUT / "p5.png", dpi=110)


if __name__ == "__main__":
    write_outputs()
