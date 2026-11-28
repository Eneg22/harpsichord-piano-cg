"""P4a ヘッドレステスト: ピアノのアクション(1鍵、C4)のバックチェック。

pytest:    .venv/bin/python -m pytest tests/test_piano_action_p4a.py -s
単体実行:  .venv/bin/python tests/test_piano_action_p4a.py      (数値の要約・CSV・グラフ。1 分ほど)
出力:      tests/output/p4a/
  p4a_summary.txt    要約(合わせ込み・押す力ごとの値・P3 との比較・押さえておく力・離したあと・ジャックの振れ・計算時間)
  p4a_forces.csv     押す力ごと(P4a と P3): 打弦の時間・速さ・回数、捕まったか・位置・時間、押したままの位置、ジャックの振れの最大、
                     離したあとの鍵の戻り・ハンマーがバックチェックから離れたか・何に載ったか
  p4a_catch_sweep.csv  細かい押す力の刻みで、捕まるかどうか(捕まらない範囲を探す)
  p4a_hold_force.csv   押したまま、力をゆっくり減らしたときの記録(鍵を押さえておく力)
  p4a_release.csv    離したあとの時間波形(押す力ごと): 前端の沈み・ハンマーと弦の距離・バックチェックの力・ジャックの回転
  p4a_waveforms.csv  押してから離すまでの時間波形(押す力ごと)
  p4a_step_time.csv  1 ステップの計算時間(P4a と P3)
  p4a.png            グラフ

自動判定(P4a の指示):
  60〜3000 gf のすべての力で 1 回の押下の打弦は 1 回、120 gf と 400 gf でバックチェックに捕まる、
  120 gf で捕まった位置が弦から 15.0 ± 2.0 mm、打弦の速さが押す力に対して単調に増える、貫通・暴れなし、
  休止の姿勢でハンマーの尾がバックチェックに触れていない。
"""
from __future__ import annotations

import csv
import math
import sys
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pybullet as p
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.physics.piano.action import PianoAction, Strike, build_action  # noqa: E402
from src.physics.units import GRAVITY_STD  # noqa: E402
from test_piano_action_p2 import step_time, to_rest  # noqa: E402

OUT = Path(__file__).resolve().parent / "output" / "p4a"
GF = GRAVITY_STD * 1e-3

FORCES_GF = (50, 60, 80, 120, 200, 400, 1000, 2000, 3000)   # 指示の押す力
HOLD_S, REST_S = 0.4, 0.6

# 判定のしきい値
CHECK_TARGET, CHECK_TOL = 15.0e-3, 2.0e-3   # 120 gf で捕まった位置(論文 2.3 節の調整 7)
MAX_PEN_ALL_M = 7.5e-3       # 弦への食い込みの上限(P3 と同じ。弦のばね 5 N/mm が仮置きで柔らかい)
MAX_CHECK_PEN_M = 1.0e-3     # バックチェックへの食い込みの上限(ばね 31 N/mm。1 mm で 31 N)
MAX_HAMMER_OMEGA = 80.0      # [rad/s] 暴れの目安(P3 と同じ)
MAX_JACK_OMEGA = 200.0
RETURN_TOL_M = 0.2e-3        # 前端の沈みがこれ未満で「休止位置に戻った」(P3 と同じ)


def make(stage: str = "p4a", time_step: float | None = None) -> tuple[int, PianoAction]:
    cid = p.connect(p.DIRECT)
    act, _ = build_action(cid, time_step=time_step, stage=stage)
    act.settle()
    return cid, act


# ====================================================================== 押す → 離す
@dataclass
class Press:
    force_gf: float
    strikes: list[Strike] = field(default_factory=list)   # 時刻は押し始めから
    hold_gap: float = 0.0            # 離す直前のハンマーと弦の距離 [m]
    hold_support: str = ""
    hold_dip: float = 0.0
    hold_check_force: float = 0.0    # 離す直前のバックチェックの法線力 [N]
    max_pen: float = 0.0             # 弦への食い込みの最大 [m]
    max_check_pen: float = 0.0       # バックチェックへの食い込みの最大 [m]
    max_hammer_omega: float = 0.0
    max_jack_omega: float = 0.0
    max_jack_deg: float = 0.0        # ジャックの回転の最大(外れる向き)[deg]
    jack_at_limit_ms: float = 0.0    # ジャックが予備の可動範囲の端にいた時間 [ms]
    # 離したあと
    t_return: float | None = None    # 離してから前端の沈みが RETURN_TOL_M 未満になるまで [s]
    t_check_off: float | None = None  # 離してから、ハンマーがバックチェックから離れた(力 0 が 20 ms 続いた最初)[s]
    end_dip: float = 0.0
    end_gap: float = 0.0
    end_support: str = ""
    end_jack_deg: float = 0.0
    wave: list = field(default_factory=list)   # (t, 前端の沈み [mm], 頭と弦の距離 [mm], バックチェックの力 [N], ジャックの回転 [deg],
                                               #  バックチェックとのすき間 [mm])

    @property
    def first(self) -> Strike | None:
        return self.strikes[0] if self.strikes else None

    @property
    def n(self) -> int:
        return len(self.strikes)

    @property
    def caught(self) -> bool:
        """最初の打弦のあと捕まり、離す直前もバックチェックに載っている。"""
        s = self.first
        return s is not None and s.check_gap is not None and "backcheck" in self.hold_support


def press_release(act: PianoAction, force_gf: float, hold: float = HOLD_S, rest: float = REST_S, ramp: float = 0.01,
                  record: bool = False) -> Press:
    dt = act.dt
    r = Press(force_gf)
    n_hold, n_rest = int(round(hold / dt)), int(round(rest / dt))
    t0 = act.t
    n0 = len(act.log.strikes)
    lim = act.jack_limit_deg() if act.p3 else math.inf
    off_run = 0
    for i in range(n_hold + n_rest):
        pressing = i < n_hold
        act.set_front_force(force_gf * GF * min(1.0, (i + 1) * dt / ramp) if pressing else 0.0)
        act.step()
        t = (i + 1) * dt
        th, om = act.hammer_state()
        d, _, _ = act.head_pen(th, om)
        dip = act.key.front_dip()
        jd = act.jack_rot_deg()
        r.max_pen = max(r.max_pen, d)
        r.max_hammer_omega = max(r.max_hammer_omega, abs(om))
        r.max_jack_omega = max(r.max_jack_omega, abs(act.jack_state()[1]))
        r.max_jack_deg = max(r.max_jack_deg, jd)
        if jd >= lim - 0.05:
            r.jack_at_limit_ms += dt * 1e3
        bg = act.backcheck_gap() if act.p4a else math.inf
        r.max_check_pen = max(r.max_check_pen, -bg)
        if pressing:
            if i == n_hold - 1:
                r.hold_gap, r.hold_dip = -d, dip
                r.hold_support, r.hold_check_force = act.hammer_support(), act.check_force
        else:
            if r.t_return is None and dip < RETURN_TOL_M:
                r.t_return = t - hold
            off_run = off_run + 1 if act.check_force == 0 else 0
            if r.t_check_off is None and off_run >= 20:
                r.t_check_off = t - hold - 0.019
        if record:
            r.wave.append((t, dip * 1e3, -d * 1e3, act.check_force, jd, bg * 1e3))
    r.end_dip, r.end_gap, r.end_support = act.key.front_dip(), act.head_gap(), act.hammer_support()
    r.end_jack_deg = act.jack_rot_deg()
    for s in act.log.strikes[n0:]:
        sh = lambda x: None if x is None else x - t0
        r.strikes.append(replace(s, t=s.t - t0, t_leave=sh(s.t_leave), free_t=sh(s.free_t),
                                 check_touch_t=sh(s.check_touch_t), check_t=sh(s.check_t)))
    return r


def run_forces(act: PianoAction, forces=FORCES_GF, record: bool = False) -> list[Press]:
    out = []
    for f in forces:
        to_rest(act)
        out.append(press_release(act, f, record=record))
    return out


def check_motion(res: list[Press]) -> None:
    """貫通・暴れがない(鍵の予備のストッパーは見ない: 2000 gf 以上で前のフェルトが 3 mm 近く縮んで届く。P3 と同じ)。"""
    assert max(r.max_pen for r in res) < MAX_PEN_ALL_M
    assert max(r.max_check_pen for r in res) < MAX_CHECK_PEN_M
    assert max(r.max_hammer_omega for r in res) < MAX_HAMMER_OMEGA
    assert max(r.max_jack_omega for r in res) < MAX_JACK_OMEGA


def hold_force(act: PianoAction, press_gf: float = 120.0, from_gf: float = 60.0, rate_gf_s: float = 20.0,
               rows: list | None = None) -> tuple[float | None, float]:
    """押して(press_gf、0.4 s)ハンマーが落ち着いたあと、力を from_gf から rate_gf_s でゆっくり減らし、前端が 0.2 mm 上がったときの力 [gf]
    (= 鍵を押さえておくのに要る力。None = 力 0 でも上がらない)。2 つ目の値 = 減らし始めるときのバックチェックの法線力 [N]。"""
    to_rest(act)
    dt = act.dt
    for i in range(int(0.4 / dt)):
        act.set_front_force(press_gf * GF * min(1.0, (i + 1) * dt / 0.01))
        act.step()
    for _ in range(int(0.2 / dt)):
        act.set_front_force(from_gf * GF)
        act.step()
    d0, n0 = act.key.front_dip(), act.check_force
    f = from_gf
    k = 0
    while f > 0:
        f = max(0.0, f - rate_gf_s * dt)
        act.set_front_force(f * GF)
        act.step()
        k += 1
        if rows is not None and k % 20 == 0:
            rows.append((act.ap.stage, f, act.key.front_dip() * 1e3, act.head_gap() * 1e3, act.check_force))
        if d0 - act.key.front_dip() > 0.2e-3:
            return f, n0
    for _ in range(int(0.3 / dt)):
        act.set_front_force(0.0)
        act.step()
    return (0.0 if d0 - act.key.front_dip() > 0.2e-3 else None), n0


# ====================================================================== pytest
@pytest.fixture(scope="module")
def act():
    cid, a = make()
    yield a
    p.disconnect(cid)


@pytest.fixture(scope="module")
def sweep(act):
    return run_forces(act)


def test_rest_clear_of_backcheck(act):
    """休止の姿勢で、ハンマーの尾はバックチェックに触れていない。"""
    to_rest(act)
    print(f"rest: tail-backcheck gap {act.backcheck_gap() * 1e3:.2f} mm, shift {act.ap.bc_shift * 1e3:+.3f} mm")
    assert act.backcheck_gap() > 0.5e-3 and act.check_force == 0


@pytest.mark.smoke
def test_one_strike_per_press(sweep):
    for r in sweep:
        s = r.first
        cg = "-" if s is None or s.check_gap is None else f"{s.check_gap * 1e3:.2f} mm"
        print(f"{r.force_gf:5.0f} gf: strikes {r.n}, caught at {cg}, hold {r.hold_gap * 1e3:.2f} mm on {r.hold_support}")
    assert all(r.n == 1 for r in sweep if r.force_gf >= 60)


def test_caught_120_400(sweep):
    for f in (120, 400):
        r = next(x for x in sweep if x.force_gf == f)
        assert r.caught, (f, r.hold_support)


def test_check_gap_120(sweep):
    r = next(x for x in sweep if x.force_gf == 120)
    print(f"120 gf caught at {r.first.check_gap * 1e3:.2f} mm (target 15.0 ± 2.0)")
    assert abs(r.first.check_gap - CHECK_TARGET) <= CHECK_TOL


def test_speed_increases_with_force(sweep):
    v = [r.first.speed for r in sweep if r.force_gf >= 60]
    assert all(b > a for a, b in zip(v, v[1:]))


def test_no_penetration_or_wild_motion(sweep):
    check_motion(sweep)


# ====================================================================== 単体実行: 出力
CATCH_SWEEP_GF = (51, 52, 54, 56, 58, 60, 65, 70, 80, 100, 120, 150, 200, 300, 400, 600, 800, 1000, 1500, 2000, 2500, 3000)
RELEASE_GF = (60, 120, 400, 1000, 3000)


def write_outputs() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    cid, act = make()
    ap = act.ap
    rest_gap = (to_rest(act), act.backcheck_gap())[1]
    forces = run_forces(act, record=True)
    sweep = run_forces(act, CATCH_SWEEP_GF)
    hrows: list = []
    hf_p4a, n_hold = hold_force(act, rows=hrows)
    st_p4a = step_time(act)
    jack_lim = act.jack_limit_deg()
    p.disconnect(cid)
    cid3, act3 = make(stage="p3")
    forces_p3 = run_forces(act3)
    hf_p3, _ = hold_force(act3, rows=hrows)
    st_p3 = step_time(act3)
    p.disconnect(cid3)

    def fmt(x, k=1e3, f=".2f"):
        return "" if x is None else format(x * k, f)

    with open(OUT / "p4a_forces.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["stage", "force_gf", "n_strikes", "t_strike_ms", "v_strike_m_s", "free_gap_mm", "caught", "check_touch_gap_mm",
                    "check_gap_mm", "t_check_after_strike_ms", "hold_gap_mm", "hold_support", "hold_dip_mm", "hold_check_force_N",
                    "max_check_pen_mm", "max_pen_mm", "max_jack_deg", "jack_at_limit_ms", "t_return_ms", "t_check_off_ms",
                    "end_dip_mm", "end_gap_mm", "end_support", "end_jack_deg"])
        for stage, res in (("p4a", forces), ("p3", forces_p3)):
            for r in res:
                s = r.first
                w.writerow([stage, r.force_gf, r.n, fmt(s and s.t, f=".0f"), "" if s is None else f"{s.speed:.3f}",
                            fmt(s and s.free_gap), int(r.caught), fmt(s and s.check_touch_gap), fmt(s and s.check_gap),
                            "" if s is None or s.check_t is None else f"{(s.check_t - s.t) * 1e3:.0f}",
                            fmt(r.hold_gap), r.hold_support, fmt(r.hold_dip, f=".3f"), f"{r.hold_check_force:.3f}",
                            fmt(max(r.max_check_pen, 0.0), f=".3f"), fmt(r.max_pen), f"{r.max_jack_deg:.2f}",
                            f"{r.jack_at_limit_ms:.0f}", fmt(r.t_return, f=".0f"), fmt(r.t_check_off, f=".0f"),
                            fmt(r.end_dip, f=".3f"), fmt(r.end_gap), r.end_support, f"{r.end_jack_deg:.2f}"])
    with open(OUT / "p4a_catch_sweep.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["force_gf", "n_strikes", "v_strike_m_s", "caught", "check_gap_mm", "hold_gap_mm", "hold_dip_mm", "hold_support"])
        for r in sweep:
            s = r.first
            w.writerow([r.force_gf, r.n, "" if s is None else f"{s.speed:.3f}", int(r.caught), fmt(s and s.check_gap),
                        fmt(r.hold_gap), fmt(r.hold_dip, f=".3f"), r.hold_support])
    with open(OUT / "p4a_hold_force.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["stage", "finger_force_gf", "front_dip_mm", "head_gap_mm", "check_force_N"])
        w.writerows([(a, f"{b:.2f}", f"{c:.4f}", f"{d:.3f}", f"{e:.4f}") for a, b, c, d, e in hrows])
    with open(OUT / "p4a_waveforms.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["force_gf", "t_ms", "front_dip_mm", "head_gap_mm", "check_force_N", "jack_rot_deg", "check_gap_mm"])
        for r in forces:
            for t, dp, g, cf, j, bg in r.wave:
                w.writerow([r.force_gf, f"{t * 1e3:.0f}", f"{dp:.4f}", f"{g:.4f}", f"{cf:.4f}", f"{j:.3f}", f"{bg:.4f}"])
    with open(OUT / "p4a_release.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["force_gf", "t_after_release_ms", "front_dip_mm", "head_gap_mm", "check_force_N", "jack_rot_deg"])
        for r in forces:
            if r.force_gf not in RELEASE_GF:
                continue
            for t, dp, g, cf, j, _ in r.wave:
                if t > HOLD_S:
                    w.writerow([r.force_gf, f"{(t - HOLD_S) * 1e3:.0f}", f"{dp:.4f}", f"{g:.4f}", f"{cf:.4f}", f"{j:.3f}"])
    st_rows = [("piano P4a (backcheck)", *st_p4a.mean(axis=0), st_p4a.sum(axis=1).mean(), np.percentile(st_p4a.sum(axis=1), 99)),
               ("piano P3 (escapement)", *st_p3.mean(axis=0), st_p3.sum(axis=1).mean(), np.percentile(st_p3.sum(axis=1), 99))]
    with open(OUT / "p4a_step_time.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["case", "apply_us", "step_us", "events_us", "total_us", "total_p99_us"])
        w.writerows([(a, *(f"{x:.1f}" for x in rest)) for a, *rest in st_rows])

    plot(forces, forces_p3, sweep)

    # ---- 要約
    pk = ap.pk
    L = [
        "== backcheck regulation (Hirschkorn 2.3 step 7: medium blow -> caught at 15.0 mm from string)",
        f"face shift along its normal: rigid geometry {ap.bc_shift_geo * 1e3:+.3f} mm -> regulated in sim {ap.bc_shift * 1e3:+.3f} mm "
        f"(press {pk.press_force / GF:.0f} gf: caught at {ap.check_sim * 1e3:.2f} mm; iterations: "
        + ", ".join(f"{x * 1e3:+.3f}->{g * 1e3:.2f}" for x, g in ap.check_iters) + ")",
        f"rest: tail-backcheck gap {rest_gap * 1e3:.2f} mm; contact k {ap.bc_k / 1e3:.1f} N/mm, c {ap.bc_c:.0f} N·s/m, "
        f"mu (A, B1, B2) {ap.bc_mu}, vt {ap.bc_vt * 1e3:.2f} mm/s, stop fraction {ap.bc_alpha}",
        f"letoff button {ap.button_y * 1e3:.3f} mm (static letoff {ap.letoff_sim * 1e3:.3f} mm)",
        "== press force sweep (hold 0.4 s, release 0.6 s). times from the start of the press; check = from the strike",
        "force  t_strike v_strike(P3)        n  caught  touch / settled  t_check  hold gap / on              max_jack  "
        "release: key back / leaves check / end on",
    ]
    p3 = {r.force_gf: r for r in forces_p3}
    for r in forces:
        s, s3 = r.first, p3[r.force_gf].first
        if s is None:
            L.append(f"{r.force_gf:5.0f}  no strike (hold dip {r.hold_dip * 1e3:.2f} mm, gap {r.hold_gap * 1e3:.2f} mm on {r.hold_support}); "
                     f"P3 {'no strike' if s3 is None else f'{s3.speed:.3f} m/s'}")
            continue
        chk = (f"{s.check_touch_gap * 1e3:5.2f} / {s.check_gap * 1e3:5.2f} mm  {(s.check_t - s.t) * 1e3:4.0f} ms"
               if s.check_gap is not None else "  -- not caught --         ")
        L.append(f"{r.force_gf:5.0f}  {s.t * 1e3:4.0f} ms {s.speed:6.3f} ({'-' if s3 is None else f'{s3.speed:.3f}'}) m/s  {r.n}  "
                 f"{'yes' if r.caught else 'NO '}   {chk}  {r.hold_gap * 1e3:6.2f} mm {r.hold_support:22s} "
                 f"{r.max_jack_deg:5.1f}°{'*' if r.jack_at_limit_ms > 0 else ' '} "
                 f"{'%4.0f ms' % (r.t_return * 1e3) if r.t_return is not None else 'NO':>7s} / "
                 f"{'%4.0f ms' % (r.t_check_off * 1e3) if r.t_check_off is not None else 'NO':>7s} / "
                 f"{r.end_support} (dip {r.end_dip * 1e3:.2f} mm, gap {r.end_gap * 1e3:.1f} mm, jack {r.end_jack_deg:.1f}°)")
    L.append(f"   (* = the jack reached its backup joint limit {jack_lim:.1f}° = rest - 0.35 rad)")
    nc = [r.force_gf for r in sweep if not r.caught]
    L.append("== catch sweep: not caught at " + (", ".join(f"{f:g}" for f in nc) if nc else "none") + " gf")
    L += [f"   {r.force_gf:5.0f} gf: strikes {r.n}, caught {'yes' if r.caught else 'no '}, "
          f"check {'-' if not r.first or r.first.check_gap is None else f'{r.first.check_gap * 1e3:.2f}'} mm, "
          f"hold dip {r.hold_dip * 1e3:.2f} mm, on {r.hold_support}" for r in sweep]
    L.append("== holding force (press 120 gf, then lower the finger force from 60 gf at 20 gf/s; force when the key front rises 0.2 mm)")
    L.append(f"P4a: {'stays down even at 0 gf' if hf_p4a is None else f'{hf_p4a:.1f} gf'} (backcheck normal force before lowering "
             f"{n_hold:.3f} N); P3: {'stays down even at 0 gf' if hf_p3 is None else f'{hf_p3:.1f} gf'}")
    L.append("== step time [us]  apply  step  events  total  p99")
    L += [f"  {a:24s} {b:6.1f} {c:6.1f} {d:6.1f} {e:6.1f} {f:6.1f}" for a, b, c, d, e, f in st_rows]
    L.append(f"(outputs written in {time.perf_counter() - t_start:.0f} s)")
    text = "\n".join(L)
    print(text)
    (OUT / "p4a_summary.txt").write_text(text + "\n")
    print(f"-> {OUT}")


def plot(forces, forces_p3, sweep) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(3, 2, figsize=(12, 13))
    a = ax[0, 0]
    pts = [(r.force_gf, r.first.check_gap * 1e3) for r in sweep if r.first and r.first.check_gap is not None]
    a.plot(*zip(*pts), "o-", label="caught (settled on backcheck)")
    pts = [(r.force_gf, r.first.check_touch_gap * 1e3) for r in sweep if r.first and r.first.check_touch_gap is not None]
    a.plot(*zip(*pts), "x--", alpha=0.6, label="first touch")
    nc = [r for r in sweep if not r.caught]
    if nc:
        a.plot([r.force_gf for r in nc], [r.hold_gap * 1e3 for r in nc], "rv", label="not caught (gap while held)")
    a.axhspan((CHECK_TARGET - CHECK_TOL) * 1e3, (CHECK_TARGET + CHECK_TOL) * 1e3, color="g", alpha=0.1, label="15.0 ± 2.0 mm")
    a.set_xscale("log")
    a.set_xlabel("press force [gf]")
    a.set_ylabel("hammer - string gap [mm]")
    a.set_title("where the backcheck catches the hammer")
    a.legend(fontsize=7)
    a.grid(alpha=0.3, which="both")
    a2 = a.twinx()
    a2.plot([r.force_gf for r in sweep], [r.hold_dip * 1e3 for r in sweep], color="tab:gray", alpha=0.5, ls=":")
    a2.set_ylabel("key front dip while held [mm] (gray dotted)")

    a = ax[0, 1]
    for res, lab, m in ((forces, "P4a backcheck", "o-"), (forces_p3, "P3 escapement", "s--")):
        pts = [(r.force_gf, r.first.speed) for r in res if r.first]
        a.plot(*zip(*pts), m, label=lab)
    a.set_xscale("log")
    a.set_xlabel("press force [gf]")
    a.set_ylabel("hammer speed at strike [m/s]")
    a.set_title("press force vs strike speed (P4a vs P3)")
    a.legend(fontsize=8)
    a.grid(alpha=0.3, which="both")

    a = ax[1, 0]
    for r in forces:
        w = np.array(r.wave)
        a.plot(w[:, 0] * 1e3, w[:, 2], label=f"{r.force_gf:.0f} gf")
    a.axhline(0, color="k", lw=0.5)
    a.axhline(CHECK_TARGET * 1e3, color="g", lw=0.5, ls=":")
    a.axvline(HOLD_S * 1e3, color="k", lw=0.5)
    a.set_xlabel(f"time [ms] (release at {HOLD_S * 1e3:.0f} ms)")
    a.set_ylabel("head - string gap [mm]")
    a.set_title("hammer head gap (P4a)")
    a.legend(fontsize=7)
    a.grid(alpha=0.3)

    a = ax[1, 1]
    for r in forces:
        w = np.array(r.wave)
        a.plot(w[:, 0] * 1e3, w[:, 3], label=f"{r.force_gf:.0f} gf")
    a.axvline(HOLD_S * 1e3, color="k", lw=0.5)
    a.set_xlabel("time [ms]")
    a.set_ylabel("backcheck normal force [N]")
    a.set_ylim(0, 3)
    a.set_title("backcheck force (clipped at 3 N)")
    a.legend(fontsize=7)
    a.grid(alpha=0.3)

    a = ax[2, 0]
    for r in forces:
        if r.force_gf not in RELEASE_GF:
            continue
        w = np.array(r.wave)
        m = w[:, 0] > HOLD_S - 0.02
        a.plot((w[m, 0] - HOLD_S) * 1e3, w[m, 1], label=f"{r.force_gf:.0f} gf")
    a.set_xlabel("time after release [ms]")
    a.set_ylabel("key front dip [mm]")
    a.set_title("key return after release (P4a)")
    a.legend(fontsize=7)
    a.grid(alpha=0.3)

    a = ax[2, 1]
    for r in forces:
        w = np.array(r.wave)
        a.plot(w[:, 0] * 1e3, w[:, 4], label=f"{r.force_gf:.0f} gf")
    a.set_xlabel("time [ms]")
    a.set_ylabel("jack rotation [deg] (+ = escaping)")
    a.set_title("jack swing (backup joint limit about 20°)")
    a.legend(fontsize=7)
    a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "p4a.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    write_outputs()
