"""P3 ヘッドレステスト: ピアノのアクション(1鍵、C4)のエスケープメント。

pytest:    .venv/bin/python -m pytest tests/test_piano_action_p3.py -s
単体実行:  .venv/bin/python tests/test_piano_action_p3.py      (数値の要約・CSV・グラフ。1〜2 分)
出力:      tests/output/p3/
  p3_summary.txt     要約(組み立て・レットオフの合わせ・静的な値・押す力ごとの値・100 回・慣性の倍率・計算時間)
  p3_slow.csv        ごくゆっくり押して戻す(位置で押す): 時刻・目標の沈み・沈み・指の力・ハンマーと弦の距離・ジャックの回転・
                     ボタンの力・ナックルの力
  p3_forces.csv      押す力ごと(P3 と P2): 押し始め → 打弦の時間、打弦の速さ、打弦の回数、ジャックが外れたときの弦との距離、
                     押したままのハンマーの位置(弦との距離・何に載っているか)、離したあと鍵が戻ったか
  p3_strikes.csv     押す力ごとの、すべての打弦
  p3_waveforms.csv   押す力ごとの、時間とハンマーの角度・頭と弦の距離・鍵の沈み・ジャックの回転
  p3_cycles.csv      押す→離すを 100 回(120 gf と 400 gf): 1 回ごとの値
  p3_min_force.csv   弦まで届くかどうかの境目の力を探した記録
  p3_inertia.csv     ジャックの慣性の倍率(水増し)を変えたときの打弦の速さ
  p3_step_time.csv   1 ステップの計算時間(P3、P2、P1、ハプシコード 1 鍵)
  p3.png             グラフ

自動判定(P3 の指示):
  静的なレットオフ 2.0 ± 0.3 mm(ごくゆっくり = 1 mm/s。ボタンの高さを合わせたときの 2 mm/s とは別の測定)、
  鍵の沈み 10.0 ± 0.3 mm(120 gf)、3000 gf までのすべての力で打弦後にハンマーが弦から離れる(押したままでも)、
  打弦の速さが押す力に対して単調に増える。
  押す→離すを 100 回: P4b の組み立て(レペティションレバーあり)で検収する(P4b の指示)。P3 の部品だけでは物理的に満たせない
  (理由は test_100_cycles の説明)。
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
from src.physics.piano.action import (PianoAction, Strike, build_action, load_action,  # noqa: E402
                                      regulate_letoff_sim, slow_press)
from src.physics.units import GRAVITY_STD  # noqa: E402
from test_piano_action_p2 import measure_dw, step_time, to_rest  # noqa: E402

OUT = Path(__file__).resolve().parent / "output" / "p3"
GF = GRAVITY_STD * 1e-3

FORCES_GF = (50, 60, 80, 120, 200, 400, 1000, 2000, 3000)   # 指示の押す力
CYCLE_FORCES_GF = (120, 400)
N_CYCLES = 100
HOLD_S, REST_S = 0.4, 0.5

# 判定のしきい値
LETOFF_TARGET, LETOFF_TOL = 2.0e-3, 0.3e-3
DIP_TARGET, DIP_TOL = 10.0e-3, 0.3e-3
SLOW_SPEED = 1.0e-3          # 「ごくゆっくり」[m/s](鍵の前端)
LEAVE_S = 0.050              # 打弦後、これ以内に弦から離れる
MAX_PEN_M = 5.0e-3           # 弦への食い込みの上限(貫通。120・400 gf の 100 回)
MAX_PEN_ALL_M = 7.5e-3       # 3000 gf までの全力: 弦のばね(5 N/mm、仮置き)が柔らかく、強い力では食い込みが大きい
                             #   (P2 でも 3000 gf で 6.4 mm)。ハンマーの予備のストッパー(8 mm)に届かないことを見る
MAX_HAMMER_OMEGA = 80.0      # [rad/s] 暴れの目安
MAX_JACK_OMEGA = 200.0       # [rad/s] ジャックの暴れの目安
RETURN_TOL_M = 0.2e-3        # 前端の沈みがこれ未満で「休止位置に戻った」
JACK_HOME_DEG = 0.5          # 休止に戻ったジャックの回転のずれの上限


def make(time_step: float | None = None, stage: str = "p3", ap=None) -> tuple[int, PianoAction]:
    cid = p.connect(p.DIRECT)
    if ap is None:
        act, _ = build_action(cid, time_step=time_step, stage=stage)
    else:
        act = PianoAction(ap, cid)
    act.settle()
    return cid, act


# ====================================================================== 押す → 離す
@dataclass
class PressResult:
    force_gf: float
    strikes: list[Strike] = field(default_factory=list)   # 時刻は押し始めから
    hold_gap: float = 0.0          # 離す直前のハンマーと弦の距離 [m]
    hold_support: str = ""         # 離す直前、ハンマーが何に載っているか(PianoAction.hammer_support)
    hold_dip: float = 0.0
    hold_jack_deg: float = 0.0     # 離す直前のジャックの回転(外れる向きが正)
    hold_knuckle_jack: tuple = (0.0, 0.0)   # 離す直前のナックルの中心(ジャックの座標)[m]
    t_return: float | None = None  # 離してから前端の沈みが RETURN_TOL_M 未満になるまで [s](None = 戻らない)
    end_dip: float = 0.0
    end_support: str = ""
    end_jack_deg: float = 0.0
    end_hammer_deg: float = 0.0
    max_pen: float = 0.0
    max_hammer_omega: float = 0.0
    max_jack_omega: float = 0.0
    max_key_angle: float = -1.0
    min_key_angle: float = 1.0
    wave: list = field(default_factory=list)   # (t, ハンマーの回転 [deg], 頭と弦の距離 [mm], 前端の沈み [mm], ジャックの回転 [deg])

    @property
    def first(self) -> Strike | None:
        return self.strikes[0] if self.strikes else None

    @property
    def n(self) -> int:
        return len(self.strikes)

    @property
    def jack_home(self) -> bool:
        """休止の終わりに、ジャックがナックルの下に戻っていて、ハンマーがその上に載っている。"""
        return (self.t_return is not None and self.end_support.startswith("jack top")
                and abs(self.end_jack_deg) < JACK_HOME_DEG)


def press_release(act: PianoAction, force_gf: float, hold: float = HOLD_S, rest: float = REST_S, ramp: float = 0.01,
                  record: bool = False) -> PressResult:
    dt = act.dt
    r = PressResult(force_gf)
    n_hold, n_rest = int(round(hold / dt)), int(round(rest / dt))
    t0 = act.t
    n0 = len(act.log.strikes)
    for i in range(n_hold + n_rest):
        pressing = i < n_hold
        act.set_front_force(force_gf * GF * min(1.0, (i + 1) * dt / ramp) if pressing else 0.0)
        act.step()
        t = (i + 1) * dt
        th, om = act.hammer_state()
        d, _, _ = act.head_pen(th, om)
        ang, _ = act.key.joint_state()
        dip = act.key.front_dip()
        r.max_pen = max(r.max_pen, d)
        r.max_hammer_omega = max(r.max_hammer_omega, abs(om))
        r.max_jack_omega = max(r.max_jack_omega, abs(act.jack_state()[1]))
        r.max_key_angle, r.min_key_angle = max(r.max_key_angle, ang), min(r.min_key_angle, ang)
        if pressing:
            if i == n_hold - 1:
                r.hold_gap, r.hold_dip = -d, dip
                r.hold_support, r.hold_jack_deg = act.hammer_support(), act.jack_rot_deg()
                r.hold_knuckle_jack = tuple(act.knuckle_in_jack())
        elif r.t_return is None and dip < RETURN_TOL_M:
            r.t_return = t - hold
        if record:
            r.wave.append((t, act.hammer_rise_deg(), -d * 1e3, dip * 1e3, act.jack_rot_deg()))
    r.end_dip, r.end_support = act.key.front_dip(), act.hammer_support()
    r.end_jack_deg, r.end_hammer_deg = act.jack_rot_deg(), act.hammer_rise_deg()
    for s in act.log.strikes[n0:]:
        r.strikes.append(replace(s, t=s.t - t0, t_leave=None if s.t_leave is None else s.t_leave - t0,
                                 free_t=None if s.free_t is None else s.free_t - t0))
    return r


def run_forces(act: PianoAction, forces=FORCES_GF, record: bool = False) -> list[PressResult]:
    out = []
    for f in forces:
        to_rest(act)
        out.append(press_release(act, f, record=record))
    return out


def run_cycles(act: PianoAction, force_gf: float, n: int = N_CYCLES) -> list[PressResult]:
    pk = act.ap.pk
    to_rest(act)
    return [press_release(act, force_gf, pk.hold, pk.rest, ramp=pk.press_ramp) for _ in range(n)]


def leaves_string(r: PressResult) -> bool:
    """打弦したら必ず離れ(LEAVE_S 以内)、押したままでも弦に押し付けられていない。"""
    return (r.n >= 1 and all(s.t_leave is not None and s.t_leave - s.t <= LEAVE_S for s in r.strikes)
            and r.hold_gap > 0 and "string" not in r.hold_support)


MIN_FORCE_HOLD_S = 1.5   # 弦に届く一番弱い力を探すときの押す時間(DW すれすれの力では鍵がゆっくり加速するので長めに)


def strikes_at(act: PianoAction, force_gf: float) -> bool:
    to_rest(act)
    return press_release(act, force_gf, hold=MIN_FORCE_HOLD_S, rest=0.05).n > 0


def strikes_at_speed(act: PianoAction, speed: float) -> tuple[bool, float]:
    """前端を一定の速さ speed [m/s] で最下点まで沈めたとき(位置で押す)に打弦するか、とハンマーが一番近づいた距離。"""
    to_rest(act)
    sp = slow_press(act, speed=speed, record_every=10 ** 9)
    return sp.strikes > 0, sp.min_gap


def closest_gap(act: PianoAction, force_gf: float) -> tuple[float, float]:
    """押したとき、ハンマーが弦に一番近づいた距離 [m] と前端の沈み [m](弦に届かない力で使う)。"""
    to_rest(act)
    dt = act.dt
    best = (math.inf, 0.0)
    for i in range(int(MIN_FORCE_HOLD_S / dt)):
        act.set_front_force(force_gf * GF * min(1.0, (i + 1) * dt / 0.01))
        act.step()
        g = act.head_gap()
        if g < best[0]:
            best = (g, act.key.front_dip())
    return best


def check_motion(act: PianoAction, res: list[PressResult], max_pen: float = MAX_PEN_M, check_key: bool = True) -> None:
    """貫通・暴れ・引っかかり(硬いストッパーに当たる)がない。
    check_key=False: 鍵の予備のストッパーは見ない(2000 gf 以上では、前のフェルト(10 N/mm、P1 の仮置き)が 3 mm 近く縮んで届く)。"""
    kp = act.key.kp
    assert max(r.max_pen for r in res) < max_pen
    if check_key:
        assert max(r.max_key_angle for r in res) < kp.bottom_angle - 1e-4
        assert min(r.min_key_angle for r in res) > kp.rest_limit_angle + 1e-4
    assert max(r.max_hammer_omega for r in res) < MAX_HAMMER_OMEGA
    assert max(r.max_jack_omega for r in res) < MAX_JACK_OMEGA


# ====================================================================== pytest
@pytest.fixture(scope="module")
def act():
    cid, a = make()
    yield a
    p.disconnect(cid)


def test_static_letoff(act):
    to_rest(act)
    sp = slow_press(act, speed=SLOW_SPEED)
    print(f"static letoff {sp.min_gap * 1e3:.3f} mm at dip {sp.min_gap_dip * 1e3:.3f} mm (button {act.ap.button_y * 1e3:.3f} mm)")
    assert sp.strikes == 0
    assert abs(sp.min_gap - LETOFF_TARGET) <= LETOFF_TOL


def test_key_dip_120gf(act):
    to_rest(act)
    r = press_release(act, 120, hold=0.5, rest=0.05)
    print(f"dip at 120 gf {r.hold_dip * 1e3:.3f} mm")
    assert abs(r.hold_dip - DIP_TARGET) <= DIP_TOL


def test_hammer_leaves_string_all_forces(act):
    res = run_forces(act, [f for f in FORCES_GF if f >= 60])
    for r in res:
        s = r.first
        print(f"{r.force_gf:5.0f} gf: strikes {r.n}, v {s.speed:.2f} m/s, hold gap {r.hold_gap * 1e3:6.2f} mm on {r.hold_support}")
    assert all(leaves_string(r) for r in res)
    check_motion(act, res, max_pen=MAX_PEN_ALL_M, check_key=False)


def test_speed_increases_with_force(act):
    res = run_forces(act, [f for f in FORCES_GF if f >= 60])
    v = [r.first.speed if r.first else 0.0 for r in res]
    assert all(r.first is not None for r in res)
    assert all(b > a for a, b in zip(v, v[1:]))


@pytest.fixture(scope="module")
def act_p4b():
    cid, a = make(stage="p4b")
    yield a
    p.disconnect(cid)


@pytest.mark.slow
@pytest.mark.parametrize("force_gf", CYCLE_FORCES_GF)
def test_100_cycles(act_p4b, force_gf):
    """押す→離すを 100 回: 毎回打弦し、鍵が戻り、ジャックがナックルの下に戻る。
    P4b で検収する(P3 では xfail だった)。P3 の部品だけでは満たせない: ジャックが外れたあと、ハンマーはハンマーの休みに落ちる。
    (1) ハンマーの重さが鍵に乗らないと、鍵は前が重い(静的な UW 約 −28 gf)ので最下点から戻らない。
    (2) 戻ったとしても、休みに載ったナックルは休止のジャックの上面より 約 0.2 mm 低く、ジャックが下に戻れない。
    レペティションレバー(ハンマーをウィペンで受けて持ち上げる)がこれを解消する(P4b)。
    前提の変更: 組み立てが p3 → p4b。jack_home の判定(休止でハンマーが「jack top」で始まる支えに載る)はそのまま
    (P4b の休止の支えは「jack top+rep」)"""
    act = act_p4b
    res = run_cycles(act, force_gf)
    n = [r.n for r in res]
    print(f"{force_gf} gf: presses with a strike {sum(x > 0 for x in n)}/{N_CYCLES}, jack home {sum(r.jack_home for r in res)}")
    check_motion(act, res)
    assert all(r.n >= 1 for r in res)
    assert all(r.jack_home for r in res)


def test_p2_stage_still_builds():
    """P2 の組み立て(ジャック固定・仮の沈み)が残っている(P2 のテストはこれを使う)。"""
    cid, a = make(stage="p2")
    try:
        assert not a.p3 and a.ap.stage == "p2"
        r = press_release(a, 120, hold=0.3, rest=0.3)
        assert r.n >= 1 and r.hold_support.startswith("jack")
    finally:
        p.disconnect(cid)


# ====================================================================== 単体実行: 出力
def inertia_compare(forces=(120, 400, 1000, 3000)) -> list[tuple]:
    """ジャックの慣性の倍率を変えて、打弦の速さを比べる。倍率ごとにボタンの高さを合わせ直す(静的なレットオフを 2 mm にそろえる)。
    倍率 1 は、止めとボタンを 1 ms で解ける柔らかさ(1.0 N/mm、1.5 N/mm)にした組(水増しなしの参考)。"""
    base, _ = load_action(stage="p3")   # P4a から既定の組み立てが p4a になったので、P3 を明示する
    cases = [("x1 soft stop/button", replace(base, jack_inertia_factor=1.0, js_k=1000.0, js_c=1.0, lb_k=1500.0, lb_c=1.5))]
    # 止めとボタンの硬さは採用値(倍率 16)のまま、慣性の倍率だけを変える(倍率 8 は k·dt²/m が 1 を超えるので、
    # 硬さも半分にした組)
    cases.append(("x8 (stop/button k/2)", replace(base, jack_inertia_factor=8.0, js_k=base.js_k / 2, js_c=base.js_c / 2,
                                                  lb_k=base.lb_k / 2, lb_c=base.lb_c / 2)))
    for f in (16.0, 32.0):
        cases.append((f"x{f:g}", replace(base, jack_inertia_factor=f)))
    rows = []
    for name, ap in cases:
        ap = regulate_letoff_sim(replace(ap, button_y=ap.button_y_geo))
        cid, a = make(ap=ap)
        for r in run_forces(a, forces):
            s = r.first
            rows.append((name, ap.jack_inertia_factor, r.force_gf, ap.letoff_sim * 1e3, s.speed if s else float("nan"), r.n,
                         s.free_gap * 1e3 if s and s.free_gap is not None else float("nan"),
                         int(bool(s and s.jack_at_strike)), r.hold_gap * 1e3, r.hold_support))
        p.disconnect(cid)
    return rows


def write_outputs() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    cid, act = make()
    ap, st = act.ap, act.ap.setup
    dw = measure_dw(act)
    to_rest(act)
    slow = slow_press(act, speed=SLOW_SPEED, up=True, record_every=5)
    to_rest(act)
    dip120 = press_release(act, 120, hold=0.5, rest=0.05).hold_dip
    forces = run_forces(act, record=True)
    cycles = {f: run_cycles(act, f) for f in CYCLE_FORCES_GF}
    # 弦に届く一番弱い力(二分法)と、届かない力でハンマーが一番近づいた距離
    lo, hi, mrows = 45.0, 80.0, []
    while hi - lo > 0.1:
        mid = (lo + hi) / 2
        ok = strikes_at(act, mid)
        g, d = closest_gap(act, mid)
        mrows.append((mid, int(ok), g * 1e3, d * 1e3))
        lo, hi = (lo, mid) if ok else (mid, hi)
    f_min = hi
    # 弦に届く一番遅い鍵の速さ(位置で押す)。二分法(対数)
    vlo, vhi, vrows = 1e-3, 0.1, []
    assert strikes_at_speed(act, vhi)[0] and not strikes_at_speed(act, vlo)[0]
    while vhi / vlo > 1.02:
        mid = math.sqrt(vlo * vhi)
        ok, g = strikes_at_speed(act, mid)
        vrows.append((mid, int(ok), g * 1e3))
        vlo, vhi = (vlo, mid) if ok else (mid, vhi)
    v_min = vhi
    st_p3 = step_time(act)
    rest_settled = act.rest_pose
    p.disconnect(cid)
    cid2, act2 = make(stage="p2")
    forces_p2 = run_forces(act2)
    st_p2 = step_time(act2)
    p.disconnect(cid2)
    inertia = inertia_compare()

    # ---- CSV
    with open(OUT / "p3_slow.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["t_s", "target_dip_mm", "front_dip_mm", "finger_force_gf", "head_gap_mm", "jack_rot_deg", "button_force_N",
                    "knuckle_force_N"])
        for t, tg, d, f, g, jr, bf, kf in slow.rows:
            w.writerow([f"{t:.3f}", f"{tg * 1e3:.4f}", f"{d * 1e3:.4f}", f"{f / GF:.2f}", f"{g * 1e3:.3f}", f"{jr:.3f}",
                        f"{bf:.4f}", f"{kf:.4f}"])

    def fmt(x, k=1e3, f=".2f"):
        return "" if x is None else format(x * k, f)

    with open(OUT / "p3_forces.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["stage", "force_gf", "n_strikes", "t_strike_ms", "v_strike_m_s", "contact_ms", "max_pen_mm", "free_gap_mm",
                    "jack_at_strike", "hold_gap_mm", "hold_support", "hold_dip_mm", "hold_jack_deg", "t_return_ms",
                    "end_dip_mm", "end_support"])
        for stage, res in (("p3", forces), ("p2", forces_p2)):
            for r in res:
                s = r.first
                w.writerow([stage, r.force_gf, r.n, fmt(s and s.t, f=".0f"), "" if s is None else f"{s.speed:.3f}",
                            fmt(s and s.contact_s, f=".0f"), fmt(s and s.max_pen),
                            fmt(getattr(s, "free_gap", None)), int(bool(s and s.jack_at_strike)),
                            fmt(r.hold_gap), getattr(r, "hold_support", ""), fmt(r.hold_dip, f=".3f"),
                            f"{getattr(r, 'hold_jack_deg', 0.0):.2f}", fmt(r.t_return, f=".0f"), fmt(r.end_dip, f=".3f"),
                            getattr(r, "end_support", "")])
    with open(OUT / "p3_strikes.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["force_gf", "index", "t_ms", "v_m_s", "contact_ms", "max_pen_mm", "rebound_ratio", "t_leave_ms",
                    "free_gap_mm", "free_t_ms", "jack_at_strike"])
        for r in forces:
            for i, s in enumerate(r.strikes):
                w.writerow([r.force_gf, i, f"{s.t * 1e3:.0f}", f"{s.speed:.3f}", f"{s.contact_s * 1e3:.0f}",
                            f"{s.max_pen * 1e3:.3f}", "" if s.rebound_ratio is None else f"{s.rebound_ratio:.3f}",
                            fmt(s.t_leave, f=".0f"), fmt(s.free_gap), fmt(s.free_t, f=".0f"), int(s.jack_at_strike)])
    with open(OUT / "p3_waveforms.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["force_gf", "t_ms", "hammer_rise_deg", "head_gap_mm", "front_dip_mm", "jack_rot_deg"])
        for r in forces:
            for t, a, g, d, j in r.wave:
                w.writerow([r.force_gf, f"{t * 1e3:.0f}", f"{a:.4f}", f"{g:.4f}", f"{d:.4f}", f"{j:.4f}"])
    with open(OUT / "p3_cycles.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["force_gf", "cycle", "n_strikes", "v_first_m_s", "free_gap_mm", "hold_gap_mm", "hold_support",
                    "t_return_ms", "end_dip_mm", "end_support", "end_jack_deg", "jack_home"])
        for f, res in cycles.items():
            for i, r in enumerate(res):
                s = r.first
                w.writerow([f, i, r.n, "" if s is None else f"{s.speed:.3f}", fmt(s and s.free_gap), fmt(r.hold_gap),
                            r.hold_support, fmt(r.t_return, f=".0f"), fmt(r.end_dip, f=".3f"), r.end_support,
                            f"{r.end_jack_deg:.2f}", int(r.jack_home)])
    with open(OUT / "p3_min_force.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["search", "value", "strikes", "closest_gap_mm", "dip_at_closest_mm"])
        w.writerows([("force_gf", f"{a:.2f}", b, f"{c:.3f}", f"{d:.3f}") for a, b, c, d in mrows])
        w.writerows([("key_speed_mm_s", f"{a * 1e3:.2f}", b, f"{c:.3f}", "") for a, b, c in vrows])
    with open(OUT / "p3_inertia.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["case", "inertia_factor", "force_gf", "static_letoff_mm", "v_strike_m_s", "n_strikes", "free_gap_mm",
                    "jack_at_strike", "hold_gap_mm", "hold_support"])
        w.writerows([(a, b, c, f"{d:.3f}", f"{e:.3f}", g, f"{h:.2f}", i, f"{j:.2f}", k)
                     for a, b, c, d, e, g, h, i, j, k in inertia])

    st_rows = [("piano P3 (escapement)", "press/release", *st_p3.mean(axis=0), st_p3.sum(axis=1).mean(),
                np.percentile(st_p3.sum(axis=1), 99)),
               ("piano P2 (hammer direct)", "press/release", *st_p2.mean(axis=0), st_p2.sum(axis=1).mean(),
                np.percentile(st_p2.sum(axis=1), 99))]
    try:
        import h6_step_time as H
        import test_piano_key_p1 as P1
        c1, k1 = P1.make()
        s1 = P1.step_time(k1)
        p.disconnect(c1)
        st_rows.append(("piano P1 (key only)", "press/release", *s1.mean(axis=0), s1.sum(axis=1).mean(),
                        np.percentile(s1.sum(axis=1), 99)))
        hcid = p.connect(p.DIRECT)
        m = H.measure(H.make(hcid, n_keys=1), "chord")
        st_rows.append(("harpsichord 1 key", "chord", m["apply_us"], m["step_us"], m["events_us"], m["total_us"],
                        m["total_p99_us"]))
        p.disconnect(hcid)
    except Exception as e:
        print(f"(comparison step time skipped: {e})")
    with open(OUT / "p3_step_time.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["case", "mode", "apply_us", "step_us", "events_us", "total_us", "total_p99_us"])
        w.writerows([(a, b, *(f"{x:.1f}" for x in rest)) for a, b, *rest in st_rows])

    plot(slow, forces, forces_p2, cycles, inertia)

    # ---- 要約
    sr = np.array(slow.rows)
    n_down = int(round(ap.pk.key.felt_touch_dip / SLOW_SPEED / act.dt)) // 5
    down = sr[:n_down]
    after = down[down[:, 2] > slow.min_gap_dip]
    pre = down[(down[:, 2] > 2e-3) & (down[:, 2] < slow.min_gap_dip - 1.5e-3)]
    i_peak = int(np.argmax(down[:, 3]))
    L = [
        "== assembly (P3 escapement; Hirschkorn 2004 App. A; spec/piano/action.yaml)",
        f"rest (PyBullet settled): key {math.degrees(rest_settled[0]):.3f}, whippen {math.degrees(rest_settled[1]):.3f}, "
        f"jack {math.degrees(rest_settled[2]):.3f} (geometry {math.degrees(st.rest.thj):.3f}), hammer {math.degrees(rest_settled[3]):.3f} deg",
        f"jack inertia factor x{ap.jack_inertia_factor:g} (pivot inertia {act.jack_iyy_pivot * 1e7:.1f} g·cm²); "
        f"stop {ap.js_k / 1e3:.1f} N/mm, button {ap.lb_k / 1e3:.1f} N/mm",
        f"letoff button Y: paper Pg6 {ap.geo.button_p[1] * 1e3:.2f} mm, rigid geometry {ap.button_y_geo * 1e3:.3f} mm "
        f"-> regulated in sim {ap.button_y * 1e3:.3f} mm (iterations: "
        + ", ".join(f"{y * 1e3:.3f}->{g * 1e3:.3f}" for y, g in ap.letoff_iters) + ")",
        f"rest toe-button gap {st.rest_toe_gap * 1e3:.2f} mm (geometry); front felt touch dip {ap.touch_dip * 1e3:.3f} mm",
        f"geometry: letoff dip {st.letoff_dip * 1e3:.3f} mm -> aftertouch {(ap.pk.key.key_dip - st.letoff_dip) * 1e3:.2f} mm",
        "== static (slow press 1 mm/s, position-controlled finger)",
        f"static letoff {slow.min_gap * 1e3:.3f} mm (target {LETOFF_TARGET * 1e3:.1f} ± {LETOFF_TOL * 1e3:.1f}) at dip "
        f"{slow.min_gap_dip * 1e3:.3f} mm; dip at 120 gf {dip120 * 1e3:.3f} mm (target 10.0 ± 0.3) -> aftertouch "
        f"{(dip120 - slow.min_gap_dip) * 1e3:.2f} mm (Nakamura 1.5 mm)",
        f"finger force: before button {pre[:, 3].mean() / GF:.1f} gf (dip 2 mm..letoff-1.5 mm); peak {down[i_peak, 3] / GF:.1f} gf "
        f"at dip {down[i_peak, 2] * 1e3:.2f} mm; after letoff {after[:, 3].mean() / GF if len(after) else float('nan'):.1f} gf; "
        f"DW (force ramp) {dw:.1f} gf",
        f"return stroke: key front at end {sr[-1, 2] * 1e3:.2f} mm (finger force 0 -> the key does not come back by itself)",
        "== press force sweep (P3; hold 0.4 s then release 0.5 s; first strike). free_gap = head gap at the last 1 ms step "
        "with jack-knuckle contact (resolution = speed x 1 ms)",
        "force  t_strike  v_strike  n  free_gap(jack->hammer released)  hold: gap / on       return",
    ]
    for r in forces:
        s = r.first
        if s is None:
            L.append(f"{r.force_gf:5.0f}  no strike (hold dip {r.hold_dip * 1e3:.2f} mm, gap {r.hold_gap * 1e3:.2f} mm on {r.hold_support})")
            continue
        fg = "n/a" if s.free_gap is None else f"{s.free_gap * 1e3:6.2f} mm{' (still on jack at strike)' if s.jack_at_strike else ''}"
        kp = ap.pk.key
        stop = " [key reached backup stop]" if r.max_key_angle >= kp.bottom_angle - 1e-4 else ""
        L.append(f"{r.force_gf:5.0f}  {s.t * 1e3:5.0f} ms {s.speed:6.3f} m/s {r.n}  {fg:34s} {r.hold_gap * 1e3:6.2f} mm {r.hold_support:16s} "
                 f"{'%4.0f ms' % (r.t_return * 1e3) if r.t_return is not None else 'NO (key stays down)'}; "
                 f"max pen {r.max_pen * 1e3:.1f} mm, max dip {r.hold_dip * 1e3:.2f} mm{stop}")
    L.append("== P2 (hammer direct) for comparison")
    for r in forces_p2:
        s = r.first
        L.append(f"{r.force_gf:5.0f}  " + ("no strike" if s is None else f"{s.speed:6.3f} m/s, strikes {r.n}"))
    L.append(f"== weakest constant force that reaches the string: {f_min:.1f} gf (hold {MIN_FORCE_HOLD_S} s, ramp 10 ms; "
             f"DW {dw:.1f} gf)")
    L += [f"   {a:6.2f} gf: {'strike' if b else 'no strike'}, closest gap {c:.2f} mm at dip {d:.2f} mm" for a, b, c, d in mrows]
    L.append(f"== slowest key-front speed (position-controlled) that reaches the string: {v_min * 1e3:.1f} mm/s")
    L += [f"   {a * 1e3:6.2f} mm/s: {'strike' if b else 'no strike'}, closest gap {c:.2f} mm" for a, b, c in vrows]
    L.append("== 100 press/release cycles (not achievable in P3: see test_100_cycles)")
    for f, res in cycles.items():
        n = np.array([r.n for r in res])
        L.append(f"{f} gf: presses with a strike {int((n > 0).sum())}/{N_CYCLES} (first {n[:3].tolist()}...), "
                 f"key returned {sum(r.t_return is not None for r in res)}, jack home {sum(r.jack_home for r in res)}; "
                 f"after press 1: hold {res[0].hold_support}, end {res[0].end_support}, end dip {res[0].end_dip * 1e3:.2f} mm")
    L.append("== jack inertia factor (button re-regulated for each)")
    L.append("case                  force  v_strike  n  free_gap  on_jack  hold")
    L += [f"{a:20s} {c:6.0f}  {e:6.3f}  {g}  {h:6.2f}  {i}  {j:6.2f} {k}" for a, b, c, d, e, g, h, i, j, k in inertia]
    L.append("== step time [us]  apply  step  events  total  p99")
    L += [f"  {a:26s} {b:13s} {c:6.1f} {d:6.1f} {e:6.1f} {f:6.1f} {g:6.1f}" for a, b, c, d, e, f, g in st_rows]
    L.append(f"(outputs written in {time.perf_counter() - t_start:.0f} s)")
    text = "\n".join(L)
    print(text)
    (OUT / "p3_summary.txt").write_text(text + "\n")
    print(f"-> {OUT}")


def plot(slow, forces, forces_p2, cycles, inertia) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(3, 2, figsize=(12, 13))
    a = ax[0, 0]
    for res, lab, m in ((forces, "P3 escapement", "o-"), (forces_p2, "P2 hammer direct", "s--")):
        pts = [(r.force_gf, r.first.speed) for r in res if r.first]
        a.plot(*zip(*pts), m, label=lab)
    a.set_xscale("log")
    a.set_xlabel("press force [gf]")
    a.set_ylabel("hammer speed at first strike [m/s]")
    a.set_title("press force vs strike speed (P3 vs P2)")
    a.legend(fontsize=8)
    a.grid(alpha=0.3, which="both")

    a = ax[0, 1]
    sr = np.array(slow.rows)
    n_down = int(np.argmax(sr[:, 1])) + 1
    a.plot(sr[:n_down, 2] * 1e3, sr[:n_down, 3] / GF, label="pressing down (1 mm/s)")
    a.plot(sr[n_down:, 2] * 1e3, sr[n_down:, 3] / GF, label="letting up (finger force)")
    a.axvline(slow.min_gap_dip * 1e3, color="k", lw=0.6, ls=":", label=f"static letoff (gap {slow.min_gap * 1e3:.2f} mm)")
    a.set_xlabel("key front dip [mm]")
    a.set_ylabel("finger force [gf]")
    a.set_title("slow press: force vs dip")
    a.legend(fontsize=7)
    a.grid(alpha=0.3)
    a2 = a.twinx()
    a2.plot(sr[:n_down, 2] * 1e3, sr[:n_down, 5], color="tab:green", alpha=0.5)
    a2.set_ylabel("jack rotation [deg] (green, + = escaping)")

    a = ax[1, 0]
    for r in forces:
        w = np.array(r.wave)
        a.plot(w[:, 0] * 1e3, w[:, 2], label=f"{r.force_gf:.0f} gf")
    a.axhline(0, color="k", lw=0.5)
    a.axvline(HOLD_S * 1e3, color="k", lw=0.5)
    a.set_xlabel(f"time [ms] (release at {HOLD_S * 1e3:.0f} ms)")
    a.set_ylabel("head - string gap [mm]")
    a.set_title("hammer head gap (P3)")
    a.legend(fontsize=7)
    a.grid(alpha=0.3)

    a = ax[1, 1]
    for r in forces:
        if not r.first:
            continue
        w = np.array(r.wave)
        t1 = r.first.t * 1e3
        m = (w[:, 0] * 1e3 > t1 - 15) & (w[:, 0] * 1e3 < t1 + 15)
        a.plot(w[m, 0] * 1e3 - t1, w[m, 4], ".-", ms=3, label=f"{r.force_gf:.0f} gf")
    a.set_xlabel("time from first strike [ms]")
    a.set_ylabel("jack rotation from rest [deg] (+ = escaping)")
    a.set_title("jack escaping around the strike")
    a.legend(fontsize=7)
    a.grid(alpha=0.3)

    a = ax[2, 0]
    fs = [r.force_gf for r in forces]
    a.plot(fs, [r.hold_gap * 1e3 for r in forces], "o-")
    for i, r in enumerate(forces):
        a.annotate(r.hold_support, (r.force_gf, r.hold_gap * 1e3), xytext=(0, -14 - 10 * (i % 2)),
                   textcoords="offset points", fontsize=6, ha="center")
    a.set_ylim(top=max(r.hold_gap for r in forces) * 1e3 + 3)
    a.set_xscale("log")
    a.set_xlabel("press force [gf]")
    a.set_ylabel("head - string gap while held [mm]")
    a.set_title("where the hammer settles (key held)")
    a.grid(alpha=0.3, which="both")

    a = ax[2, 1]
    names = sorted({r[0] for r in inertia}, key=lambda s: [r[1] for r in inertia if r[0] == s][0])
    for nm in names:
        rs = [r for r in inertia if r[0] == nm]
        a.plot([r[2] for r in rs], [r[4] for r in rs], "o-", label=nm)
    a.set_xscale("log")
    a.set_xlabel("press force [gf]")
    a.set_ylabel("strike speed [m/s]")
    a.set_title("jack inertia factor vs strike speed")
    a.legend(fontsize=7)
    a.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(OUT / "p3.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    write_outputs()
