"""P2 ヘッドレステスト: ピアノのアクション(1鍵、C4、ハンマー直結)。

P3 以降: 既定の組み立ては P3(エスケープメント)になった。このテストは build_action(stage="p2") で P2 の組み立て
(ジャックをウィペンに固定、仮の沈み)を使うので、判定と数値は P2 のときのまま。

pytest:    .venv/bin/python -m pytest tests/test_piano_action_p2.py -s
単体実行:  .venv/bin/python tests/test_piano_action_p2.py      (数値の要約・CSV・グラフ。2〜3 分)
出力:      tests/output/p2/
  p2_summary.txt     要約(組み立て・DW/UW・押す力ごとの値・100 回・計算時間・刻みの比較)
  p2_weights.csv     静的な DW / UW(力をゆっくり変えたときの時刻・力・沈み)
  p2_forces.csv      押す力ごと: 押し始め → 打弦の時間、打弦の速さ、触れている時間、最大の食い込み、跳ね返りの比、打弦の回数、
                     押したままのときのハンマーと弦のすき間・ジャックの上に載っているか
  p2_strikes.csv     押す力ごとの、すべての打弦(二度打ちを含む)
  p2_waveforms.csv   押す力ごとの、時間とハンマーの角度・頭と弦のすき間・鍵の沈み・弦の力
  p2_cycles.csv      押す→離すを 100 回(120 gf と 400 gf): 1 回ごとの値
  p2_dt.csv          刻み 1 / 0.5 / 0.25 ms での打弦の比較(同じ押し方)
  p2_phase.csv       押す力を少しずつ変えたとき(当たるタイミングが 1 ステップの中でずれる)の打弦の値のばらつき
  p2_step_time.csv   1 ステップの計算時間(P2、P1、ハプシコード 1 鍵)
  p2.png             グラフ

自動判定(P2 の指示): DW 50 ± 5 gf、押す→離す 100 回(120 gf・400 gf)で毎回 1 回以上打弦し、打弦後 50 ms 以内に弦から離れる、
  貫通・暴れなし、打弦の速さが押す力に対して単調に増える。二度打ちは判定しない(記録だけ。受け止めは P4)。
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
from src.physics.piano.action import PianoAction, Strike, build_action  # noqa: E402
from src.physics.units import GRAVITY_STD  # noqa: E402

OUT = Path(__file__).resolve().parent / "output" / "p2"
GF = GRAVITY_STD * 1e-3

FORCES_GF = (60, 120, 200, 400, 1000, 2000, 3000)   # 指示の押す力
CYCLE_FORCES_GF = (120, 400)
N_CYCLES = 100
RAMP_GF_PER_S = 2.0          # 静的な DW / UW を測るときの力の変え方(P1 と同じ)
MOVE_M = 0.5e-3              # 「動き出した」とみなす前端の動き(P1 と同じ)
RETURN_TOL_M = 0.2e-3        # 前端の沈みがこれ未満で「休止位置に戻った」(P1 と同じ)

# 判定のしきい値
DW_TARGET, DW_TOL = 50.0, 5.0
LEAVE_S = 0.050              # 打弦後、これ以内に弦から離れる
MAX_PEN_M = 5.0e-3           # 弦への食い込みの上限(これを超えたら「貫通」。可動範囲の予備は 8 mm)
MAX_HAMMER_OMEGA = 80.0      # [rad/s] 暴れの目安(打点で 約 11 m/s。3000 gf でも 約 46 rad/s)
MAX_FRONT_SPEED = 3.0        # [m/s] 鍵の前端(P1 と同じ)
STOP_MARGIN_RAD = 1e-4
REST_HAMMER_DEG = 0.5        # 休止に戻ったときのハンマーの角度のずれの上限


def make(time_step: float | None = None) -> tuple[int, PianoAction]:
    cid = p.connect(p.DIRECT)
    act, _ = build_action(cid, time_step=time_step, stage="p2")
    act.settle()
    return cid, act


def to_rest(act: PianoAction, seconds: float = 0.1) -> None:
    act.reset_to_rest()
    act.set_front_force(0.0)
    for _ in range(int(seconds / act.dt)):
        act.step()
    act.log.strikes.clear()
    act.t = 0.0


# ====================================================================== 静的な DW / UW
def measure_dw(act: PianoAction, rows: list | None = None) -> float:
    """休止位置から前端の力を 0 からゆっくり増やし、前端が MOVE_M 動いたときの力 [gf]。"""
    to_rest(act)
    f, t, dt = 0.0, 0.0, act.dt
    while act.key.front_dip() < MOVE_M:
        f += RAMP_GF_PER_S * dt
        act.set_front_force(f * GF)
        act.step()
        t += dt
        if rows is not None and round(t / dt) % 20 == 0:
            rows.append(("DW", t, f, act.key.front_dip() * 1e3))
        if f > 200:
            raise RuntimeError("DW: 動かない")
    return f


def measure_uw(act: PianoAction, rows: list | None = None, start_gf: float = 70.0) -> float:
    """最下点まで押してから、力を start_gf からゆっくり減らし、前端が MOVE_M 上がったときの力 [gf]。"""
    to_rest(act)
    dt = act.dt
    for _ in range(int(0.5 / dt)):
        act.set_front_force(120 * GF)
        act.step()
    for _ in range(int(0.3 / dt)):
        act.set_front_force(start_gf * GF)
        act.step()
    d0 = act.key.front_dip()
    f, t = start_gf, 0.0
    while act.key.front_dip() > d0 - MOVE_M:
        f -= RAMP_GF_PER_S * dt
        act.set_front_force(max(0.0, f) * GF)
        act.step()
        t += dt
        if rows is not None and round(t / dt) % 20 == 0:
            rows.append(("UW", t, f, act.key.front_dip() * 1e3))
        if f < -50:
            raise RuntimeError("UW: 上がらない")
    return f


# ====================================================================== 押す → 離す
@dataclass
class PressResult:
    force_gf: float
    strikes: list[Strike] = field(default_factory=list)   # この押下の間のすべての打弦(時刻は押し始めから)
    hold_gap: float = 0.0          # 離す直前のハンマーと弦のすき間 [m](負 = 弦に押し付けられている)
    hold_knuckle: float = 0.0      # 離す直前のジャック → ナックルの力 [N](> 0 = ジャックに載っている)
    hold_dip: float = 0.0          # 離す直前の前端の沈み [m]
    t_return: float | None = None  # 離してから前端の沈みが RETURN_TOL_M 未満になるまで [s]
    end_dip: float = 0.0
    end_hammer_deg: float = 0.0    # 休止の終わりのハンマーの角度のずれ(休止から)[deg]
    max_pen: float = 0.0
    max_hammer_omega: float = 0.0
    max_front_speed: float = 0.0
    max_key_angle: float = -1.0
    min_key_angle: float = 1.0
    wave: list = field(default_factory=list)   # (t, ハンマーの回転 [deg], 頭と弦のすき間 [mm], 前端の沈み [mm], 弦の力 [N])

    @property
    def first(self) -> Strike | None:
        return self.strikes[0] if self.strikes else None

    @property
    def n(self) -> int:
        return len(self.strikes)


def press_release(act: PianoAction, force_gf: float, hold: float, rest: float, ramp: float = 0.01,
                  record: bool = False) -> PressResult:
    dt = act.dt
    r = PressResult(force_gf)
    n_hold, n_rest = int(round(hold / dt)), int(round(rest / dt))
    t0 = act.t
    n0 = len(act.log.strikes)
    for i in range(n_hold + n_rest):
        pressing = i < n_hold
        f = force_gf * GF * min(1.0, (i + 1) * dt / ramp) if pressing else 0.0
        act.set_front_force(f)
        act.step()
        t = (i + 1) * dt
        th, om = act.hammer_state()
        d, _, _ = act.head_pen(th, om)
        ang, _ = act.key.joint_state()
        dip = act.key.front_dip()
        r.max_pen = max(r.max_pen, d)
        r.max_hammer_omega = max(r.max_hammer_omega, abs(om))
        r.max_front_speed = max(r.max_front_speed, abs(act.key.front_speed()))
        r.max_key_angle, r.min_key_angle = max(r.max_key_angle, ang), min(r.min_key_angle, ang)
        if pressing:
            r.hold_dip = dip
            if i == n_hold - 1:
                r.hold_gap = -d
                r.hold_knuckle = act.knuckle_force()
        else:
            if r.t_return is None and dip < RETURN_TOL_M:
                r.t_return = t - hold
            r.end_dip = dip
        if record:
            r.wave.append((t, act.hammer_rise_deg(), -d * 1e3, dip * 1e3, act.string_force))
    r.end_hammer_deg = act.hammer_rise_deg()
    for s in act.log.strikes[n0:]:
        r.strikes.append(Strike(s.t - t0, s.speed, s.contact_s, s.max_pen, s.rebound,
                                None if s.t_leave is None else s.t_leave - t0))
    return r


def run_forces(act: PianoAction, forces=FORCES_GF, record: bool = False, hold: float = 0.4,
               rest: float = 0.5) -> list[PressResult]:
    out = []
    for f in forces:
        to_rest(act)
        out.append(press_release(act, f, hold=hold, rest=rest, record=record))
    return out


def run_cycles(act: PianoAction, force_gf: float) -> list[PressResult]:
    pk = act.ap.pk
    to_rest(act)
    return [press_release(act, force_gf, pk.hold, pk.rest, ramp=pk.press_ramp) for _ in range(N_CYCLES)]


def check_cycles(act: PianoAction, res: list[PressResult]) -> None:
    kp = act.key.kp
    assert all(r.n >= 1 for r in res), "打弦しない押下がある"
    for r in res:
        for s in r.strikes:
            assert s.t_leave is not None and s.t_leave - s.t <= LEAVE_S, f"弦から離れない: {s}"
    assert max(r.max_pen for r in res) < MAX_PEN_M                                  # 貫通
    assert max(r.max_key_angle for r in res) < kp.bottom_angle - STOP_MARGIN_RAD    # 鍵が硬いストッパーに届かない
    assert min(r.min_key_angle for r in res) > kp.rest_limit_angle + STOP_MARGIN_RAD
    assert max(r.max_hammer_omega for r in res) < MAX_HAMMER_OMEGA                  # 暴れ
    assert max(r.max_front_speed for r in res) < MAX_FRONT_SPEED
    assert all(r.t_return is not None for r in res)                                  # 毎回戻る
    assert max(abs(r.end_hammer_deg) for r in res) < REST_HAMMER_DEG


# ====================================================================== 計算時間
def step_time(act: PianoAction, seconds: float = 2.0) -> np.ndarray:
    """1 ステップの内訳 [µs]: (力を与える, stepSimulation, 打弦の記録)。押す→離すを繰り返しながら測る。"""
    to_rest(act)
    rows = []
    for i in range(int(seconds / act.dt)):
        t = i * act.dt
        act.set_front_force(act.ap.pk.press_force if t % 0.7 < 0.3 else 0.0)
        t0 = time.perf_counter()
        act.apply_inputs()
        t1 = time.perf_counter()
        p.stepSimulation(physicsClientId=act.cid)
        t2 = time.perf_counter()
        act.after_step()
        t3 = time.perf_counter()
        rows.append((t1 - t0, t2 - t1, t3 - t2))
    return np.array(rows) * 1e6


# ====================================================================== pytest
@pytest.fixture(scope="module")
def act():
    cid, a = make()
    yield a
    p.disconnect(cid)


def test_down_weight(act):
    dw = measure_dw(act)
    print(f"DW (action loaded) = {dw:.2f} gf")
    assert abs(dw - DW_TARGET) <= DW_TOL


@pytest.mark.slow
@pytest.mark.parametrize("force_gf", CYCLE_FORCES_GF)
def test_100_cycles(act, force_gf):
    res = run_cycles(act, force_gf)
    n = [r.n for r in res]
    print(f"{force_gf} gf: strikes per press min {min(n)} max {max(n)} (double strikes in {sum(x > 1 for x in n)}/{N_CYCLES})")
    check_cycles(act, res)


def test_speed_increases_with_force(act):
    res = run_forces(act)
    v = [r.first.speed if r.first else 0.0 for r in res]
    print("strike speed [m/s]: " + ", ".join(f"{f} gf {x:.2f}" for f, x in zip(FORCES_GF, v)))
    assert all(r.first is not None for r in res)
    assert all(b > a for a, b in zip(v, v[1:]))


# ====================================================================== 単体実行: 出力
def dt_compare(forces=(120, 400, 1000)) -> list[tuple]:
    """同じ押し方を刻み 1 / 0.5 / 0.25 ms で。PyBullet の刻みも、自前の接触の計算も同じ刻みで進む。"""
    rows = []
    for dt in (1e-3, 0.5e-3, 0.25e-3):
        cid, a = make(time_step=dt)
        for r in run_forces(a, forces, hold=0.3, rest=0.3):
            s = r.first
            rows.append((dt * 1e3, r.force_gf, s.t * 1e3, s.speed, s.contact_s * 1e3, s.max_pen * 1e3, s.rebound_ratio, r.n,
                         r.hold_gap * 1e3))
        p.disconnect(cid)
    return rows


def phase_sweep(act: PianoAction, base=(120, 400), span=0.10, n=21) -> list[tuple]:
    """押す力を ±10 % の範囲で少しずつ変える。打弦の速さはなめらかに変わるはずなので、そこからのずれが
    「当たるタイミングが 1 ステップの中のどこか」によるばらつき(1 ms の刻みの限界)の目安になる。"""
    rows = []
    for b in base:
        for f in np.linspace(b * (1 - span), b * (1 + span), n):
            to_rest(act)
            r = press_release(act, float(f), hold=0.3, rest=0.3)
            s = r.first
            rows.append((b, float(f), s.t * 1e3, s.speed, s.contact_s * 1e3, s.max_pen * 1e3, s.rebound_ratio, r.n))
    return rows


def write_outputs() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    cid, act = make()
    ap, st = act.ap, act.ap.setup
    w_rows: list = []
    dw = measure_dw(act, w_rows)
    uw = measure_uw(act, w_rows)
    forces = run_forces(act, record=True)
    cycles = {f: run_cycles(act, f) for f in CYCLE_FORCES_GF}
    phase = phase_sweep(act)
    st_p2 = step_time(act)
    rest_settled = act.rest_pose
    p.disconnect(cid)
    dts = dt_compare()

    with open(OUT / "p2_weights.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["phase", "t_s", "force_gf", "front_dip_mm"])
        w.writerows([(a, f"{b:.3f}", f"{c:.3f}", f"{d:.4f}") for a, b, c, d in w_rows])
    with open(OUT / "p2_forces.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["force_gf", "t_strike_ms", "v_strike_m_s", "contact_ms", "max_pen_mm", "rebound_ratio", "n_strikes",
                    "hold_gap_mm", "hold_knuckle_N", "hold_dip_mm", "t_return_ms"])
        for r in forces:
            s = r.first
            w.writerow([r.force_gf, f"{s.t * 1e3:.0f}", f"{s.speed:.3f}", f"{s.contact_s * 1e3:.0f}", f"{s.max_pen * 1e3:.3f}",
                        f"{s.rebound_ratio:.3f}", r.n, f"{r.hold_gap * 1e3:.3f}", f"{r.hold_knuckle:.3f}",
                        f"{r.hold_dip * 1e3:.3f}", f"{r.t_return * 1e3:.0f}"])
    with open(OUT / "p2_strikes.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["force_gf", "index", "t_ms", "v_m_s", "contact_ms", "max_pen_mm", "rebound_ratio", "t_leave_ms"])
        for r in forces:
            for i, s in enumerate(r.strikes):
                w.writerow([r.force_gf, i, f"{s.t * 1e3:.0f}", f"{s.speed:.3f}", f"{s.contact_s * 1e3:.0f}",
                            f"{s.max_pen * 1e3:.3f}", f"{s.rebound_ratio:.3f}", f"{s.t_leave * 1e3:.0f}"])
    with open(OUT / "p2_waveforms.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["force_gf", "t_ms", "hammer_rise_deg", "head_gap_mm", "front_dip_mm", "string_force_N"])
        for r in forces:
            for t, a, g, d, fs in r.wave:
                w.writerow([r.force_gf, f"{t * 1e3:.2f}", f"{a:.4f}", f"{g:.4f}", f"{d:.4f}", f"{fs:.3f}"])
    with open(OUT / "p2_cycles.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["force_gf", "cycle", "n_strikes", "t_strike_ms", "v_strike_m_s", "contact_ms", "max_pen_mm",
                    "rebound_ratio", "v_second_m_s", "hold_gap_mm", "hold_knuckle_N", "t_return_ms", "end_dip_mm",
                    "end_hammer_deg"])
        for f, res in cycles.items():
            for i, r in enumerate(res):
                s = r.first
                w.writerow([f, i, r.n, f"{s.t * 1e3:.0f}", f"{s.speed:.3f}", f"{s.contact_s * 1e3:.0f}",
                            f"{s.max_pen * 1e3:.3f}", f"{s.rebound_ratio:.3f}",
                            f"{r.strikes[1].speed:.3f}" if r.n > 1 else "", f"{r.hold_gap * 1e3:.3f}",
                            f"{r.hold_knuckle:.3f}", f"{r.t_return * 1e3:.0f}", f"{r.end_dip * 1e3:.4f}",
                            f"{r.end_hammer_deg:.4f}"])
    with open(OUT / "p2_dt.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["dt_ms", "force_gf", "t_strike_ms", "v_strike_m_s", "contact_ms", "max_pen_mm", "rebound_ratio",
                    "n_strikes", "hold_gap_mm"])
        w.writerows([(a, b, f"{c:.2f}", f"{d:.3f}", f"{e:.2f}", f"{g:.3f}", f"{h:.3f}", i, f"{j:.3f}")
                     for a, b, c, d, e, g, h, i, j in dts])
    with open(OUT / "p2_phase.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["base_gf", "force_gf", "t_strike_ms", "v_strike_m_s", "contact_ms", "max_pen_mm", "rebound_ratio",
                    "n_strikes"])
        w.writerows([(a, f"{b:.1f}", f"{c:.0f}", f"{d:.4f}", f"{e:.0f}", f"{g:.3f}", f"{h:.3f}", i)
                     for a, b, c, d, e, g, h, i in phase])

    # 計算時間: P2・P1・ハプシコード 1 鍵(tests/h6_step_time.py と同じ測り方)
    st_rows = [("piano P2 (key+action)", "press/release", *st_p2.mean(axis=0), st_p2.sum(axis=1).mean(),
                np.percentile(st_p2.sum(axis=1), 99))]
    try:
        import test_piano_key_p1 as P1
        c1, k1 = P1.make()
        s1 = P1.step_time(k1)
        p.disconnect(c1)
        st_rows.append(("piano P1 (key only)", "press/release", *s1.mean(axis=0), s1.sum(axis=1).mean(),
                        np.percentile(s1.sum(axis=1), 99)))
        import h6_step_time as H
        hcid = p.connect(p.DIRECT)
        for mode in ("idle", "chord"):
            m = H.measure(H.make(hcid, n_keys=1), mode)
            st_rows.append(("harpsichord 1 key", mode, m["apply_us"], m["step_us"], m["events_us"], m["total_us"],
                            m["total_p99_us"]))
        p.disconnect(hcid)
    except Exception as e:
        print(f"(comparison step time skipped: {e})")
    with open(OUT / "p2_step_time.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["case", "mode", "apply_us", "step_us", "events_us", "total_us", "total_p99_us"])
        w.writerows([(a, b, *(f"{x:.1f}" for x in rest)) for a, b, *rest in st_rows])

    plot(forces, cycles, dts, phase)

    # 要約
    b = st.balance
    L = [
        "== assembly (Hirschkorn 2004 App. A; see spec/piano/action.yaml)",
        f"key rest tilt {math.degrees(-act.ap.kin.thk_rest):.3f} deg (front up); jack fixed at {math.degrees(st.rest.thj):.2f} deg "
        f"from whippen; rest pose (geometry) whippen {math.degrees(st.rest.thw):.3f} hammer {math.degrees(st.rest.thh):.3f} deg; "
        f"(PyBullet settled) whippen {math.degrees(rest_settled[1]):.3f} hammer {math.degrees(rest_settled[3]):.3f} deg",
        f"blow distance: raw {st.blow_distance_raw * 1e3:.2f} mm -> regulated {st.blow_distance * 1e3:.2f} mm "
        f"(capstan {st.capstan_dy * 1e3:+.3f} mm); shank above hammer rest {st.rest_gap * 1e3:.2f} mm; "
        f"jack right side - knuckle right edge {st.jack_align * 1e3:+.2f} mm",
        f"raw key dip to front felt (paper geometry) {st.dip_raw * 1e3:.2f} mm; P2 dip (hammer {ap.geo.letoff * 1e3:.1f} mm from string, "
        f"on jack) {st.p2_dip * 1e3:.3f} mm; front felt touch dip {ap.touch_dip * 1e3:.3f} mm",
        f"lead (added to Hirschkorn key) {st.lead_mass * 1e3:+.2f} g at X {ap.geo.lead_c[0] * 1e3:.0f} mm; "
        f"static (analytic): BW {b['bw'] / GF:.1f} + friction joints {b['friction_joint'] / GF:.1f} + contacts "
        f"{b['friction_contact'] / GF:.1f} -> DW {b['dw'] / GF:.1f} UW {b['uw'] / GF:.1f} gf",
        f"ratios at rest: whippen/key {b['dthw']:.2f}, hammer/key {b['dthh']:.2f}, head travel / front travel "
        f"{b['dhead'] / b['dfront']:.2f}",
        f"DW (sim) {dw:.2f} gf (target {DW_TARGET:.0f} ± {DW_TOL:.0f}), UW (sim, from bottom) {uw:.2f} gf",
        "== press force sweep (first strike; hold 0.4 s)",
        "force  t_strike  v_strike  contact  max_pen  rebound  n  hold_gap  on_jack  t_return",
    ]
    for r in forces:
        s = r.first
        L.append(f"{r.force_gf:5.0f}  {s.t * 1e3:5.0f} ms {s.speed:6.3f} m/s {s.contact_s * 1e3:4.0f} ms {s.max_pen * 1e3:6.2f} mm "
                 f"{s.rebound_ratio:6.2f}  {r.n}  {r.hold_gap * 1e3:6.2f} mm  {'yes' if r.hold_knuckle > 1e-3 and r.hold_gap > 0 else 'NO '} "
                 f"({r.hold_knuckle:.2f} N)  {r.t_return * 1e3:4.0f} ms")
    L.append("== 100 press/release cycles")
    for f, res in cycles.items():
        v = np.array([r.first.speed for r in res])
        n = np.array([r.n for r in res])
        cs = np.array([s.contact_s for r in res for s in r.strikes]) * 1e3
        tr = np.array([r.t_return for r in res]) * 1e3
        L.append(f"{f} gf: strikes/press min {n.min()} max {n.max()}, double strikes {int((n > 1).sum())}/{N_CYCLES}; "
                 f"v first {v.mean():.3f} ± {v.std():.4f} m/s; contact {cs.min():.0f}..{cs.max():.0f} ms; "
                 f"max pen {max(r.max_pen for r in res) * 1e3:.2f} mm; return {tr.min():.0f}..{tr.max():.0f} ms; "
                 f"max hammer ω {max(r.max_hammer_omega for r in res):.1f} rad/s")
    L.append("== time step comparison (first strike)")
    L.append("dt_ms force  t_strike  v_strike  contact  max_pen  rebound  n")
    L += [f"{a:5.2f} {b:5.0f}  {c:6.2f} ms {d:6.3f}  {e:5.2f} ms {g:5.2f} mm  {h:5.2f}  {i}" for a, b, c, d, e, g, h, i, _ in dts]
    L.append("== phase sweep (force ±10 %, 21 steps): deviation of v from a straight-line fit, and spread")
    for base in sorted({r[0] for r in phase}):
        rs = [r for r in phase if r[0] == base]
        f = np.array([r[1] for r in rs]); v = np.array([r[3] for r in rs])
        pen = np.array([r[5] for r in rs]); con = np.array([r[4] for r in rs]); e = np.array([r[6] for r in rs])
        res_v = v - np.polyval(np.polyfit(f, v, 1), f)
        L.append(f"{base} gf: v residual rms {res_v.std() / v.mean() * 100:.2f} % (max {abs(res_v).max() / v.mean() * 100:.2f} %); "
                 f"max_pen {pen.min():.2f}..{pen.max():.2f} mm; contact {con.min():.0f}..{con.max():.0f} ms; "
                 f"rebound {e.min():.2f}..{e.max():.2f}")
    L.append("== step time [us]  apply  step  events  total  p99")
    L += [f"  {a:24s} {b:13s} {c:6.1f} {d:6.1f} {e:6.1f} {f:6.1f} {g:6.1f}" for a, b, c, d, e, f, g in st_rows]
    L.append(f"(outputs written in {time.perf_counter() - t_start:.0f} s)")
    text = "\n".join(L)
    print(text)
    (OUT / "p2_summary.txt").write_text(text + "\n")
    print(f"-> {OUT}")


def plot(forces: list[PressResult], cycles: dict, dts: list, phase: list) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(3, 2, figsize=(12, 13))
    f = [r.force_gf for r in forces]
    a = ax[0, 0]
    a.plot(f, [r.first.speed for r in forces], "o-", label="1st strike")
    sec = [(r.force_gf, r.strikes[1].speed) for r in forces if r.n > 1]
    if sec:
        a.plot(*zip(*sec), "s--", label="2nd strike (bounce)")
    a.set_xscale("log")
    a.set_xlabel("press force [gf]")
    a.set_ylabel("hammer speed at strike [m/s]")
    a.set_title("press force vs strike speed")
    a.legend(fontsize=8)
    a.grid(alpha=0.3, which="both")

    a = ax[0, 1]
    for r in forces:
        w = np.array(r.wave)
        a.plot(w[:, 0] * 1e3, w[:, 1], label=f"{r.force_gf:.0f} gf")
    a.axvline(400, color="k", lw=0.5)
    a.set_xlabel("time [ms] (release at 400 ms)")
    a.set_ylabel("hammer rotation from rest [deg] (+ = toward string)")
    a.set_title("hammer angle")
    a.legend(fontsize=7)
    a.grid(alpha=0.3)

    a = ax[1, 0]   # 当たる前後を拡大(すき間)
    for r in forces:
        w = np.array(r.wave)
        t1 = r.first.t * 1e3
        m = (w[:, 0] * 1e3 > t1 - 8) & (w[:, 0] * 1e3 < t1 + 12)
        a.plot(w[m, 0] * 1e3 - t1, w[m, 2], ".-", ms=3, label=f"{r.force_gf:.0f} gf")
    a.axhline(0, color="k", lw=0.5)
    a.set_xlabel("time from first strike [ms] (dots = 1 ms steps)")
    a.set_ylabel("head - string gap [mm] (negative = penetration)")
    a.set_title("around the strike (zoom)")
    a.legend(fontsize=7)
    a.grid(alpha=0.3)

    a = ax[1, 1]
    for i, (fgf, res) in enumerate(cycles.items()):
        n = np.array([r.n for r in res])
        a.bar(np.arange(1, 5) + (i - 0.5) * 0.35, [int((n == k).sum()) for k in range(1, 5)], width=0.35,
              label=f"{fgf} gf")
    a.set_xticks(range(1, 5))
    a.set_xlabel("strikes per press (100 presses)")
    a.set_ylabel("count")
    a.set_title("double strikes (no backcheck in P2)")
    a.legend(fontsize=8)

    a = ax[2, 0]
    for fgf in sorted({r[1] for r in dts}):
        rs = [r for r in dts if r[1] == fgf]
        a.plot([r[0] for r in rs], [r[5] for r in rs], "o-", label=f"max pen, {fgf} gf")
    a.set_xscale("log")
    a.invert_xaxis()
    a.set_xlabel("time step [ms]")
    a.set_ylabel("max penetration into string [mm]")
    a2 = a.twinx()
    for fgf in sorted({r[1] for r in dts}):
        rs = [r for r in dts if r[1] == fgf]
        a2.plot([r[0] for r in rs], [r[3] for r in rs], "s--", alpha=0.6, label=f"v, {fgf} gf")
    a2.set_ylabel("strike speed [m/s] (dashed)")
    a.set_title("time step comparison")
    a.legend(fontsize=7, loc="upper left")
    a.grid(alpha=0.3)

    a = ax[2, 1]
    for base in sorted({r[0] for r in phase}):
        rs = [r for r in phase if r[0] == base]
        fr = np.array([r[1] for r in rs]) / base
        a.plot(fr, [r[3] / rs[len(rs) // 2][3] for r in rs], "o-", label=f"v / v(center), {base} gf")
        a.plot(fr, [r[5] / rs[len(rs) // 2][5] for r in rs], "s--", alpha=0.6, label=f"max pen / center, {base} gf")
    a.set_xlabel("force / base force")
    a.set_ylabel("relative to center")
    a.set_title("phase sweep: smooth = trustworthy at 1 ms")
    a.legend(fontsize=7)
    a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "p2.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    write_outputs()
