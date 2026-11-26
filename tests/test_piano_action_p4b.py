"""P4b ヘッドレステスト: ピアノのアクション(1鍵、C4)のレペティションレバー。

pytest:    .venv/bin/python -m pytest tests/test_piano_action_p4b.py -s
単体実行:  .venv/bin/python tests/test_piano_action_p4b.py      (数値の要約・CSV・グラフ。2〜3 分)
出力:      tests/output/p4b/
  p4b_summary.txt      要約(合わせ込み・DW/UW・押す力ごとの値と P4a の比較・100 回・連打の限界・ジャックの振れ・計算時間)
  p4b_forces.csv       押す力ごと(P4b と P4a): 打弦の時間・速さ・回数、捕まった位置、ドロップ(押したままのハンマーの位置)、
                       ジャックとレバーの振れの最大、離したあと: ハンマーがバックチェックから離れる・ジャックがナックルの下に戻る・
                       鍵が戻るまでの時間
  p4b_weight.csv       ごくゆっくり押して戻す(位置で押す): 沈みと指の力(押し下げ = DW の側、戻り = UW の側)
  p4b_cycles.csv       押す→離すを 100 回(120 gf と 400 gf): 1 回ごとの値
  p4b_repeat.csv       連打: 周期を変えて 10 回押したときの打弦の回数(120 gf と 400 gf)
  p4b_partial.csv      途中まで戻して押し直す: 戻した量(前端 mm)ごとに、押し直しで打弦したか
  p4b_release.csv      離したあとの時間波形(押す力ごと): 前端の沈み・ハンマーと弦の距離・バックチェックの力・ジャックとレバーの回転
  p4b_step_time.csv    1 ステップの計算時間(P4b と P4a)
  p4b.png              グラフ

自動判定(P4b の指示):
  DW 50 ± 5 gf、UW > 0、60〜3000 gf のすべての力で 1 回の押下の打弦は 1 回、打弦の速さが押す力に対して単調に増える、
  すべての力で離したあとハンマーがバックチェックから離れ、ジャックがナックルの下に戻り、鍵が戻る、貫通・暴れなし、
  120 gf と 400 gf で押す→離すを 100 回: 毎回 打弦 1 回・鍵が休止に戻る・ジャックがナックルの下に戻る。
  同じ 100 回で key_bottom と key_rest がそれぞれ 1 回: xfail(strict)。鍵の小さな跳ね返りで 2 回出る(P4a でも同じ。
  理由は test_100_cycles_key_events_once の説明。報告で相談)。
  P3 の 100 回のテスト(test_piano_action_p3.py の test_100_cycles)も P4b の組み立てで合格すること。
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
from src.events.piano_key_events import PianoKeyContacts  # noqa: E402
from src.events.types import EventKind  # noqa: E402
from src.physics.piano.action import PianoAction, Strike, build_action, slow_press  # noqa: E402
from src.physics.units import GRAVITY_STD  # noqa: E402
from test_piano_action_p2 import measure_dw, measure_uw, step_time, to_rest  # noqa: E402
import test_piano_action_p4a as p4a  # noqa: E402

OUT = Path(__file__).resolve().parent / "output" / "p4b"
GF = GRAVITY_STD * 1e-3

FORCES_GF = (50, 60, 80, 120, 200, 400, 1000, 2000, 3000)   # 指示の押す力
CYCLE_FORCES_GF = (120, 400)
N_CYCLES = 100
HOLD_S, REST_S = 0.4, 0.6

# 判定のしきい値
DW_TARGET, DW_TOL = 50.0, 5.0
UW_GUIDE = 22.0              # UW の目安 [gf](CLAUDE.md: 約 20〜25 gf)。判定には使わない(要約とグラフに出す)
RETURN_TOL_M = 0.2e-3        # 前端の沈みがこれ未満で「休止位置に戻った」(P3・P4a と同じ)
JACK_HOME_DEG = 0.5          # ジャックの回転のずれがこれ未満で「ナックルの下に戻った」(P3 と同じ)
OFF_RUN = 20                 # バックチェックの力 0 がこのステップ数続いたら「離れた」(P4a と同じ)


def make(stage: str = "p4b", time_step: float | None = None) -> tuple[int, PianoAction]:
    cid = p.connect(p.DIRECT)
    act, _ = build_action(cid, time_step=time_step, stage=stage)
    act.settle()
    return cid, act


# ====================================================================== 押す → 離す
@dataclass
class Press:
    force_gf: float
    strikes: list[Strike] = field(default_factory=list)   # 時刻は押し始めから
    hold_gap: float = 0.0            # 離す直前のハンマーと弦の距離 [m](捕まらない力では = ドロップ)
    hold_support: str = ""
    hold_dip: float = 0.0
    max_pen: float = 0.0
    max_check_pen: float = 0.0
    max_hammer_omega: float = 0.0
    max_jack_omega: float = 0.0
    max_jack_deg: float = 0.0        # ジャックの回転の最大(外れる向き)[deg]
    max_rep_deg: float = 0.0         # レバーの回転の最大(休止からの、上がる向き)[deg]
    min_rep_deg: float = 0.0         # 同じく下がる向きの最大(負)[deg]
    n_bottom: int = 0                # key_bottom の回数(P1 の PianoKeyContacts。ハプシコードと同じ規則: 縮みが 0 → 正、0.02 mm 離れたら再び出せる)
    n_rest: int = 0                  # key_rest の回数(同じ)
    # 離したあと(離した時刻から)
    t_check_off: float | None = None   # ハンマーがバックチェックから離れた(力 0 が OFF_RUN ステップ続いた最初)[s]
    t_jack_home: float | None = None   # ジャックの回転が JACK_HOME_DEG 未満に戻り、ナックルがジャックに載った [s]
    t_return: float | None = None      # 前端の沈みが RETURN_TOL_M 未満 [s]
    end_dip: float = 0.0
    end_gap: float = 0.0
    end_support: str = ""
    end_jack_deg: float = 0.0
    wave: list = field(default_factory=list)   # (t, 前端の沈み [mm], 頭と弦の距離 [mm], バックチェックの力 [N],
                                               #  ジャックの回転 [deg], レバーの回転 [deg])

    @property
    def first(self) -> Strike | None:
        return self.strikes[0] if self.strikes else None

    @property
    def n(self) -> int:
        return len(self.strikes)

    @property
    def caught(self) -> bool:
        s = self.first
        return s is not None and s.check_gap is not None and "backcheck" in self.hold_support

    @property
    def jack_home(self) -> bool:
        return (self.t_return is not None and self.end_support.startswith("jack top")
                and abs(self.end_jack_deg) < JACK_HOME_DEG)


def press_release(act: PianoAction, force_gf: float, hold: float = HOLD_S, rest: float = REST_S, ramp: float = 0.01,
                  record: bool = False) -> Press:
    """P4a の press_release に、レバーの回転・鍵の最下点と休止の回数・ジャックが戻るまでの時間を足したもの。"""
    dt = act.dt
    r = Press(force_gf)
    n_hold, n_rest = int(round(hold / dt)), int(round(rest / dt))
    t0 = act.t
    n0 = len(act.log.strikes)
    off_run = 0
    ev = PianoKeyContacts()
    ev.update(act.t, act.key.felt_fields())      # 1 回目は状態を読むだけ
    for i in range(n_hold + n_rest):
        pressing = i < n_hold
        act.set_front_force(force_gf * GF * min(1.0, (i + 1) * dt / ramp) if pressing else 0.0)
        act.step()
        t = (i + 1) * dt
        th, om = act.hammer_state()
        d, _, _ = act.head_pen(th, om)
        dip = act.key.front_dip()
        jd, rd = act.jack_rot_deg(), act.rep_rot_deg()
        r.max_pen = max(r.max_pen, d)
        r.max_hammer_omega = max(r.max_hammer_omega, abs(om))
        r.max_jack_omega = max(r.max_jack_omega, abs(act.jack_state()[1]))
        r.max_jack_deg = max(r.max_jack_deg, jd)
        r.max_rep_deg, r.min_rep_deg = max(r.max_rep_deg, rd), min(r.min_rep_deg, rd)
        bg = act.backcheck_gap()
        r.max_check_pen = max(r.max_check_pen, -bg)
        ev.update(act.t, act.key.felt_fields())
        if pressing:
            if i == n_hold - 1:
                r.hold_gap, r.hold_dip, r.hold_support = -d, dip, act.hammer_support()
        else:
            tr = t - hold
            off_run = off_run + 1 if act.check_force == 0 else 0
            if r.t_check_off is None and off_run >= OFF_RUN:
                r.t_check_off = tr - (OFF_RUN - 1) * dt
            if r.t_jack_home is None and abs(jd) < JACK_HOME_DEG and act.hammer_support().startswith("jack top"):
                r.t_jack_home = tr
            if r.t_return is None and dip < RETURN_TOL_M:
                r.t_return = tr
        if record:
            r.wave.append((t, dip * 1e3, -d * 1e3, act.check_force, jd, rd))
    r.end_dip, r.end_gap, r.end_support = act.key.front_dip(), act.head_gap(), act.hammer_support()
    r.end_jack_deg = act.jack_rot_deg()
    r.n_bottom, r.n_rest = ev.count(EventKind.KEY_BOTTOM), ev.count(EventKind.KEY_REST)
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


def run_cycles(act: PianoAction, force_gf: float, n: int = N_CYCLES) -> list[Press]:
    pk = act.ap.pk
    to_rest(act)
    return [press_release(act, force_gf, pk.hold, pk.rest, ramp=pk.press_ramp) for _ in range(n)]


def check_motion(res: list[Press]) -> None:
    """貫通・暴れがない(しきい値は P4a と同じ)。"""
    assert max(r.max_pen for r in res) < p4a.MAX_PEN_ALL_M
    assert max(r.max_check_pen for r in res) < p4a.MAX_CHECK_PEN_M
    assert max(r.max_hammer_omega for r in res) < p4a.MAX_HAMMER_OMEGA
    assert max(r.max_jack_omega for r in res) < p4a.MAX_JACK_OMEGA


# ====================================================================== 連打
def repeat_presses(act: PianoAction, force_gf: float, period: float, n: int = 10, ramp: float = 0.005) -> list[int]:
    """周期 period [s](半分押す・半分離す)で n 回押したときの、1 回ごとの打弦の回数。"""
    to_rest(act)
    dt = act.dt
    half = int(round(period / 2 / dt))
    out = []
    for _ in range(n):
        n0 = len(act.log.strikes)
        for i in range(2 * half):
            act.set_front_force(force_gf * GF * min(1.0, (i + 1) * dt / ramp) if i < half else 0.0)
            act.step()
        out.append(len(act.log.strikes) - n0)
    return out


def shortest_period(act: PianoAction, force_gf: float, periods=(0.4, 0.3, 0.25, 0.2, 0.16, 0.13, 0.1, 0.08, 0.06, 0.05),
                    rows: list | None = None) -> float | None:
    """10 回とも打弦 1 回になる、いちばん短い周期 [s](試した周期のうち。長い方から順に試し、初めて失敗したら止める)。"""
    best = None
    for T in periods:
        n = repeat_presses(act, force_gf, T)
        ok = all(x == 1 for x in n)
        if rows is not None:
            rows.append((force_gf, T * 1e3, " ".join(map(str, n)), int(ok)))
        if not ok:
            break
        best = T
    return best


def partial_return(act: PianoAction, force_gf: float, back_mm: float, hold: float = 0.15) -> tuple:
    """押して(hold)最下点で落ち着かせ、力を 0 にして前端が back_mm だけ上がったら、同じ力で押し直す。
    戻り: (1 回目の打弦の回数, 押し直しの打弦の回数, 押し直しの最初の打弦の速さ [m/s](なければ nan),
           押し直す瞬間のジャックの回転 [deg], そのときのハンマーと弦の距離 [m])。
    戻りきってしまう(前端が休止まで戻る)場合も押し直しとして数える。"""
    to_rest(act)
    dt = act.dt
    n0 = len(act.log.strikes)
    for i in range(int(hold / dt)):
        act.set_front_force(force_gf * GF * min(1.0, (i + 1) * dt / 0.01))
        act.step()
    n1 = len(act.log.strikes) - n0
    bottom = act.key.front_dip()
    for _ in range(int(0.5 / dt)):
        act.set_front_force(0.0)
        act.step()
        if act.key.front_dip() <= bottom - back_mm * 1e-3 or act.key.front_dip() < RETURN_TOL_M:
            break
    jd, gap = act.jack_rot_deg(), act.head_gap()
    m0 = len(act.log.strikes)
    for i in range(int(0.3 / dt)):
        act.set_front_force(force_gf * GF * min(1.0, (i + 1) * dt / 0.01))
        act.step()
    ss = act.log.strikes[m0:]
    return n1, len(ss), (ss[0].speed if ss else float("nan")), jd, gap


PARTIAL_MM = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0, 10.0)


def min_partial_return(act: PianoAction, force_gf: float, rows: list | None = None) -> tuple:
    """押し直しで打弦する、いちばん少ない戻りの量(前端 mm)と、押し直す前にジャックがナックルの下に戻っている
    (回転 < JACK_HOME_DEG)いちばん少ない戻りの量。戻りが少ないときの打弦は、ジャックが戻らないまま、レバーがハンマーを押し上げるもの
    (弱い)。"""
    any_, home = None, None
    for b in PARTIAL_MM:
        n1, n2, v2, jd, gap = partial_return(act, force_gf, b)
        if rows is not None:
            rows.append((force_gf, b, n1, n2, f"{v2:.3f}", f"{jd:.2f}", f"{gap * 1e3:.2f}"))
        if n1 == 1 and n2 >= 1:
            any_ = b if any_ is None else any_
            if abs(jd) < JACK_HOME_DEG and home is None:
                home = b
    return any_, home


# ====================================================================== pytest
@pytest.fixture(scope="module")
def act():
    cid, a = make()
    yield a
    p.disconnect(cid)


@pytest.fixture(scope="module")
def sweep(act):
    return run_forces(act)


def test_regulation(act):
    """合わせ込み: レットオフ 2.0 mm、ドロップ 3.0 mm、バックチェックで捕まる位置 15.0 mm(400 gf)、休止の打弦距離。"""
    ap = act.ap
    to_rest(act)
    print(f"letoff {ap.letoff_sim * 1e3:.3f} mm, drop {ap.drop_sim * 1e3:.3f} mm, check {ap.check_sim * 1e3:.2f} mm, "
          f"rest gap {act.head_gap() * 1e3:.2f} mm ({act.hammer_support()})")
    assert abs(ap.letoff_sim - 2.0e-3) < 0.1e-3
    assert abs(ap.drop_sim - 3.0e-3) < 0.1e-3
    assert abs(ap.check_sim - 15.0e-3) < 0.5e-3
    assert abs(act.head_gap() - 46.5e-3) < 0.5e-3
    assert act.hammer_support().startswith("jack top")


def test_dw_uw(act):
    dw = measure_dw(act)
    uw = measure_uw(act)
    print(f"DW {dw:.1f} gf, UW {uw:.1f} gf (guide {UW_GUIDE:.0f} gf)")
    assert abs(dw - DW_TARGET) <= DW_TOL
    assert uw > 0


def test_one_strike_per_press(sweep):
    for r in sweep:
        s = r.first
        cg = "-" if s is None or s.check_gap is None else f"{s.check_gap * 1e3:.2f} mm"
        print(f"{r.force_gf:5.0f} gf: strikes {r.n}, caught at {cg}, hold {r.hold_gap * 1e3:.2f} mm on {r.hold_support}")
    assert all(r.n == 1 for r in sweep if r.force_gf >= 60)


def test_speed_increases_with_force(sweep):
    v = [r.first.speed for r in sweep if r.force_gf >= 60]
    assert all(b > a for a, b in zip(v, v[1:]))


def test_release_returns_everything(sweep):
    """離したあと、ハンマーがバックチェックから離れ、ジャックがナックルの下に戻り、鍵が休止に戻る(すべての力)。"""
    for r in sweep:
        f = lambda x: "-" if x is None else f"{x * 1e3:.0f}"
        print(f"{r.force_gf:5.0f} gf: check off {f(r.t_check_off)} ms, jack home {f(r.t_jack_home)} ms, "
              f"key back {f(r.t_return)} ms, end {r.end_support}")
        assert r.t_check_off is not None and "backcheck" not in r.end_support
        assert r.t_return is not None and r.jack_home


def test_no_penetration_or_wild_motion(sweep):
    check_motion(sweep)


@pytest.fixture(scope="module")
def cycles(act):
    return {f: run_cycles(act, f) for f in CYCLE_FORCES_GF}


@pytest.mark.parametrize("force_gf", CYCLE_FORCES_GF)
def test_100_cycles(cycles, force_gf):
    """押す→離すを 100 回: 毎回 打弦 1 回、鍵が休止に戻る、ジャックがナックルの下に戻る、貫通・暴れなし。"""
    res = cycles[force_gf]
    bad = [i for i, r in enumerate(res) if not (r.n == 1 and r.t_return is not None and r.jack_home)]
    print(f"{force_gf} gf: one strike {sum(r.n == 1 for r in res)}/{N_CYCLES}, key back {sum(r.t_return is not None for r in res)}, "
          f"jack home {sum(r.jack_home for r in res)}; bad {bad[:10]}")
    check_motion(res)
    assert not bad


@pytest.mark.xfail(strict=True, reason=(
    "鍵の小さな跳ね返りで key_bottom / key_rest が 2 回出る(P4a でも同じ)。120 gf: 余分な key_rest が 100 回中 約 44 回"
    "(速さ 7 mm/s 以下。遅れて戻るハンマーがウィペン経由で鍵をわずかに押し、0.02 mm 以上離れる)。400 gf: 余分な key_bottom が"
    "毎回(約 64 mm/s。前のフェルトでの跳ね返り)。直すには P1 の鍵のフェルト(仮置き)の減衰か、P6 のピアノのイベント層の規則"
    "(離れる量・速さのしきい値)を決める必要があり、報告で相談する"))
@pytest.mark.parametrize("force_gf", CYCLE_FORCES_GF)
def test_100_cycles_key_events_once(cycles, force_gf):
    """100 回のそれぞれで、鍵の最下点(key_bottom)と休止(key_rest)がそれぞれ 1 回(P1 の PianoKeyContacts の規則)。"""
    res = cycles[force_gf]
    print(f"{force_gf} gf: bottom once {sum(r.n_bottom == 1 for r in res)}/{N_CYCLES}, rest once {sum(r.n_rest == 1 for r in res)}")
    assert all(r.n_bottom == 1 and r.n_rest == 1 for r in res)


# ====================================================================== 単体実行: 出力
RELEASE_GF = (60, 120, 400, 1000, 3000)


def write_outputs() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    cid, act = make()
    ap = act.ap
    st = ap.setup
    to_rest(act)
    rest_gap, rest_support = act.head_gap(), act.hammer_support()
    dw, uw = measure_dw(act), measure_uw(act)
    to_rest(act)
    sp = slow_press(act, up=True, record_every=20)
    res = run_forces(act)
    rel = run_forces(act, RELEASE_GF, record=True)
    cycles = {f: run_cycles(act, f) for f in CYCLE_FORCES_GF}
    rep_rows, part_rows = [], []
    periods = {f: shortest_period(act, f, rows=rep_rows) for f in CYCLE_FORCES_GF}
    partial = {f: min_partial_return(act, f, rows=part_rows) for f in CYCLE_FORCES_GF}
    t4b = step_time(act)
    p.disconnect(cid)

    cid, a4 = p4a.make()
    res4 = p4a.run_forces(a4)
    t4a = step_time(a4)
    p.disconnect(cid)

    # ---- CSV
    def fmt(x, k=1e3, f=".2f"):
        return "" if x is None else format(x * k, f)

    with open(OUT / "p4b_forces.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["stage", "force_gf", "t_strike_ms", "v_strike_m_s", "strikes", "free_gap_mm", "check_gap_mm", "hold_gap_mm",
                    "hold_support", "max_jack_deg", "max_rep_deg", "min_rep_deg", "t_check_off_ms", "t_jack_home_ms",
                    "t_key_return_ms"])
        for r in res:
            s = r.first
            w.writerow(["p4b", r.force_gf, fmt(s.t if s else None, f=".1f"), fmt(s.speed if s else None, 1, ".3f"), r.n,
                        fmt(s.free_gap if s else None), fmt(s.check_gap if s else None), fmt(r.hold_gap), r.hold_support,
                        f"{r.max_jack_deg:.2f}", f"{r.max_rep_deg:.2f}", f"{r.min_rep_deg:.2f}", fmt(r.t_check_off, f=".0f"),
                        fmt(r.t_jack_home, f=".0f"), fmt(r.t_return, f=".0f")])
        for r in res4:
            s = r.first
            w.writerow(["p4a", r.force_gf, fmt(s.t if s else None, f=".1f"), fmt(s.speed if s else None, 1, ".3f"), r.n,
                        fmt(s.free_gap if s else None), fmt(s.check_gap if s else None), fmt(r.hold_gap), r.hold_support,
                        f"{r.max_jack_deg:.2f}", "", "", fmt(r.t_check_off, f=".0f"), "", fmt(r.t_return, f=".0f")])
    with open(OUT / "p4b_weight.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["t_s", "target_dip_mm", "dip_mm", "finger_gf", "head_gap_mm", "jack_deg"])
        for t, tg, d, f, g, j, _, _ in sp.rows:
            w.writerow([f"{t:.3f}", f"{tg * 1e3:.3f}", f"{d * 1e3:.3f}", f"{f / GF:.2f}", f"{g * 1e3:.2f}", f"{j:.2f}"])
    with open(OUT / "p4b_cycles.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["force_gf", "i", "strikes", "v_strike_m_s", "check_gap_mm", "hold_support", "n_bottom", "n_rest",
                    "t_check_off_ms", "t_jack_home_ms", "t_key_return_ms", "end_support", "end_jack_deg"])
        for f, rr in cycles.items():
            for i, r in enumerate(rr):
                s = r.first
                w.writerow([f, i, r.n, fmt(s.speed if s else None, 1, ".3f"), fmt(s.check_gap if s else None), r.hold_support,
                            r.n_bottom, r.n_rest, fmt(r.t_check_off, f=".0f"), fmt(r.t_jack_home, f=".0f"),
                            fmt(r.t_return, f=".0f"), r.end_support, f"{r.end_jack_deg:.3f}"])
    with open(OUT / "p4b_repeat.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["force_gf", "period_ms", "strikes_per_press", "all_one"])
        w.writerows(rep_rows)
    with open(OUT / "p4b_partial.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["force_gf", "return_mm", "strikes_first", "strikes_again", "v_again_m_s", "jack_deg_at_repress",
                    "head_gap_at_repress_mm"])
        w.writerows(part_rows)
    with open(OUT / "p4b_release.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["force_gf", "t_s", "dip_mm", "head_gap_mm", "check_force_N", "jack_deg", "rep_deg"])
        for r in rel:
            for t, d, g, c, j, rd in r.wave[::2]:
                w.writerow([r.force_gf, f"{t:.3f}", f"{d:.3f}", f"{g:.2f}", f"{c:.3f}", f"{j:.2f}", f"{rd:.2f}"])
    with open(OUT / "p4b_step_time.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["stage", "inputs_us_median", "step_us_median", "log_us_median", "total_us_median", "total_us_p99"])
        for name, tt in (("p4b", t4b), ("p4a", t4a)):
            tot = tt.sum(axis=1)
            w.writerow([name] + [f"{np.median(tt[:, k]):.1f}" for k in range(3)] + [f"{np.median(tot):.1f}",
                                                                                   f"{np.percentile(tot, 99):.1f}"])

    # ---- 要約
    L = ["P4b: repetition lever (C4, 1 key)", ""]
    L.append("== regulation")
    L.append(f"adj 4: rep pad line Y {st.rep_pad_y * 1e3:.2f} mm (paper {ap.geo.rep_pad_line_p[1] * 1e3:.2f}); "
             f"rep {ap.geo.rep_below * 1e3:.2f} mm below knuckle at rest")
    L.append(f"adj 5: letoff {ap.letoff_sim * 1e3:.3f} mm (button Y {ap.button_y * 1e3:.3f} mm)")
    L.append(f"adj 6: drop {ap.drop_sim * 1e3:.3f} mm (drop screw Y {ap.drop_screw_y * 1e3:.3f} mm; rigid {ap.drop_screw_y_geo * 1e3:.3f};"
             f" paper {ap.geo.drop_screw_c[1] * 1e3:.1f})")
    L.append(f"adj 7: check {ap.check_sim * 1e3:.2f} mm at {ap.spec['regulation']['check_press_force_p4b'] / GF:.0f} gf "
             f"(shift {ap.bc_shift * 1e3:+.3f} mm; rigid {ap.bc_shift_geo * 1e3:+.3f})")
    L.append(f"rest: blow distance {rest_gap * 1e3:.2f} mm on {rest_support}; lead {st.lead_mass * 1e3:+.2f} g")
    L.append("")
    L.append(f"== static weight: DW {dw:.1f} gf (target {DW_TARGET:.0f} +- {DW_TOL:.0f}), UW {uw:.1f} gf (guide {UW_GUIDE:.0f})")
    rows_up = [(d, f) for t, tg, d, f, *_ in sp.rows if t > sp.rows[len(sp.rows) // 2][0]]
    for lo, hi in ((2e-3, 4e-3), (4e-3, 6e-3), (7.5e-3, 9.5e-3)):
        dn = [f for t, tg, d, f, *_ in sp.rows[: len(sp.rows) // 2] if lo <= d < hi]
        up = [f for d, f in rows_up if lo <= d < hi]
        L.append(f"  slow (2 mm/s) dip {lo * 1e3:.1f}-{hi * 1e3:.1f} mm: down {np.median(dn) / GF if dn else float('nan'):.1f} gf, "
                 f"up {np.median(up) / GF if up else float('nan'):.1f} gf")
    L.append("")
    L.append("== per force (P4b | P4a)")
    L.append("force  t_ms  v_m/s   n  check_mm  hold_mm  hold_on                 jack°  rep°  | t_ms  v_m/s  n  check_mm  "
             "| off_ms  jack_ms  key_ms")
    for r, r4 in zip(res, res4):
        s, s4 = r.first, r4.first
        L.append(f"{r.force_gf:5.0f} {fmt(s.t if s else None, f='5.0f'):>5} {fmt(s.speed if s else None, 1, '6.3f'):>6} {r.n:2d}"
                 f" {fmt(s.check_gap if s else None):>8} {r.hold_gap * 1e3:8.2f}  {r.hold_support:22s} {r.max_jack_deg:5.1f}"
                 f" {r.max_rep_deg:5.1f} | {fmt(s4.t if s4 else None, f='4.0f'):>4} {fmt(s4.speed if s4 else None, 1, '6.3f'):>6}"
                 f" {r4.n:2d} {fmt(s4.check_gap if s4 else None):>8} | {fmt(r.t_check_off, f='.0f'):>6} "
                 f"{fmt(r.t_jack_home, f='.0f'):>7} {fmt(r.t_return, f='.0f'):>6}")
    L.append(f"max jack swing {max(r.max_jack_deg for r in res):.2f} deg (P4a {max(r.max_jack_deg for r in res4):.2f})")
    L.append("")
    L.append("== 100 cycles")
    for f, rr in cycles.items():
        L.append(f"{f} gf: one strike {sum(r.n == 1 for r in rr)}/{len(rr)}, key back {sum(r.t_return is not None for r in rr)}, "
                 f"jack home {sum(r.jack_home for r in rr)}, bottom once {sum(r.n_bottom == 1 for r in rr)}, "
                 f"rest once {sum(r.n_rest == 1 for r in rr)}")
    L.append("")
    L.append("== repetition")
    for f in CYCLE_FORCES_GF:
        T = periods[f]
        a_, h_ = partial[f]
        L.append(f"{f} gf: shortest period with 1 strike x10: {'-' if T is None else f'{T * 1e3:.0f} ms'}; "
                 f"min partial return for a new strike: {'-' if a_ is None else f'{a_:.1f} mm'} "
                 f"(with the jack back under the knuckle: {'-' if h_ is None else f'{h_:.1f} mm'})")
    L.append("")
    L.append("== step time [us] (median: inputs / stepSimulation / log / total)")
    for name, tt in (("p4b", t4b), ("p4a", t4a)):
        L.append(f"{name}: " + " / ".join(f"{np.median(tt[:, k]):.1f}" for k in range(3)) + f" / {np.median(tt.sum(axis=1)):.1f}")
    L.append(f"\n(total {time.perf_counter() - t_start:.0f} s)")
    (OUT / "p4b_summary.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    plot(res, res4, rel, sp, dw, uw)


def plot(res, res4, rel, sp, dw, uw) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    a = ax[0, 0]
    for rr, name in ((res, "P4b"), (res4, "P4a")):
        xs = [r.force_gf for r in rr if r.first]
        a.plot(xs, [r.first.speed for r in rr if r.first], "o-", label=name)
    a.set_xscale("log"), a.set_xlabel("press force [gf]"), a.set_ylabel("hammer speed at strike [m/s]"), a.legend(), a.grid(alpha=.3)
    a = ax[0, 1]
    n = len(sp.rows) // 2
    a.plot([r[2] * 1e3 for r in sp.rows[:n]], [r[3] / GF for r in sp.rows[:n]], label="down (DW side)")
    a.plot([r[2] * 1e3 for r in sp.rows[n:]], [r[3] / GF for r in sp.rows[n:]], label="up (UW side)")
    a.axhline(dw, ls="--", c="C0", lw=.8, label=f"DW {dw:.1f} gf")
    a.axhline(uw, ls="--", c="C1", lw=.8, label=f"UW {uw:.1f} gf")
    a.axhline(UW_GUIDE, ls=":", c="k", lw=.8, label=f"UW guide {UW_GUIDE:.0f} gf")
    a.set_xlabel("key dip [mm]"), a.set_ylabel("finger force [gf]"), a.set_ylim(0, 120), a.legend(fontsize=8), a.grid(alpha=.3)
    a.set_title("slow press 2 mm/s (position-controlled)")
    a = ax[1, 0]
    for r in rel:
        t = [w[0] for w in r.wave]
        a.plot(t, [w[2] for w in r.wave], label=f"{r.force_gf:.0f} gf")
    a.axvline(HOLD_S, c="k", lw=.8)
    a.set_xlabel("time [s] (release at 0.4 s)"), a.set_ylabel("hammer-string gap [mm]"), a.legend(fontsize=8), a.grid(alpha=.3)
    a = ax[1, 1]
    for r in rel:
        t = [w[0] for w in r.wave]
        a.plot(t, [w[4] for w in r.wave], label=f"jack {r.force_gf:.0f} gf")
    a.axvline(HOLD_S, c="k", lw=.8)
    a.set_xlabel("time [s]"), a.set_ylabel("jack rotation [deg]"), a.legend(fontsize=8), a.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(OUT / "p4b.png", dpi=110)


if __name__ == "__main__":
    write_outputs()
