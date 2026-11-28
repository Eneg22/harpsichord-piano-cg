"""P1 ヘッドレステスト: ピアノの鍵(1鍵、C4)。ハンマーなし。

pytest:    .venv/bin/python -m pytest tests/test_piano_key_p1.py -s
単体実行:  .venv/bin/python tests/test_piano_key_p1.py      (数値の要約 + 計算時間の比較。CSV とグラフを書く)
出力:      tests/output/p1/
  p1_weights.csv     静的な DW / UW(力をゆっくり変えたときの時刻・力・沈み)
  p1_forces.csv      押す力ごとの、最下点に着くまでの時間・速さ・食い込み・戻り時間
  p1_waveforms.csv   押す力ごとの、時間と角度・沈みの波形
  p1_cycles.csv      押す→離すを 100 回: 1 回ごとの時間・速さ・沈み・戻り時間
  p1_step_time.csv   1 ステップの計算時間(ピアノ 1 鍵とハプシコード 1 鍵・13 鍵)
  p1.png             グラフ(押す力と最下点での速さ、時間と角度、戻り時間のばらつき)

自動判定(P1 の指示): DW 50 ± 3 gf、UW 22 ± 3 gf、中くらいの力(120 gf)での沈み 10.0 ± 0.3 mm、
  100 回で引っかかり・貫通・暴れがなく、key_bottom / key_rest がそれぞれ 100 回。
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
from src.events.piano_key_events import PianoKeyContacts  # noqa: E402
from src.events.types import EventKind  # noqa: E402
from src.physics.piano.key import PianoKey, build_piano_key  # noqa: E402
from src.physics.units import GRAVITY_STD  # noqa: E402

OUT = Path(__file__).resolve().parent / "output" / "p1"
GF = GRAVITY_STD * 1e-3

FORCES_GF = (60, 80, 120, 200, 400)
N_CYCLES = 100
RAMP_GF_PER_S = 2.0          # 静的な DW / UW を測るときの力の変え方(ゆっくり。速すぎると慣性の分だけ大きく出る)
MOVE_M = 0.5e-3              # 「動き出した」とみなす前端の動き(フェルトの縮みの戻り 0.05 mm 程度より十分大きく)
RETURN_TOL_M = 0.2e-3        # 前端の沈みがこれ未満になったら「休止位置に戻った」(沈み 10 mm の 2%。H1 と同じ割合)

# 判定のしきい値
DW_TARGET, UW_TARGET, WEIGHT_TOL = 50.0, 22.0, 3.0   # [gf]
DIP_TARGET_MM, DIP_TOL_MM = 10.0, 0.3
MAX_FRONT_SPEED = 3.0        # [m/s] 暴れの目安(400 gf でも約 1.1 m/s)
STOP_MARGIN_RAD = 1e-4       # 硬いストッパー(ジョイントの可動範囲)にこれ以上近づいたら「貫通」とみなす
REST_DRIFT_MM = 0.1          # 休止位置のずれの上限(摩擦で止まる位置が少しずれる分を許す)


def make() -> tuple[int, PianoKey]:
    cid = p.connect(p.DIRECT)
    key, _, _ = build_piano_key(cid)
    key.settle()
    return cid, key


# ====================================================================== 静的な DW / UW
def measure_dw(key: PianoKey, rows: list | None = None) -> float:
    """休止位置から前端の力を 0 からゆっくり増やし、前端が MOVE_M 動いたときの力 [gf]。"""
    dt = key.sim.time_step
    key.reset_to_rest()
    key.settle(0.1)
    f, t = 0.0, 0.0
    while key.front_dip() < MOVE_M:
        f += RAMP_GF_PER_S * dt
        key.set_front_force(f * GF)
        key.step()
        t += dt
        if rows is not None and round(t / dt) % 20 == 0:
            rows.append(("DW", t, f, key.front_dip() * 1e3))
        if f > 200:
            raise RuntimeError("DW: 動かない")
    return f


def measure_uw(key: PianoKey, rows: list | None = None, start_gf: float = 60.0) -> float:
    """最下点まで押してから、力を start_gf からゆっくり減らし、前端がフロントレールから MOVE_M 上がったときの力 [gf]。"""
    dt = key.sim.time_step
    kp = key.kp
    key.reset_to_rest()
    key.settle(0.1)
    for _ in range(int(0.5 / dt)):           # 120 gf で押して最下点に置く
        key.set_front_force(120 * GF)
        key.step()
    for _ in range(int(0.3 / dt)):           # start_gf にして落ち着かせる(DW より大きいので最下点のまま)
        key.set_front_force(start_gf * GF)
        key.step()
    f, t = start_gf, 0.0
    while key.front_dip() > kp.felt_touch_dip - MOVE_M:
        f -= RAMP_GF_PER_S * dt
        key.set_front_force(max(0.0, f) * GF)
        key.step()
        t += dt
        if rows is not None and round(t / dt) % 20 == 0:
            rows.append(("UW", t, f, key.front_dip() * 1e3))
        if f < -50:
            raise RuntimeError("UW: 上がらない")
    return f


# ====================================================================== 押す → 離す
@dataclass
class PressResult:
    force_gf: float
    t_bottom: float | None = None       # 押し始めてから key_bottom まで [s]
    v_bottom: float | None = None       # key_bottom の speed_mm_s / 1e3 [m/s]
    max_dip: float = 0.0                # 押している間の最大の沈み [m]
    hold_dip: float = 0.0               # 離す直前の沈み(止まったときの沈み)[m]
    t_rest_event: float | None = None   # 離してから key_rest まで [s]
    t_return: float | None = None       # 離してから沈みが RETURN_TOL_M 未満になるまで [s]
    v_rest: float | None = None         # key_rest の speed_mm_s / 1e3 [m/s]
    end_dip: float = 0.0                # 休止の終わりの沈み [m]
    min_dip: float = 0.0                # 休止中の最小の沈み(負 = 休止より上 = 後端がバックレールに食い込む)[m]
    max_angle: float = -1.0
    min_angle: float = 1.0
    max_speed: float = 0.0              # 前端の速さの最大 [m/s]
    n_bottom: int = 0
    n_rest: int = 0
    wave: list = field(default_factory=list)   # (t, 角度, 沈み, 力)


def press_release(key: PianoKey, ev: PianoKeyContacts, force_gf: float, hold: float, rest: float,
                  t0: float = 0.0, ramp: float = 0.01, record: bool = False) -> PressResult:
    dt = key.sim.time_step
    r = PressResult(force_gf)
    n_hold, n_rest = int(round(hold / dt)), int(round(rest / dt))
    nb0, nr0 = ev.count(EventKind.KEY_BOTTOM), ev.count(EventKind.KEY_REST)
    for i in range(n_hold + n_rest):
        pressing = i < n_hold
        f = force_gf * GF * min(1.0, (i + 1) * dt / ramp) if pressing else 0.0
        key.set_front_force(f)
        key.step()
        t = (i + 1) * dt
        for e in ev.update(t0 + t, key.felt_fields()):
            if e.kind == EventKind.KEY_BOTTOM and r.t_bottom is None and pressing:
                r.t_bottom, r.v_bottom = t, e.data["speed_mm_s"] / 1e3
            elif e.kind == EventKind.KEY_REST and r.t_rest_event is None and not pressing:
                r.t_rest_event, r.v_rest = t - hold, e.data["speed_mm_s"] / 1e3
        ang, _ = key.joint_state()
        d = key.front_dip()
        r.max_angle, r.min_angle = max(r.max_angle, ang), min(r.min_angle, ang)
        r.max_speed = max(r.max_speed, abs(key.front_speed()))
        if pressing:
            r.max_dip = max(r.max_dip, d)
            r.hold_dip = d
        else:
            if r.t_return is None and d < RETURN_TOL_M:
                r.t_return = t - hold
            r.min_dip = min(r.min_dip, d)
            r.end_dip = d
        if record:
            r.wave.append((t, ang, d, f / GF))
    r.n_bottom = ev.count(EventKind.KEY_BOTTOM) - nb0
    r.n_rest = ev.count(EventKind.KEY_REST) - nr0
    return r


def run_forces(key: PianoKey) -> list[PressResult]:
    out = []
    for f in FORCES_GF:
        key.reset_to_rest()
        key.settle(0.1)
        ev = PianoKeyContacts()
        ev.update(0.0, key.felt_fields())   # 1 回目は状態を読むだけ
        out.append(press_release(key, ev, f, hold=0.4, rest=0.4, record=True))
    return out


def run_cycles(key: PianoKey) -> tuple[list[PressResult], PianoKeyContacts, np.ndarray]:
    """押す→離すを 100 回(中くらいの力)。計算時間(力を与える + stepSimulation、イベント)も測る。"""
    pk = key.pk
    key.reset_to_rest()
    key.settle(0.1)
    ev = PianoKeyContacts()
    ev.update(0.0, key.felt_fields())
    res = []
    period = pk.hold + pk.rest
    for c in range(N_CYCLES):
        res.append(press_release(key, ev, pk.press_force / GF, pk.hold, pk.rest, t0=c * period, ramp=pk.press_ramp))
    return res, ev, step_time(key)


def step_time(key: PianoKey, seconds: float = 2.0) -> np.ndarray:
    """1 ステップの内訳 [µs]: (力を与える, stepSimulation, イベント)。押す→離すを繰り返しながら測る。"""
    dt, cid = key.sim.time_step, key.cid
    ev = PianoKeyContacts()
    rows = []
    for i in range(int(seconds / dt)):
        t = i * dt
        key.set_front_force(key.pk.press_force if t % 0.5 < 0.25 else 0.0)
        t0 = time.perf_counter()
        key.apply_inputs()
        t1 = time.perf_counter()
        p.stepSimulation(physicsClientId=cid)
        t2 = time.perf_counter()
        ev.update(t, key.felt_fields())
        t3 = time.perf_counter()
        rows.append((t1 - t0, t2 - t1, t3 - t2))
    return np.array(rows) * 1e6


# ====================================================================== pytest
@pytest.fixture(scope="module")
def key():
    cid, k = make()
    yield k
    p.disconnect(cid)


@pytest.mark.smoke
def test_down_weight(key):
    dw = measure_dw(key)
    print(f"DW = {dw:.2f} gf")
    assert abs(dw - DW_TARGET) <= WEIGHT_TOL


def test_up_weight(key):
    uw = measure_uw(key)
    print(f"UW = {uw:.2f} gf")
    assert abs(uw - UW_TARGET) <= WEIGHT_TOL


def test_dip_medium_force(key):
    key.reset_to_rest()
    key.settle(0.1)
    ev = PianoKeyContacts()
    ev.update(0.0, key.felt_fields())
    r = press_release(key, ev, key.pk.press_force / GF, hold=0.5, rest=0.4)
    print(f"dip at {key.pk.press_force / GF:.0f} gf = {r.hold_dip * 1e3:.3f} mm")
    assert abs(r.hold_dip * 1e3 - DIP_TARGET_MM) <= DIP_TOL_MM


@pytest.mark.slow
def test_100_cycles(key):
    res, ev, _ = run_cycles(key)
    kp = key.kp
    n_b, n_r = ev.count(EventKind.KEY_BOTTOM), ev.count(EventKind.KEY_REST)
    print(f"key_bottom {n_b}/{N_CYCLES}, key_rest {n_r}/{N_CYCLES}")
    assert n_b == N_CYCLES and n_r == N_CYCLES
    assert all(r.n_bottom == 1 and r.n_rest == 1 for r in res)                     # 1 回の打鍵で 1 回ずつ
    # 引っかかり: 毎回最下点まで行き、毎回休止位置に戻る
    assert all(abs(r.hold_dip * 1e3 - DIP_TARGET_MM) <= DIP_TOL_MM for r in res)
    assert all(r.t_return is not None for r in res)
    assert max(abs(r.end_dip) for r in res) * 1e3 < REST_DRIFT_MM
    # 貫通: 硬いストッパー(フェルトの外側の予備)に届かない
    assert max(r.max_angle for r in res) < kp.bottom_angle - STOP_MARGIN_RAD
    assert min(r.min_angle for r in res) > kp.rest_limit_angle + STOP_MARGIN_RAD
    # 暴れ
    assert max(r.max_speed for r in res) < MAX_FRONT_SPEED


def test_speed_increases_with_force(key):
    """判定は指示にないが、P2 以降の前提(強く押すほど速い)なので確かめておく。"""
    res = run_forces(key)
    v = [r.v_bottom for r in res]
    assert all(x is not None for x in v) and all(b > a for a, b in zip(v, v[1:]))


# ====================================================================== 単体実行: 出力
def write_outputs() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cid, key = make()
    kp, pk = key.kp, key.pk
    w_rows: list = []
    dw = measure_dw(key, w_rows)
    uw = measure_uw(key, w_rows)
    forces = run_forces(key)
    cycles, ev, st = run_cycles(key)
    p.disconnect(cid)

    with open(OUT / "p1_weights.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["phase", "t_s", "force_gf", "front_dip_mm"])
        w.writerows([(a, f"{b:.3f}", f"{c:.3f}", f"{d:.4f}") for a, b, c, d in w_rows])
    with open(OUT / "p1_forces.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["force_gf", "t_bottom_ms", "v_bottom_mm_s", "max_dip_mm", "max_into_felt_mm", "hold_dip_mm",
                    "hold_into_felt_mm", "t_key_rest_ms", "t_return_ms", "v_rest_mm_s", "min_dip_after_mm"])
        for r in forces:
            w.writerow([r.force_gf, f"{r.t_bottom * 1e3:.0f}", f"{r.v_bottom * 1e3:.0f}", f"{r.max_dip * 1e3:.3f}",
                        f"{(r.max_dip - kp.felt_touch_dip) * 1e3:.3f}", f"{r.hold_dip * 1e3:.3f}",
                        f"{(r.hold_dip - kp.felt_touch_dip) * 1e3:.3f}", f"{r.t_rest_event * 1e3:.0f}",
                        f"{r.t_return * 1e3:.0f}", f"{r.v_rest * 1e3:.0f}", f"{r.min_dip * 1e3:.3f}"])
    with open(OUT / "p1_waveforms.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["force_gf", "t_s", "angle_deg", "front_dip_mm", "applied_gf"])
        for r in forces:
            for t, a, d, f in r.wave:
                w.writerow([r.force_gf, f"{t:.3f}", f"{math.degrees(a):.5f}", f"{d * 1e3:.4f}", f"{f:.2f}"])
    with open(OUT / "p1_cycles.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["cycle", "t_bottom_ms", "v_bottom_mm_s", "max_dip_mm", "hold_dip_mm", "t_key_rest_ms",
                    "t_return_ms", "end_dip_mm", "n_key_bottom", "n_key_rest"])
        for i, r in enumerate(cycles):
            w.writerow([i, f"{r.t_bottom * 1e3:.0f}", f"{r.v_bottom * 1e3:.1f}", f"{r.max_dip * 1e3:.4f}",
                        f"{r.hold_dip * 1e3:.4f}", f"{r.t_rest_event * 1e3:.0f}", f"{r.t_return * 1e3:.0f}",
                        f"{r.end_dip * 1e3:.4f}", r.n_bottom, r.n_rest])

    # 計算時間: ピアノ 1 鍵と、ハプシコード(tests/h6_step_time.py と同じ測り方)
    st_rows = [("piano 1 key (P1)", "press/release", *st.mean(axis=0), st.sum(axis=1).mean(),
                np.percentile(st.sum(axis=1), 99))]
    try:
        import h6_step_time as H
        hcid = p.connect(p.DIRECT)
        for name, kw in (("harpsichord 1 key", dict(n_keys=1)), ("harpsichord 13 keys", {})):
            for mode in ("idle", "chord"):
                m = H.measure(H.make(hcid, **kw), mode)
                st_rows.append((name, mode, m["apply_us"], m["step_us"], m["events_us"], m["total_us"],
                                m["total_p99_us"]))
        p.disconnect(hcid)
    except Exception as e:   # ハプシコードの測定に失敗してもピアノの出力は残す
        print(f"(harpsichord step time skipped: {e})")
    with open(OUT / "p1_step_time.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["case", "mode", "apply_us", "step_us", "events_us", "total_us", "total_p99_us"])
        w.writerows([(a, b, *(f"{x:.1f}" for x in rest)) for a, b, *rest in st_rows])

    plot(forces, cycles, kp)

    # 要約
    tr = np.array([r.t_return for r in cycles]) * 1e3
    te = np.array([r.t_rest_event for r in cycles]) * 1e3
    hd = np.array([r.hold_dip for r in cycles]) * 1e3
    ed = np.array([r.end_dip for r in cycles]) * 1e3
    L = [
        f"capstan weight (solved) {pk.bal.capstan_mass * 1e3:.2f} g at +{pk.bal.capstan_x * 1e3:.0f} mm; "
        f"friction torque (solved) {pk.bal.friction_torque * 1e3:.2f} N·mm (= {pk.bal.friction_force / GF:.1f} gf at front)",
        f"key wood {kp.key_mass * 1e3:.1f} g, I_pivot {kp.inertia_about_pivot() * 1e7:.0f} g·cm² "
        f"(equivalent mass at front {kp.inertia_about_pivot() / kp.pivot_from_front ** 2 * 1e3:.1f} g)",
        f"front rail touch dip (solved) {kp.felt_touch_dip * 1e3:.3f} mm",
        f"DW {dw:.2f} gf (target {DW_TARGET:.0f} ± {WEIGHT_TOL:.0f}), UW {uw:.2f} gf (target {UW_TARGET:.0f} ± {WEIGHT_TOL:.0f})",
        "force  t_bottom  v_bottom  max_dip(into felt)  hold_dip(into felt)  t_key_rest  t_return  v_rest",
    ]
    for r in forces:
        L.append(f"{r.force_gf:5.0f}  {r.t_bottom * 1e3:6.0f} ms {r.v_bottom * 1e3:6.0f} mm/s  "
                 f"{r.max_dip * 1e3:7.3f} ({(r.max_dip - kp.felt_touch_dip) * 1e3:.3f})  "
                 f"{r.hold_dip * 1e3:7.3f} ({(r.hold_dip - kp.felt_touch_dip) * 1e3:.3f})  "
                 f"{r.t_rest_event * 1e3:5.0f} ms  {r.t_return * 1e3:5.0f} ms  {r.v_rest * 1e3:4.0f} mm/s")
    L += [
        f"100 cycles @ {pk.press_force / GF:.0f} gf: key_bottom {ev.count(EventKind.KEY_BOTTOM)}, "
        f"key_rest {ev.count(EventKind.KEY_REST)}; hold dip {hd.min():.3f}..{hd.max():.3f} mm; "
        f"rest dip {ed.min():.4f}..{ed.max():.4f} mm",
        f"  return time (dip < {RETURN_TOL_M * 1e3:.1f} mm): mean {tr.mean():.1f} ms, min {tr.min():.0f}, max {tr.max():.0f}; "
        f"key_rest: mean {te.mean():.1f} ms, min {te.min():.0f}, max {te.max():.0f}",
        f"  max front speed {max(r.max_speed for r in cycles):.3f} m/s; max angle {math.degrees(max(r.max_angle for r in cycles)):.4f} deg "
        f"(hard stop {math.degrees(kp.bottom_angle):.4f}); min angle {math.degrees(min(r.min_angle for r in cycles)):.4f} deg "
        f"(hard stop {math.degrees(kp.rest_limit_angle):.4f})",
        "step time [us]  apply  step  events  total  p99",
    ]
    L += [f"  {a:22s} {b:13s} {c:6.1f} {d:6.1f} {e:6.1f} {f:6.1f} {g:6.1f}" for a, b, c, d, e, f, g in st_rows]
    text = "\n".join(L)
    print(text)
    (OUT / "p1_summary.txt").write_text(text + "\n")
    print(f"-> {OUT}")


def plot(forces: list[PressResult], cycles: list[PressResult], kp) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    f = [r.force_gf for r in forces]
    a = ax[0, 0]
    a.plot(f, [r.v_bottom * 1e3 for r in forces], "o-", label="front speed at key_bottom [mm/s]")
    a.set_xlabel("press force [gf]")
    a.set_ylabel("speed at bottom [mm/s]")
    a2 = a.twinx()
    a2.plot(f, [r.t_bottom * 1e3 for r in forces], "s--", color="C1", label="time to bottom [ms]")
    a2.set_ylabel("time to bottom [ms]", color="C1")
    a.set_title("press force vs speed / time at bottom")
    a.grid(alpha=0.3)

    a = ax[0, 1]
    for r in forces:
        w = np.array(r.wave)
        a.plot(w[:, 0] * 1e3, np.degrees(w[:, 1]), label=f"{r.force_gf:.0f} gf")
    a.axvline(400, color="k", lw=0.5)
    a.set_xlabel("time [ms] (release at 400 ms)")
    a.set_ylabel("key angle [deg] (+ = front down)")
    a.set_title("angle vs time")
    a.legend(fontsize=8)
    a.grid(alpha=0.3)

    a = ax[1, 0]
    for r in forces:
        w = np.array(r.wave)
        a.plot(w[:, 0] * 1e3, (w[:, 2] - kp.felt_touch_dip) * 1e3, label=f"{r.force_gf:.0f} gf")
    a.set_xlim(0, 400)
    a.set_ylim(-0.2, 0.6)
    a.set_xlabel("time [ms]")
    a.set_ylabel("into front rail felt [mm]")
    a.set_title("front rail felt compression while held")
    a.legend(fontsize=8)
    a.grid(alpha=0.3)

    a = ax[1, 1]
    a.hist([r.t_return * 1e3 for r in cycles], bins=20, alpha=0.7, label="dip < 0.2 mm")
    a.hist([r.t_rest_event * 1e3 for r in cycles], bins=20, alpha=0.7, label="key_rest event")
    a.set_xlabel("time after release [ms]")
    a.set_ylabel("count (100 cycles)")
    a.set_title("return time spread")
    a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "p1.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    write_outputs()
