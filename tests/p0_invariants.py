"""P0: 「変わってはいけないもの」を測る(対策の前後で比べる)。

基準の保存(対策の前に 1 回):  .venv/bin/python tests/p0_invariants.py --save-baseline
今の値を表示:                   .venv/bin/python tests/p0_invariants.py
基準: tests/data/p0_baseline.json(コミットする。対策の前のコードで測った値)

測るもの(1 鍵、P6 の組み立て = stage "p5"、PianoAction.step):
  ・押す力ごと(60, 120, 400, 1000, 3000 gf): 打弦の速さ、押す → 打弦の時間(休止から。力は 10 ms で立ち上げ、0.4 s 押す → 0.6 s 離す)
  ・DW / UW(ペダルなし・あり。P2 の測り方 = 力をゆっくり変えて前端が 0.5 mm 動いた力。UW は最下点から)
    と、2 mm/s で押して戻すときの沈み 2〜6 mm の指の力(dw_slow / uw_slow。CLAUDE.md の UW の測り方)
  ・ダンパーが弦から離れる鍵の沈み(2 mm/s でゆっくり押す。P5 の測り方)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pybullet as p

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.input.commands import GF  # noqa: E402
from src.physics.piano.action import PianoAction, build_action, slow_press  # noqa: E402
from src.physics.piano.damper import DamperLog  # noqa: E402
from test_piano_action_p2 import measure_dw, measure_uw, to_rest  # noqa: E402

BASELINE = Path(__file__).resolve().parent / "data" / "p0_baseline.json"
FORCES_GF = (60, 120, 400, 1000, 3000)
HOLD_S, REST_S, RAMP_S = 0.4, 0.6, 0.01
# 許容(P0 の指示)
SPEED_TOL = 0.02        # 打弦の速さ ±2%
TIME_TOL_S = 2e-3       # 押す → 打弦 ±2 ms
WEIGHT_TOL_GF = 1.0     # DW / UW ±1 gf
LIFT_TOL_M = 0.2e-3     # ダンパーが離れる沈み ±0.2 mm


def make() -> tuple[int, PianoAction]:
    cid = p.connect(p.DIRECT)
    act, _ = build_action(cid, stage="p5")
    act.settle()
    return cid, act


def press_once(act: PianoAction, force_gf: float) -> dict:
    """休止から押す → 離す 1 回。最初の打弦の速さと時刻(押し始めから)、打弦の数。"""
    to_rest(act, 0.3)
    n0 = len(act.log.strikes)
    dt = act.dt
    nh, nr = int(round(HOLD_S / dt)), int(round(REST_S / dt))
    for i in range(nh + nr):
        act.set_front_force(force_gf * GF * min(1.0, (i + 1) * dt / RAMP_S) if i < nh else 0.0)
        act.step()
    ss = act.log.strikes[n0:]
    return dict(speed=ss[0].speed if ss else None, t_strike=ss[0].t if ss else None, n_strikes=len(ss))


def set_pedal(act: PianoAction, on: bool) -> None:
    act.set_pedal(on)
    act.set_front_force(0.0)
    for _ in range(int(0.2 / act.dt)):
        act.step()


def lift_dip(act: PianoAction) -> float | None:
    to_rest(act)
    act.damper.log = DamperLog()
    slow_press(act, record_every=10 ** 9)
    lifts = act.damper.log.of("lift")
    return lifts[0].key_dip if lifts else None


def slow_weights(act: PianoAction) -> tuple[float, float]:
    """2 mm/s で押して戻す(位置で押す)ときの、沈み 2〜6 mm の指の力の中央値 [gf](押し下げ, 戻り)。
    CLAUDE.md: UW はゆっくり戻す途中(2〜6 mm)で測る(最下点ではドロップスクリューのぶん大きく出る)。"""
    import numpy as np
    to_rest(act)
    sp = slow_press(act, up=True, record_every=10)
    half = len(sp.rows) // 2
    dn = [r[3] for r in sp.rows[:half] if 2e-3 <= r[2] < 6e-3]
    up = [r[3] for r in sp.rows[half:] if 2e-3 <= r[2] < 6e-3]
    return float(np.median(dn) / GF), float(np.median(up) / GF)


def measure(act: PianoAction | None = None) -> dict:
    own = act is None
    if own:
        cid, act = make()
    try:
        out = {"strikes": {str(f): press_once(act, f) for f in FORCES_GF}}
        set_pedal(act, False)
        out["dw"], out["uw"] = measure_dw(act), measure_uw(act)
        out["dw_slow"], out["uw_slow"] = slow_weights(act)
        set_pedal(act, True)
        out["dw_pedal"], out["uw_pedal"] = measure_dw(act), measure_uw(act)
        set_pedal(act, False)
        out["lift_dip"] = lift_dip(act)
        return out
    finally:
        if own:
            p.disconnect(cid)


NEAR60_GF = 0.2        # 60 gf の判定: 対策の前のコードの 60 ± 0.2 gf の値の幅(下の説明)
EPS = 1e-9


def near60_band(base: dict) -> tuple[float, float, float, float]:
    """対策の前のコードで 60 ± 0.2 gf を押したときの (速さの最小, 最大, 時刻の最小, 最大)。
    60 gf は DW(約 50 gf)のすぐ上で、ハンマーがやっと弦に届く。対策の前のコードでも 0.1 gf の違いで速さが 15% 以上変わった
    (59.8 gf 0.073、59.9 gf 0.088、60.0 gf 0.091、60.1 gf 0.082、60.2 gf 0.115 m/s。計算の丸めの違いだけで ±2% を超える)。
    そこで 60 gf だけは「この幅 ±2%(時刻は ±2 ms)に入る」で判定する(報告に書いて人間に確認してもらう)。"""
    rows = [r for r in base["near60"]["rows_force_speed_t_n"] if abs(r[0] - 60.0) <= NEAR60_GF + EPS]
    v = [r[1] for r in rows]
    t = [r[2] for r in rows]
    return min(v), max(v), min(t), max(t)


def compare(now: dict, base: dict) -> list[tuple[str, float, float, float, float, bool]]:
    """(名前, 前, 後, 差, 許容, 合格) の並び。"""
    rows = []
    for f in FORCES_GF:
        b, n = base["strikes"][str(f)], now["strikes"][str(f)]
        d = (n["speed"] - b["speed"]) / b["speed"]
        dt = n["t_strike"] - b["t_strike"]
        if f == 60 and "near60" in base:
            vlo, vhi, tlo, thi = near60_band(base)
            ok_v = vlo * (1 - SPEED_TOL) - EPS <= n["speed"] <= vhi * (1 + SPEED_TOL) + EPS
            ok_t = tlo - TIME_TOL_S - EPS <= n["t_strike"] <= thi + TIME_TOL_S + EPS
            rows.append((f"speed 60 gf [m/s] (band {vlo:.3f}-{vhi:.3f})", b["speed"], n["speed"], d * 100, SPEED_TOL * 100, ok_v))
            rows.append((f"press->strike 60 gf [ms] (band {tlo * 1e3:.0f}-{thi * 1e3:.0f})", b["t_strike"] * 1e3,
                         n["t_strike"] * 1e3, dt * 1e3, TIME_TOL_S * 1e3, ok_t))
        else:
            rows.append((f"speed {f} gf [m/s]", b["speed"], n["speed"], d * 100, SPEED_TOL * 100, abs(d) <= SPEED_TOL + EPS))
            rows.append((f"press->strike {f} gf [ms]", b["t_strike"] * 1e3, n["t_strike"] * 1e3, dt * 1e3, TIME_TOL_S * 1e3,
                         abs(dt) <= TIME_TOL_S + EPS))
        rows.append((f"strikes per press {f} gf", b["n_strikes"], n["n_strikes"], n["n_strikes"] - b["n_strikes"], 0,
                     n["n_strikes"] == 1))
    for k in ("dw", "uw", "dw_slow", "uw_slow", "dw_pedal", "uw_pedal"):
        d = now[k] - base[k]
        rows.append((f"{k} [gf]", base[k], now[k], d, WEIGHT_TOL_GF, abs(d) <= WEIGHT_TOL_GF))
    d = now["lift_dip"] - base["lift_dip"]
    rows.append(("damper lift dip [mm]", base["lift_dip"] * 1e3, now["lift_dip"] * 1e3, d * 1e3, LIFT_TOL_M * 1e3,
                 abs(d) <= LIFT_TOL_M))
    return rows


def table(rows) -> str:
    L = [f"{'item':44s} {'before':>10} {'after':>10} {'diff':>9} {'tol':>6}  ok"]
    for nm, b, n, d, tol, ok in rows:
        unit = "%" if nm.startswith("speed") else ""
        L.append(f"{nm:44s} {b:10.4f} {n:10.4f} {d:+8.3f}{unit:1s} {tol:6.2f}  {'OK' if ok else 'NG'}")
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--save-baseline", action="store_true")
    args = ap.parse_args()
    now = measure()
    if args.save_baseline:
        BASELINE.parent.mkdir(parents=True, exist_ok=True)
        if BASELINE.exists():   # 60 gf の幅(near60)は対策の前のコードで測ったもの。上書きしない
            old = json.loads(BASELINE.read_text())
            if "near60" in old:
                now["near60"] = old["near60"]
        BASELINE.write_text(json.dumps(now, indent=1, ensure_ascii=False) + "\n")
        print(f"saved -> {BASELINE}")
    print(json.dumps(now, indent=1))
    if BASELINE.exists() and not args.save_baseline:
        print(table(compare(now, json.loads(BASELINE.read_text()))))


if __name__ == "__main__":
    main()
