"""H6: 13 鍵の計算時間(DIRECT。描画なし)。1 ステップの内訳と、遅れたときの対策の候補の効き目を測る(対策は採用しない)。

実行: .venv/bin/python tests/h6_step_time.py
出力: tests/output/h6_step_time.csv、表示

測るもの(どれも 1 ms のステップあたり [µs]):
  apply   … 13 鍵の力・トルクを与える(setJointMotorControl2 など。Python 側)
  step    … stepSimulation 1 回(Bullet の中: 衝突判定 + 拘束の解法 + 積分)
  events  … 13 鍵の event_sample()(接触の問い合わせ 2 回 + 関節・リンクの状態)
状況: idle = 全鍵が休止 / chord = 全 13 鍵を押し続ける(押した直後の 0.3 s を含む)/ scale = 1 鍵ずつ順に
比べるもの(候補): 1 鍵だけ / 衝突の絞り込みなし / 拘束の解法の反復回数を減らす(既定 50 → 20, 10)
"""
from __future__ import annotations

import csv
import dataclasses
import sys
import time
from pathlib import Path

import numpy as np
import pybullet as p

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.physics import keyboard as K  # noqa: E402
from src.physics.jack import load_mechanism  # noqa: E402

OUT = Path(__file__).resolve().parent / "output"
GF50 = 50 * 9.80665e-3
DURATION_S = 1.0


def make(cid: int, n_keys: int = 13, filtered: bool = True, iters: int | None = None) -> K.Keyboard:
    p.resetSimulation(physicsClientId=cid)
    if iters is not None:
        p.setPhysicsEngineParameter(numSolverIterations=iters, physicsClientId=cid)
    kp, sim, inp, jp, pp, tp, _ = load_mechanism()
    kb, _ = K.load_keyboard_params()
    kb = dataclasses.replace(kb, n_keys=n_keys, pc_keys=kb.pc_keys[:n_keys])
    kbd = K.Keyboard(cid, kb, kp, sim, jp, pp, tp)
    if not filtered:
        for k in range(kbd.n):
            for b in kbd.bodies_of(k):
                for link in range(-1, p.getNumJoints(b, physicsClientId=cid)):
                    p.setCollisionFilterGroupMask(b, link, 1, -1, physicsClientId=cid)   # 既定に戻す(全部と当たる)
    kbd.settle(0.3)
    return kbd


def measure(kbd: K.Keyboard, mode: str) -> dict:
    cid, dt = kbd.cid, kbd.sim.time_step
    t_apply, t_step, t_ev = [], [], []
    n = int(round(DURATION_S / dt))
    for i in range(n):
        t = i * dt
        for k in range(kbd.n):
            if mode == "idle":
                f = 0.0
            elif mode == "chord":
                f = GF50 if t < 0.5 else 0.0
            else:  # scale: 0.07 s ごとに次の鍵、各 0.06 s
                f = GF50 if int(t // 0.07) == k and t % 0.07 < 0.06 else 0.0
            kbd.set_force(k, f)
        t0 = time.perf_counter()
        for a in kbd.keys:
            a.apply_inputs()
        t1 = time.perf_counter()
        p.stepSimulation(physicsClientId=cid)
        t2 = time.perf_counter()
        kbd.event_samples()
        t3 = time.perf_counter()
        t_apply.append(t1 - t0)
        t_step.append(t2 - t1)
        t_ev.append(t3 - t2)
    a, s, e = (np.array(x) * 1e6 for x in (t_apply, t_step, t_ev))
    tot = a + s + e
    return dict(apply_us=a.mean(), step_us=s.mean(), events_us=e.mean(), total_us=tot.mean(),
                total_p99_us=float(np.percentile(tot, 99)), total_max_us=tot.max(),
                budget_pct=tot.mean() / (dt * 1e6) * 100)


def main() -> None:
    cid = p.connect(p.DIRECT)
    rows = []
    cases = [("1 key", dict(n_keys=1)), ("13 keys", {}), ("13 keys, no collision filter", dict(filtered=False)),
             ("13 keys, solver iterations 20", dict(iters=20)), ("13 keys, solver iterations 10", dict(iters=10))]
    for name, kw in cases:
        for mode in ("idle", "chord", "scale"):
            kbd = make(cid, **kw)
            r = measure(kbd, mode)
            r = dict(case=name, mode=mode, **r)
            rows.append(r)
            print(f"{name:32s} {mode:5s}: apply {r['apply_us']:6.1f}  step {r['step_us']:6.1f}  events {r['events_us']:6.1f}"
                  f"  total {r['total_us']:6.1f} us (p99 {r['total_p99_us']:6.1f}, max {r['total_max_us']:7.1f})"
                  f" = {r['budget_pct']:4.1f}% of 1 ms")
        if kw.get("iters"):
            p.setPhysicsEngineParameter(numSolverIterations=50, physicsClientId=cid)   # 既定に戻す
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "h6_step_time.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.1f}" if isinstance(v, float) else v) for k, v in r.items()})
    print(f"-> {OUT / 'h6_step_time.csv'}")


if __name__ == "__main__":
    main()
