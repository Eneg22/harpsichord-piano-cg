"""P0: ピアノの物理の 1 ステップの内訳を測る(判定しない記録。tests/output/p0/)。

実行:  .venv/bin/python tests/p0_bench.py --label before     (対策の前)
       .venv/bin/python tests/p0_bench.py --label after      (対策の後)
       オプション: --n 1 4 13  --seconds 3  --kinds rest one all random
出力:  tests/output/p0/bench_<label>.csv(N・動かし方ごとの平均と 99 パーセンタイル)、bench_<label>.txt(表)、
       bench_<label>_api.csv(PyBullet の呼び出しの回数と時間)

測り方:
  1) 時間だけ(PyBullet の関数は包まない): ①力 ②stepSimulation ③イベント ④姿勢 と合計。目標の判定に使うのはこちら
  2) 内訳(PyBullet の関数を包んで、呼び出しの回数と時間を数える。包む分 約 0.2 µs/回 遅くなる):
     ①の中の「自前の計算」= ① − (①の中の PyBullet の呼び出し)。衝突フィルタの切り替え(setCollisionFilterPair)は別に数える。
     ③も同じく、自前の判定と PyBullet の読み出しに分ける
  3) 鍵ごとの時間(動かし方 "one" で、押している鍵 0 と休止している鍵 1〜N−1 の、①と③の時間)
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pybullet as p

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.physics.piano.rack import PianoRack, make_script  # noqa: E402

OUT = Path(__file__).resolve().parent / "output" / "p0"
KINDS = ("rest", "one", "all", "random")
WARM_S = 0.2   # 最初の数百ステップは捨てる(numba の初回のコンパイルなど)

READS = ("getJointState", "getJointStates", "getLinkState", "getContactPoints", "multiplyTransforms",
         "getBasePositionAndOrientation")
WRITES = ("setJointMotorControl2", "setJointMotorControlArray", "applyExternalForce", "applyExternalTorque",
          "resetJointState")
FILTER = ("setCollisionFilterPair", "setCollisionFilterGroupMask")
WRAPPED = READS + WRITES + FILTER


class ApiProbe:
    """pybullet モジュールの関数を包み、今の区間(phase)ごとに回数と時間を数える。"""

    def __init__(self):
        self.phase = "other"
        self.count: dict = defaultdict(int)
        self.time: dict = defaultdict(float)
        self._orig = {}

    def __enter__(self):
        pc = time.perf_counter
        for name in WRAPPED:
            f = getattr(p, name, None)
            if f is None:
                continue
            self._orig[name] = f

            def wrap(*a, _f=f, _n=name, **k):
                t = pc()
                r = _f(*a, **k)
                key = (self.phase, _n)
                self.time[key] += pc() - t
                self.count[key] += 1
                return r
            setattr(p, name, wrap)
        return self

    def __exit__(self, *exc):
        for name, f in self._orig.items():
            setattr(p, name, f)


def timed_run(rack: PianoRack, kind: str, seconds: float, probe: ApiProbe | None = None, per_key: bool = False):
    """台本 kind で seconds 進める。戻り値: (内訳の配列 [ステップ, 4] [s], 鍵ごとの ①③ の時間 [ステップ, N, 2] or None)。"""
    sc = make_script(kind, rack.n, seconds + WARM_S)
    pc = time.perf_counter
    rows, keyrows = [], []
    n_warm = int(WARM_S / rack.dt)
    for k in range(int(round((seconds + WARM_S) / rack.dt))):
        t = k * rack.dt
        for i in range(rack.n):
            rack.set_force(i, sc.force_at(i, t))
        if probe is None and not per_key:
            _, st = rack.step()
            if k >= n_warm:
                rows.append((st.forces, st.step, st.events, st.pose))
            continue
        # 区間ごとに phase を切り替える(rack.step と同じ処理を、ここで分けて書く)
        kt = np.zeros((rack.n, 2))
        if probe:
            probe.phase = "forces"
        t0 = pc()
        for i, a in enumerate(rack.acts):
            ta = pc()
            a.set_front_force(rack.forces_n[i])
            a.apply_inputs()
            kt[i, 0] = pc() - ta
        t1 = pc()
        if probe:
            probe.phase = "step"
        p.stepSimulation(physicsClientId=rack.cid)
        t2 = pc()
        rack.k += 1
        rack.t = rack.k * rack.dt
        if probe:
            probe.phase = "events"
        samples = []
        for i, a in enumerate(rack.acts):
            ta = pc()
            a.after_step()
            samples.append(a.event_sample())
            kt[i, 1] = pc() - ta
        rack.ev.update(rack.t, samples)
        t3 = pc()
        if probe:
            probe.phase = "pose"
        if rack.pose is not None and rack.k % 2 == 0:
            rack.publish()
        t4 = pc()
        if probe:
            probe.phase = "other"
        if k >= n_warm:
            rows.append((t1 - t0, t2 - t1, t3 - t2, t4 - t3))
            keyrows.append(kt)
    return np.array(rows), (np.array(keyrows) if keyrows else None)


def stat(x: np.ndarray) -> tuple[float, float]:
    return float(x.mean() * 1e6), float(np.percentile(x, 99) * 1e6)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="now")
    ap.add_argument("--n", type=int, nargs="+", default=[1, 4, 13])
    ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--kinds", nargs="+", default=list(KINDS))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    summary, api_rows, L = [], [], []
    L.append(f"P0 bench label={args.label}  seconds={args.seconds} per case (after {WARM_S} s warm-up)  "
             f"[us, mean / p99]")
    hdr = f"{'N':>3} {'kind':7} | {'forces':>13} | {'stepSim':>13} | {'events':>13} | {'pose':>11} | {'TOTAL':>13}"
    L.append(hdr)
    for n in args.n:
        rack = PianoRack(n)
        for kind in args.kinds:
            rows, _ = timed_run(rack, kind, args.seconds)
            tot = rows.sum(axis=1)
            cols = [stat(rows[:, j]) for j in range(4)] + [stat(tot)]
            summary.append((n, kind, *[v for c in cols for v in c]))
            L.append(f"{n:3d} {kind:7} | " + " | ".join(f"{m:6.1f}/{q:6.1f}" for m, q in cols))
            rack.ev = type(rack.ev)(n)
            rack.ev.update(rack.t, [a.event_sample() for a in rack.acts])
        rack.close()
    # --- 内訳(PyBullet の呼び出しを数える)
    L.append("")
    L.append("breakdown with API probe (wrapped calls are ~0.2 us slower each) [us per step, mean]:")
    L.append(f"{'N':>3} {'kind':7} | {'own forces':>10} {'API forces':>10} {'filter':>7} | {'stepSim':>8} | "
             f"{'own events':>10} {'API events':>10} | {'pose':>6} | calls/step (forces, events, pose)")
    per_key_lines = []
    for n in args.n:
        rack = PianoRack(n)
        for kind in args.kinds:
            with ApiProbe() as pr:
                rows, keyrows = timed_run(rack, kind, args.seconds, probe=pr)
            ns = len(rows)
            api = lambda ph, names=WRAPPED: sum(v for (q, nm), v in pr.time.items() if q == ph and nm in names) / ns * 1e6
            calls = lambda ph: sum(v for (q, nm), v in pr.count.items() if q == ph) / ns
            filt = api("forces", FILTER)
            f_api = api("forces") - filt
            e_api = api("events")
            own_f = rows[:, 0].mean() * 1e6 - f_api - filt
            own_e = rows[:, 2].mean() * 1e6 - e_api
            L.append(f"{n:3d} {kind:7} | {own_f:10.1f} {f_api:10.1f} {filt:7.1f} | {rows[:, 1].mean() * 1e6:8.1f} | "
                     f"{own_e:10.1f} {e_api:10.1f} | {rows[:, 3].mean() * 1e6:6.1f} | "
                     f"{calls('forces'):.0f}, {calls('events'):.0f}, {calls('pose'):.1f}")
            for (ph, nm), c in sorted(pr.count.items()):
                api_rows.append((n, kind, ph, nm, c / ns, pr.time[(ph, nm)] / ns * 1e6))
            if kind == "one" and n > 1:
                kf = keyrows[:, 0, :].mean(axis=0) * 1e6
                kr = keyrows[:, 1:, :].mean(axis=(0, 1)) * 1e6
                per_key_lines.append(f"{n:3d} one     | pressed key 0: forces {kf[0]:6.1f}, events {kf[1]:6.1f} | "
                                     f"resting key (mean of 1..{n - 1}): forces {kr[0]:6.1f}, events {kr[1]:6.1f}  "
                                     f"(resting/pressed {(kr.sum()) / kf.sum() * 100:.0f}%)")
            rack.ev = type(rack.ev)(n)
            rack.ev.update(rack.t, [a.event_sample() for a in rack.acts])
        rack.close()
    L.append("")
    L.append("per key (with API probe) [us per step per key]:")
    L += per_key_lines
    # stepSimulation の鍵ごとの増え方(休止の N に対する傾き)
    txt = "\n".join(L) + "\n"
    (OUT / f"bench_{args.label}.txt").write_text(txt)
    with open(OUT / f"bench_{args.label}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["n", "kind"] + [f"{c}_{s}_us" for c in ("forces", "step", "events", "pose", "total")
                                     for s in ("mean", "p99")])
        for r in summary:
            w.writerow([r[0], r[1]] + [f"{v:.2f}" for v in r[2:]])
    with open(OUT / f"bench_{args.label}_api.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["n", "kind", "phase", "call", "calls_per_step", "us_per_step"])
        for r in api_rows:
            w.writerow([*r[:4], f"{r[4]:.2f}", f"{r[5]:.2f}"])
    print(txt)
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
