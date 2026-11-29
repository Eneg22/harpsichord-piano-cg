"""E1a: ピアノ 88 鍵(A0〜C8)の 1 ステップの計算時間(DIRECT、実時間の待ちなし)。

場面(各 SECONDS 秒。押す力は演奏の既定 200 gf):
  rest     88 鍵すべて休止
  chord    10 鍵を同時に押して 1 s 保持 → 離して 1 s(を繰り返す)
  pedal    ペダルを踏む → 2 s 保持 → 離す → 2 s(を繰り返す)。ダンパーが落ち着いたあとに眠るかも見る
  passage  ペダルを踏んだまま、C3〜C5 の白鍵の音階(2 オクターブ)を 16 分音符(♩=120 → 125 ms)で往復。各音 110 ms 押す
測るもの: 1 ステップの時間(PianoRack.step 全体 = 力 + stepSimulation + イベント + 姿勢の書き込み)、起きている鍵の数。
出力: tests/output/e1a/step_time.png(分布。1 ms の線)、step_time.csv(場面ごとの統計)、awake.csv(起きている鍵の数の推移)
実行: .venv/bin/python tests/e1a_step_time.py [--seconds 10]
  正式な値は他のアプリを閉じて Terminal.app から流す(CLAUDE.md の P7 の測り方と同じ)。
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.input.commands import GF  # noqa: E402
from src.physics.piano.keyboard88 import PianoKeyboard88  # noqa: E402

OUT = ROOT / "tests" / "output" / "e1a"
FORCE_GF = 200.0
RAMP_S = 0.01              # 押し始めの力の立ち上げ(rack.ramp と同じ)
CHORD_MIDI = (48, 52, 55, 60, 64, 67, 72, 76, 79, 84)   # C3 E3 G3 C4 E4 G4 C5 E5 G5 C6
WHITE = (0, 2, 4, 5, 7, 9, 11)
NOTE_S, HOLD_S = 0.125, 0.110   # 16 分音符(♩=120)、押している長さ
SCENES = ("rest", "chord", "pedal", "passage")


def passage_midi() -> list[int]:
    """C3〜C5 の白鍵(15 音)を上って下る(端の音は 1 回)。"""
    up = [48 + 12 * o + s for o in range(2) for s in WHITE] + [72]
    return up + up[-2:0:-1]


def plan(scene: str, seconds: float) -> tuple[list[tuple[float, float, int]], list[tuple[float, bool]]]:
    """([(押す時刻, 離す時刻, MIDI)], [(時刻, ペダル)])。"""
    notes: list = []
    pedal: list = []
    if scene == "chord":
        t = 0.05
        while t < seconds:
            notes += [(t, t + 1.0, m) for m in CHORD_MIDI]
            t += 2.0
    elif scene == "pedal":
        t = 0.05
        while t < seconds:
            pedal += [(t, True), (t + 2.0, False)]
            t += 4.0
    elif scene == "passage":
        pedal = [(0.05, True)]
        seq = passage_midi()
        t, i = 0.3, 0
        while t < seconds:
            notes.append((t, t + HOLD_S, seq[i % len(seq)]))
            t += NOTE_S
            i += 1
    return notes, pedal


def run(kbd: PianoKeyboard88, scene: str, seconds: float) -> dict:
    notes, pedal = plan(scene, seconds)
    n = int(round(seconds / kbd.dt))
    t0 = kbd.t
    times = np.zeros(n)
    awake = np.zeros(n, dtype=np.int16)
    n_strike = 0
    pi = 0
    pc = time.perf_counter
    from src.events.types import EventKind
    for i in range(n):
        t = kbd.t - t0
        while pi < len(pedal) and pedal[pi][0] <= t:
            kbd.set_pedal(pedal[pi][1])
            pi += 1
        f = [0.0] * kbd.n
        for on, off, m in notes:
            if on <= t < off:
                f[m - 21] = FORCE_GF * GF * min(1.0, (t - on + 1e-3) / RAMP_S)
        for k in range(kbd.n):
            kbd.set_force(k, f[k])
        a = pc()
        evs, _ = kbd.step()
        times[i] = pc() - a
        awake[i] = sum(1 for x in kbd.acts if not x.asleep)
        n_strike += sum(1 for e in evs if e.kind == EventKind.HAMMER_STRIKE)
    kbd.set_pedal(False)
    for k in range(kbd.n):
        kbd.set_force(k, 0.0)
    for _ in range(int(0.6 / kbd.dt)):     # 次の場面の前に休止へ(眠るまで)
        kbd.step()
    us = times * 1e6
    return dict(scene=scene, us=us, awake=awake, n_strike=n_strike, n_notes=len(notes),
                mean=us.mean(), p99=np.percentile(us, 99), max=us.max(), over=(us > 1000).mean() * 100,
                awake_mean=awake.mean(), awake_max=int(awake.max()))


def stats_line(r: dict) -> str:
    return (f"| {r['scene']:8s} | {r['mean']:6.0f} | {r['p99']:6.0f} | {r['max']:7.0f} | {r['over']:6.2f} % | "
            f"{r['awake_mean']:5.1f} | {r['awake_max']:3d} | {r['n_strike']}/{r['n_notes']} |")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--scenes", default=",".join(SCENES))
    args = ap.parse_args()
    t0 = time.perf_counter()
    kbd = PianoKeyboard88(share_pose=True)    # 姿勢の書き込みも含めて測る(物理のプロセスと同じ)
    print(f"build + settle 88 keys: {time.perf_counter() - t0:.1f} s")
    for _ in range(int(0.5 / kbd.dt)):
        kbd.step()
    res = [run(kbd, s, args.seconds) for s in args.scenes.split(",")]
    head = ("| 場面 | 平均 µs | p99 µs | 最大 µs | 1 ms 超 | 起きている鍵 平均 | 最大 | 打弦/音 |\n"
            "|---|---|---|---|---|---|---|---|")
    lines = [head] + [stats_line(r) for r in res]
    print("\n".join(lines))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "step_time.md").write_text(f"seconds per scene {args.seconds:g}\n" + "\n".join(lines) + "\n", encoding="utf-8")
    with open(OUT / "awake.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["t_s"] + [r["scene"] for r in res])
        for i in range(0, len(res[0]["awake"]), 10):
            w.writerow([f"{i * kbd.dt:.3f}"] + [int(r["awake"][i]) for r in res])
    plot(res, kbd.dt)
    kbd.close()


def plot(res: list[dict], dt: float) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 7))
    bins = np.linspace(0, max(1500, max(np.percentile(r["us"], 99.9) for r in res) * 1.1), 120)
    for r in res:
        a1.hist(r["us"], bins=bins, histtype="step", lw=1.5, label=f"{r['scene']} (mean {r['mean']:.0f}, p99 {r['p99']:.0f} µs)")
        t = np.arange(len(r["awake"])) * dt
        a2.plot(t, r["awake"], lw=1, label=r["scene"])
    a1.axvline(1000, color="k", ls="--", lw=1)
    a1.text(1010, a1.get_ylim()[1] * 0.5, "1 ms", fontsize=9)
    a1.set_yscale("log")
    a1.set_xlabel("1 step [µs]")
    a1.set_ylabel("steps")
    a1.set_title("E1a: piano 88 keys, step time per scene (DIRECT, no realtime wait)")
    a1.legend(fontsize=8)
    a2.set_xlabel("t [s]")
    a2.set_ylabel("awake keys")
    a2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "step_time.png", dpi=110)
    print(f"-> {OUT / 'step_time.png'}")


if __name__ == "__main__":
    main()
