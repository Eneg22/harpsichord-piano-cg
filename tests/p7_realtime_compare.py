"""P7 の 0: 実時間テストの見直し。ハプシコード 13 鍵と ピアノ 13 本(P0 の PianoRack)を、同じ待ち方で 60 秒ずつ動かして比べる。

なぜ: P0 の実時間テスト(ピアノ 13 本 60 秒、遅れ 0 ms)は最大 18.8 ms の遅れで不合格だった。macOS の割り込み
  (環境)なのか、ピアノのコードなのかを、ハプシコード(合格済みのコード)と並べて見分ける。
ハプシコードのコードは変えない(build_keyboard / Keyboard.step / KeyboardEventLayer をそのまま呼ぶだけ)。

待ち方: 物理のプロセスと同じ(key_gui.wait_until で、t_start + (k+1)·dt まで待つ)。
測るもの(1 回 60 秒):
  遅れ  lag[k] = ステップ k の計算が終わった時刻 − 予定の時刻(負は 0)
  止まった瞬間  1 ステップの計算(力 → step → イベント)の壁時計の時間が STALL_MS を超えたもの。
               実際の計算は 1 ms 未満なので、これを超えるのは OS に止められた(割り込み・スケジューラ)と推定する
  分布  止まった長さの区間ごとの回数
打鍵: P0 と同じ「ばらばらの台本」(make_script("random", seed=7))。押す力はピアノ 60〜1000 gf、
  ハプシコードは同じ乱数で 20〜200 gf(ハプシコードの ↑↓ の範囲に近い)に写す。

実行: .venv/bin/python tests/p7_realtime_compare.py [--seconds 60] [--reps 2]
  ハプシコード → ピアノ → ハプシコード → ピアノ … の順に、1 回ずつ別のプロセス(spawn)で動かす(時間による環境の変化をならす)。
出力: tests/output/p7/realtime_compare.txt、realtime_compare.csv(止まった瞬間の一覧)
"""
from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "tests" / "output" / "p7"
STALL_MS = 2.0                       # これより長い 1 ステップを「止まった」とみなす
BINS_MS = (2, 5, 10, 15, 20, 30, 1e9)


def _harp_force_gf(gf_piano: float) -> float:
    """ピアノの台本の力(60〜1000 gf の対数)を、ハプシコードの 20〜200 gf の対数に写す(打鍵の時刻は同じ)。"""
    u = (math.log(gf_piano) - math.log(60)) / (math.log(1000) - math.log(60))
    return math.exp(math.log(20) + u * (math.log(200) - math.log(20)))


def run_one(kind: str, seconds: float, conn) -> None:
    import pybullet as p

    from src.input.commands import GF
    from src.physics.key_gui import wait_until
    from src.physics.piano.rack import make_script

    sc = make_script("random", 13, seconds, seed=7)
    if kind == "harpsichord":
        from src.events.keyboard_events import KeyboardEventLayer
        from src.physics.keyboard import build_keyboard
        cid = p.connect(p.DIRECT)
        kbd, _, _ = build_keyboard(cid)
        kbd.settle(0.3)
        ev = KeyboardEventLayer(kbd.n)
        dt = kbd.sim.time_step
        # 同じ台本を、力だけ写して使う
        sc.presses = [[(a, b, _harp_force_gf(g)) for a, b, g in row] for row in sc.presses]

        def step(t):
            for i in range(13):
                kbd.set_force(i, sc.force_at(i, t))
            kbd.step()
            return ev.update(t + dt, kbd.event_samples())

        close = lambda: p.disconnect(cid)   # noqa: E731
    else:
        from src.physics.piano.rack import PianoRack
        rack = PianoRack(13)
        dt = rack.dt

        def step(t):
            for i in range(13):
                rack.set_force(i, sc.force_at(i, t))
            return rack.step()[0]

        close = rack.close
    _ = GF
    n_steps = int(round(seconds / dt))
    lag = np.zeros(n_steps)
    comp = np.zeros(n_steps)
    n_ev = 0
    t_start = time.perf_counter()
    for k in range(n_steps):
        a = time.perf_counter()
        n_ev += len(step(k * dt))
        b = time.perf_counter()
        target = t_start + (k + 1) * dt
        comp[k] = b - a
        lag[k] = max(0.0, b - target)
        wait_until(target)
    wall = time.perf_counter() - t_start
    close()
    conn.send(dict(kind=kind, lag=lag, comp=comp, wall=wall, n_ev=n_ev, dt=dt, seconds=seconds))


def summarize(r: dict) -> dict:
    lag, comp, dt = r["lag"], r["comp"], r["dt"]
    stalls = comp[comp * 1e3 > STALL_MS] * 1e3
    hist = np.histogram(stalls, bins=BINS_MS)[0]
    return dict(kind=r["kind"], mean_us=comp.mean() * 1e6, p99_us=float(np.percentile(comp, 99)) * 1e6,
                n_stall=len(stalls), stall_max_ms=float(stalls.max()) if len(stalls) else 0.0,
                stall_sum_ms=float(stalls.sum()), hist=hist,
                late=int((lag > 0).sum()), late_pct=float((lag > 0).mean() * 100),
                lag_max_ms=float(lag.max() * 1e3), lag_end_ms=float(lag[-100:].max() * 1e3),
                wall_over_ms=(r["wall"] - r["seconds"]) * 1e3, n_ev=r["n_ev"],
                stall_idx=np.nonzero(comp * 1e3 > STALL_MS)[0], comp=comp)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--reps", type=int, default=2)
    a = ap.parse_args()
    ctx = mp.get_context("spawn")
    rows = []
    for rep in range(a.reps):
        for kind in ("harpsichord", "piano"):
            rx, tx = ctx.Pipe(duplex=False)
            pr = ctx.Process(target=run_one, args=(kind, a.seconds, tx))
            pr.start()
            res = rx.recv()
            pr.join()
            s = summarize(res)
            s["rep"] = rep
            rows.append(s)
            print(f"{kind:11s} rep {rep}: mean {s['mean_us']:.0f} us, stalls {s['n_stall']}, "
                  f"max lag {s['lag_max_ms']:.2f} ms, late {s['late']} ({s['late_pct']:.3f}%)", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    edges = [f"{BINS_MS[i]:g}-{BINS_MS[i + 1]:g}" if BINS_MS[i + 1] < 1e8 else f">{BINS_MS[i]:g}"
             for i in range(len(BINS_MS) - 1)]
    lines = [f"P7-0 realtime compare: {a.seconds:.0f} s x {a.reps}, stall = 1 step > {STALL_MS} ms (wall clock)",
             "kind        rep  mean_us p99_us  stalls  stall_max_ms stall_sum_ms  late  late_%  lag_max_ms "
             "lag_end_ms wall_over_ms events  hist[" + " ".join(edges) + " ms]"]
    for s in rows:
        lines.append(f"{s['kind']:11s} {s['rep']:3d} {s['mean_us']:7.0f} {s['p99_us']:6.0f} {s['n_stall']:7d} "
                     f"{s['stall_max_ms']:12.2f} {s['stall_sum_ms']:12.1f} {s['late']:5d} {s['late_pct']:7.3f} "
                     f"{s['lag_max_ms']:11.2f} {s['lag_end_ms']:10.2f} {s['wall_over_ms']:12.2f} {s['n_ev']:6d}  "
                     + " ".join(str(int(h)) for h in s["hist"]))
    for kind in ("harpsichord", "piano"):
        ss = [s for s in rows if s["kind"] == kind]
        lines.append(f"{kind}: worst max lag {max(s['lag_max_ms'] for s in ss):.2f} ms, "
                     f"worst late {max(s['late_pct'] for s in ss):.3f} %")
    h = [s for s in rows if s["kind"] == "harpsichord"]
    pi = [s for s in rows if s["kind"] == "piano"]
    r_lag = max(s["lag_max_ms"] for s in pi) / max(1e-9, max(s["lag_max_ms"] for s in h))
    r_late = max(s["late"] for s in pi) / max(1, max(s["late"] for s in h))
    lines.append(f"ratio piano/harpsichord (worst): max lag {r_lag:.2f}x, late steps {r_late:.2f}x")
    txt = "\n".join(lines)
    (OUT / "realtime_compare.txt").write_text(txt + "\n")
    with open(OUT / "realtime_compare.csv", "w") as fh:
        fh.write("kind,rep,step,t_s,step_ms\n")
        for s in rows:
            for k in s["stall_idx"]:
                fh.write(f"{s['kind']},{s['rep']},{k},{k * 1e-3:.3f},{s['comp'][k] * 1e3:.3f}\n")
    print(txt)


if __name__ == "__main__":
    main()
