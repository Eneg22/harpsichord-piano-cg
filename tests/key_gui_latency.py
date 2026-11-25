"""GUI の入力ログ(key_gui_input_log_*.csv)から、押下ごとの遅れを集計する。

使い方: .venv/bin/python tests/key_gui_latency.py tests/output/key_gui_input_log_<input>_<display>_<wait>.csv
"""
import csv
import sys

ANGLE_EPS = 1e-6  # [rad] これを超えたら「動き出した」とみなす(休止中の揺れは 1e-7 以下)
STALL_MS = 5.0  # ループの間隔がこれを超えたら「止まった」と数える(1 ステップ = 1 ms)
VISIBLE_RAD = 1e-3 / 0.230  # 前端が 1 mm 沈む角度(目で見て動いたと分かる目安。支点〜前端 230 mm)


def load(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def analyze(rows):
    """押下 = スペースの通知に KEY_WAS_TRIGGERED が立ったループ。1 回ずつ独立に集計する。"""
    n = len(rows)
    w = lambda k: float(rows[k]["wall_s"])  # noqa: E731
    s = lambda k: float(rows[k]["sim_s"])  # noqa: E731
    flags = [r["space_flags"].split("|") if r["space_flags"] else [] for r in rows]
    presses = []
    for ev in range(n):
        if "TRIG" not in flags[ev]:
            continue
        if "TRIG" in flags[ev] and ev > 0 and "TRIG" in flags[ev - 1]:
            continue  # 同じ押下が続けて報告された分はまとめる
        # 次の押下の直前まで(この押下の範囲)
        nxt = next((j for j in range(ev + 1, n) if "TRIG" in flags[j] and "TRIG" not in flags[j - 1]), n)
        force = next((j for j in range(ev, nxt) if float(rows[j]["force_N"]) > 0), None)
        move = vis = None
        if force is not None:
            move = next((j for j in range(force, nxt) if float(rows[j]["angle_rad"]) > ANGLE_EPS), None)
            vis = next((j for j in range(force, nxt) if float(rows[j]["angle_rad"]) > VISIBLE_RAD), None)
        rel = next((j for j in range(ev, nxt) if "REL" in flags[j]), None)
        # 押している間に TRIGGERED が再度来たら、それはキーリピート由来の繰り返し通知
        repeats = sum(1 for j in range(ev + 1, rel if rel is not None else nxt) if "TRIG" in flags[j])
        ms = lambda a, b: None if a is None or b is None else (w(b) - w(a)) * 1e3  # noqa: E731
        presses.append(dict(
            t_event=w(ev), first_flags=rows[ev]["space_flags"],
            poll_gap_before_ms=(w(ev) - w(ev - 1)) * 1e3 if ev > 0 else 0.0,
            ev_to_force_ms=ms(ev, force), ev_to_move_ms=ms(ev, move), ev_to_1mm_ms=ms(ev, vis),
            wall_minus_sim_ms=(w(ev) - s(ev)) * 1e3,
            held_ms=ms(ev, rel) if rel is not None and rel != ev else 0.0,
            repeats=repeats,
        ))
    return presses


def _mean(v):
    return sum(v) / len(v) if v else 0.0


def main(path):
    rows = load(path)
    kbd = sorted(float(r["kbd_call_us"]) for r in rows)
    wall = [float(r["wall_s"]) for r in rows]
    gaps = sorted((b - a) * 1e3 for a, b in zip(wall, wall[1:]))  # キーを読む間隔 = 受け取りが遅れうる最大値
    print(f"keyboard poll interval: median {gaps[len(gaps)//2]:.2f} ms, p99 {gaps[int(len(gaps)*0.99)]:.2f} ms, "
          f"max {gaps[-1]:.1f} ms")
    stalls = [g for g in gaps if g > STALL_MS]
    print(f"loop stalls > {STALL_MS:.0f} ms: {len(stalls)} times, total {sum(stalls):.0f} ms, "
          f"max {max(stalls) if stalls else 0:.1f} ms, median {stalls[len(stalls)//2] if stalls else 0:.1f} ms")
    lag = [(float(r["wall_s"]) - float(r["sim_s"])) * 1e3 for r in rows]
    print(f"wall - sim: max {max(lag):.1f} ms, final {lag[-1]:.1f} ms")
    if "wait_us" in rows[0]:
        wt = sorted(float(r["wait_us"]) for r in rows)
        print(f"wait per loop: median {wt[len(wt)//2]:.0f} us, max {wt[-1] / 1e3:.1f} ms")
    print(f"{path}: {len(rows)} loops, getKeyboardEvents median {kbd[len(kbd)//2]:.0f} us, "
          f"max {kbd[-1]:.0f} us, display update (when drawn) mean "
          f"{_mean([float(r['display_us']) for r in rows if float(r['display_us']) > 100]) / 1e3:.1f} ms, final wall-sim {(float(rows[-1]['wall_s'])-float(rows[-1]['sim_s']))*1e3:.1f} ms")
    f = lambda v: "-" if v is None else f"{v:.1f}"  # noqa: E731
    pr_all = analyze(rows)
    for k, pr in enumerate(pr_all):
        print(f"#{k+1:2d} t={pr['t_event']:6.3f}s first={pr['first_flags']:<9} held {f(pr['held_ms']):>6} ms | "
              f"poll gap before {f(pr['poll_gap_before_ms']):>6} ms | event->force {f(pr['ev_to_force_ms'])}, "
              f"->move {f(pr['ev_to_move_ms'])}, ->1mm {f(pr['ev_to_1mm_ms'])} ms | wall-sim {pr['wall_minus_sim_ms']:.0f} ms"
              f" | repeats {pr['repeats']}")
    ok = [p_ for p_ in pr_all if p_["ev_to_1mm_ms"] is not None]
    missed = len(pr_all) - len([p_ for p_ in pr_all if p_["ev_to_force_ms"] is not None])
    if ok:
        v = sorted(p_["ev_to_1mm_ms"] for p_ in ok)
        print(f"presses {len(pr_all)}, no force applied {missed}, event->1mm median {v[len(v)//2]:.1f} ms, max {v[-1]:.1f} ms, "
              f"repeats total {sum(p_['repeats'] for p_ in pr_all)}")

if __name__ == "__main__":
    main(sys.argv[1])
