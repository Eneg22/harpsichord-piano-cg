"""H1: ハープシコード 61 鍵のリアルタイム演奏の準備。対策(HarpsichordKeyboard61(realtime=True))の前後の比較と、音の重さ。

測るもの:
  physics  5 つの場面(tests/h1_common.py、各 SECONDS 秒、DIRECT、実時間の待ちなし、押す力 50 gf)で、1 ステップの時間
           (力の設定 + 物理 + イベント)と起きている鍵の数。前(今の 61 鍵 = 動画と同じ道)と後を同じ台本で回し、
           pluck・pass_down・damper_lift・damper_touch(と機構音)の数と時刻の差を比べる
  force    C4 を 1 回押す(20〜200 gf)ときの、押す → pluck の時間(前と後)
  audio    ハープシコード 61 鍵の音源(src/audio/harpsichord61.py)を 128 サンプルのブロックで回し、鳴っている音の数
           (10・20・40・61)ごとの 1 ブロックの計算時間。ピアノ 88 鍵の音源と足した 2 つの音源(DualSynth、演奏の出力と同じ)の最悪も
出力: tests/output/h1/measure.txt(+ measure.json)
実行: .venv/bin/python tests/h1_measure.py [--part physics|force|audio|all] [--seconds 10]
  正式な値は、他のアプリ(VS Code を含む)を閉じて Terminal.app から流す。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from h1_common import LABEL, SCENES, run_scene  # noqa: E402

OUT = ROOT / "tests" / "output" / "h1"
KINDS = ("pluck", "pass_down", "damper_lift", "damper_touch", "key_bottom", "jack_rail", "key_rest")
FS, BLOCK = 48000.0, 128


def compare(e0: list, e1: list) -> dict:
    """イベントの数と、同じ鍵・同じ種類の n 回目どうしの時刻の差 [ms]。"""
    out = {}
    for kind in KINDS:
        a, b = defaultdict(list), defaultdict(list)
        for t, m, k in e0:
            if k == kind:
                a[m].append(t)
        for t, m, k in e1:
            if k == kind:
                b[m].append(t)
        d = [abs(y - x) * 1e3 for m in set(a) | set(b) for x, y in zip(a.get(m, []), b.get(m, []))]
        miss = sum(abs(len(a.get(m, [])) - len(b.get(m, []))) for m in set(a) | set(b))
        out[kind] = dict(n0=sum(map(len, a.values())), n1=sum(map(len, b.values())), miss=miss,
                         dt_max_ms=max(d, default=0.0), dt_mean_ms=float(np.mean(d)) if d else 0.0)
    return out


def part_physics(seconds: float) -> dict:
    res = {}
    for sc in SCENES:
        r = {}
        for rt in (False, True):
            t0 = time.perf_counter()
            x = run_scene(sc, seconds, rt)
            print(f"{sc:9s} {'after ' if rt else 'before'}: mean {x['mean']:.0f} us, p99 {x['p99']:.0f}, max {x['max']:.0f}, "
                  f">1ms {x['over']:.2f} %, awake {x['awake_mean']:.1f}/{x['awake_max']}, events {len(x['events'])} "
                  f"({time.perf_counter() - t0:.0f} s)", flush=True)
            r["after" if rt else "before"] = x
        r["diff"] = compare(r["before"]["events"], r["after"]["events"])
        res[sc] = r
    return res


def part_force(forces=(20.0, 30.0, 50.0, 100.0, 200.0)) -> list:
    out = []
    for gf in forces:
        row = dict(gf=gf)
        for rt in (False, True):
            x = run_scene("rest", 0.6, rt, notes=[(0.1, 0.45, 60)], force_gf=gf)
            pl = [t for t, m, k in x["events"] if k == "pluck"]
            row["after" if rt else "before"] = (pl[0] - 0.1) * 1e3 if pl else None
            row["n_pluck_" + ("after" if rt else "before")] = len(pl)
        print(f"force {gf:5.0f} gf: press -> pluck before {row['before']}, after {row['after']} ms", flush=True)
        out.append(row)
    return out


def _bench(syn, n_blocks: int) -> dict:
    ts = np.zeros(n_blocks)
    for i in range(n_blocks):
        a = time.perf_counter()
        syn.render(BLOCK)
        ts[i] = time.perf_counter() - a
    budget = BLOCK / FS
    return dict(mean_ms=float(ts.mean() * 1e3), p99_ms=float(np.percentile(ts, 99) * 1e3), max_ms=float(ts.max() * 1e3),
                mean_pct=float(ts.mean() / budget * 100), p99_pct=float(np.percentile(ts, 99) / budget * 100))


def part_audio(counts=(0, 10, 20, 40, 61), n_blocks: int = 200) -> dict:
    """ハープシコード: 鍵ごとに damper_lift(ダンパーを上げたまま)+ pluck で音を足し、各段階で n_blocks ブロック(約 0.5 s)を測る。
    2 つの音源の最悪: ハープシコード 61 音 + ピアノ 88 音(ペダルあり)を同時に鳴らす(切り替えた直後に両方が鳴っている場面の上限)。"""
    from src.audio.dual import HARPSICHORD, PIANO, DualParams, DualSynth, Routed
    from src.audio.harpsichord61 import load_harpsichord61_params
    from src.audio.synths import make_synth
    from src.events.types import Event, EventKind
    from src.render.audio_export import synth_params
    hp = load_harpsichord61_params()
    syn = make_synth(FS, hp)
    order = list(np.random.default_rng(1).permutation(61))
    for _ in range(100):
        syn.render(BLOCK)

    def pluck(s, k, wrap=None):
        for kind in (EventKind.DAMPER_LIFT, EventKind.PLUCK):
            ev = Event(kind, 0.0, 0.0, k, k, {"release_speed": 0.05} if kind == EventKind.PLUCK else {})
            s.handle(wrap(ev) if wrap else ev)
    harp, done = [], 0
    for c in counts:
        while done < c:
            pluck(syn, int(order[done]))
            done += 1
        r = dict(notes=c, active=int(syn.n_active), **_bench(syn, n_blocks))
        print(f"harpsichord61 notes {c:2d} (active {r['active']}): mean {r['mean_ms']:.3f} ms ({r['mean_pct']:.0f} %), "
              f"p99 {r['p99_ms']:.3f} ms ({r['p99_pct']:.0f} %), max {r['max_ms']:.3f} ms", flush=True)
        harp.append(r)
    t0 = time.perf_counter()
    dual = DualSynth(FS, DualParams(harpsichord=hp, piano=synth_params()))
    print(f"dual synth built in {time.perf_counter() - t0:.0f} s", flush=True)
    for _ in range(100):
        dual.render(BLOCK)
    both = []
    rec = dict(case="静か(どちらも鳴っていない)", **_bench(dual, n_blocks))
    both.append(rec)
    pr = lambda ev: Routed(PIANO, ev)
    dual.handle(pr(Event(EventKind.PEDAL_DOWN, 0.0, 0.0, 0, 0, {})))
    for k in range(88):
        dual.handle(pr(Event(EventKind.DAMPER_LIFT, 0.0, 0.0, k, k, {})))
        dual.handle(pr(Event(EventKind.HAMMER_STRIKE, 0.0, 0.0, k, k, {"velocity": 2.0, "contact_pos": 0.12})))
    both.append(dict(case="ピアノ 88 音(ペダル)", **_bench(dual, n_blocks)))
    for k in range(61):
        pluck(dual, k, wrap=lambda ev: Routed(HARPSICHORD, ev))
    both.append(dict(case="ピアノ 88 音 + ハープシコード 61 音", **_bench(dual, n_blocks)))
    for r in both:
        print(f"dual {r['case']}: mean {r['mean_ms']:.3f} ms ({r['mean_pct']:.0f} %), p99 {r['p99_ms']:.3f} ms "
              f"({r['p99_pct']:.0f} %), max {r['max_ms']:.3f} ms", flush=True)
    return dict(budget_ms=BLOCK / FS * 1e3, harp=harp, dual=both)


def summary(res, force, au, seconds) -> str:
    L = ["H1: ハープシコード 61 鍵のリアルタイム演奏の準備(対策 = realtime=True)", ""]
    if res:
        L += [f"## 物理の計算時間(各 {seconds:g} 秒、DIRECT、実時間の待ちなし、押す力 50 gf)", "",
              "| 場面 | 案 | 平均 µs | p99 µs | 最大 µs | 1 ms 超 | 起きている鍵 平均 | 最大 |", "|---|---|---|---|---|---|---|---|"]
        for sc, r in res.items():
            for w, lab in (("before", "前"), ("after", "後")):
                x = r[w]
                L.append(f"| {LABEL[sc]} | {lab} | {x['mean']:.0f} | {x['p99']:.0f} | {x['max']:.0f} | {x['over']:.2f} % | "
                         f"{x['awake_mean']:.1f} | {x['awake_max']} |")
        L += ["", "## 動きの違い(前 → 後。数、時刻の差の最大 / 平均)", "",
              "| 場面 | " + " | ".join(KINDS) + " |", "|---" * (len(KINDS) + 1) + "|"]
        for sc, r in res.items():
            d = r["diff"]
            L.append(f"| {LABEL[sc]} | " + " | ".join(
                f"{d[k]['n0']}→{d[k]['n1']}, {d[k]['dt_max_ms']:.0f} / {d[k]['dt_mean_ms']:.2f} ms" for k in KINDS) + " |")
    if force:
        L += ["", "## 押す力ごとの、押す → pluck(C4、休止から 1 回)", "", "| 押す力 gf | 前 ms | 後 ms |", "|---|---|---|"]
        for r in force:
            f = lambda v: "—" if v is None else f"{v:.0f}"
            L.append(f"| {r['gf']:.0f} | {f(r['before'])} | {f(r['after'])} |")
    if au:
        L += ["", f"## 音の重さ(128 サンプル / ブロック、48 kHz、持ち時間 {au['budget_ms']:.2f} ms)", "",
              "| ハープシコード 61 鍵の音の数 | 平均 ms | 平均 % | p99 ms | p99 % | 最大 ms |", "|---|---|---|---|---|---|"]
        for r in au["harp"]:
            L.append(f"| {r['notes']} | {r['mean_ms']:.3f} | {r['mean_pct']:.0f} % | {r['p99_ms']:.3f} | {r['p99_pct']:.0f} % | "
                     f"{r['max_ms']:.3f} |")
        L += ["", "| 2 つの音源(演奏の出力と同じ) | 平均 ms | 平均 % | p99 ms | p99 % | 最大 ms |", "|---|---|---|---|---|---|"]
        for r in au["dual"]:
            L.append(f"| {r['case']} | {r['mean_ms']:.3f} | {r['mean_pct']:.0f} % | {r['p99_ms']:.3f} | {r['p99_pct']:.0f} % | "
                     f"{r['max_ms']:.3f} |")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="all", choices=("physics", "force", "audio", "all"))
    ap.add_argument("--seconds", type=float, default=10.0)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    res = part_physics(a.seconds) if a.part in ("physics", "all") else None
    force = part_force() if a.part in ("force", "all") else None
    au = part_audio() if a.part in ("audio", "all") else None
    text = summary(res, force, au, a.seconds)
    (OUT / f"measure_{a.part}.txt").write_text(text, encoding="utf-8")
    js = {}
    if res:
        js["physics"] = {sc: {w: {k: v for k, v in r[w].items() if k not in ("us", "awake", "events", "notes")}
                              for w in ("before", "after")} | {"diff": r["diff"]} for sc, r in res.items()}
    if force:
        js["force"] = force
    if au:
        js["audio"] = au
    (OUT / f"measure_{a.part}.json").write_text(json.dumps(js, indent=1, ensure_ascii=False), encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
