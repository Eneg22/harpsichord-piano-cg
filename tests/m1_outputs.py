"""M1 の出力(tests/output/m1/)。pytest ではなくスクリプト: .venv/bin/python tests/m1_outputs.py   (約 2 分)

  timing.png   ベロシティごとの「hammer_strike − MIDI のノートオンの時刻」(単音の列、A0〜C8 の 5 鍵)
  demo.wav     demo.mid の音(renders/midi_cache/ の結果をコピー。なければ計算する)
  summary.txt  demo.mid の中身の一覧、変換の結果、窓の更新の速さ(DIRECT で測った値)、計算にかかった時間
窓の更新の速さ: GUI は開かない(人間が開く)ので、同じ組み立て(scene.build_full_scene)を DIRECT で作り、demo の姿勢を
  60 Hz の時刻で 1 曲分写して、1 回の更新(PoseUpdater.update)の時間を測る。GUI では描画の待ちが加わり、これより遅い
  (再生の窓は終わるときに、実際の更新の速さを端末に出す)。
"""
from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.events.types import EventKind as K  # noqa: E402
from src.midi.convert import convert, load_tables, velocity_to_gf  # noqa: E402
from src.midi.smf import W, read_song, write_smf  # noqa: E402

OUT = ROOT / "tests" / "output" / "m1"
DEMO = ROOT / "assets" / "midi" / "demo.mid"
TPB = 480


def timing_plot(lines: list[str]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from src.render.record import run_physics
    vels = list(range(1, 128, 3)) + [127]
    keys = [21, 40, 60, 84, 108]
    tr = [W(0, "tempo", a=500000)]
    for i, v in enumerate(vels):
        b, m = 0.2 + 1.2 * i, keys[i % len(keys)]
        tr += [W(round(b * TPB), "on", 0, m, v), W(round((b + 0.8) * TPB), "off", 0, m)]
    c = convert(read_song(write_smf(None, [tr], TPB)), "timing")
    rec = run_physics(c.score)
    xs, es = [], []
    for p in c.planned:
        s = [e.t_sim for e in rec.events if e.kind == K.HAMMER_STRIKE and e.key_id == p.midi and abs(e.t_sim - p.t_note) < 0.1]
        if len(s) == 1:
            xs.append(p.velocity)
            es.append((s[0] - p.t_note) * 1e3)
    es = np.array(es)
    fig, ax = plt.subplots(figsize=(8, 4), dpi=120)
    ax.axhspan(-5, 5, color="#e8e8e8", lw=0, zorder=0)
    ax.axhline(0, color="#9a9a9a", lw=1, zorder=1)
    ax.scatter(xs, es, s=22, color="#2a6fdb", zorder=3, edgecolors="white", linewidths=1)
    ax.set_xlabel("MIDI velocity")
    ax.set_ylabel("hammer_strike − note on [ms]")
    ax.set_title(f"M1: strike time vs MIDI note on ({len(xs)}/{len(vels)} notes, |err| max {np.abs(es).max():.1f} ms; "
                 "gray = ±5 ms)", fontsize=10)
    ax.set_ylim(-8, 8)
    ax.set_xlim(0, 130)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#eeeeee")
    fig.tight_layout()
    fig.savefig(OUT / "timing.png")
    plt.close(fig)
    lines.append(f"## 時刻(timing.png): 単音 {len(vels)} 個(vel 1〜127、A0・E2・C4・C6・C8 を順に)")
    lines.append(f"  打弦 {len(xs)}/{len(vels)}、hammer_strike − ノートオン: 平均 {es.mean():+.2f} ms、"
                 f"最大 |差| {np.abs(es).max():.1f} ms")


def window_speed(meta: dict, npz: Path, lines: list[str]) -> None:
    import pybullet as p

    from src.render import scene
    from src.render.midi_player import PoseTrack, PoseUpdater
    with np.load(npz) as z:
        tr = PoseTrack(z["poses"], float(z["fps"]))
    cid = p.connect(p.DIRECT)
    try:
        t0 = time.perf_counter()
        kbd = scene.build_full_scene(cid, "piano")
        build = time.perf_counter() - t0
        u = PoseUpdater(kbd)
        u.update(tr.at(0.0))
        work, moved = [], []
        for i in range(int(meta["length"] * 60)):
            a = time.perf_counter()
            moved.append(u.update(tr.at(i / 60 + 0.007)))     # フレームの間の時刻(補間あり)
            work.append(time.perf_counter() - a)
    finally:
        p.disconnect(cid)
    w = np.array(work) * 1e3
    lines.append("## 窓の更新(DIRECT で測った値。GUI は描画の待ちの分だけ遅い)")
    lines.append(f"  組み立て {build:.1f} s(DIRECT)。60 Hz × {meta['length']:.1f} s = {len(w)} 回")
    lines.append(f"  1 回の更新: 平均 {w.mean():.2f} ms、p99 {np.percentile(w, 99):.2f} ms、最大 {w.max():.2f} ms"
                 f"(60 Hz の持ち時間 16.7 ms)")
    lines.append(f"  動いた鍵の数: 平均 {np.mean(moved):.1f}、最大 {max(moved)}(88 鍵中)、"
                 f"動いた鍵なしの回 {np.mean(np.array(moved) == 0) * 100:.0f}%")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    from src.render.midi_cache import prepare
    lines = ["# M1 summary", ""]
    t0 = time.perf_counter()
    c = prepare(DEMO)
    meta = c.meta
    shutil.copyfile(c.wav, OUT / "demo.wav")
    s = read_song(DEMO)
    tb = load_tables()
    lines.append(f"## demo.mid({DEMO.relative_to(ROOT)}、{DEMO.stat().st_size} バイト)")
    lines.append(f"  フォーマット {s.format}、トラック {s.n_tracks}(音の数 {s.notes_by_track})、四分音符 = {s.ticks_per_beat} 刻み")
    lines.append(f"  テンポ: " + "、".join(f"{t:.2f} s ♩={b:.0f}" for t, b in s.tempos) + f"。長さ {s.length:.2f} s")
    ms = [n.midi for n in s.notes]
    vs = [n.velocity for n in s.notes]
    lines.append(f"  音 {len(s.notes)}(MIDI {min(ms)}〜{max(ms)})、ベロシティ {min(vs)}〜{max(vs)}"
                 f"(押す力 {velocity_to_gf(min(vs), tb):.0f}〜{velocity_to_gf(max(vs), tb):.0f} gf)、"
                 f"ペダルの変化 {len(s.pedal)}(踏む {sum(d for _, d in s.pedal)} 回)")
    on: dict = {}
    for n in s.notes:
        on.setdefault(round(n.t_on, 4), []).append(n.midi)
    ch = sorted((t, len(v)) for t, v in on.items() if len(v) >= 5)
    lines.append("  5 音以上の和音: " + "、".join(f"{t:.2f} s {k} 音" for t, k in ch))
    lines.append("  A0: " + "、".join(f"{n.t_on:.2f} s" for n in s.notes if n.midi == 21)
                 + "  C8: " + "、".join(f"{n.t_on:.2f} s" for n in s.notes if n.midi == 108))
    d5 = [n for n in s.notes if n.midi == 74 and 9 <= n.t_on < 11]
    lines.append(f"  連打: D5 × {len(d5)}({d5[0].t_on:.2f}〜{d5[-1].t_on:.2f} s、{(d5[1].t_on - d5[0].t_on) * 1e3:.0f} ms おき、"
                 f"vel {min(n.velocity for n in d5)}〜{max(n.velocity for n in d5)})")
    cr = [n for n in s.notes if 16 * 60 / 90 - 1e-6 <= n.t_on < 20 * 60 / 90 and n.midi >= 60]
    lines.append(f"  クレッシェンド: {len(cr)} 音 C4→C8、vel {cr[0].velocity}→{cr[-1].velocity}")
    lines.append("")
    lines.append("## 変換と計算(demo.mid)")
    lines.append(f"  頭に足した無音 {meta['offset'] * 1e3:.0f} ms、長さ {meta['length']:.1f} s、印 {meta['flags']}")
    lines.append(f"  hammer_strike {meta['hammer_strike']}/{meta['notes']}。打弦 − ノートオン: "
                 f"平均 {meta['strike_error']['mean_ms']:+.1f} ms、最大 |差| {meta['strike_error']['max_abs_ms']:.1f} ms、"
                 f"p95 {meta['strike_error']['p95_abs_ms']:.1f} ms")
    lines.append(f"  計算の時間: " + "、".join(f"{k} {v:.1f} s" for k, v in meta["times_s"].items())
                 + f"(物理の 1 ステップ 平均 {meta['step_us_mean']:.0f} µs、最大 {meta['step_us_max'] / 1e3:.1f} ms)")
    lines.append(f"  音のピーク {meta['peak_dbfs']:.1f} dBFS。保存先 {c.dir.relative_to(ROOT)}")
    lines.append("")
    window_speed(meta, c.npz, lines)
    lines.append("")
    timing_plot(lines)
    lines.append("")
    lines.append(f"(このスクリプト {time.perf_counter() - t0:.0f} s)")
    (OUT / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
