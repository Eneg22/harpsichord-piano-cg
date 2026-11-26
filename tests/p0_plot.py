"""P0: 1 ステップの時間と鍵の数 N のグラフ(記録。判定しない)。

実行:  .venv/bin/python tests/p0_plot.py            (bench_before.csv と bench_after.csv から)
出力:  tests/output/p0/time_vs_n.png(合計の平均・99 パーセンタイルと N、対策の前後)
       tests/output/p0/breakdown_13.png(13 本・ばらばらの打鍵の内訳、対策の前後)
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(__file__).resolve().parent / "output" / "p0"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
TEXT2, GRID = "#666666", "#e5e5e5"
TARGET = {"total_mean_us": 600.0, "total_p99_us": 900.0}


def load(label: str) -> list[dict]:
    with open(OUT / f"bench_{label}.csv") as fh:
        return [dict(r, n=int(r["n"])) for r in csv.DictReader(fh)]


def style(ax) -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(TEXT2)
    ax.tick_params(colors=TEXT2)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def time_vs_n(before, after) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, col, title in zip(axes, ("total_mean_us", "total_p99_us"), ("mean", "99th percentile")):
        for rows, label, color in ((before, "before", BLUE), (after, "after", ORANGE)):
            r = sorted((x for x in rows if x["kind"] == "random"), key=lambda x: x["n"])
            ns, ys = [x["n"] for x in r], [float(x[col]) for x in r]
            ax.plot(ns, ys, color=color, lw=2, marker="o", ms=8, mec="white", mew=2, label=label)
            ax.annotate(f"{ys[-1]:.0f}", (ns[-1], ys[-1]), xytext=(6, 0), textcoords="offset points",
                        va="center", color="#191919", fontsize=9)
        ax.axhline(1000, color=TEXT2, lw=1, ls=":")
        ax.text(1, 1000, " 1 ms budget", va="bottom", color=TEXT2, fontsize=8)
        ax.axhline(TARGET[col], color=TEXT2, lw=1, ls="--")
        ax.text(1, TARGET[col], f" target {TARGET[col]:.0f} us", va="top", color=TEXT2, fontsize=8)
        ax.set_yscale("log")
        ax.set_xticks([1, 4, 13])
        ax.set_xlabel("keys N (random presses)", color=TEXT2)
        ax.set_title(f"step time, {title}", loc="left", fontsize=11)
        style(ax)
    axes[0].set_ylabel("us per 1 ms step (log)", color=TEXT2)
    axes[0].legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "time_vs_n.png", dpi=130)
    plt.close(fig)


def breakdown(before, after) -> None:
    parts = (("forces_mean_us", "forces", BLUE), ("step_mean_us", "stepSimulation", ORANGE),
             ("events_mean_us", "events", AQUA), ("pose_mean_us", "pose", YELLOW))
    fig, ax = plt.subplots(figsize=(8, 2.8))
    for y, (rows, label) in enumerate(((after, "after"), (before, "before"))):
        r = next(x for x in rows if x["n"] == 13 and x["kind"] == "random")
        left = 0.0
        for col, name, color in parts:
            w = float(r[col])
            ax.barh(y, w, left=left, color=color, edgecolor="white", linewidth=2, height=0.6,
                    label=name if y == 0 else None)
            left += w
        ax.text(left + 30, y, f"{left:.0f} us", va="center", fontsize=9)
    ax.set_yticks([0, 1], ["after", "before"])
    ax.set_xlabel("us per step, mean (13 keys, random presses)", color=TEXT2)
    ax.legend(frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    style(ax)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(OUT / "breakdown_13.png", dpi=130)
    plt.close(fig)


def main() -> None:
    before, after = load("before"), load("after")
    time_vs_n(before, after)
    breakdown(before, after)
    print(f"-> {OUT / 'time_vs_n.png'}, {OUT / 'breakdown_13.png'}")


if __name__ == "__main__":
    main()
