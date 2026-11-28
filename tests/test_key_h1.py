"""H1 ヘッドレステスト: 鍵を 100 回 押す→保持→離す し、沈み量・戻り・ずれ・ジッターを判定する。

pytest:      .venv/bin/python -m pytest tests/test_key_h1.py -s
単体実行:    .venv/bin/python tests/test_key_h1.py [--dt 0.001]   (数値の要約を表示)
タイムステップ: 既定は仕様書の値。環境変数 KEY_H1_DT か --dt で上書きできる(比較用)。
出力:        tests/output/key_h1_dt{1/dt}.csv / .png
"""
from __future__ import annotations

import csv
import dataclasses
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pybullet as p
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.physics.key import HarpsichordKey, load_params  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "output"
N_CYCLES = 100

# 判定のしきい値(テスト側の仮置き)
DIP_TOL = 0.10            # 沈み量は仕様値の ±10%
RETURN_FRAC = 0.02        # 前端の沈みが仕様値の 2% 未満になったら「休止位置に戻った」とみなす
SETTLE_AFTER_S = 0.05     # 戻ってからこの時間後〜次の押下までを「休止中」としてジッターを見る
JITTER_MAX_RAD_S = 1e-3   # 休止中の角速度の上限(前端換算で約 0.23 mm/s)
DRIFT_MAX_MM = 0.05       # 休止位置のずれの上限


@dataclass
class RunResult:
    t: np.ndarray
    angle: np.ndarray
    omega: np.ndarray
    dip_mm: np.ndarray
    force_n: np.ndarray
    cycle_start: np.ndarray   # 各サイクルの押し始め時刻
    release_t: np.ndarray     # 各サイクルの離した時刻
    spec_dip_mm: float


def force_profile(tc: float, f: float, ramp: float, hold: float) -> float:
    """サイクル内時刻 tc での前端の力: 立ち上がり(ramp)→ 保持(hold)→ 0。"""
    if tc < ramp:
        return f * tc / ramp
    if tc < ramp + hold:
        return f
    return 0.0


def run_cycles(n_cycles: int = N_CYCLES, time_step: float | None = None) -> RunResult:
    kp, sim, inp, _ = load_params()
    # H2 で仕様書の後端荷重は無効にした(本物のジャックに置き換え)。H1 の再現のため、ここでだけ有効に戻す。
    kp = dataclasses.replace(kp, tail_enabled=True)
    if time_step is not None:
        sim = dataclasses.replace(sim, time_step=time_step)
    cid = p.connect(p.DIRECT)  # ヘッドレス(画面なし)。GUI より速く、決まった動きを再現できる
    try:
        key = HarpsichordKey(kp, sim, cid)
        dt = sim.time_step
        period = inp.press_ramp + inp.hold + inp.rest
        steps_per_cycle = int(round(period / dt))
        rows = []
        for c in range(n_cycles):
            for s in range(steps_per_cycle):
                tc = s * dt
                f = force_profile(tc, inp.press_force, inp.press_ramp, inp.hold)
                key.set_front_force(f)
                key.step()
                ang, om = key.joint_state()
                t = (c * steps_per_cycle + s + 1) * dt  # step() 後の時刻
                rows.append((t, ang, om, key.front_dip() * 1e3, f))
        arr = np.array(rows)
    finally:
        p.disconnect(cid)
    starts = np.arange(n_cycles) * steps_per_cycle * dt
    return RunResult(t=arr[:, 0], angle=arr[:, 1], omega=arr[:, 2], dip_mm=arr[:, 3], force_n=arr[:, 4],
                     cycle_start=starts, release_t=starts + inp.press_ramp + inp.hold,
                     spec_dip_mm=kp.key_dip * 1e3)


def analyze(r: RunResult) -> dict:
    n = len(r.cycle_start)
    period = r.cycle_start[1] - r.cycle_start[0] if n > 1 else r.t[-1]
    max_dip, ret_time, rest_dip, jitter = [], [], [], []
    thresh = RETURN_FRAC * r.spec_dip_mm
    for i in range(n):
        t0, tr, t1 = r.cycle_start[i], r.release_t[i], r.cycle_start[i] + period
        in_cycle = (r.t > t0) & (r.t <= t1 + 1e-9)
        max_dip.append(r.dip_mm[in_cycle].max())
        after = (r.t > tr) & in_cycle
        back = np.nonzero(after & (r.dip_mm < thresh))[0]
        if len(back) == 0:
            ret_time.append(math.nan)
            jitter.append(math.nan)
        else:
            t_back = r.t[back[0]]
            ret_time.append(t_back - tr)
            resting = in_cycle & (r.t >= t_back + SETTLE_AFTER_S)
            jitter.append(np.abs(r.omega[resting]).max() if resting.any() else math.nan)
        rest_dip.append(r.dip_mm[np.nonzero(in_cycle)[0][-1]])  # 次に押す直前の沈み量(=休止位置のずれ)
    return dict(max_dip=np.array(max_dip), return_time=np.array(ret_time),
                rest_dip=np.array(rest_dip), jitter=np.array(jitter))


def _tag(r: RunResult) -> str:
    return f"key_h1_dt{round(1 / (r.t[1] - r.t[0]))}"


def save_outputs(r: RunResult, a: dict) -> tuple[Path, Path]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUT_DIR / f"{_tag(r)}.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_s", "angle_rad", "omega_rad_s", "front_dip_mm", "front_force_N"])
        for row in zip(r.t, r.angle, r.omega, r.dip_mm, r.force_n):
            w.writerow([f"{row[0]:.6f}", f"{row[1]:.8e}", f"{row[2]:.8e}", f"{row[3]:.6f}", f"{row[4]:.5f}"])

    import matplotlib
    matplotlib.use("Agg")  # 画面なしで PNG だけ書く
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(3, 1, figsize=(9, 10))
    ax = axs[0]
    ax.plot(r.t, r.dip_mm, lw=0.6)
    ax.axhline(r.spec_dip_mm, color="gray", ls="--", lw=0.8, label=f"spec {r.spec_dip_mm:.1f} mm")
    ax.set(title=f"Front dip, {len(r.cycle_start)} cycles (dt = 1/{round(1 / (r.t[1] - r.t[0]))} s)", xlabel="t [s]", ylabel="dip [mm]")
    ax.legend(loc="upper right")

    ax = axs[1]
    period = r.cycle_start[1] - r.cycle_start[0]
    for t0 in r.cycle_start:
        m = (r.t > t0) & (r.t <= t0 + period + 1e-9)
        ax.plot(r.t[m] - t0, r.dip_mm[m], lw=0.5, alpha=0.4, color="C0")
    ax.axvline(r.release_t[0] - r.cycle_start[0], color="C3", lw=0.8, label="release")
    ax.axhline(r.spec_dip_mm, color="gray", ls="--", lw=0.8)
    ax.set(title="All cycles overlaid (aligned at press start)", xlabel="t in cycle [s]", ylabel="dip [mm]")
    ax.legend(loc="upper right")

    ax = axs[2]
    ax.plot(np.arange(1, len(a["return_time"]) + 1), a["return_time"] * 1e3, "o-", ms=3)
    ax.set(title="Return time after release (dip < 2% of spec)", xlabel="cycle", ylabel="return time [ms]")
    # ばらつきが計算誤差レベルだと自動の軸が 1e-10 まで拡大して誤解を招くので、平均 ±20 ms に固定する
    mean_rt = np.nanmean(a["return_time"]) * 1e3
    ax.set_ylim(mean_rt - 20, mean_rt + 20)
    ax.ticklabel_format(axis="y", useOffset=False)

    fig.tight_layout()
    png_path = OUT_DIR / f"{_tag(r)}.png"
    fig.savefig(png_path, dpi=120)
    plt.close(fig)
    return csv_path, png_path


def summary(r: RunResult, a: dict) -> str:
    rt = a["return_time"] * 1e3
    return "\n".join([
        f"spec dip           : {r.spec_dip_mm:.3f} mm",
        f"max dip per cycle  : min {a['max_dip'].min():.4f} / max {a['max_dip'].max():.4f} mm",
        f"return time        : mean {np.nanmean(rt):.2f} ms, std {np.nanstd(rt):.3f} ms, "
        f"min {np.nanmin(rt):.2f}, max {np.nanmax(rt):.2f} ms (step = {(r.t[1]-r.t[0])*1e3:.2f} ms)",
        f"rest drift (max)   : {np.abs(a['rest_dip']).max():.2e} mm",
        f"jitter |omega| max : {np.nanmax(a['jitter']):.2e} rad/s",
    ])


# ---------------------------------------------------------------- pytest
@pytest.fixture(scope="module")
def result():
    dt = os.environ.get("KEY_H1_DT")
    r = run_cycles(time_step=float(dt) if dt else None)
    a = analyze(r)
    save_outputs(r, a)
    print("\n" + summary(r, a))
    return r, a


@pytest.mark.smoke
def test_dip_reaches_spec(result):
    r, a = result
    lo, hi = (1 - DIP_TOL) * r.spec_dip_mm, (1 + DIP_TOL) * r.spec_dip_mm
    assert np.all((a["max_dip"] >= lo) & (a["max_dip"] <= hi)), a["max_dip"]


def test_returns_every_cycle(result):
    _, a = result
    assert not np.isnan(a["return_time"]).any(), "休止位置に戻らなかったサイクルがある"


def test_no_rest_drift(result):
    _, a = result
    assert np.abs(a["rest_dip"]).max() < DRIFT_MAX_MM


def test_no_jitter_at_rest(result):
    _, a = result
    assert np.nanmax(a["jitter"]) < JITTER_MAX_RAD_S


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--dt", type=float, default=None, help="タイムステップ [s](省略時は仕様書の値)")
    r = run_cycles(time_step=ap.parse_args().dt)
    a = analyze(r)
    c, png = save_outputs(r, a)
    print(summary(r, a))
    print(f"csv: {c}\npng: {png}")
