"""H2 ヘッドレステスト: 鍵 + ジャック + ダンパーを 100 回 押す→保持→離す し、上昇量・ダンパーの離接・休止を判定する。

pytest:      .venv/bin/python -m pytest tests/test_jack_h2.py -s
単体実行:    .venv/bin/python tests/test_jack_h2.py        (数値の要約を表示)
出力(tests/output/):
  jack_h2_steps.csv   … 毎ステップの値(鍵の角度、前端の沈み、ジャックの高さ、各接触の有無と力、damper_lift/damper_touch)
  jack_h2_events.csv  … damper_lift / damper_touch の時刻と、そのときの前端の沈み
  jack_h2_strong.csv  … 強く押したとき(押す力 ×1, ×2, ×4, ×8)の毎ステップの値
  jack_h2.png         … グラフ
ログはメモリ(リスト)に貯め、終わってからまとめて書き出す(ループ内でファイルに書かない)。
"""
from __future__ import annotations

import csv
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pybullet as p
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.physics.jack import KeyJackAssembly, build  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "output"
N_CYCLES = 100
SETTLE_S = 0.3            # 最初に置いて落ち着かせる時間

# 判定のしきい値(テスト側の仮置き)
RISE_TOL = 0.10           # ジャックの上昇量は期待値の ±10%
RETURN_FRAC = 0.02        # H1 と同じ: 前端の沈みが仕様値の 2% 未満で「戻った」
SETTLE_AFTER_S = 0.05     # 戻ってからこの時間後〜次の押下までを「休止中」とする
REST_FORCE_RATIO_MAX = 0.2  # 休止時のダンパー接触力 / ジャックの重さ の上限(「十分小さい」の目安)
DRIFT_MAX_MM = 0.01       # ジャックの休止位置のずれの上限
JITTER_MAX_MM_S = 0.1     # 休止中のジャックの速さの上限

STRONG_FACTORS = (1, 2, 4, 8)  # 強く押す確認
STRONG_CYCLES = 3
# 仮の判定(H2 修正の目標)
SEP_GAP_MAX_MM = 0.3      # 50 gf: ジャックが鍵から離れる距離
SEP_TIME_MAX_MS = 5.0     # 50 gf: 離れている時間(1 回の連続区間)
RAIL_PEN_MAX_MM = 0.2     # ×8: レールへのめり込み
REBOUNCE_GAP_MM = 0.05    # これより大きく離れた区間を「跳ね」と数える(数値の小さなゆらぎは数えない)

COLUMNS = ["t_s", "front_force_N", "key_angle_rad", "front_dip_mm", "jack_rise_mm", "jack_vel_mm_s",
           "key_jack_contact", "key_jack_force_N", "damper_contact", "damper_force_N", "felt_comp_mm",
           "jack_rail_contact", "jack_rail_force_N", "jack_key_gap_mm", "key_felt_force_N",
           "rail_felt_force_N", "rail_felt_comp_mm", "rail_pen_mm", "damper_lift", "damper_touch"]


def force_profile(tc: float, f: float, ramp: float, hold: float) -> float:
    """H1 と同じ: 立ち上がり(ramp)→ 保持(hold)→ 0。"""
    if tc < ramp:
        return f * tc / ramp
    if tc < ramp + hold:
        return f
    return 0.0


@dataclass
class Run:
    rows: np.ndarray                       # COLUMNS の順の毎ステップの値
    events: list[tuple] = field(default_factory=list)  # (cycle, name, t, t_in_cycle, dip_mm, rise_mm)
    cycle_start: np.ndarray = None
    release_t: np.ndarray = None
    period: float = 0.0
    dt: float = 0.0
    spec_dip_mm: float = 0.0
    lever: float = 0.0                     # 支点〜ジャック中心 / 支点〜前端
    expected_rise_mm: float = 0.0
    geometric_rise_mm: float = 0.0
    jack_weight_n: float = 0.0
    rail_gap_rest_mm: float = 0.0          # 休止時のジャックの頭とレールのフェルトのすき間
    rail_felt_thickness_mm: float = 0.0

    def col(self, name: str) -> np.ndarray:
        return self.rows[:, COLUMNS.index(name)]


def run_cycles(n_cycles: int = N_CYCLES, force_factor: float = 1.0) -> Run:
    cid = p.connect(p.DIRECT)  # ヘッドレス(画面なし)
    try:
        asm, inp, _ = build(cid, plectrum=False)  # H2 は爪なしで実行する(H3 の爪は plectrum.yaml で有効)
        asm.settle(SETTLE_S)
        dt = asm.sim.time_step
        period = inp.press_ramp + inp.hold + inp.rest
        spc = int(round(period / dt))
        f_max = inp.press_force * force_factor
        rows: list[tuple] = []
        events: list[tuple] = []
        touching = asm.sample().ds_contact  # 休止中は触れている(前の状態との比較で離接を検出する)
        for c in range(n_cycles):
            for s in range(spc):
                tc = s * dt
                f = force_profile(tc, f_max, inp.press_ramp, inp.hold)
                asm.set_front_force(f)
                asm.step()
                smp = asm.sample()
                t = (c * spc + s + 1) * dt  # step() 後の時刻(settle の時間は含めない)
                lift = touching and not smp.ds_contact
                touch = (not touching) and smp.ds_contact
                touching = smp.ds_contact
                if lift or touch:
                    events.append((c, "damper_lift" if lift else "damper_touch", t, t - c * spc * dt,
                                   smp.front_dip * 1e3, smp.jack_rise * 1e3))
                rows.append((t, f, smp.angle, smp.front_dip * 1e3, smp.jack_rise * 1e3, smp.jack_vel * 1e3,
                             int(smp.kj_contact), smp.kj_force, int(smp.ds_contact), smp.ds_force,
                             smp.felt_comp * 1e3, int(smp.jr_contact), smp.jr_force,
                             smp.jack_key_gap * 1e3, smp.key_felt_force, smp.rail_felt_force,
                             smp.rail_felt_comp * 1e3,
                             # 硬いレールへのめり込み = フェルトの縮み − フェルトの厚み(正 = 硬いレールに入った)
                             (smp.rail_felt_comp - asm.jp.rail_felt_thickness) * 1e3,
                             int(lift), int(touch)))
        r = Run(rows=np.array(rows, dtype=float), events=events)
        r.cycle_start = np.arange(n_cycles) * spc * dt
        r.release_t = r.cycle_start + inp.press_ramp + inp.hold
        r.period, r.dt = spc * dt, dt
        r.spec_dip_mm = asm.kp.key_dip * 1e3
        r.lever = asm.jack_x / asm.kp.pivot_from_front
        r.expected_rise_mm = asm.expected_rise * 1e3
        r.geometric_rise_mm = asm.geometric_rise * 1e3
        r.jack_weight_n = asm.jp.mass * abs(asm.sim.gravity)
        # 休止時のジャックの頭とレールのフェルトのすき間 = フェルトに当たるときの上昇量
        r.rail_gap_rest_mm = (asm.rail_felt_z - asm.jack_rest_z - asm.jp.height) * 1e3
        r.rail_felt_thickness_mm = asm.jp.rail_felt_thickness * 1e3
    finally:
        p.disconnect(cid)
    return r


def analyze(r: Run) -> dict:
    t, dip, rise = r.col("t_s"), r.col("front_dip_mm"), r.col("jack_rise_mm")
    vel, ds_f = r.col("jack_vel_mm_s"), r.col("damper_force_N")
    n = len(r.cycle_start)
    out = {k: [] for k in ("hold_rise", "hold_dip", "hold_expected", "max_rise", "return_time", "rest_rise",
                           "rest_ds_force", "jitter", "n_lift", "n_touch", "lift_dip", "lift_t", "touch_t",
                           "order_ok")}
    ev = r.events
    for i in range(n):
        t0, tr, t1 = r.cycle_start[i], r.release_t[i], r.cycle_start[i] + r.period
        cyc = (t > t0) & (t <= t1 + 1e-9)
        k_hold = np.nonzero(cyc & (t <= tr))[0][-1]  # 離す直前(保持の終わり。揺れが収まった値)
        out["hold_rise"].append(rise[k_hold])
        out["hold_dip"].append(dip[k_hold])
        # 期待値 = その時点の前端の沈み × てこの比(仕様の 6 mm ではなく実測の沈みを使う)
        out["hold_expected"].append(dip[k_hold] * r.lever)
        out["max_rise"].append(rise[cyc].max())
        back = np.nonzero(cyc & (t > tr) & (dip < RETURN_FRAC * r.spec_dip_mm))[0]
        if len(back):
            t_back = t[back[0]]
            out["return_time"].append(t_back - tr)
            resting = cyc & (t >= t_back + SETTLE_AFTER_S)
            out["jitter"].append(np.abs(vel[resting]).max() if resting.any() else math.nan)
        else:
            out["return_time"].append(math.nan)
            out["jitter"].append(math.nan)
        k_end = np.nonzero(cyc)[0][-1]  # 次に押す直前
        out["rest_rise"].append(rise[k_end])
        out["rest_ds_force"].append(ds_f[k_end])
        lifts = [e for e in ev if e[0] == i and e[1] == "damper_lift"]
        touches = [e for e in ev if e[0] == i and e[1] == "damper_touch"]
        out["n_lift"].append(len(lifts))
        out["n_touch"].append(len(touches))
        out["lift_dip"].append(lifts[0][4] if lifts else math.nan)
        out["lift_t"].append(lifts[0][3] if lifts else math.nan)
        out["touch_t"].append(touches[0][3] if touches else math.nan)
        # 押している間に離れ、離した後に触れる(順序の確認)
        ok = (len(lifts) == 1 and len(touches) == 1 and lifts[0][2] <= tr < touches[0][2])
        out["order_ok"].append(ok)
    return {k: np.array(v) for k, v in out.items()}


def strong_runs() -> dict[float, Run]:
    return {f: run_cycles(STRONG_CYCLES, force_factor=f) for f in STRONG_FACTORS}


def separations(r: Run, i: int) -> list[tuple[float, float, float]]:
    """サイクル i の押している間(押し始め〜離す)に、鍵とジャックの接触力が 0 だった連続区間。
    戻り値: [(始まりの時刻 [s], 長さ [ms], 最大のすき間 [mm]), ...]"""
    t, gap, kj = r.col("t_s"), r.col("jack_key_gap_mm"), r.col("key_jack_contact")
    idx = np.nonzero((t > r.cycle_start[i]) & (t <= r.release_t[i]))[0]
    out, k = [], 0
    while k < len(idx):
        if kj[idx[k]] == 0:
            k0 = k
            while k < len(idx) and kj[idx[k]] == 0:
                k += 1
            seg = idx[k0:k]
            out.append((t[seg[0]], len(seg) * r.dt * 1e3, gap[seg].max()))
        k += 1
    return out


def analyze_strong(r: Run) -> dict:
    """離れた最大距離・時間、跳ねの回数、レールのフェルトの縮み、硬いレールへのめり込み(押している間)。"""
    t = r.col("t_s")
    res = dict(max_gap=0.0, max_sep_ms=0.0, rebounces=0, max_felt_comp=-np.inf, max_rigid_pen=-np.inf,
               max_key_felt_n=0.0, max_dip=0.0)
    for i in range(len(r.cycle_start)):
        m = (t > r.cycle_start[i]) & (t <= r.release_t[i])
        seps = separations(r, i)
        if seps:
            res["max_gap"] = max(res["max_gap"], max(x[2] for x in seps))
            res["max_sep_ms"] = max(res["max_sep_ms"], max(x[1] for x in seps))
            big = [x for x in seps if x[2] > REBOUNCE_GAP_MM]
            res["rebounces"] += max(0, len(big) - 1)  # 最初の 1 回(底に着いたときの離れ)は跳ねに数えない
        res["max_felt_comp"] = max(res["max_felt_comp"], r.col("rail_felt_comp_mm")[m].max())
        res["max_rigid_pen"] = max(res["max_rigid_pen"], r.col("rail_pen_mm")[m].max())
        res["max_key_felt_n"] = max(res["max_key_felt_n"], r.col("key_felt_force_N")[m].max())
        res["max_dip"] = max(res["max_dip"], r.col("front_dip_mm")[m].max())
    return res


# ---------------------------------------------------------------- 書き出し
def save_csv(r: Run, name: str) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / name
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(COLUMNS)
        ints = {"key_jack_contact", "damper_contact", "jack_rail_contact", "damper_lift", "damper_touch"}
        for row in r.rows:
            w.writerow([str(int(v)) if c in ints else f"{v:.7g}" for c, v in zip(COLUMNS, row)])
    return path


def save_events(r: Run) -> Path:
    path = OUT_DIR / "jack_h2_events.csv"
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["cycle", "event", "t_s", "t_in_cycle_s", "front_dip_mm", "jack_rise_mm"])
        for e in r.events:
            w.writerow([e[0], e[1], f"{e[2]:.4f}", f"{e[3]:.4f}", f"{e[4]:.5f}", f"{e[5]:.5f}"])
    return path


def save_strong_csv(strong: dict[float, Run]) -> Path:
    path = OUT_DIR / "jack_h2_strong.csv"
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["force_factor"] + COLUMNS)
        for f, r in strong.items():
            for row in r.rows:
                w.writerow([f] + [f"{v:.7g}" for v in row])
    return path


def save_png(r: Run, a: dict, strong: dict[float, Run]) -> Path:
    import matplotlib
    matplotlib.use("Agg")  # 画面なしで PNG だけ書く
    import matplotlib.pyplot as plt

    t = r.col("t_s")
    fig, axs = plt.subplots(4, 1, figsize=(9, 14))
    tr0 = r.release_t[0] - r.cycle_start[0]

    ax = axs[0]
    for i, t0 in enumerate(r.cycle_start):
        m = (t > t0) & (t <= t0 + r.period + 1e-9)
        ax.plot(t[m] - t0, r.col("front_dip_mm")[m], lw=0.5, alpha=0.3, color="C0",
                label="front dip" if i == 0 else None)
        ax.plot(t[m] - t0, r.col("jack_rise_mm")[m], lw=0.5, alpha=0.3, color="C1",
                label="jack rise" if i == 0 else None)
    ax.axhline(r.expected_rise_mm, color="C1", ls="--", lw=0.8, label=f"expected rise {r.expected_rise_mm:.2f} mm")
    ax.axvline(tr0, color="C3", lw=0.8, label="release")
    ax.set(title=f"Front dip and jack rise, {len(r.cycle_start)} cycles overlaid", xlabel="t in cycle [s]",
           ylabel="[mm]")
    ax.legend(loc="upper right", fontsize=8)

    ax = axs[1]
    for i, t0 in enumerate(r.cycle_start):
        m = (t > t0) & (t <= t0 + r.period + 1e-9)
        ax.plot(t[m] - t0, r.col("key_jack_force_N")[m] * 1e3, lw=0.5, alpha=0.3, color="C2",
                label="key-jack force" if i == 0 else None)
        ax.plot(t[m] - t0, r.col("damper_force_N")[m] * 1e3, lw=0.5, alpha=0.3, color="C4",
                label="damper-string force" if i == 0 else None)
    ax.axhline(r.jack_weight_n * 1e3, color="gray", ls="--", lw=0.8, label=f"jack weight {r.jack_weight_n*1e3:.0f} mN")
    ax.axvline(tr0, color="C3", lw=0.8)
    ax.set(title="Contact normal forces", xlabel="t in cycle [s]", ylabel="[mN]", ylim=(-5, 320))
    ax.legend(loc="upper right", fontsize=8)

    ax = axs[2]
    cyc = np.arange(1, len(a["lift_t"]) + 1)
    ax.plot(cyc, a["lift_t"] * 1e3, "o", ms=3, label="damper_lift (t in cycle)")
    ax.plot(cyc, (a["touch_t"] - tr0) * 1e3, "s", ms=3, label="damper_touch (t after release)")
    ax.set(title="Damper event times per cycle", xlabel="cycle", ylabel="[ms]")
    ax.ticklabel_format(axis="y", useOffset=False)
    ax2 = ax.twinx()
    ax2.plot(cyc, a["lift_dip"], "^", ms=3, color="C2", label="front dip at damper_lift [mm]")
    ax2.set_ylabel("front dip at lift [mm]")
    ax2.ticklabel_format(axis="y", useOffset=False)
    ax.legend(loc="upper left", fontsize=8)
    ax2.legend(loc="upper right", fontsize=8)

    ax = axs[3]
    for k, (f, rs) in enumerate(strong.items()):
        ts = rs.col("t_s")
        m = ts <= rs.cycle_start[1] if len(rs.cycle_start) > 1 else ts > 0
        ax.plot(ts[m], rs.col("jack_rise_mm")[m], lw=0.8, color=f"C{k}", label=f"jack rise, force x{f}")
        ax.plot(ts[m], rs.col("front_dip_mm")[m] * rs.lever, lw=0.6, ls=":", color=f"C{k}")
    ax.axhline(r.rail_gap_rest_mm, color="k", lw=0.8, label="rail felt surface (rise at contact)")
    ax.axhline(r.rail_gap_rest_mm + r.rail_felt_thickness_mm, color="k", ls="--", lw=0.8, label="rigid rail")
    ax.set(title="Strong press, 1st cycle (dotted = front dip x lever = key tail)", xlabel="t [s]",
           ylabel="[mm]", xlim=(0, 0.35), ylim=(-0.2, 7))
    ax.legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    path = OUT_DIR / "jack_h2.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def summary(r: Run, a: dict, strong: dict[float, Run]) -> str:
    rt = a["return_time"] * 1e3
    err = (a["hold_rise"] / a["hold_expected"] - 1) * 100
    ratio = a["rest_ds_force"] / r.jack_weight_n
    lines = [
        f"lever (pivot-jack / pivot-front): {r.lever:.4f}",
        f"hold dip           : {a['hold_dip'].min():.4f} .. {a['hold_dip'].max():.4f} mm (spec {r.spec_dip_mm:.1f})",
        f"jack rise (hold)   : {a['hold_rise'].min():.4f} .. {a['hold_rise'].max():.4f} mm, "
        f"expected {a['hold_expected'].mean():.4f} mm -> error {err.min():+.2f} .. {err.max():+.2f} %",
        f"  geometric (rear edge of jack on key): {r.geometric_rise_mm:.4f} mm at spec dip",
        f"jack rise (max)    : {a['max_rise'].max():.4f} mm (includes jack flying off the key at bottom)",
        f"damper lift/touch  : lifts {a['n_lift'].sum()}, touches {a['n_touch'].sum()}, "
        f"order ok {a['order_ok'].sum()}/{len(a['order_ok'])}",
        f"dip at damper_lift : {np.nanmin(a['lift_dip']):.4f} .. {np.nanmax(a['lift_dip']):.4f} mm "
        f"(t in cycle {np.nanmin(a['lift_t'])*1e3:.0f}..{np.nanmax(a['lift_t'])*1e3:.0f} ms)",
        f"damper_touch       : {np.nanmin(a['touch_t'] - (r.release_t[0]-r.cycle_start[0]))*1e3:.0f}.."
        f"{np.nanmax(a['touch_t'] - (r.release_t[0]-r.cycle_start[0]))*1e3:.0f} ms after release",
        f"rest damper force  : {a['rest_ds_force'].min()*1e3:.3f} .. {a['rest_ds_force'].max()*1e3:.3f} mN, "
        f"jack weight {r.jack_weight_n*1e3:.1f} mN -> ratio {ratio.min()*100:.2f} .. {ratio.max()*100:.2f} %",
        f"return time        : mean {np.nanmean(rt):.2f} ms, std {np.nanstd(rt):.3f}, "
        f"min {np.nanmin(rt):.0f}, max {np.nanmax(rt):.0f} ms",
        f"jack rest drift    : max |rise| at rest {np.abs(a['rest_rise']).max():.2e} mm",
        f"jack jitter at rest: max |v| {np.nanmax(a['jitter']):.2e} mm/s",
        f"rail felt gap rest : {r.rail_gap_rest_mm:.3f} mm (jack rise at which it touches the rail felt), "
        f"felt thickness {r.rail_felt_thickness_mm:.2f} mm",
        "press tests (press phase; separation = key-jack force 0; felt comp > 0 = into rail felt; "
        "rigid pen > 0 = into rigid rail):",
    ]
    for name, rs in [("main x1 (100 cycles)", r)] + [(f"x{f}", v) for f, v in strong.items()]:
        s = analyze_strong(rs)
        lines.append(f"  {name:20s}: max dip {s['max_dip']:.3f} mm, max gap {s['max_gap']:.3f} mm, "
                     f"longest sep {s['max_sep_ms']:.0f} ms, rebounces {s['rebounces']}, "
                     f"rail felt comp {s['max_felt_comp']:+.3f} mm, rigid pen {s['max_rigid_pen']:+.3f} mm, "
                     f"key felt max {s['max_key_felt_n']:.2f} N")
    return "\n".join(lines)


# ---------------------------------------------------------------- pytest
@pytest.fixture(scope="module")
def result():
    r = run_cycles()
    a = analyze(r)
    strong = strong_runs()
    save_csv(r, "jack_h2_steps.csv")
    save_events(r)
    save_strong_csv(strong)
    save_png(r, a, strong)
    print("\n" + summary(r, a, strong))
    return r, a


def test_jack_rise_matches_lever(result):
    _, a = result
    err = a["hold_rise"] / a["hold_expected"] - 1
    assert np.all(np.abs(err) <= RISE_TOL), err


def test_damper_lifts_and_touches_every_cycle(result):
    r, a = result
    n = len(r.cycle_start)
    assert a["n_lift"].sum() == n and a["n_touch"].sum() == n, (a["n_lift"].sum(), a["n_touch"].sum())
    assert a["order_ok"].all()


def test_rest_damper_force_small(result):
    r, a = result
    assert np.all(a["rest_ds_force"] > 0)
    assert np.all(a["rest_ds_force"] / r.jack_weight_n < REST_FORCE_RATIO_MAX)


def test_jack_rest_no_drift(result):
    _, a = result
    assert np.abs(a["rest_rise"]).max() < DRIFT_MAX_MM


def test_jack_no_jitter_at_rest(result):
    _, a = result
    assert not np.isnan(a["jitter"]).any(), "休止位置に戻らなかったサイクルがある"
    assert np.nanmax(a["jitter"]) < JITTER_MAX_MM_S


# ---- 仮の判定(H2 修正の目標)
@pytest.fixture(scope="module")
def strong():
    return {f: run_cycles(STRONG_CYCLES, force_factor=f) for f in (8,)}


def test_x1_separation_small(result):
    r, _ = result
    s = analyze_strong(r)
    assert s["max_gap"] <= SEP_GAP_MAX_MM and s["max_sep_ms"] <= SEP_TIME_MAX_MS, s


def test_x8_rail_penetration_small(strong):
    s = analyze_strong(strong[8])
    assert s["max_rigid_pen"] <= RAIL_PEN_MAX_MM, s


def test_x8_no_rebounce(strong):
    s = analyze_strong(strong[8])
    assert s["rebounces"] == 0, s


if __name__ == "__main__":
    r = run_cycles()
    a = analyze(r)
    strong = strong_runs()
    paths = [save_csv(r, "jack_h2_steps.csv"), save_events(r), save_strong_csv(strong), save_png(r, a, strong)]
    print(summary(r, a, strong))
    print("\n".join(str(x) for x in paths))
