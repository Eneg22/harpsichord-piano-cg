"""H4 ヘッドレステスト: タングあり。押す→保持→離す を 100 回、リセットなしで連続して繰り返す。

pytest:      .venv/bin/python -m pytest tests/test_tongue_h4.py -s
単体実行:    .venv/bin/python tests/test_tongue_h4.py        (数値の要約を表示)
出力(tests/output/):
  tongue_h4_steps.csv   … 毎ステップの値(タングの角度、爪の曲がり角、爪と弦の接触の有無と力、ジャックの高さ、前端の沈み、
                           damper_lift / damper_touch / pluck / pass_down / tongue_return / contact_lost)
  tongue_h4_events.csv  … イベントの一覧
  tongue_h4_force.csv   … 押す力 ×1, ×2, ×4 の比較表
  tongue_h4_repeat.csv  … 連打(周期を短くしたとき)の結果
  tongue_h4.png         … グラフ
ログはメモリ(リスト)に貯め、終わってからまとめて書き出す。
"""
from __future__ import annotations

import csv
import dataclasses
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pybullet as p
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.physics.jack import KeyJackAssembly, build  # noqa: E402
from src.physics.plectrum import PlectrumMonitor  # noqa: E402
from src.physics.tongue import TongueMonitor  # noqa: E402
from src.physics.units import GRAVITY_STD  # noqa: E402

pytestmark = [pytest.mark.slow]   # PA3: テストの整理

OUT_DIR = Path(__file__).resolve().parent / "output"
N_CYCLES = 100
SETTLE_S = 0.3
GF = GRAVITY_STD * 1e-3

# 判定のしきい値(テスト側の仮置き)
REST_RISE_MM = 0.02        # ジャックの上昇の絶対値がこれ未満を「休止の範囲」とする(H2 の休止のずれは 0.01 mm 未満)
REST_HOLD_S = 0.010        # 離したあと、休止の範囲に続けてこの時間とどまったら「休止に戻った」
                           # (1 点だけで見ると、着地のわずかなはね返りと判定の時刻が重なって外れることがあった。H4 の周期 200 ms)
UP_DEV_MAX_DEG = 1.0       # 上り(爪が弦に触れている間)のタングの、休止角からのずれの上限(どちらの向きも)
DRIFT_JACK_MM = 0.01       # 100 回後の休止位置のずれ(1 回目の後との差)
DRIFT_ANGLE_DEG = 0.05     # タング・爪の角度のずれ
DIP_RANGE_MM = (2.0, 4.0)

FORCE_FACTORS = (1, 2, 4)
FORCE_CYCLES = 5
REPEAT_PERIODS_MS = (600, 400, 300, 250, 200, 180, 160, 150, 140, 130, 110, 100, 90, 80, 70, 60, 50)  # 連打: 押す→離すの周期
REPEAT_CYCLES = 20

COLUMNS = ["t_s", "cycle", "front_force_N", "front_dip_mm", "jack_rise_mm", "jack_vel_mm_s", "tongue_angle_deg",
           "tongue_stop_torque_Nmm", "plectrum_angle_deg", "plectrum_contact", "plectrum_force_N", "tip_dz_mm",
           "damper_contact", "key_jack_contact",
           "damper_lift", "damper_touch", "pluck", "pass_down", "tongue_return", "contact_lost"]
EV_COLUMNS = ["cycle", "event", "phase", "side", "t_s", "t_in_cycle_s", "front_dip_mm", "jack_rise_mm",
              "jack_vel_mm_s", "max_contact_force_N", "max_plectrum_angle_deg", "tongue_min_deg", "tongue_max_deg",
              "front_weight_gf", "t_contact_s", "tongue_max_open_deg", "t_open_s"]


def static_weight_gf(asm: KeyJackAssembly) -> float:
    g = abs(asm.sim.gravity)
    return (asm.kp.return_moment(g) + asm.jp.mass * g * asm.jack_x) / asm.kp.pivot_from_front / GF


@dataclass
class Run:
    rows: np.ndarray
    events: list[dict] = field(default_factory=list)
    ends: list[dict] = field(default_factory=list)   # サイクルの終わり(次に押す直前)の状態
    cycle_start: np.ndarray = None
    release_t: np.ndarray = None
    period: float = 0.0
    tongue_rest: float = 0.0
    static_gf: float = 0.0
    info: dict = field(default_factory=dict)

    def col(self, name: str) -> np.ndarray:
        return self.rows[:, COLUMNS.index(name)]

    def ev(self, name: str, cycle: int | None = None) -> list[dict]:
        return [e for e in self.events if e["event"] == name and (cycle is None or e["cycle"] == cycle)]


def run_cycles(n_cycles: int = N_CYCLES, force_factor: float = 1.0, period_s: float | None = None,
               tongue: bool = True, tongue_override: dict | None = None, keep_rows: bool = True) -> Run:
    """押す→保持→離す を n 回連続で(リセットなし)。period_s を渡すと、保持と休止を等分して周期を短くする。"""
    cid = p.connect(p.DIRECT)
    try:
        asm, inp, _ = build(cid, plectrum=True, tongue=tongue)
        if tongue_override:
            # パラメータの比較用(仕様書を書き換えずに試す)。組み立て直す
            p.resetSimulation(physicsClientId=cid)
            asm = KeyJackAssembly(asm.kp, asm.sim, asm.jp, cid, asm.pp, dataclasses.replace(asm.tp, **tongue_override))
        asm.settle(SETTLE_S)
        dt = asm.sim.time_step
        ramp = inp.press_ramp
        if period_s is None:
            hold, rest = inp.hold, inp.rest
        else:
            hold = rest = (period_s - ramp) / 2
        spc = int(round((ramp + hold + rest) / dt))
        t_rel = ramp + hold
        lever = asm.jack_x / asm.kp.pivot_from_front
        f_max = inp.press_force * force_factor
        mon = PlectrumMonitor()
        tmon = TongueMonitor(asm.rest_state.get("tongue", 0.0)) if asm.tp is not None else None
        static = static_weight_gf(asm)
        rows, events, ends = [], [], []
        touching = asm.sample().ds_contact
        hold_steps = int(round(REST_HOLD_S / dt))
        for c in range(n_cycles):
            t0c = c * spc * dt
            in_rest, t_rest = 0, None   # 離したあと休止の範囲に続けて入っているステップ数、戻ったと決まった時刻
            for s in range(spc):
                tc = s * dt
                f = f_max * min(1.0, tc / ramp) if tc < t_rel else 0.0
                asm.set_front_force(f)
                asm.step()
                smp = asm.sample()
                t = (c * spc + s + 1) * dt
                lift = touching and not smp.ds_contact
                touch = (not touching) and smp.ds_contact
                touching = smp.ds_contact
                flags = dict.fromkeys(["damper_lift", "damper_touch", "pluck", "pass_down", "tongue_return",
                                       "contact_lost"], 0)

                def add(name, te, **kw):
                    flags[name] = 1
                    tic = te - t0c
                    events.append(dict(cycle=c, event=name, phase="press" if tic <= t_rel + 1e-9 else "release",
                                       t_s=te, t_in_cycle_s=tic, **kw))
                if lift or touch:
                    add("damper_lift" if lift else "damper_touch", t, front_dip_mm=smp.front_dip * 1e3,
                        jack_rise_mm=smp.jack_rise * 1e3, jack_vel_mm_s=smp.jack_vel * 1e3)
                pe = mon.update(t, smp)
                if pe is not None:
                    add(pe.name, pe.t, side=pe.side, front_dip_mm=pe.front_dip * 1e3, jack_rise_mm=pe.jack_rise * 1e3,
                        jack_vel_mm_s=pe.jack_vel * 1e3, max_contact_force_N=pe.max_force,
                        max_plectrum_angle_deg=math.degrees(pe.max_angle),
                        tongue_min_deg=math.degrees(pe.tg_min), tongue_max_deg=math.degrees(pe.tg_max),
                        front_weight_gf=pe.max_down_force * lever / GF + static, t_contact_s=pe.t_contact)
                if tmon is not None:
                    te = tmon.update(t, smp.tg_angle)
                    if te is not None:
                        add("tongue_return", t, tongue_max_open_deg=math.degrees(te["max_open"]), t_open_s=te["t_open"])
                if tc >= t_rel and t_rest is None:
                    in_rest = in_rest + 1 if abs(smp.jack_rise) * 1e3 < REST_RISE_MM else 0
                    if in_rest >= hold_steps:
                        t_rest = t - (hold_steps - 1) * dt   # 範囲に入った時刻
                if keep_rows:
                    rows.append((t, c, f, smp.front_dip * 1e3, smp.jack_rise * 1e3, smp.jack_vel * 1e3,
                                 math.degrees(smp.tg_angle), smp.tg_stop_torque * 1e3, math.degrees(smp.pl_angle),
                                 int(smp.pl_contact), smp.pl_force, smp.pl_tip_dz * 1e3, int(smp.ds_contact),
                                 int(smp.kj_contact), *flags.values()))
            smp = asm.sample()
            ends.append(dict(cycle=c, t_rest=t_rest, jack_rise_mm=smp.jack_rise * 1e3, front_dip_mm=smp.front_dip * 1e3,
                             tongue_deg=math.degrees(smp.tg_angle), plectrum_deg=math.degrees(smp.pl_angle),
                             jack_q=asm.jack_state()[0], plectrum_contact=int(smp.pl_contact)))
        r = Run(rows=np.array(rows, dtype=float) if rows else np.zeros((0, len(COLUMNS))), events=events, ends=ends)
        r.cycle_start = np.arange(n_cycles) * spc * dt
        r.release_t = r.cycle_start + t_rel
        r.period = spc * dt
        r.tongue_rest = asm.rest_state.get("tongue", 0.0)
        r.static_gf = static
        if asm.tp is not None:
            tp = asm.tp
            r.info = dict(stability=tp.stability_numbers(), sim_inertia=tp.sim_inertia, real_inertia=tp.real_inertia,
                          rest_deg=math.degrees(r.tongue_rest), mount=asm.pl_mount_rel, pivot=asm.tg_pivot_rel)
    finally:
        p.disconnect(cid)
    return r


# ---------------------------------------------------------------- 解析
def analyze(r: Run) -> dict:
    n = len(r.cycle_start)
    keys = ("n_pluck_press", "n_pluck_release", "n_pass_down", "n_lost", "returned", "order_ok", "pluck_dip",
            "pluck_vel", "front_weight", "up_dev_min", "up_dev_max", "down_force", "down_dip", "tongue_open",
            "tongue_return_ms", "pass_after_release_ms", "touch_after_release_ms", "rest_after_release_ms")
    out = {k: [] for k in keys}
    rest = math.degrees(r.tongue_rest)
    for i in range(n):
        tr = r.release_t[i]
        pl = r.ev("pluck", i)
        press = [e for e in pl if e["phase"] == "press"]
        out["n_pluck_press"].append(len(press))
        out["n_pluck_release"].append(len(pl) - len(press))
        pd = r.ev("pass_down", i)
        out["n_pass_down"].append(len(pd))
        out["n_lost"].append(len(r.ev("contact_lost", i)))
        out["returned"].append(r.ends[i]["t_rest"] is not None)
        out["rest_after_release_ms"].append((r.ends[i]["t_rest"] - tr) * 1e3 if r.ends[i]["t_rest"] is not None else math.nan)
        lifts, touches = r.ev("damper_lift", i), r.ev("damper_touch", i)
        ok = (len(lifts) == 1 and len(press) == 1 and len(touches) == 1
              and lifts[0]["t_s"] < press[0]["t_s"] < touches[0]["t_s"])
        out["order_ok"].append(ok)
        e = press[0] if press else None
        out["pluck_dip"].append(e["front_dip_mm"] if e else math.nan)
        out["pluck_vel"].append(e["jack_vel_mm_s"] if e else math.nan)
        out["front_weight"].append(e["front_weight_gf"] if e else math.nan)
        out["up_dev_min"].append(e["tongue_min_deg"] - rest if e else math.nan)
        out["up_dev_max"].append(e["tongue_max_deg"] - rest if e else math.nan)
        d = pd[0] if pd else None
        out["down_force"].append(d["max_contact_force_N"] if d else math.nan)
        out["down_dip"].append(d["front_dip_mm"] if d else math.nan)
        out["pass_after_release_ms"].append((d["t_s"] - tr) * 1e3 if d else math.nan)
        out["touch_after_release_ms"].append((touches[0]["t_s"] - tr) * 1e3 if touches else math.nan)
        trn = [x for x in r.ev("tongue_return", i) if d and x["t_s"] >= d["t_s"]]
        out["tongue_open"].append(trn[0]["tongue_max_open_deg"] if trn else math.nan)
        out["tongue_return_ms"].append((trn[0]["t_s"] - d["t_s"]) * 1e3 if trn else math.nan)
    return {k: np.array(v, dtype=float) for k, v in out.items()}


def drift(r: Run) -> dict:
    """1 回目の後と最後の後の休止状態の差。"""
    a, b = r.ends[0], r.ends[-1]
    return dict(jack_mm=(b["jack_q"] - a["jack_q"]) * 1e3, tongue_deg=b["tongue_deg"] - a["tongue_deg"],
                plectrum_deg=b["plectrum_deg"] - a["plectrum_deg"])


def repeat_limit() -> list[dict]:
    out = []
    for ms in REPEAT_PERIODS_MS:
        r = run_cycles(REPEAT_CYCLES, period_s=ms / 1e3, keep_rows=False)
        a = analyze(r)
        ok = bool(np.all(a["n_pluck_press"] == 1) and np.all(a["n_pluck_release"] == 0))
        out.append(dict(period_ms=ms, hold_ms=(ms - 10) / 2, n_cycles=REPEAT_CYCLES,
                        plucks_ok=int(np.sum(a["n_pluck_press"] == 1)), ok=int(ok),
                        returned=int(np.sum(a["returned"])), n_pass_down=int(a["n_pass_down"].sum()),
                        pluck_dip_mean=float(np.nanmean(a["pluck_dip"])) if np.any(~np.isnan(a["pluck_dip"])) else math.nan))
    return out


def force_table() -> list[dict]:
    rows = []
    for f in FORCE_FACTORS:
        r = run_cycles(FORCE_CYCLES, force_factor=f, keep_rows=False)
        a = analyze(r)
        rows.append(dict(force_factor=f, press_force_gf=50 * f, n_pluck=int(a["n_pluck_press"].sum()),
                         n_returned=int(a["returned"].sum()), pluck_dip_mm=float(np.nanmean(a["pluck_dip"])),
                         jack_vel_mm_s=float(np.nanmean(a["pluck_vel"])), front_weight_gf=float(np.nanmax(a["front_weight"])),
                         up_dev_min_deg=float(np.nanmin(a["up_dev_min"])), up_dev_max_deg=float(np.nanmax(a["up_dev_max"])),
                         down_force_N=float(np.nanmax(a["down_force"]))))
    return rows


# ---------------------------------------------------------------- 書き出し
def save_csv(path: Path, header: list[str], rows) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        for x in rows:
            w.writerow([f"{v:.6g}" if isinstance(v, float) else v for v in x])
    return path


def save_all(r: Run, a: dict, table: list[dict], rep: list[dict]) -> list[Path]:
    ints = {"cycle", "plectrum_contact", "damper_contact", "key_jack_contact", "damper_lift", "damper_touch", "pluck",
            "pass_down", "tongue_return", "contact_lost"}
    steps = ([int(v) if c in ints else float(f"{v:.7g}") for c, v in zip(COLUMNS, row)] for row in r.rows)
    paths = [save_csv(OUT_DIR / "tongue_h4_steps.csv", COLUMNS, steps),
             save_csv(OUT_DIR / "tongue_h4_events.csv", EV_COLUMNS, ([e.get(c, "") for c in EV_COLUMNS] for e in r.events)),
             save_csv(OUT_DIR / "tongue_h4_force.csv", list(table[0].keys()), (x.values() for x in table)),
             save_csv(OUT_DIR / "tongue_h4_repeat.csv", list(rep[0].keys()), (x.values() for x in rep))]
    paths.append(save_png(r, a, rep))
    return paths


def save_png(r: Run, a: dict, rep: list[dict]) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = r.col("t_s")
    tr0 = r.release_t[0] - r.cycle_start[0]
    fig, axs = plt.subplots(5, 1, figsize=(9, 18))

    def overlay(ax, col, color, label, scale=1.0):
        for i, t0 in enumerate(r.cycle_start):
            m = (t > t0) & (t <= t0 + r.period + 1e-9)
            ax.plot(t[m] - t0, r.col(col)[m] * scale, lw=0.5, alpha=0.3, color=color, label=label if i == 0 else None)
        ax.axvline(tr0, color="C3", lw=0.8, label="release" if col == "front_dip_mm" else None)

    ax = axs[0]
    overlay(ax, "front_dip_mm", "C0", "front dip")
    overlay(ax, "jack_rise_mm", "C1", "jack rise")
    ax.axhspan(*DIP_RANGE_MM, color="C2", alpha=0.08, label="pluck dip range")
    for name, mk, col in (("pluck", "x", "C2"), ("pass_down", "v", "C4")):
        ev = r.ev(name)
        ax.plot([e["t_in_cycle_s"] for e in ev], [e["front_dip_mm"] for e in ev], mk, color=col, ms=4, label=name)
    ax.set(title=f"Front dip and jack rise, {len(r.cycle_start)} consecutive cycles (no reset)", xlabel="t in cycle [s]",
           ylabel="[mm]")
    ax.legend(loc="upper right", fontsize=8)

    ax = axs[1]
    overlay(ax, "tongue_angle_deg", "C5", "tongue angle (+ = escape)")
    overlay(ax, "plectrum_angle_deg", "C4", "plectrum bend (+ = tip down)")
    ax.set(title="Tongue and plectrum angles", xlabel="t in cycle [s]", ylabel="[deg]")
    ax.legend(loc="upper right", fontsize=8)

    ax = axs[2]
    overlay(ax, "plectrum_force_N", "C6", "plectrum-string normal force", scale=1e3)
    ax.set(title="Plectrum-string contact force (up: pluck, down: pass)", xlabel="t in cycle [s]", ylabel="[mN]")
    ax.legend(loc="upper right", fontsize=8)

    ax = axs[3]
    cyc = np.arange(1, len(a["pluck_dip"]) + 1)
    ax.plot(cyc, a["up_dev_min"], "o", ms=3, label="tongue dev. during up contact: min (into stop)")
    ax.plot(cyc, a["up_dev_max"], "s", ms=3, label="max (escape side)")
    ax.plot(cyc, a["tongue_open"], "^", ms=3, label="max open on the way down")
    ax.axhline(UP_DEV_MAX_DEG, color="k", lw=0.6, ls="--")
    ax.axhline(-UP_DEV_MAX_DEG, color="k", lw=0.6, ls="--", label=f"up threshold +-{UP_DEV_MAX_DEG} deg")
    ax.set(title="Tongue per cycle", xlabel="cycle", ylabel="[deg]")
    ax.legend(loc="center right", fontsize=8)

    ax = axs[4]
    ms = [x["period_ms"] for x in rep]
    ax.plot(ms, [x["plucks_ok"] for x in rep], "o-", label="cycles with exactly 1 pluck")
    ax.plot(ms, [x["returned"] for x in rep], "s--", label="cycles where jack reached rest before next press")
    ax.set(title=f"Repetition ({REPEAT_CYCLES} cycles each; hold = rest = (period - 10 ms) / 2)",
           xlabel="period [ms]", ylabel="cycles", xscale="log")
    ax.invert_xaxis()
    ax.legend(loc="lower left", fontsize=8)

    fig.tight_layout()
    path = OUT_DIR / "tongue_h4.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def summary(r: Run, a: dict, dr: dict, table: list[dict], rep: list[dict], r3: Run) -> str:
    st = r.info["stability"]
    ok_periods = [x["period_ms"] for x in rep if x["ok"]]
    first_fail = next((x["period_ms"] for x in rep if not x["ok"]), None)
    a3 = analyze(r3)
    L = [
        f"tongue: I_sim {r.info['sim_inertia']:.2e} kg m2 (x{st['inertia_factor']:.0f} real), "
        f"k_stop*dt^2/I {st['k_stop_dt2_over_I_sim']:.2f} (real {st['k_stop_dt2_over_I_real']:.0f}), "
        f"c*dt/I {st['c_stop_dt_over_I']:.2f}, return spring {st['f_spring_hz']:.1f} Hz, rest {r.info['rest_deg']:.3f} deg",
        f"pluck per press   : {np.bincount(a['n_pluck_press'].astype(int)).tolist()}, during release {int(a['n_pluck_release'].sum())}",
        f"pass_down         : {int(a['n_pass_down'].sum())}/{len(a['n_pass_down'])}, contact_lost {int(a['n_lost'].sum())}",
        f"returned to rest  : {int(a['returned'].sum())}/{len(a['returned'])} (|rise| < {REST_RISE_MM} mm for "
        f"{REST_HOLD_S*1e3:.0f} ms), {np.nanmean(a['rest_after_release_ms']):.0f} ms after release",
        f"order lift<pluck<touch: {int(a['order_ok'].sum())}/{len(a['order_ok'])}",
        f"pluck dip         : {np.nanmin(a['pluck_dip']):.3f} .. {np.nanmax(a['pluck_dip']):.3f} mm",
        f"tongue dev (up)   : {np.nanmin(a['up_dev_min']):+.3f} .. {np.nanmax(a['up_dev_max']):+.3f} deg (threshold +-{UP_DEV_MAX_DEG})",
        f"down: max contact force {np.nanmax(a['down_force']):.3f} N, pass at dip {np.nanmean(a['down_dip']):.2f} mm, "
        f"{np.nanmean(a['pass_after_release_ms']):.0f} ms after release; tongue open {np.nanmax(a['tongue_open']):.2f} deg, "
        f"returns {np.nanmin(a['tongue_return_ms']):.1f}..{np.nanmax(a['tongue_return_ms']):.1f} ms after pass",
        f"damper_touch      : {np.nanmean(a['touch_after_release_ms']):.0f} ms after release",
        f"drift after 100   : jack {dr['jack_mm']:+.2e} mm, tongue {dr['tongue_deg']:+.2e} deg, plectrum {dr['plectrum_deg']:+.2e} deg",
        f"front weight (dyn): max {np.nanmax(a['front_weight']):.1f} gf",
        "force table (factor: plucks, returned, dip mm, jack mm/s, front gf, tongue up dev deg, down force N):",
    ]
    for x in table:
        L.append(f"  x{x['force_factor']}: {x['n_pluck']}/{FORCE_CYCLES}, {x['n_returned']}/{FORCE_CYCLES}, "
                 f"{x['pluck_dip_mm']:.2f}, {x['jack_vel_mm_s']:.0f}, {x['front_weight_gf']:.1f}, "
                 f"{x['up_dev_min_deg']:+.2f}..{x['up_dev_max_deg']:+.2f}, {x['down_force_N']:.3f}")
    L.append("repeat (period ms: plucks ok / returned):  " + ", ".join(
        f"{x['period_ms']}:{x['plucks_ok']}/{x['returned']}" for x in rep))
    L.append(f"repeat limit      : shortest all-OK period {min(ok_periods) if ok_periods else None} ms, first failure {first_fail} ms")
    L.append(f"no tongue (H3 config, 10 cycles): plucks per cycle {a3['n_pluck_press'].astype(int).tolist()}, "
             f"returned {int(a3['returned'].sum())}/10")
    return "\n".join(L)


def run_all():
    r = run_cycles()
    a = analyze(r)
    dr = drift(r)
    table = force_table()
    rep = repeat_limit()
    r3 = run_cycles(10, tongue=False, keep_rows=False)
    paths = save_all(r, a, table, rep)
    return r, a, dr, r3, summary(r, a, dr, table, rep, r3), paths


# ---------------------------------------------------------------- pytest
@pytest.fixture(scope="module")
def result():
    r, a, dr, r3, text, _ = run_all()
    print("\n" + text)
    return r, a, dr, r3


def test_one_pluck_up_none_down(result):
    _, a, _, _ = result
    assert np.all(a["n_pluck_press"] == 1), a["n_pluck_press"]
    assert np.all(a["n_pluck_release"] == 0)


def test_jack_returns_every_cycle(result):
    _, a, _, _ = result
    assert a["returned"].all(), np.nonzero(~a["returned"].astype(bool))


def test_order_lift_pluck_touch(result):
    _, a, _, _ = result
    assert a["order_ok"].all()


def test_pluck_dip_range(result):
    _, a, _, _ = result
    lo, hi = DIP_RANGE_MM
    assert np.all((a["pluck_dip"] >= lo) & (a["pluck_dip"] <= hi)), (np.nanmin(a["pluck_dip"]), np.nanmax(a["pluck_dip"]))


def test_tongue_holds_on_the_way_up(result):
    _, a, _, _ = result
    assert np.nanmax(np.abs(a["up_dev_min"])) <= UP_DEV_MAX_DEG
    assert np.nanmax(np.abs(a["up_dev_max"])) <= UP_DEV_MAX_DEG


def test_rest_positions_do_not_drift(result):
    _, _, dr, _ = result
    assert abs(dr["jack_mm"]) < DRIFT_JACK_MM
    assert abs(dr["tongue_deg"]) < DRIFT_ANGLE_DEG and abs(dr["plectrum_deg"]) < DRIFT_ANGLE_DEG


def test_without_tongue_reproduces_h3_hang(result):
    *_, r3 = result
    a3 = analyze(r3)
    assert a3["n_pluck_press"][0] == 1 and a3["n_pluck_press"][1:].sum() == 0
    assert not a3["returned"].any()


if __name__ == "__main__":
    *_, text, paths = run_all()
    print(text)
    print("\n".join(str(x) for x in paths))
