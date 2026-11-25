"""H3 ヘッドレステスト: 爪あり。100 回 押す→保持→離す し、上りの pluck を判定、下りの挙動を記録する。

pytest:      .venv/bin/python -m pytest tests/test_plectrum_h3.py -s
単体実行:    .venv/bin/python tests/test_plectrum_h3.py        (数値の要約を表示)
出力(tests/output/):
  plectrum_h3_steps.csv    … 毎ステップの値(前端の沈み、ジャックの高さ・速さ、爪の曲がり角、爪と弦の接触の有無と力、
                              damper_lift / damper_touch / pluck / pass_down / contact_lost)
  plectrum_h3_events.csv   … イベントの一覧(時刻、前端の沈み、ジャックの速さ、直前の接触力の最大、爪の最大の曲がり角 など)
  plectrum_h3_down.csv     … 1 打鍵ごとの下りの挙動(上から当たって弾いたか、引っかかったか、引っかかった位置)
  plectrum_h3_force.csv    … 押す力 ×1, ×2, ×4 の比較表
  plectrum_h3.png          … グラフ
ログはメモリ(リスト)に貯め、終わってからまとめて書き出す(ループ内でファイルに書かない)。

下りの扱い: タングがない(H4 で作る)ので、離すと爪が上から弦に当たる。ジャックが弦に引っかかって休止に戻らなかったサイクルは、
その位置を記録したうえで、次の打鍵の前に全関節を休止位置に戻す(reset_to_rest)。上りの判定を毎回「休止から押した」条件で行うため。
戻さない場合の挙動も別に数サイクル走らせて記録する(判定はしない)。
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
from src.physics.plectrum import PlectrumMonitor  # noqa: E402
from src.physics.units import GRAVITY_STD  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "output"
N_CYCLES = 100
SETTLE_S = 0.3
GF = GRAVITY_STD * 1e-3   # 1 gf [N]

STUCK_RISE_MM = 0.2       # 次に押す直前にジャックがこれ以上 上がったままなら「引っかかった」(H2 の休止のずれは 0.01 mm 未満)
FORCE_FACTORS = (1, 2, 4)  # 押す力の比較(判定なし)
FORCE_CYCLES = 5
NO_RESET_CYCLES = 10      # 休止に戻さない場合の観察(判定なし)
RAMP_S, RAMP_MAX_GF = 3.0, 60.0  # ゆっくり押す(準静的な「重さ」の測定): 0 → 60 gf を 3 秒で

COLUMNS = ["t_s", "cycle", "front_force_N", "front_dip_mm", "jack_rise_mm", "jack_vel_mm_s",
           "plectrum_angle_deg", "plectrum_contact", "plectrum_force_N", "plectrum_fz_N", "plectrum_normal_z",
           "tip_dy_mm", "tip_dz_mm", "damper_contact", "key_jack_contact",
           "damper_lift", "damper_touch", "pluck", "pass_down", "contact_lost"]
EV_COLUMNS = ["cycle", "event", "phase", "side", "t_s", "t_in_cycle_s", "front_dip_mm", "jack_rise_mm", "jack_vel_mm_s",
              "max_contact_force_N", "max_plectrum_angle_deg", "max_down_force_N", "front_weight_gf", "t_contact_s"]


def force_profile(tc: float, f: float, ramp: float, hold: float) -> float:
    """H1/H2 と同じ: 立ち上がり(ramp)→ 保持(hold)→ 0。"""
    if tc < ramp:
        return f * tc / ramp
    if tc < ramp + hold:
        return f
    return 0.0


def static_weight_gf(asm: KeyJackAssembly) -> float:
    """爪なしでの前端の静的な重さ [gf](鍵とジャックの重さによる支点まわりのモーメント ÷ 前端の腕)。"""
    g = abs(asm.sim.gravity)
    m = asm.kp.return_moment(g) + asm.jp.mass * g * asm.jack_x
    return m / asm.kp.pivot_from_front / GF


@dataclass
class Run:
    rows: np.ndarray
    events: list[dict] = field(default_factory=list)
    down: list[dict] = field(default_factory=list)   # サイクルごとの下りの挙動
    cycle_start: np.ndarray = None
    release_t: np.ndarray = None
    period: float = 0.0
    lever: float = 0.0
    static_gf: float = 0.0
    dip_range: tuple[float, float] = (0.0, 0.0)
    est: dict = field(default_factory=dict)
    stability: dict = field(default_factory=dict)

    def col(self, name: str) -> np.ndarray:
        return self.rows[:, COLUMNS.index(name)]

    def ev(self, name: str, cycle: int | None = None) -> list[dict]:
        return [e for e in self.events if e["event"] == name and (cycle is None or e["cycle"] == cycle)]


def run_cycles(n_cycles: int = N_CYCLES, force_factor: float = 1.0, reset_on_stuck: bool = True) -> Run:
    cid = p.connect(p.DIRECT)
    try:
        asm, inp, _ = build(cid, plectrum=True, tongue=False)
        asm.settle(SETTLE_S)
        dt = asm.sim.time_step
        lever = asm.jack_x / asm.kp.pivot_from_front
        period = inp.press_ramp + inp.hold + inp.rest
        spc = int(round(period / dt))
        t_rel = inp.press_ramp + inp.hold
        f_max = inp.press_force * force_factor
        mon = PlectrumMonitor()
        rows, events, down = [], [], []
        touching = asm.sample().ds_contact
        for c in range(n_cycles):
            for s in range(spc):
                tc = s * dt
                f = force_profile(tc, f_max, inp.press_ramp, inp.hold)
                asm.set_front_force(f)
                asm.step()
                smp = asm.sample()
                t = (c * spc + s + 1) * dt
                phase = "press" if tc < t_rel else "release"
                lift = touching and not smp.ds_contact
                touch = (not touching) and smp.ds_contact
                touching = smp.ds_contact
                flags = {"damper_lift": int(lift), "damper_touch": int(touch), "pluck": 0, "pass_down": 0,
                         "contact_lost": 0}
                for name in ("damper_lift", "damper_touch"):
                    if flags[name]:
                        events.append(dict(cycle=c, event=name, phase=phase, side="", t_s=t, t_in_cycle_s=t - c * spc * dt,
                                           front_dip_mm=smp.front_dip * 1e3, jack_rise_mm=smp.jack_rise * 1e3,
                                           jack_vel_mm_s=smp.jack_vel * 1e3))
                pe = mon.update(t, smp)
                if pe is not None:
                    flags[pe.name] = 1
                    events.append(dict(cycle=c, event=pe.name, phase=phase, side=pe.side, t_s=pe.t,
                                       t_in_cycle_s=pe.t - c * spc * dt, front_dip_mm=pe.front_dip * 1e3,
                                       jack_rise_mm=pe.jack_rise * 1e3, jack_vel_mm_s=pe.jack_vel * 1e3,
                                       max_contact_force_N=pe.max_force,
                                       max_plectrum_angle_deg=math.degrees(pe.max_angle),
                                       max_down_force_N=pe.max_down_force,
                                       # 爪が弦から受ける下向きの力を、てこの比で前端の力にした値 + 爪なしの静的な重さ
                                       front_weight_gf=pe.max_down_force * lever / GF + static_weight_gf(asm),
                                       t_contact_s=pe.t_contact))
                rows.append((t, c, f, smp.front_dip * 1e3, smp.jack_rise * 1e3, smp.jack_vel * 1e3,
                             math.degrees(smp.pl_angle), int(smp.pl_contact), smp.pl_force, smp.pl_fz, smp.pl_normal_z,
                             smp.pl_tip_dy * 1e3, smp.pl_tip_dz * 1e3, int(smp.ds_contact), int(smp.kj_contact),
                             *flags.values()))
            # 次に押す直前: ジャックが休止に戻ったか
            smp = asm.sample()
            stuck = smp.jack_rise * 1e3 > STUCK_RISE_MM
            down.append(dict(cycle=c, stuck=int(stuck), front_dip_mm=smp.front_dip * 1e3,
                             jack_rise_mm=smp.jack_rise * 1e3, plectrum_angle_deg=math.degrees(smp.pl_angle),
                             plectrum_contact=int(smp.pl_contact), plectrum_force_N=smp.pl_force,
                             key_jack_contact=int(smp.kj_contact),
                             n_pass_down=len([e for e in events if e["cycle"] == c and e["event"] == "pass_down"]),
                             n_contact_from_above=len([e for e in events if e["cycle"] == c and e.get("side") == "above"])
                             + int(mon.episode is not None and mon.episode.side == "above"),
                             reset=int(stuck and reset_on_stuck)))
            if stuck and reset_on_stuck:
                asm.reset_to_rest()
                mon.reset()
                touching = asm.sample().ds_contact
        r = Run(rows=np.array(rows, dtype=float), events=events, down=down)
        r.cycle_start = np.arange(n_cycles) * spc * dt
        r.release_t = r.cycle_start + t_rel
        r.period, r.lever = spc * dt, lever
        r.static_gf = static_weight_gf(asm)
        r.dip_range = (asm.pp.pluck_dip_min * 1e3, asm.pp.pluck_dip_max * 1e3)
        r.est = dict(pluck_angle_deg=math.degrees(asm.pl_pluck_angle_est), pluck_rise_mm=asm.pl_pluck_rise_est * 1e3,
                     pluck_dip_mm=asm.pl_pluck_rise_est / lever * 1e3,
                     touch_dip_mm=asm.pp.rest_gap / lever * 1e3, overlap_mm=asm.pl_overlap * 1e3,
                     kappa_Nmm_per_rad=asm.pp.torsion_stiffness * 1e3, k_tip_N_per_mm=asm.pp.tip_stiffness * 1e-3)
        r.stability = asm.pp.stability_numbers()
    finally:
        p.disconnect(cid)
    return r


def slow_ramp() -> dict:
    """前端の力を 0 → RAMP_MAX_GF に RAMP_S 秒かけて上げ、pluck した瞬間の力 = 準静的な「弾くときの重さ」を測る。"""
    cid = p.connect(p.DIRECT)
    try:
        asm, _, _ = build(cid, plectrum=True, tongue=False)
        asm.settle(SETTLE_S)
        dt = asm.sim.time_step
        mon = PlectrumMonitor()
        trace, res = [], {}
        f_peak_before = 0.0
        for k in range(int(RAMP_S / dt)):
            f = RAMP_MAX_GF * GF * k * dt / RAMP_S
            asm.set_front_force(f)
            asm.step()
            smp = asm.sample()
            trace.append((f / GF, smp.front_dip * 1e3, -smp.pl_fz * asm.jack_x / asm.kp.pivot_from_front / GF))
            pe = mon.update(k * dt, smp)
            if pe is not None and pe.name == "pluck" and not res:
                res = dict(force_at_pluck_gf=f / GF, dip_at_pluck_mm=pe.front_dip * 1e3,
                           max_down_force_gf_front=pe.max_down_force * asm.jack_x / asm.kp.pivot_from_front / GF)
            if res and k * dt > 0.05 + (res["force_at_pluck_gf"] / RAMP_MAX_GF) * RAMP_S:
                break
        res["static_weight_gf"] = static_weight_gf(asm)
        res["trace"] = np.array(trace)
    finally:
        p.disconnect(cid)
    return res


# ---------------------------------------------------------------- 解析
def analyze(r: Run) -> dict:
    n = len(r.cycle_start)
    out = {k: [] for k in ("n_pluck_press", "n_pluck_release", "lift_before_pluck", "pluck_dip", "pluck_vel",
                           "pluck_angle", "pluck_force", "front_weight", "n_up_episodes", "n_up_lost", "lift_dip")}
    for i in range(n):
        pl = r.ev("pluck", i)
        press = [e for e in pl if e["phase"] == "press"]
        out["n_pluck_press"].append(len(press))
        out["n_pluck_release"].append(len(pl) - len(press))
        lifts = r.ev("damper_lift", i)
        out["lift_dip"].append(lifts[0]["front_dip_mm"] if lifts else math.nan)
        out["lift_before_pluck"].append(bool(lifts and press and lifts[0]["t_s"] < press[0]["t_s"]))
        e = press[0] if press else None
        out["pluck_dip"].append(e["front_dip_mm"] if e else math.nan)
        out["pluck_vel"].append(e["jack_vel_mm_s"] if e else math.nan)
        out["pluck_angle"].append(e["max_plectrum_angle_deg"] if e else math.nan)
        out["pluck_force"].append(e["max_contact_force_N"] if e else math.nan)
        out["front_weight"].append(e["front_weight_gf"] if e else math.nan)
        # 下から当たった接触区間(上り)の数と、そのうち外れずに途切れたもの(すり抜け・取りこぼし)
        ups = [x for x in r.events if x["cycle"] == i and x.get("side") == "below"]
        out["n_up_episodes"].append(len(ups))
        out["n_up_lost"].append(len([x for x in ups if x["event"] == "contact_lost"]))
    return {k: np.array(v) for k, v in out.items()}


def down_summary(r: Run) -> dict:
    d = r.down
    plucks = [len(r.ev("pluck", i)) for i in range(len(d))]
    stuck = [x for x in d if x["stuck"]]
    return dict(n=len(d), n_stuck=len(stuck), plucks_per_cycle=plucks, n_pass_down=sum(x["n_pass_down"] for x in d),
                n_cycles_pass_down=sum(1 for x in d if x["n_pass_down"] > 0),
                n_contact_from_above=sum(x["n_contact_from_above"] for x in d),
                stuck_dip=[x["front_dip_mm"] for x in stuck], stuck_rise=[x["jack_rise_mm"] for x in stuck],
                stuck_angle=[x["plectrum_angle_deg"] for x in stuck],
                stuck_kj=[x["key_jack_contact"] for x in stuck])


# ---------------------------------------------------------------- 書き出し
def save_steps(r: Run) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / "plectrum_h3_steps.csv"
    ints = {"cycle", "plectrum_contact", "damper_contact", "key_jack_contact", "damper_lift", "damper_touch",
            "pluck", "pass_down", "contact_lost"}
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(COLUMNS)
        for row in r.rows:
            w.writerow([str(int(v)) if c in ints else f"{v:.7g}" for c, v in zip(COLUMNS, row)])
    return path


def save_events(r: Run) -> Path:
    path = OUT_DIR / "plectrum_h3_events.csv"
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(EV_COLUMNS)
        for e in r.events:
            w.writerow([f"{e[c]:.6g}" if isinstance(e.get(c), float) else e.get(c, "") for c in EV_COLUMNS])
    return path


def save_down(r: Run, r_noreset: Run) -> Path:
    path = OUT_DIR / "plectrum_h3_down.csv"
    keys = list(r.down[0].keys())
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["run"] + keys)
        for name, rr in (("reset_on_stuck", r), ("no_reset", r_noreset)):
            for x in rr.down:
                w.writerow([name] + [f"{x[k]:.6g}" if isinstance(x[k], float) else x[k] for k in keys])
    return path


def force_table(runs: dict[float, Run]) -> list[dict]:
    rows = []
    for f, rr in runs.items():
        a = analyze(rr)
        rows.append(dict(force_factor=f, press_force_gf=50 * f, n_cycles=len(rr.cycle_start),
                         n_pluck=int(a["n_pluck_press"].sum()),
                         pluck_dip_mm_mean=np.nanmean(a["pluck_dip"]), pluck_dip_mm_min=np.nanmin(a["pluck_dip"]),
                         pluck_dip_mm_max=np.nanmax(a["pluck_dip"]), jack_vel_mm_s_mean=np.nanmean(a["pluck_vel"]),
                         max_angle_deg=np.nanmax(a["pluck_angle"]), max_force_N=np.nanmax(a["pluck_force"]),
                         front_weight_gf_max=np.nanmax(a["front_weight"]),
                         n_stuck=down_summary(rr)["n_stuck"]))
    return rows


def save_force_table(rows: list[dict]) -> Path:
    path = OUT_DIR / "plectrum_h3_force.csv"
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(rows[0].keys())
        for x in rows:
            w.writerow([f"{v:.4g}" if isinstance(v, float) else v for v in x.values()])
    return path


def save_png(r: Run, a: dict, ramp: dict) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = r.col("t_s")
    tr0 = r.release_t[0] - r.cycle_start[0]
    fig, axs = plt.subplots(5, 1, figsize=(9, 18))

    def overlay(ax, cols, colors, labels, scale=1.0, xlim=None):
        for i, t0 in enumerate(r.cycle_start):
            m = (t > t0) & (t <= t0 + r.period + 1e-9)
            for c, col, lab in zip(cols, colors, labels):
                ax.plot(t[m] - t0, r.col(c)[m] * scale, lw=0.5, alpha=0.3, color=col, label=lab if i == 0 else None)
        ax.axvline(tr0, color="C3", lw=0.8, label="release")
        if xlim:
            ax.set_xlim(*xlim)

    ax = axs[0]
    overlay(ax, ["front_dip_mm", "jack_rise_mm"], ["C0", "C1"], ["front dip", "jack rise"])
    ax.axhspan(*r.dip_range, color="C2", alpha=0.08, label="pluck dip range (spec)")
    pe = r.ev("pluck")
    ax.plot([e["t_in_cycle_s"] for e in pe], [e["front_dip_mm"] for e in pe], "x", color="C2", ms=4, label="pluck")
    ax.set(title=f"Front dip and jack rise, {len(r.cycle_start)} cycles overlaid (stuck cycles reset before next press)",
           xlabel="t in cycle [s]", ylabel="[mm]")
    ax.legend(loc="upper right", fontsize=8)

    ax = axs[1]
    overlay(ax, ["plectrum_angle_deg"], ["C4"], ["plectrum bend angle (+ = tip down)"])
    ax.axhline(r.est["pluck_angle_deg"], color="C4", ls="--", lw=0.8,
               label=f"quasi-static estimate at pluck {r.est['pluck_angle_deg']:.1f} deg")
    ax.set(title="Plectrum bend angle", xlabel="t in cycle [s]", ylabel="[deg]")
    ax.legend(loc="upper right", fontsize=8)

    ax = axs[2]
    overlay(ax, ["plectrum_force_N"], ["C5"], ["plectrum-string normal force"], scale=1e3, xlim=(0, 0.06))
    ax.set(title="Plectrum-string contact force (press, zoom)", xlabel="t in cycle [s]", ylabel="[mN]")
    ax.legend(loc="upper right", fontsize=8)

    ax = axs[3]
    cyc = np.arange(1, len(a["pluck_dip"]) + 1)
    ax.plot(cyc, a["pluck_dip"], "o", ms=3, label="front dip at pluck [mm]")
    ax.plot(cyc, a["lift_dip"], "s", ms=3, label="front dip at damper_lift [mm]")
    ax.axhspan(*r.dip_range, color="C2", alpha=0.08)
    ax.set(title="Per cycle", xlabel="cycle", ylabel="[mm]")
    ax2 = ax.twinx()
    ax2.plot(cyc, a["pluck_vel"], "^", ms=3, color="C3", label="jack speed at pluck [mm/s]")
    ax2.set_ylabel("[mm/s]")
    ax.legend(loc="upper left", fontsize=8)
    ax2.legend(loc="upper right", fontsize=8)

    ax = axs[4]
    tr = ramp["trace"]
    ax.plot(tr[:, 1], tr[:, 0], lw=1, label="applied front force [gf]")
    ax.plot(tr[:, 1], tr[:, 2] + ramp["static_weight_gf"], lw=1,
            label="plectrum force x lever + static key weight [gf]")
    ax.axvline(ramp["dip_at_pluck_mm"], color="C2", lw=0.8, label=f"pluck ({ramp['force_at_pluck_gf']:.1f} gf)")
    ax.set(title=f"Slow press (0 -> {RAMP_MAX_GF:.0f} gf in {RAMP_S:.0f} s)", xlabel="front dip [mm]", ylabel="[gf]")
    ax.legend(loc="upper left", fontsize=8)

    fig.tight_layout()
    path = OUT_DIR / "plectrum_h3.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def summary(r: Run, a: dict, d: dict, d_nr: dict, table: list[dict], ramp: dict) -> str:
    st = r.stability
    lines = [
        f"estimate: overlap {r.est['overlap_mm']:.3f} mm, pluck angle {r.est['pluck_angle_deg']:.1f} deg, "
        f"pluck dip {r.est['pluck_dip_mm']:.2f} mm, touch dip {r.est['touch_dip_mm']:.2f} mm, "
        f"k_tip {r.est['k_tip_N_per_mm']:.3f} N/mm, kappa {r.est['kappa_Nmm_per_rad']:.3f} N*mm/rad",
        f"stability: k*dt^2/I real {st['k_dt2_over_I_real']:.0f}, sim {st['k_dt2_over_I_sim']:.2f}; "
        f"c*dt/I {st['c_dt_over_I_sim']:.2f}; natural freq sim {st['f_natural_sim_hz']:.0f} Hz (real ~{st['f_natural_real_hz']:.0f} Hz)",
        f"pluck per press   : {np.bincount(a['n_pluck_press'].astype(int)).tolist()} (index = count), "
        f"during release: {int(a['n_pluck_release'].sum())}",
        f"damper_lift first : {int(a['lift_before_pluck'].sum())}/{len(a['lift_before_pluck'])}, "
        f"dip at damper_lift {np.nanmin(a['lift_dip']):.3f}..{np.nanmax(a['lift_dip']):.3f} mm",
        f"pluck dip         : {np.nanmin(a['pluck_dip']):.3f} .. {np.nanmax(a['pluck_dip']):.3f} mm "
        f"(range {r.dip_range[0]:.1f}..{r.dip_range[1]:.1f})",
        f"jack speed @pluck : {np.nanmin(a['pluck_vel']):.1f} .. {np.nanmax(a['pluck_vel']):.1f} mm/s",
        f"max bend angle    : {np.nanmin(a['pluck_angle']):.2f} .. {np.nanmax(a['pluck_angle']):.2f} deg",
        f"max contact force : {np.nanmin(a['pluck_force']):.3f} .. {np.nanmax(a['pluck_force']):.3f} N",
        f"front weight (dyn): max {np.nanmax(a['front_weight']):.1f} gf (incl. static key weight {r.static_gf:.1f} gf)",
        f"front weight (slow ramp): pluck at {ramp['force_at_pluck_gf']:.1f} gf, dip {ramp['dip_at_pluck_mm']:.2f} mm",
        f"up episodes/cycle : {np.bincount(a['n_up_episodes'].astype(int)).tolist()}, lost before pluck {int(a['n_up_lost'].sum())}",
        f"down (reset)      : stuck {d['n_stuck']}/{d['n']}, pass_down {d['n_pass_down']} "
        f"(in {d['n_cycles_pass_down']} cycles), contacts from above {d['n_contact_from_above']}",
    ]
    if d["n_stuck"]:
        lines.append(f"  stuck position  : front dip {min(d['stuck_dip']):.2f}..{max(d['stuck_dip']):.2f} mm, "
                     f"jack rise {min(d['stuck_rise']):.2f}..{max(d['stuck_rise']):.2f} mm, "
                     f"bend {min(d['stuck_angle']):.1f}..{max(d['stuck_angle']):.1f} deg, "
                     f"key-jack contact {sum(d['stuck_kj'])}/{d['n_stuck']}")
    lines.append(f"down (no reset, {d_nr['n']} cycles): stuck {d_nr['n_stuck']}, pass_down {d_nr['n_pass_down']}, "
                 f"up plucks per cycle {d_nr['plucks_per_cycle']}")
    lines.append("force table (factor: n_pluck, dip mean [min..max] mm, jack speed mm/s, max angle, front weight gf, stuck):")
    for x in table:
        lines.append(f"  x{x['force_factor']}: {x['n_pluck']}/{x['n_cycles']}, {x['pluck_dip_mm_mean']:.2f} "
                     f"[{x['pluck_dip_mm_min']:.2f}..{x['pluck_dip_mm_max']:.2f}], {x['jack_vel_mm_s_mean']:.0f}, "
                     f"{x['max_angle_deg']:.1f} deg, {x['front_weight_gf_max']:.1f}, {x['n_stuck']}")
    return "\n".join(lines)


def run_all():
    r = run_cycles()
    a = analyze(r)
    r_nr = run_cycles(NO_RESET_CYCLES, reset_on_stuck=False)
    runs = {f: (r if f == 1 else run_cycles(FORCE_CYCLES, force_factor=f)) for f in FORCE_FACTORS}
    table = force_table(runs)
    ramp = slow_ramp()
    paths = [save_steps(r), save_events(r), save_down(r, r_nr), save_force_table(table), save_png(r, a, ramp)]
    text = summary(r, a, down_summary(r), down_summary(r_nr), table, ramp)
    return r, a, r_nr, table, ramp, paths, text


# ---------------------------------------------------------------- pytest
@pytest.fixture(scope="module")
def result():
    r, a, _, _, _, _, text = run_all()
    print("\n" + text)
    return r, a


def test_one_pluck_per_press_on_the_way_up(result):
    _, a = result
    assert np.all(a["n_pluck_press"] == 1), a["n_pluck_press"]
    assert np.all(a["n_pluck_release"] == 0), a["n_pluck_release"]


def test_damper_lifts_before_pluck(result):
    _, a = result
    assert a["lift_before_pluck"].all()


def test_pluck_dip_in_spec_range(result):
    r, a = result
    lo, hi = r.dip_range
    assert np.all((a["pluck_dip"] >= lo) & (a["pluck_dip"] <= hi)), (np.nanmin(a["pluck_dip"]), np.nanmax(a["pluck_dip"]))


def test_no_pass_through(result):
    """上りの接触は 1 打鍵に 1 区間で、途切れずに pluck で終わる(途中で外れずに離れたら、すり抜け・取りこぼし)。"""
    _, a = result
    assert np.all(a["n_up_episodes"] == 1), a["n_up_episodes"]
    assert a["n_up_lost"].sum() == 0


if __name__ == "__main__":
    *_, paths, text = run_all()
    print(text)
    print("\n".join(str(x) for x in paths))
