"""バックタッチ(休止側のフェルト)の前後比較: 離したあとの跳ね返り・戻り・イベント・連打の限界。

before = バックタッチなし(H5 まで。休止はジョイントの可動範囲の下限で止める)
after  = バックタッチあり(key.yaml の back_felt)

pytest:      .venv/bin/python -m pytest tests/test_backtouch.py -s
単体実行:    .venv/bin/python tests/test_backtouch.py          (比較表と、硬さ・減衰の比較を表示)
出力: tests/output/backtouch_steps_{before,after}.csv、backtouch_compare.csv、backtouch_sweep.csv、backtouch.png

跳ね返りの指標(離してから次に押すまで。前端の沈み dip は休止 = 0、下向きが正):
  arrive     … 離したあと、はじめて dip ≤ 0(休止位置に着いた)時刻
  overshoot  … 着いたあと、前端が休止より上に出た最大量(−min dip)[mm]
  rebound    … 上に出たあと、前端が休止より下へ戻った最大量(max dip)[mm]。これが「跳ね返って見える」動き
  reversals  … 着いたあと、前端の動きの向きが変わった回数(振れ幅 REV_MIN_MM 以上のものだけ)
  settle     … 離してから、|dip| < SETTLE_MM に入って以後出ない時刻 [ms]
"""
from __future__ import annotations

import csv
import dataclasses
import math
import sys
from pathlib import Path

import numpy as np
import pybullet as p
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.events.detector import KeyEventDetector  # noqa: E402
from src.events.types import EventKind  # noqa: E402
from src.physics.jack import KeyJackAssembly, build  # noqa: E402

pytestmark = [pytest.mark.slow]   # PA3: テストの整理

OUT_DIR = Path(__file__).resolve().parent / "output"
N_CYCLES = 100
SETTLE_S = 0.3
REV_MIN_MM = 0.005    # これより小さい振れは数えない(数値の揺れ)
SETTLE_MM = 0.005     # 休止に入ったとみなす前端の範囲
GAP_MM = 0.005        # ジャックが鍵から離れたとみなすすき間
REST_RISE_MM, REST_HOLD_S = 0.02, 0.010   # 「休止に戻った」の判定(H4 と同じ)
REPEAT_PERIODS_MS = (250, 200, 180, 170, 160, 150)
REPEAT_CYCLES = 20

COLS = ["t", "cycle", "dip_mm", "omega", "jack_mm", "gap_mm", "ds", "pl", "pl_nz", "damper_felt_mm", "back_N"]


def make(cid, backtouch: bool, key_override: dict | None = None):
    asm, inp, _ = build(cid, backtouch=backtouch)
    if key_override:
        # 仕様書を書き換えずに硬さ・減衰を比べる。組み立て直す
        p.resetSimulation(physicsClientId=cid)
        asm = KeyJackAssembly(dataclasses.replace(asm.kp, **key_override), asm.sim, asm.jp, cid, asm.pp, asm.tp)
    asm.settle(SETTLE_S)
    return asm, inp


def run(backtouch: bool, n_cycles: int = N_CYCLES, period_s: float | None = None, key_override: dict | None = None,
        plectrum: bool = True) -> dict:
    cid = p.connect(p.DIRECT)
    try:
        if plectrum:
            asm, inp = make(cid, backtouch, key_override)
        else:
            asm, inp, _ = build(cid, plectrum=False, backtouch=backtouch)
            asm.settle(SETTLE_S)
        dt = asm.sim.time_step
        hold, rest = (inp.hold, inp.rest) if period_s is None else ((period_s - inp.press_ramp) / 2,) * 2
        spc = int(round((inp.press_ramp + hold + rest) / dt))
        t_rel = inp.press_ramp + hold
        det = KeyEventDetector() if plectrum else None
        rows = []
        for c in range(n_cycles):
            for s in range(spc):
                tc = s * dt
                asm.set_front_force(inp.press_force * min(1.0, tc / inp.press_ramp) if tc < t_rel else 0.0)
                asm.step()
                m = asm.sample()
                t = (c * spc + s + 1) * dt
                if det is not None:
                    det.update(t, m)
                rows.append((t, c, m.front_dip * 1e3, m.omega, m.jack_rise * 1e3, m.jack_key_gap * 1e3, int(m.ds_contact),
                             int(m.pl_contact), m.pl_normal_z, m.felt_comp * 1e3, asm.key.back_felt_force))
        rest_dev = (asm.rest_angle_settled - asm.kp.rest_angle) * asm.kp.pivot_from_front * 1e3
        return dict(rows=np.array(rows), det=det, spc=spc, dt=dt, t_rel=t_rel, period=spc * dt, n=n_cycles,
                    rest_front_mm=rest_dev, back_comp_mm=asm.key.back_rest_comp * 1e3, kp=asm.kp)
    finally:
        p.disconnect(cid)


def cycle_metrics(r: dict) -> dict:
    a, dt, spc, t_rel = r["rows"], r["dt"], r["spc"], r["t_rel"]
    keys = ("arrive_ms", "overshoot_mm", "rebound_mm", "reversals", "settle_ms", "gap_max_mm", "gap_steps", "ds_toggles",
            "felt_over_mm", "pass_slow_pct", "touch_ms", "rest_ms", "n_lift", "n_pluck", "n_touch", "order_ok")
    out = {k: [] for k in keys}
    ev = r["det"].events if r["det"] else []
    for c in range(r["n"]):
        cyc = a[c * spc:(c + 1) * spc]
        tc = cyc[:, 0] - c * spc * dt
        rel = tc > t_rel
        dip, om, gap, ds = cyc[:, 2], cyc[:, 3], cyc[:, 5], cyc[:, 6]
        idx_rel = np.nonzero(rel)[0]
        arr = idx_rel[np.nonzero(dip[idx_rel] <= 0)[0]]
        if len(arr):
            i0 = arr[0]
            after = dip[i0:]
            imin = int(np.argmin(after))
            out["arrive_ms"].append((tc[i0] - t_rel) * 1e3)
            out["overshoot_mm"].append(max(0.0, -after.min()))
            out["rebound_mm"].append(max(0.0, after[imin:].max()))
            # 向きの変化: dip の極値を順に取り、隣の極値との差が REV_MIN_MM 以上のものを数える
            ext, last = [], after[0]
            d = np.sign(np.diff(after))
            turns = np.nonzero(d[1:] * d[:-1] < 0)[0] + 1
            for k in turns:
                if abs(after[k] - last) >= REV_MIN_MM:
                    ext.append(k)
                    last = after[k]
            out["reversals"].append(len(ext))
        else:
            for k in ("arrive_ms", "overshoot_mm", "rebound_mm", "reversals"):
                out[k].append(math.nan)
        outside = idx_rel[np.abs(dip[idx_rel]) >= SETTLE_MM]
        out["settle_ms"].append((tc[outside[-1]] - t_rel) * 1e3 + dt * 1e3 if len(outside) else 0.0)
        out["gap_max_mm"].append(gap[rel].max())
        out["gap_steps"].append(int((gap[rel] > GAP_MM).sum()))
        out["ds_toggles"].append(int(np.abs(np.diff(ds)).sum()))
        # ダンパーの布: 弦に載った直後の縮みの最大と、最後の値の差(載るときの揺れ)
        on = np.nonzero(rel & (ds == 1))[0]
        out["felt_over_mm"].append(cyc[on, 9].max() - cyc[-1, 9] if len(on) else math.nan)
        # 下りで爪が弦に当たる間に、鍵の角速度がどれだけ落ちたか(%)
        pl_dn = np.nonzero(rel & (cyc[:, 7] == 1) & (cyc[:, 8] < 0))[0]
        if len(pl_dn):
            w0, w1 = om[max(0, pl_dn[0] - 1)], om[pl_dn].max()  # 下りは ω < 0。いちばん遅くなったとき
            out["pass_slow_pct"].append((1 - w1 / w0) * 100 if w0 < 0 else math.nan)
        else:
            out["pass_slow_pct"].append(math.nan)
        # 休止に戻った時刻(ジャックの高さ。H4 と同じ判定)
        jk = cyc[:, 4]
        hold = int(round(REST_HOLD_S / dt))
        ok = rel & (np.abs(jk) < REST_RISE_MM)
        t_rest = math.nan
        run_len = 0
        for i in idx_rel:
            run_len = run_len + 1 if ok[i] else 0
            if run_len >= hold:
                t_rest = (tc[i - hold + 1] - t_rel) * 1e3
                break
        out["rest_ms"].append(t_rest)
        t0, t1 = c * spc * dt, (c + 1) * spc * dt
        ce = [e for e in ev if t0 < e.t_sim <= t1 + 1e-9
              and e.kind in (EventKind.DAMPER_LIFT, EventKind.PLUCK, EventKind.DAMPER_TOUCH)]   # A4 の接触は除く
        kinds = [e.kind for e in sorted(ce, key=lambda e: e.t_sim)]
        out["n_lift"].append(kinds.count(EventKind.DAMPER_LIFT))
        out["n_pluck"].append(kinds.count(EventKind.PLUCK))
        out["n_touch"].append(kinds.count(EventKind.DAMPER_TOUCH))
        out["order_ok"].append(kinds == [EventKind.DAMPER_LIFT, EventKind.PLUCK, EventKind.DAMPER_TOUCH])
        tt = [e.t_sim for e in ce if e.kind == EventKind.DAMPER_TOUCH]
        out["touch_ms"].append((tt[0] - t0 - t_rel) * 1e3 if tt else math.nan)
    return {k: np.array(v, dtype=float) for k, v in out.items()}


def repeat_limit(backtouch: bool, key_override: dict | None = None) -> list[dict]:
    res = []
    for ms in REPEAT_PERIODS_MS:
        r = run(backtouch, REPEAT_CYCLES, ms / 1e3, key_override)
        m = cycle_metrics(r)
        res.append(dict(period_ms=ms, plucks_ok=int((m["n_pluck"] == 1).sum()), order_ok=int(m["order_ok"].sum())))
    return res


def shortest_ok(rep: list[dict]) -> int | None:
    ok = [x["period_ms"] for x in rep if x["plucks_ok"] == REPEAT_CYCLES]
    return min(ok) if ok else None


def summarize(m: dict) -> dict:
    f = lambda x: (float(np.nanmean(x)), float(np.nanmax(x)))  # noqa: E731
    return dict(overshoot=f(m["overshoot_mm"]), rebound=f(m["rebound_mm"]), reversals=f(m["reversals"]),
                settle=f(m["settle_ms"]), gap=f(m["gap_max_mm"]), gap_steps=f(m["gap_steps"]),
                felt_over=f(m["felt_over_mm"]), pass_slow=f(m["pass_slow_pct"]), touch=f(m["touch_ms"]),
                rest=f(m["rest_ms"]), arrive=f(m["arrive_ms"]),
                events_ok=int(((m["n_lift"] == 1) & (m["n_pluck"] == 1) & (m["n_touch"] == 1)).sum()),
                order_ok=int(m["order_ok"].sum()), ds_toggles_max=int(np.nanmax(m["ds_toggles"])))


def sweep() -> list[dict]:
    """硬さ k [N/mm] と減衰 c [N·s/mm] の組み合わせ(各 10 回)。SI で KeyParams を上書きする。"""
    out = []
    for k in (3.0, 6.0, 10.0):
        for c in (0.010, 0.020, 0.030):
            ov = dict(back_stiffness=k * 1e3, back_damping=c * 1e3)
            r = run(True, 10, key_override=ov)
            s = summarize(cycle_metrics(r))
            out.append(dict(k_N_per_mm=k, c_N_s_per_mm=c, overshoot_mm=s["overshoot"][1], rebound_mm=s["rebound"][1],
                            reversals=s["reversals"][1], settle_ms=s["settle"][0], rest_front_mm=r["rest_front_mm"]))
    return out


def save_png(rb: dict, ra: dict) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2, 1, figsize=(9, 8))
    for r, lab, col in ((rb, "before (joint limit)", "C3"), (ra, "after (back-touch felt)", "C0")):
        a, spc, dt, t_rel = r["rows"], r["spc"], r["dt"], r["t_rel"]
        for c in range(min(r["n"], 20)):
            cyc = a[c * spc:(c + 1) * spc]
            t = (cyc[:, 0] - c * spc * dt - t_rel) * 1e3
            m = (t > 40) & (t < 160)
            kw = dict(color=col, lw=0.6, alpha=0.4, label=lab if c == 0 else None)
            axs[0].plot(t[m], cyc[m, 2], **kw)
            axs[1].plot(t[m], cyc[m, 4], **kw)
    for ax, yl, ttl in ((axs[0], "front dip [mm]", "Front of key after release (0 = rest, + = down)"),
                        (axs[1], "jack rise [mm]", "Jack after release")):
        ax.axhline(0, color="k", lw=0.5)
        ax.set(xlabel="time after release [ms]", ylabel=yl, title=ttl, ylim=(-0.15, 0.4))
        ax.legend(fontsize=8)
    fig.tight_layout()
    path = OUT_DIR / "backtouch.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def run_all(full: bool = True):
    rb, ra = run(False), run(True)
    mb, ma = cycle_metrics(rb), cycle_metrics(ra)
    sb, sa = summarize(mb), summarize(ma)
    rep_b, rep_a = repeat_limit(False), repeat_limit(True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for r, tag in ((rb, "before"), (ra, "after")):
        np.savetxt(OUT_DIR / f"backtouch_steps_{tag}.csv", r["rows"][: r["spc"] * 5], delimiter=",", fmt="%.6g",
                   header=",".join(COLS), comments="")
    with open(OUT_DIR / "backtouch_compare.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["metric", "before_mean", "before_max", "after_mean", "after_max"])
        for k in sb:
            if isinstance(sb[k], tuple):
                w.writerow([k, f"{sb[k][0]:.4g}", f"{sb[k][1]:.4g}", f"{sa[k][0]:.4g}", f"{sa[k][1]:.4g}"])
            else:
                w.writerow([k, sb[k], "", sa[k], ""])
    sw = []
    if full:
        sw = sweep()
        with open(OUT_DIR / "backtouch_sweep.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(sw[0].keys()))
            w.writeheader()
            w.writerows(sw)
        save_png(rb, ra)
    return dict(rb=rb, ra=ra, sb=sb, sa=sa, rep_b=rep_b, rep_a=rep_a, sweep=sw)


def text(R: dict) -> str:
    sb, sa = R["sb"], R["sa"]
    L = [f"rest front (after settle): before {R['rb']['rest_front_mm']:+.4f} mm, after {R['ra']['rest_front_mm']:+.4f} mm; "
         f"back felt compression at rest {R['ra']['back_comp_mm']:.4f} mm",
         f"{'metric (mean / max)':28s} {'before':>20s} {'after':>20s}"]
    for k, v in sb.items():
        if isinstance(v, tuple):
            L.append(f"{k:28s} {v[0]:9.4g} / {v[1]:9.4g} {sa[k][0]:9.4g} / {sa[k][1]:9.4g}")
        else:
            L.append(f"{k:28s} {v:20} {sa[k]:20}")
    L.append("repeat (period: plucks ok / 20) before: " + ", ".join(f"{x['period_ms']}:{x['plucks_ok']}" for x in R["rep_b"])
             + f" -> shortest {shortest_ok(R['rep_b'])} ms")
    L.append("repeat (period: plucks ok / 20) after : " + ", ".join(f"{x['period_ms']}:{x['plucks_ok']}" for x in R["rep_a"])
             + f" -> shortest {shortest_ok(R['rep_a'])} ms")
    for x in R["sweep"]:
        L.append(f"  sweep k {x['k_N_per_mm']:4.1f} N/mm c {x['c_N_s_per_mm']:.3f}: overshoot {x['overshoot_mm']:.3f} mm, "
                 f"rebound {x['rebound_mm']:.4f} mm, reversals {x['reversals']:.0f}, settle {x['settle_ms']:.1f} ms, "
                 f"rest {x['rest_front_mm']:+.4f} mm")
    return "\n".join(L)


# ---------------------------------------------------------------- pytest(after の判定)
@pytest.fixture(scope="module")
def result():
    R = run_all(full=False)
    print("\n" + text(R))
    return R


def test_rest_position_unchanged(result):
    assert abs(result["ra"]["rest_front_mm"]) < 0.005   # 休止の前端の高さ(0 mm)が 5 µm 以内


def test_no_rebound_with_backtouch(result):
    assert result["sa"]["rebound"][1] < REV_MIN_MM        # 休止より下へ戻る動き(跳ね返り)がない


def test_events_exactly_once(result):
    assert result["sa"]["events_ok"] == N_CYCLES and result["sa"]["order_ok"] == N_CYCLES
    assert result["sa"]["ds_toggles_max"] == 2           # ダンパーは 1 回離れて 1 回触れるだけ


def test_repeat_limit_not_worse(result):
    a, b = shortest_ok(result["rep_a"]), shortest_ok(result["rep_b"])
    assert a is not None and b is not None and a <= b


if __name__ == "__main__":
    print(text(run_all()))
