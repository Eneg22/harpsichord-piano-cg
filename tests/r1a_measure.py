"""R1a: 88 鍵のリアルタイム演奏の準備。案 A(弾いていない鍵のダンパーを計算する。src/physics/piano/idle_dampers.py)の前後の比較。

測るもの:
  physics  6 つの場面(各 SECONDS 秒、DIRECT、実時間の待ちなし、押す力 200 gf)で、1 ステップの時間(PianoRack.step 全体、
           姿勢の書き込みを含む)と起きている鍵の数。案 A の前(kinematic_idle_dampers=False = 今の 88 鍵)と後を同じ台本で回し、
           動きの違い(打弦の速さと時刻、イベントの数、弾いていない鍵のダンパーのイベントの時刻、ダンパーの角度、切り替えの飛び)も比べる
  audio    88 鍵の音源(src/audio/piano88.py。動画と同じ)を 128 サンプルのブロックで回し、ペダルを踏んで音を重ねたとき
           (10・20・40・60・88 音)の 1 ブロックの計算時間。持ち時間 = 128 / 48000 s = 2.67 ms
出力: tests/output/r1a/step_time.png、audio_load.png、summary.txt(+ physics.json、audio.json)
実行: .venv/bin/python tests/r1a_measure.py [--part physics|audio|all] [--seconds 10]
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
from e1a_step_time import CHORD_MIDI, HOLD_S, NOTE_S, WHITE, passage_midi  # noqa: E402

from src.events.types import EventKind  # noqa: E402
from src.input.commands import GF  # noqa: E402
from src.physics.piano.keyboard88 import PianoKeyboard88  # noqa: E402

OUT = ROOT / "tests" / "output" / "r1a"
FORCE_GF = 200.0
RAMP_S = 0.01
SCENES = ("rest", "chord", "pedal", "passage", "pc_worst", "octaves")
LABEL = {"rest": "休止", "chord": "和音", "pedal": "ペダル", "passage": "ペダル + パッセージ",
         "pc_worst": "PC キーボードの最悪", "octaves": "オクターブを渡る"}
PC13 = tuple(range(60, 73))       # C4〜C5(PC キーボードの 13 鍵)
REST_GAP = 0.5                    # [s] 前の音を離してからこれ以上 = 休止から押した(離して 約 0.24 s で眠る)
WATCH_KEY = 0                     # ダンパーの角度を比べる鍵(A0。どの場面でも弾かない)
FS, BLOCK = 48000.0, 128


def plan(scene: str, seconds: float):
    """([(押す時刻, 離す時刻, MIDI)], [(時刻, ペダル)])。rest〜passage は E1a と同じ。"""
    notes: list = []
    pedal: list = []
    if scene == "chord":
        t = 0.05
        while t < seconds:
            notes += [(t, t + 1.0, m) for m in CHORD_MIDI]
            t += 2.0
    elif scene == "pedal":
        t = 0.05
        while t < seconds:
            pedal += [(t, True), (t + 2.0, False)]
            t += 4.0
    elif scene == "passage":
        pedal = [(0.05, True)]
        seq = passage_midi()
        t, i = 0.3, 0
        while t < seconds:
            notes.append((t, t + HOLD_S, seq[i % len(seq)]))
            t += NOTE_S
            i += 1
    elif scene == "pc_worst":
        # 13 鍵(C4〜C5)を同時に 1 s 押して 0.5 s 離す、を繰り返す。ペダルは 0.5 s ごとに踏み替える(離して 0.1 s 後に踏む)
        t = 0.05
        while t < seconds:
            notes += [(t, t + 1.0, m) for m in PC13]
            t += 1.5
        pedal = [(0.02, True)]
        t = 0.5
        while t < seconds:
            pedal += [(t, False), (t + 0.1, True)]
            t += 0.5
    elif scene == "octaves":
        # ペダルを踏んだまま、13 鍵の窓(C2・C3・C4・C5・C6 から 1 オクターブ)を 1 s ごとに上下に渡り、
        # 窓の中の白鍵を 0.1 s おき(各 0.09 s)に上って下る(PC キーボードでオクターブを変えながら速く弾く)
        pedal = [(0.02, True)]
        bases = (36, 48, 60, 72, 84, 72, 60, 48)
        pat = [s for s in WHITE] + [12] + [s for s in WHITE[::-1]][:-1]
        t, i = 0.2, 0
        while t < seconds:
            base = bases[int((t - 0.2) // 1.0) % len(bases)]
            notes.append((t, t + 0.09, base + pat[i % len(pat)]))
            t += 0.1
            i += 1
    return notes, pedal


# ====================================================================== 物理
def run_scene(scene: str, seconds: float, kin: bool) -> dict:
    events: list = []
    kbd = PianoKeyboard88(share_pose=True, sink=events.append, kinematic_idle_dampers=kin)
    for _ in range(int(0.5 / kbd.dt)):         # 眠るまで(E1a と同じ)
        kbd.step()
    events.clear()
    if kin:
        kbd.idle.switch_log.clear()
    notes, pedal = plan(scene, seconds)
    n = int(round(seconds / kbd.dt))
    t0 = kbd.t
    times = np.zeros(n)
    awake = np.zeros(n, np.int16)
    phi = np.zeros(n)
    parts = np.zeros((n, 4))
    prev = [kbd.pose_angles(k)[5] for k in range(kbd.n)]
    on_prev = list(kbd.idle.on) if kin else None
    jump_sw, jump_all = [0.0], [0.0]     # 表示のダンパーの角度の 1 ステップの変化: 切り替えたステップ / それ以外の最大
    pi = 0
    pc = time.perf_counter
    for i in range(n):
        t = kbd.t - t0
        while pi < len(pedal) and pedal[pi][0] <= t:
            kbd.set_pedal(pedal[pi][1])
            pi += 1
        f = [0.0] * kbd.n
        for on, off, m in notes:
            if on <= t < off:
                f[m - 21] = FORCE_GF * GF * min(1.0, (t - on + 1e-3) / RAMP_S)
        for k in range(kbd.n):
            kbd.set_force(k, f[k])
        a = pc()
        _, st = kbd.step()
        times[i] = pc() - a
        parts[i] = (st.forces, st.step, st.events, st.pose)
        awake[i] = sum(1 for x in kbd.acts if not x.asleep)
        cur = [kbd.pose_angles(k)[5] for k in range(kbd.n)]
        phi[i] = cur[WATCH_KEY]
        if kin:
            on = kbd.idle.on
            for k in range(kbd.n):
                d = abs(cur[k] - prev[k])
                if on[k] != on_prev[k]:
                    jump_sw.append(d)
                elif d > jump_all[-1]:
                    jump_all.append(d)
            on_prev = list(on)
        prev = cur
    evs = [(e.t_sim - t0, e.key_id, e.kind.value, float(e.data.get("velocity", 0.0))) for e in events]
    sw = list(kbd.idle.switch_log) if kin else []
    kbd.close()
    us = times * 1e6
    pm = parts.mean(axis=0) * 1e6
    return dict(scene=scene, kin=kin, us=us, awake=awake, phi=phi, events=evs, switch=sw,
                parts_us=dict(forces=float(pm[0]), step=float(pm[1]), events=float(pm[2]), pose=float(pm[3])),
                disp_jump_switch=max(jump_sw), disp_jump_all=max(jump_all),
                played=sorted({m - 21 for _, _, m in notes}), n_notes=len(notes), notes=notes,
                mean=float(us.mean()), p99=float(np.percentile(us, 99)), max=float(us.max()),
                over=float((us > 1000).mean() * 100), awake_mean=float(awake.mean()), awake_max=int(awake.max()))


def by_key(evs, kind: str) -> dict[int, list]:
    d = defaultdict(list)
    for t, k, kd, v in evs:
        if kd == kind:
            d[k].append((t, v))
    return d


def compare(r0: dict, r1: dict) -> dict:
    """案 A の前(r0)と後(r1)の動きの違い。"""
    played = set(r0["played"])
    out = {}
    for kind in ("hammer_strike", "damper_lift", "damper_touch"):
        out["n_" + kind] = (sum(1 for e in r0["events"] if e[2] == kind), sum(1 for e in r1["events"] if e[2] == kind))
    s0, s1 = by_key(r0["events"], "hammer_strike"), by_key(r1["events"], "hammer_strike")
    # 鍵ごとの音の、前の音を離してからの間(休止から押したか)。打弦は鍵ごとに音と同じ順(数が同じとき)
    gaps = defaultdict(list)
    last_off: dict = {}
    for on, off, m in sorted(r0["notes"]):
        k = m - 21
        gaps[k].append(on - last_off.get(k, -np.inf))
        last_off[k] = off
    dv, dt, dv_rest, dv_quick, quick_self = [0.0], [0.0], [0.0], [0.0], [0.0]
    for k in s0:
        for i, ((ta, va), (tb, vb)) in enumerate(zip(s0[k], s1.get(k, []))):
            d = abs(vb / va - 1) * 100
            dv.append(d)
            dt.append(abs(tb - ta) * 1e3)
            (dv_rest if i < len(gaps[k]) and gaps[k][i] >= REST_GAP else dv_quick).append(d)
        # 前(全部を物理)の中での、休止でない押し直しの打弦の速さのばらつき(同じ鍵の最大 / 最小 − 1)
        v = [va for i, (_, va) in enumerate(s0[k]) if i < len(gaps[k]) and gaps[k][i] < REST_GAP]
        if len(v) >= 2:
            quick_self.append((max(v) / min(v) - 1) * 100)
    out["strike_dv_pct_max"], out["strike_dt_ms_max"] = max(dv), max(dt)
    out["strike_dv_rest_pct_max"], out["strike_dv_quick_pct_max"] = max(dv_rest), max(dv_quick)
    out["strike_quick_n"] = len(dv_quick) - 1
    out["strike_quick_self_spread_pct"] = max(quick_self)
    for kind in ("damper_lift", "damper_touch"):
        for grp, keys in (("idle", None), ("played", played)):
            a, b = by_key(r0["events"], kind), by_key(r1["events"], kind)
            ks = (set(a) | set(b)) - played if keys is None else (set(a) | set(b)) & played
            d, miss = [], 0
            for k in ks:
                la, lb = a.get(k, []), b.get(k, [])
                miss += abs(len(la) - len(lb))
                d += [abs(y[0] - x[0]) * 1e3 for x, y in zip(la, lb)]
            out[f"{kind}_{grp}_dt_ms_max"] = max(d) if d else 0.0
            out[f"{kind}_{grp}_dt_ms_mean"] = float(np.mean(d)) if d else 0.0
            out[f"{kind}_{grp}_count_diff"] = miss
    out["watch_phi_diff_max_rad"] = float(np.abs(r1["phi"] - r0["phi"]).max())
    out["disp_jump_switch_rad"], out["disp_jump_all_rad"] = r1["disp_jump_switch"], r1["disp_jump_all"]
    sw = r1["switch"]
    for kind in ("adopt", "release", "after_release"):
        v = [abs(x[3]) for x in sw if x[2] == kind]
        out[f"jump_{kind}_n"] = len(v)
        out[f"jump_{kind}_max_rad"] = max(v) if v else 0.0
    return out


def part_physics(seconds: float, scenes) -> dict:
    res = {}
    for sc in scenes:
        r0 = run_scene(sc, seconds, False)
        r1 = run_scene(sc, seconds, True)
        c = compare(r0, r1)
        print(f"{sc:9s} before mean {r0['mean']:5.0f} p99 {r0['p99']:5.0f} max {r0['max']:6.0f} over {r0['over']:5.2f}% "
              f"awake {r0['awake_mean']:4.1f}/{r0['awake_max']:2d} | after mean {r1['mean']:5.0f} p99 {r1['p99']:5.0f} "
              f"max {r1['max']:6.0f} over {r1['over']:5.2f}% awake {r1['awake_mean']:4.1f}/{r1['awake_max']:2d}", flush=True)
        print("   ", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in c.items()}, flush=True)
        res[sc] = dict(before={k: v for k, v in r0.items() if k not in ("events", "switch", "notes")},
                       after={k: v for k, v in r1.items() if k not in ("events", "switch", "notes")}, diff=c)
    return res


# ====================================================================== 音
def part_audio(counts=(0, 10, 20, 40, 60, 88), blocks_per_level: int = 400) -> dict:
    """ペダルを踏み、音を counts の数まで足していき、各段階で blocks_per_level ブロック(約 1 s)の計算時間を測る。
    鍵は 88 鍵から均等に選ぶ(低音から高音まで混ぜる)。打弦の速さは 2 m/s(中くらいの強さ)。"""
    from src.audio.synths import make_synth
    from src.events.types import Event
    from src.render.audio_export import synth_params
    t0 = time.perf_counter()
    syn = make_synth(FS, synth_params())
    print(f"audio params + synth: {time.perf_counter() - t0:.1f} s", flush=True)
    order = list(np.argsort(np.random.default_rng(1).permutation(88)))   # 鍵を混ぜた順(低音から高音まで散らす)
    t = 0.0
    syn.handle(Event(EventKind.PEDAL_DOWN, t, 0.0, 0, 0, {}))
    for k in range(88):                   # ペダルで全部のダンパーが上がる(音源はペダルでなく damper_lift で鳴り方が決まる)
        syn.handle(Event(EventKind.DAMPER_LIFT, t, 0.0, k, k, {}))
    for _ in range(200):                  # numba の最初のコンパイルを済ませる
        syn.render(BLOCK)
    budget = BLOCK / FS
    res, done = [], 0
    for c in counts:
        while done < c:
            k = int(order[done])
            syn.handle(Event(EventKind.HAMMER_STRIKE, t, 0.0, k, k, {"velocity": 2.0, "contact_pos": 0.12}))
            done += 1
        ts = np.zeros(blocks_per_level)
        for i in range(blocks_per_level):
            a = time.perf_counter()
            syn.render(BLOCK)
            ts[i] = time.perf_counter() - a
        r = dict(notes=c, active=int(syn.n_active() if callable(syn.n_active) else syn.n_active), mean_ms=float(ts.mean() * 1e3), p99_ms=float(np.percentile(ts, 99) * 1e3),
                 max_ms=float(ts.max() * 1e3), mean_pct=float(ts.mean() / budget * 100),
                 p99_pct=float(np.percentile(ts, 99) / budget * 100), ts=ts)
        print(f"notes {c:3d} active {r['active']:3d}: mean {r['mean_ms']:.3f} ms ({r['mean_pct']:.0f} %), "
              f"p99 {r['p99_ms']:.3f} ms ({r['p99_pct']:.0f} %), max {r['max_ms']:.3f} ms", flush=True)
        res.append(r)
    return dict(budget_ms=budget * 1e3, levels=res)


# ====================================================================== 出力
def plot_physics(res: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Hiragino Sans", "sans-serif"]
    fig, axs = plt.subplots(2, 3, figsize=(14, 7.5), sharey=True)
    for ax, sc in zip(axs.flat, res):
        hi = max(1500.0, *(np.percentile(res[sc][w]["us"], 99.9) * 1.1 for w in ("before", "after")))
        bins = np.linspace(0, hi, 100)
        for w, col, lab in (("before", "#c0504d", "案 A の前"), ("after", "#1f6fb4", "案 A の後")):
            r = res[sc][w]
            ax.hist(r["us"], bins=bins, histtype="step", lw=1.5, color=col,
                    label=f"{lab}: 平均 {r['mean']:.0f}, p99 {r['p99']:.0f} µs")
        ax.axvline(1000, color="k", ls="--", lw=1)
        ax.set_yscale("log")
        ax.set_title(LABEL[sc])
        ax.set_xlabel("1 ステップ [µs]")
        ax.legend(fontsize=8)
    axs[0, 0].set_ylabel("ステップ数")
    axs[1, 0].set_ylabel("ステップ数")
    fig.suptitle("R1a: 88 鍵の 1 ステップの時間(破線 = 持ち時間 1 ms)")
    fig.tight_layout()
    fig.savefig(OUT / "step_time.png", dpi=120)
    plt.close(fig)


def plot_audio(au: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Hiragino Sans", "sans-serif"]
    lv = au["levels"]
    x = [r["notes"] for r in lv]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(x, [r["mean_pct"] for r in lv], "o-", label="平均")
    ax.plot(x, [r["p99_pct"] for r in lv], "s-", label="p99")
    ax.plot(x, [r["max_ms"] / au["budget_ms"] * 100 for r in lv], "^:", label="最大")
    ax.axhline(70, color="#c0504d", ls="--", lw=1)
    ax.text(x[0], 72, "70 %", color="#c0504d")
    ax.axhline(100, color="k", ls="--", lw=1)
    ax.set_xlabel("鳴っている音の数(ペダルあり)")
    ax.set_ylabel(f"1 ブロックの計算時間 / 持ち時間 {au['budget_ms']:.2f} ms [%]")
    ax.set_title("R1a: 88 鍵の音源の重さ(128 サンプル、48 kHz)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "audio_load.png", dpi=120)
    plt.close(fig)


def summary(res: dict | None, au: dict | None, seconds: float) -> str:
    L = ["R1a: 88 鍵のリアルタイム演奏の準備(案 A = 弾いていない鍵のダンパーを計算する)", ""]
    if res:
        L += [f"## 物理の計算時間(各 {seconds:g} 秒、DIRECT、実時間の待ちなし、押す力 200 gf)", "",
              "| 場面 | 案 | 平均 µs | p99 µs | 最大 µs | 1 ms 超 | 起きている鍵 平均 | 最大 |", "|---|---|---|---|---|---|---|---|"]
        for sc, r in res.items():
            for w, lab in (("before", "前"), ("after", "後")):
                x = r[w]
                L.append(f"| {LABEL[sc]} | {lab} | {x['mean']:.0f} | {x['p99']:.0f} | {x['max']:.0f} | {x['over']:.2f} % | "
                         f"{x['awake_mean']:.1f} | {x['awake_max']} |")
        L += ["", "## 動きの違い(前 → 後)", "",
              "| 場面 | 打弦の数 | 打弦の速さの差 最大(休止から / 押し直し) | 打弦の時刻の差 最大 | lift の数 | touch の数 | 弾いていない鍵 lift 時刻差 最大 | touch 時刻差 最大 | 弾いた鍵 lift / touch 時刻差 最大 | A0 のダンパー角度差 最大 |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for sc, r in res.items():
            d = r["diff"]
            f = lambda k: f"{d[k][0]} → {d[k][1]}"
            L.append(f"| {LABEL[sc]} | {f('n_hammer_strike')} | {d['strike_dv_rest_pct_max']:.3f} % / "
                     f"{d['strike_dv_quick_pct_max']:.3f} %({d['strike_quick_n']} 回) | {d['strike_dt_ms_max']:.0f} ms | "
                     f"{f('n_damper_lift')} | {f('n_damper_touch')} | {d['damper_lift_idle_dt_ms_max']:.0f} ms | "
                     f"{d['damper_touch_idle_dt_ms_max']:.0f} ms | {d['damper_lift_played_dt_ms_max']:.0f} / "
                     f"{d['damper_touch_played_dt_ms_max']:.0f} ms | {d['watch_phi_diff_max_rad']:.2e} rad |")
        L += ["", f"休止から = 前の音を離してから {REST_GAP:g} s 以上(鍵は眠っている)。押し直し = それより短い(鍵がまだ動いている)。",
              "押し直しの打弦は、前(全部を物理)の中でも、同じ鍵・同じ力で回ごとにばらつく(同じ鍵の 最大/最小 − 1):",
              "  " + "、".join(f"{LABEL[sc]} {r['diff']['strike_quick_self_spread_pct']:.2f} %" for sc, r in res.items()
                            if r['diff']['strike_quick_n'] > 0)]
        L += ["", "## 切り替えのときのダンパーの角度の差(案 A の後)", "",
              "| 場面 | 計算へ(adopt)回数 | 差 最大 | 物理へ(release)回数 | 差 最大 | 戻した 2 ステップ後の差 最大 |", "|---|---|---|---|---|---|"]
        for sc, r in res.items():
            d = r["diff"]
            L.append(f"| {LABEL[sc]} | {d['jump_adopt_n']} | {d['jump_adopt_max_rad']:.2e} rad | {d['jump_release_n']} | "
                     f"{d['jump_release_max_rad']:.2e} rad | {d['jump_after_release_max_rad']:.2e} rad |")
        L += ["", "表示のダンパーの角度の 1 ステップの変化(案 A の後): 切り替えたステップの最大 / 切り替えていない鍵・ステップの最大", "",
              "| 場面 | 切り替えたステップ | 切り替えていないステップ |", "|---|---|---|"]
        for sc, r in res.items():
            d = r["diff"]
            L.append(f"| {LABEL[sc]} | {d['disp_jump_switch_rad']:.2e} rad | {d['disp_jump_all_rad']:.2e} rad |")
        L += ["", "## 1 ステップの内訳の平均 µs(力 + apply_inputs / stepSimulation / イベント / 姿勢の書き込み)", "",
              "| 場面 | 案 | 力 | stepSimulation | イベント | 姿勢 |", "|---|---|---|---|---|---|"]
        for sc, r in res.items():
            for w, lab in (("before", "前"), ("after", "後")):
                q = r[w]["parts_us"]
                L.append(f"| {LABEL[sc]} | {lab} | {q['forces']:.0f} | {q['step']:.0f} | {q['events']:.0f} | {q['pose']:.0f} |")
        L += ["", "release の差 = 物理の物体に残っていた角度(眠ったときの角度)と計算の角度の差。戻すときに計算の角度で上書きするので、",
              "表示とイベントの角度は飛ばない。表示の飛びに当たるのは「戻した 2 ステップ後の差」(起こすステップは Bullet が進めないため 1 ms 遅れる分)。"]
    if au:
        L += ["", f"## 音の重さ(88 鍵の音源、128 サンプル / ブロック、48 kHz、持ち時間 {au['budget_ms']:.2f} ms、ペダルあり)", "",
              "| 音の数 | 鳴っている鍵 | 平均 ms | 平均 % | p99 ms | p99 % | 最大 ms |", "|---|---|---|---|---|---|---|"]
        for r in au["levels"]:
            L.append(f"| {r['notes']} | {r['active']} | {r['mean_ms']:.3f} | {r['mean_pct']:.0f} % | {r['p99_ms']:.3f} | "
                     f"{r['p99_pct']:.0f} % | {r['max_ms']:.3f} |")
    return "\n".join(L) + "\n"


def _jsonable(x):
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items() if not isinstance(v, np.ndarray)}
    if isinstance(x, list):
        return [_jsonable(v) for v in x]
    return x


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="all", choices=("physics", "audio", "all"))
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--scenes", default=",".join(SCENES))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    res = au = None
    if args.part in ("physics", "all"):
        res = part_physics(args.seconds, args.scenes.split(","))
        plot_physics(res)
        (OUT / "physics.json").write_text(json.dumps(_jsonable(res), indent=1, ensure_ascii=False), encoding="utf-8")
    elif (OUT / "physics.json").exists():
        res = json.loads((OUT / "physics.json").read_text(encoding="utf-8"))
    if args.part in ("audio", "all"):
        au = part_audio()
        plot_audio(au)
        (OUT / "audio.json").write_text(json.dumps(_jsonable(au), indent=1), encoding="utf-8")
    elif (OUT / "audio.json").exists():
        au = json.loads((OUT / "audio.json").read_text(encoding="utf-8"))
    txt = summary(res, au, args.seconds)
    (OUT / "summary.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
