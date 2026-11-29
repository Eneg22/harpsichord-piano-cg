"""H6 ヘッドレステスト: 13 鍵(C4〜C5)。入力は GUI と同じ共通層(src/input の KeyboardInput)を通す。

1. 各鍵: 押す→離す を 20 回(仕様書の input: 押す 0.21 s → 離す 0.40 s)。
   毎回 damper_lift → pluck → damper_touch の順で、イベントの鍵の番号・弦の番号がその鍵であること。
   その間、他の鍵のイベントが 1 つも出ないこと。
2. 独立性: 1 の間の、隣の鍵(と他のすべての鍵)の前端の沈み・ジャックの上昇の最大値
   (その鍵を弾き始める直前の位置から。鍵を替える前に 1 s 休ませる)。
3. 同時押し: 和音 C4・E4・G4 / F4・A4・C5 / 全 13 鍵を 3 回ずつ。どの鍵も 1 回押すごとに pluck が 1 回。
4. 速い順番押し(グリッサンド): C4 → C5 を 30 ms 間隔で押す(各鍵 150 ms 押す)。取りこぼしなし。
   参考に 15 ms / 5 ms 間隔も測る(判定は 30 ms のみ)。

押す力は KeyboardInput の既定(50 gf = key.yaml の input.press_force)。力は段で加える(GUI と同じ。ランプなし)。

pytest:   .venv/bin/python -m pytest tests/test_keyboard_h6.py -s
単体実行: .venv/bin/python tests/test_keyboard_h6.py
出力(tests/output/): h6_cycles.csv(鍵ごとの要約)、h6_events.csv(全イベント)、h6_chords.csv、h6_gliss.csv、
                     h6_summary.txt、h6_keyboard.png
"""
from __future__ import annotations

import csv
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pybullet as p
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.events.keyboard_events import KeyboardEventLayer  # noqa: E402
from src.events.types import EventKind  # noqa: E402
from src.input.commands import GF, KeyboardInput  # noqa: E402
from src.physics.keyboard import build_keyboard  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "output"
N_CYCLES = 20
SETTLE_S = 0.3
MAIN_KINDS = (EventKind.DAMPER_LIFT, EventKind.PLUCK, EventKind.DAMPER_TOUCH)
CHORDS = {"C4-E4-G4": (0, 4, 7), "F4-A4-C5": (5, 9, 12), "all13": tuple(range(13))}
CHORD_REPEATS = 3
CHORD_HOLD_S, CHORD_REST_S = 0.30, 0.50
GLISS_INTERVALS_MS = (30, 15, 5)
GLISS_JUDGED_MS = 30
GLISS_HOLD_S = 0.15
GLISS_REPEATS = 3
GLISS_REST_S = 0.6
NEIGHBOR_MAX_UM = 0.01  # 他の鍵が動いてよい量の上限 [µm](判定用の仮置き。衝突を切っているので本来 0)
GAP_BEFORE_KEY_S = 1.0  # 鍵を替える前に全鍵を休ませる時間(前の鍵がまだ µm 単位で落ち着く途中の動きを、次の鍵の測定に入れない)


@dataclass
class Rig:
    """13 鍵 + イベント層 + 入力の共通層。step() で 1 ステップ進めて、イベントを集める。"""
    cid: int
    kbd: object
    ev: KeyboardEventLayer
    ki: KeyboardInput
    n: int = 0
    step_wall: list[float] = field(default_factory=list)

    @property
    def dt(self) -> float:
        return self.kbd.sim.time_step

    @property
    def t(self) -> float:
        return self.n * self.dt

    def step(self) -> None:
        for k in range(self.kbd.n):
            self.kbd.set_force(k, self.ki.force(k))
        t0 = time.perf_counter()
        self.kbd.step()
        self.n += 1
        self.ev.update(self.t, self.kbd.event_samples())
        self.step_wall.append(time.perf_counter() - t0)

    def run_for(self, seconds: float, watch: list[int] | None = None, base: dict | None = None) -> np.ndarray:
        """seconds だけ進める。watch の鍵の沈み・ジャックの上昇の、base(鍵 → (沈み, 上昇))からのずれの絶対値の最大 [m]
        を (鍵, 2) で返す。base がなければ休止位置からのずれ。"""
        mx = np.zeros((self.kbd.n, 2))
        for _ in range(int(round(seconds / self.dt))):
            self.step()
            for k in (watch or []):
                d, r = self.kbd.motion(k)
                d0, r0 = (base or {}).get(k, (0.0, 0.0))
                mx[k, 0] = max(mx[k, 0], abs(d - d0))
                mx[k, 1] = max(mx[k, 1], abs(r - r0))
        return mx


def make_rig() -> Rig:
    cid = p.connect(p.DIRECT)
    kbd, inp, _ = build_keyboard(cid)
    kbd.settle(SETTLE_S)
    return Rig(cid, kbd, KeyboardEventLayer(kbd.n), KeyboardInput(kbd.n, default_gf=inp.press_force / GF))


def main_events(evs, key: int | None = None):
    return [e for e in evs if e.kind in MAIN_KINDS and (key is None or e.key_id == key)]


# ---------------------------------------------------------------------- 1・2. 各鍵 20 回 + 独立性
def run_cycles() -> dict:
    rig = make_rig()
    kbd = rig.kbd
    inp_hold = 0.21    # 押す時間(仕様書の press_ramp + hold)
    inp_rest = 0.40
    rows, failures = [], []
    other_max = np.zeros((kbd.n, kbd.n, 2))   # [押した鍵, 見た鍵, (沈み, ジャック)]
    for k in range(kbd.n):
        ok_cycles, wrong_id, other_ev = 0, 0, 0
        pluck_dips = []
        rig.run_for(GAP_BEFORE_KEY_S)
        others = [j for j in range(kbd.n) if j != k]
        base = {j: kbd.motion(j) for j in others}   # 他の鍵の、この鍵を弾き始める前の位置(ここからのずれを測る)
        for c in range(N_CYCLES):
            t0 = rig.t
            n_before = {j: len(rig.ev.detectors[j].events) for j in range(kbd.n)}
            rig.ki.press(k, t=t0, source="script")
            m1 = rig.run_for(inp_hold, watch=others, base=base)
            rig.ki.release(k, t=rig.t, source="script")
            m2 = rig.run_for(inp_rest, watch=others, base=base)
            other_max[k] = np.maximum(other_max[k], np.maximum(m1, m2))
            mine = rig.ev.detectors[k].events[n_before[k]:]
            seq = [e.kind for e in main_events(mine)]
            if any(e.key_id != k or e.string_id != k for e in mine):
                wrong_id += 1
            other_ev += sum(len(rig.ev.detectors[j].events) - n_before[j] for j in others)
            if seq == list(MAIN_KINDS):
                ok_cycles += 1
            else:
                failures.append((k, c, [s.value for s in seq]))
            pluck_dips += [e.data["front_dip"] for e in mine if e.kind == EventKind.PLUCK]
        nb = [j for j in (k - 1, k + 1) if 0 <= j < kbd.n]
        rows.append(dict(key=k, note=kbd.kb.note_name(k), sharp=int(kbd.kb.is_sharp(k)), cycles=N_CYCLES,
                         ok_cycles=ok_cycles, wrong_id=wrong_id, other_key_events=other_ev,
                         pluck_dip_mean_mm=float(np.mean(pluck_dips) * 1e3) if pluck_dips else float("nan"),
                         neighbor_dip_max_um=float(max(other_max[k, j, 0] for j in nb) * 1e6),
                         neighbor_jack_max_um=float(max(other_max[k, j, 1] for j in nb) * 1e6),
                         others_dip_max_um=float(np.delete(other_max[k, :, 0], k).max() * 1e6),
                         others_jack_max_um=float(np.delete(other_max[k, :, 1], k).max() * 1e6)))
    st = np.array(rig.step_wall) * 1e6
    events = rig.ev.events
    p.disconnect(rig.cid)
    return dict(rows=rows, failures=failures, events=events, step_us_mean=float(st.mean()),
                step_us_p99=float(np.percentile(st, 99)), sim_s=rig.t)


# ---------------------------------------------------------------------- 3. 同時押し
def run_chords() -> list[dict]:
    rig = make_rig()
    out = []
    for name, keys in CHORDS.items():
        for r in range(CHORD_REPEATS):
            n_before = {k: len(rig.ev.detectors[k].events) for k in range(rig.kbd.n)}
            for k in keys:                  # 同じステップで押す
                rig.ki.press(k, t=rig.t, source="script")
            rig.run_for(CHORD_HOLD_S)
            for k in keys:
                rig.ki.release(k, t=rig.t, source="script")
            rig.run_for(CHORD_REST_S)
            per_key = {}
            for k in range(rig.kbd.n):
                evs = main_events(rig.ev.detectors[k].events[n_before[k]:])
                per_key[k] = [e.kind for e in evs]
            plucked = [k for k in keys if per_key[k] == list(MAIN_KINDS)]
            stray = [k for k in range(rig.kbd.n) if k not in keys and per_key[k]]
            plucks_t = [e.t_sim for k in keys for e in rig.ev.detectors[k].events[n_before[k]:]
                        if e.kind == EventKind.PLUCK]
            out.append(dict(chord=name, repeat=r, keys=len(keys), plucked=len(plucked),
                            missing=",".join(rig.kbd.kb.note_name(k) for k in keys if k not in plucked),
                            stray_keys=",".join(rig.kbd.kb.note_name(k) for k in stray),
                            pluck_spread_ms=(max(plucks_t) - min(plucks_t)) * 1e3 if plucks_t else float("nan")))
    p.disconnect(rig.cid)
    return out


# ---------------------------------------------------------------------- 4. グリッサンド
def run_gliss() -> list[dict]:
    out = []
    for iv_ms in GLISS_INTERVALS_MS:
        rig = make_rig()
        n = rig.kbd.n
        iv = iv_ms / 1e3
        for r in range(GLISS_REPEATS):
            n_before = {k: len(rig.ev.detectors[k].events) for k in range(n)}
            t0 = rig.t
            # 押す時刻 k·iv、離す時刻 k·iv + hold。1 ステップずつ進めながら、その時刻になった鍵を押す / 離す
            end = (n - 1) * iv + GLISS_HOLD_S
            while rig.t - t0 < end + 1e-9:
                tr = rig.t - t0
                for k in range(n):
                    if not rig.ki.down[k] and k * iv <= tr + 1e-9 < k * iv + GLISS_HOLD_S:
                        rig.ki.press(k, t=rig.t, source="script")
                    elif rig.ki.down[k] and tr + 1e-9 >= k * iv + GLISS_HOLD_S:
                        rig.ki.release(k, t=rig.t, source="script")
                rig.step()
            rig.ki.release_all(t=rig.t, source="script")
            rig.run_for(GLISS_REST_S)
            ok = [k for k in range(n) if [e.kind for e in main_events(rig.ev.detectors[k].events[n_before[k]:])]
                  == list(MAIN_KINDS)]
            plucks = sorted((e.t_sim, e.key_id) for k in range(n) for e in rig.ev.detectors[k].events[n_before[k]:]
                            if e.kind == EventKind.PLUCK)
            in_order = [kk for _, kk in plucks] == sorted(kk for _, kk in plucks)
            gaps = np.diff([t for t, _ in plucks]) * 1e3 if len(plucks) > 1 else np.array([0.0])
            out.append(dict(interval_ms=iv_ms, repeat=r, keys=n, plucked=len(ok),
                            missing=",".join(rig.kbd.kb.note_name(k) for k in range(n) if k not in ok),
                            plucks_in_key_order=int(in_order),
                            pluck_gap_min_ms=float(np.nanmin(gaps)), pluck_gap_max_ms=float(np.nanmax(gaps))))
        p.disconnect(rig.cid)
    return out


# ---------------------------------------------------------------------- 出力
def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.3f}" if isinstance(v, float) else v) for k, v in r.items()})


def save_outputs(cyc: dict, chords: list[dict], gliss: list[dict]) -> str:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_csv(OUT_DIR / "h6_cycles.csv", cyc["rows"])
    write_csv(OUT_DIR / "h6_chords.csv", chords)
    write_csv(OUT_DIR / "h6_gliss.csv", gliss)
    with open(OUT_DIR / "h6_events.csv", "w") as fh:
        fh.write("t_s,kind,key_id,string_id\n")
        for e in cyc["events"]:
            fh.write(f"{e.t_sim:.4f},{e.kind.value},{e.key_id},{e.string_id}\n")
    L = [f"cycles: {N_CYCLES} per key, sim {cyc['sim_s']:.1f} s, step (physics + events) mean "
         f"{cyc['step_us_mean']:.0f} us, p99 {cyc['step_us_p99']:.0f} us (DIRECT)"]
    for r in cyc["rows"]:
        L.append(f"  {r['key']:2d} {r['note']:4s} ok {r['ok_cycles']}/{r['cycles']} wrong_id {r['wrong_id']} "
                 f"other_ev {r['other_key_events']} pluck_dip {r['pluck_dip_mean_mm']:.2f} mm  neighbor max dip "
                 f"{r['neighbor_dip_max_um']:.4f} um jack {r['neighbor_jack_max_um']:.4f} um  (all others dip "
                 f"{r['others_dip_max_um']:.4f} jack {r['others_jack_max_um']:.4f} um)")
    for f in cyc["failures"][:20]:
        L.append(f"  FAIL key {f[0]} cycle {f[1]}: {f[2]}")
    for r in chords:
        L.append(f"chord {r['chord']:9s} #{r['repeat']}: plucked {r['plucked']}/{r['keys']} missing [{r['missing']}] "
                 f"stray [{r['stray_keys']}] pluck spread {r['pluck_spread_ms']:.1f} ms")
    for r in gliss:
        L.append(f"gliss {r['interval_ms']:2d} ms #{r['repeat']}: plucked {r['plucked']}/{r['keys']} missing [{r['missing']}] "
                 f"in order {r['plucks_in_key_order']} gap {r['pluck_gap_min_ms']:.0f}–{r['pluck_gap_max_ms']:.0f} ms")
    text = "\n".join(L)
    (OUT_DIR / "h6_summary.txt").write_text(text + "\n")
    plot(cyc)
    return text


def plot(cyc: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = cyc["rows"]
    fig, ax = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    x = [r["key"] for r in rows]
    names = [r["note"] for r in rows]
    ax[0].bar(x, [r["pluck_dip_mean_mm"] for r in rows],
              color=["#333" if r["sharp"] else "#bbb" for r in rows], edgecolor="k")
    ax[0].axhspan(2.0, 4.0, color="g", alpha=0.08)
    ax[0].set_ylabel("front dip at pluck [mm]")
    ax[0].set_title(f"H6: {N_CYCLES} press/release per key (grey = natural, black = sharp)")
    ax[1].bar(np.array(x) - 0.2, [r["others_dip_max_um"] for r in rows], width=0.4, label="other keys: max |dip|")
    ax[1].bar(np.array(x) + 0.2, [r["others_jack_max_um"] for r in rows], width=0.4, label="other keys: max |jack rise|")
    ax[1].set_ylabel("µm")
    ax[1].legend()
    ax[1].set_xticks(x, names)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "h6_keyboard.png", dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------------- pytest
@pytest.fixture(scope="module")
def results():
    cyc, chords, gliss = run_cycles(), run_chords(), run_gliss()
    print("\n" + save_outputs(cyc, chords, gliss))
    return cyc, chords, gliss


# ---------------------------------------------------------------------- 配置(左右の向き)
def front_camera_screen_x(points) -> list[float]:
    """H6 の GUI の既定カメラ(front。yaw −90, pitch −35。C2 で消した keyboard_gui.set_camera と同じ値)の画面の横の座標。
    大きいほど右。"""
    v = np.array(p.computeViewMatrixFromYawPitchRoll([0, 0, 0], 0.5, -90, -35, 0, 2)).reshape(4, 4).T
    return [float(v[0, :3] @ np.asarray(q) + v[0, 3]) for q in points]


def test_layout_left_c4_right_c5():
    """奏者の側から見て 左 = C4、右 = C5。弦は左ほど長い。PC キーは A=C4 … K=C5。1 鍵の中の部品は全鍵で同じ相対位置。
    頭はピアノの寸法と黒鍵の寄り方、色は反転。黒鍵の釣り合いは白鍵と同じ。"""
    cid = p.connect(p.DIRECT)
    try:
        kbd, _, _ = build_keyboard(cid)
        kb = kbd.kb
        pos = lambda b: np.array(p.getBasePositionAndOrientation(b, physicsClientId=cid)[0])  # noqa: E731
        key_pos = [pos(a.key.body) for a in kbd.keys]
        # 1. 画面の上で鍵 0 → 12 が左から右へ並ぶ(実際の物体の位置を投影)
        sx = front_camera_screen_x(key_pos)
        assert all(b > a for a, b in zip(sx, sx[1:])), sx
        # 2. 見た目の弦の長さ(衝突形状の外接箱の x の幅)が左ほど長い
        lens = []
        for a in kbd.keys:
            lo, hi = p.getAABB(a.string, physicsClientId=cid)
            lens.append(hi[0] - lo[0])
        assert all(b < a for a, b in zip(lens, lens[1:])), lens
        # 3. 鍵の名前と PC キー
        assert [kb.note_name(k) for k in (0, 12)] == ["C4", "C5"]
        assert "".join(kb.pc_keys) == "awsedftgyhujk"
        # 4. 平行移動だけ: ジャック・レールの、鍵の支点からの y のずれが全鍵で同じ(鏡写しなら符号が変わる)
        dy = [(pos(a.jack)[1] - kb.key_y(k), pos(a.rail)[1] - kb.key_y(k)) for k, a in enumerate(kbd.keys)]
        assert np.allclose(dy, dy[0], atol=1e-9), dy
        # 5. 機構は半音ごとの等間隔(164.5 / 12 mm)
        assert np.allclose(np.diff([q[1] for q in key_pos]), -164.5e-3 / 12, atol=1e-9)
        # 6. 頭(見た目)はピアノの配置: 白鍵の手前の部分が 23.5 mm 間隔で左から右へ。黒鍵は両隣の白鍵の境目より外側に寄る
        #    (C#・F# は左、D#・A# は右、G# は真ん中)。頭は質量 0。色は反転(白鍵の位置が濃い、黒鍵の位置が明るい)
        heads = {}
        for k, a in enumerate(kbd.keys):
            hs = [h for h in a.key.kp.addons if h.mass == 0 and h.rgba is not None]
            assert hs and all(h.mass == 0 for h in hs)
            lum = [sum(h.rgba[:3]) / 3 for h in hs]
            assert all(v > 0.7 for v in lum) if kb.is_sharp(k) else all(v < 0.2 for v in lum), (k, lum)
            heads[k] = [a.key.pivot_world[1] + h.center[1] for h in hs]   # 世界座標の y(手前の部分が先)
        whites = [k for k in range(kb.n_keys) if not kb.is_sharp(k)]
        front_y = [heads[k][0] for k in whites]
        assert np.allclose(np.diff(front_y), -23.5e-3, atol=1e-9), front_y
        assert front_y[0] == pytest.approx(0.0, abs=1e-12) and front_y[-1] == pytest.approx(kb.key_y(12), abs=1e-12)
        expected_shift_mm = {1: -2.35, 3: +2.35, 6: -3.357, 8: 0.0, 10: +3.357}   # + = 右(高い音の側)
        for k, shift in expected_shift_mm.items():
            border = (heads[k - 1][0] + heads[k + 1][0]) / 2          # 両隣の白鍵の境目
            assert -(heads[k][0] - border) * 1e3 == pytest.approx(shift, abs=0.01), (kb.note_name(k), heads[k][0])
        # 7. 黒鍵の釣り合い(前端の重さ・てこの比)が白鍵と同じ(頭は質量 0 なので変わらない)
        b = kbd.balance
        assert b.front_weight_sharp == pytest.approx(b.front_weight_white, rel=1e-9)
        assert b.lever_ratio == pytest.approx(b.lever_ratio_white, rel=1e-9)
    finally:
        p.disconnect(cid)


@pytest.mark.slow
def test_each_key_lift_pluck_touch_every_cycle(results):
    cyc = results[0]
    assert not cyc["failures"], cyc["failures"][:5]
    for r in cyc["rows"]:
        assert r["ok_cycles"] == N_CYCLES, r


@pytest.mark.slow
def test_event_ids_belong_to_pressed_key(results):
    for r in results[0]["rows"]:
        assert r["wrong_id"] == 0 and r["other_key_events"] == 0, r


@pytest.mark.slow
def test_neighbors_do_not_move(results):
    for r in results[0]["rows"]:
        assert r["others_dip_max_um"] < NEIGHBOR_MAX_UM and r["others_jack_max_um"] < NEIGHBOR_MAX_UM, r


@pytest.mark.slow
def test_chords_all_keys_pluck(results):
    for r in results[1]:
        assert r["plucked"] == r["keys"] and not r["stray_keys"], r


@pytest.mark.slow
def test_glissando_no_missing(results):
    for r in results[2]:
        if r["interval_ms"] == GLISS_JUDGED_MS:
            assert r["plucked"] == r["keys"], r


if __name__ == "__main__":
    cyc, chords, gliss = run_cycles(), run_chords(), run_gliss()
    print(save_outputs(cyc, chords, gliss))
