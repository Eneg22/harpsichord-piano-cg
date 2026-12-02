"""H1: ハープシコード 61 鍵の場面(計算時間と動きの比較)の共通部分。tests/h1_measure.py とテストが使う。

場面(R1a・E1a と同じ考え方。ハープシコードにはペダルがない。押す力は 13 鍵の既定 50 gf、押した瞬間から一定 = 演奏と同じ):
  rest      61 鍵すべて休止
  chord     10 鍵(C3 E3 G3 C4 E4 G4 C5 E5 G5 C6)を同時に 1 s 押して保持、離して 1 s 休む、を繰り返す
  passage   C3〜C5 の白鍵の音階を 16 分音符(♩=120、0.125 s おき、各 0.11 s)で往復
  pc_worst  13 鍵(C4〜C5)を同時に 1 s 押して 0.5 s 離す、を繰り返す
  octaves   13 鍵の窓(C2・C3・C4・C5 から 1 オクターブ)を 1 s ごとに上下に渡り、窓の中の白鍵を 0.1 s おき(各 0.09 s)
            に上って下る(PC キーボードでオクターブを変えながら速く弾く)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.input.commands import GF  # noqa: E402

SCENES = ("rest", "chord", "passage", "pc_worst", "octaves")
LABEL = {"rest": "休止", "chord": "和音", "passage": "パッセージ", "pc_worst": "PC キーボードの最悪",
         "octaves": "オクターブを渡る"}
CHORD_MIDI = (48, 52, 55, 60, 64, 67, 72, 76, 79, 84)
WHITE = (0, 2, 4, 5, 7, 9, 11)
NOTE_S, HOLD_S = 0.125, 0.110
PC13 = tuple(range(60, 73))
LOWEST = 29                       # F1(spec/harpsichord/keyboard61.yaml の lowest_midi)
FORCE_GF = 50.0
WARM_S = 0.5                      # 測る前に進める時間(対策の後は全鍵が眠るまで)


def passage_midi() -> list[int]:
    up = [48 + 12 * o + s for o in range(2) for s in WHITE] + [72]
    return up + up[-2:0:-1]


def plan(scene: str, seconds: float) -> list[tuple[float, float, int]]:
    """[(押す時刻, 離す時刻, MIDI)]。"""
    notes: list = []
    if scene == "chord":
        t = 0.05
        while t < seconds:
            notes += [(t, t + 1.0, m) for m in CHORD_MIDI]
            t += 2.0
    elif scene == "passage":
        seq = passage_midi()
        t, i = 0.3, 0
        while t < seconds:
            notes.append((t, t + HOLD_S, seq[i % len(seq)]))
            t += NOTE_S
            i += 1
    elif scene == "pc_worst":
        t = 0.05
        while t < seconds:
            notes += [(t, t + 1.0, m) for m in PC13]
            t += 1.5
    elif scene == "octaves":
        bases = (36, 48, 60, 72, 60, 48)
        pat = list(WHITE) + [12] + list(WHITE[::-1])[:-1]
        t, i = 0.2, 0
        while t < seconds:
            base = bases[int((t - 0.2) // 1.0) % len(bases)]
            notes.append((t, t + 0.09, base + pat[i % len(pat)]))
            t += 0.1
            i += 1
    elif scene != "rest":
        raise ValueError(scene)
    return notes


def make_harp61(realtime: bool, sink=None):
    """(鍵盤, 1 ステップ進めてイベントを返す関数, 閉じる関数)。realtime=False は今の 61 鍵(動画と同じ道)。"""
    import pybullet as p

    from src.physics.keyboard61 import HarpsichordKeyboard61
    cid = p.connect(p.DIRECT)
    kbd = HarpsichordKeyboard61(cid, realtime=realtime, sink=sink) if realtime else HarpsichordKeyboard61(cid)
    kbd.settle(0.3)
    if realtime:
        step = kbd.step_events
    else:
        from src.events.keyboard_events import KeyboardEventLayer
        ev = KeyboardEventLayer(kbd.n, sink=sink)
        ev.update(0.0, kbd.event_samples())
        state = dict(t=0.0, n=0)
        dt = kbd.sim.time_step

        def step():
            kbd.step()
            state["n"] += 1
            state["t"] = state["n"] * dt
            return ev.update(state["t"], kbd.event_samples())
    return kbd, step, lambda: p.disconnect(cid)


def run_scene(scene: str, seconds: float, realtime: bool, notes=None, force_gf: float = FORCE_GF) -> dict:
    """場面を回して、1 ステップの時間(力の設定 + 物理 + イベント)と、イベント・起きている鍵の数を返す。"""
    kbd, step, close = make_harp61(realtime)
    dt = kbd.sim.time_step
    for _ in range(int(round(WARM_S / dt))):
        step()
    notes = plan(scene, seconds) if notes is None else notes
    n = int(round(seconds / dt))
    us = np.zeros(n)
    awake = np.zeros(n, np.int16)
    evs = []
    f_prev = [0.0] * kbd.n
    pc = time.perf_counter
    for i in range(n):
        t = i * dt
        f = [0.0] * kbd.n
        for on, off, m in notes:
            if on <= t < off:
                f[m - LOWEST] = force_gf * GF
        a = pc()
        for k in range(kbd.n):
            if f[k] != f_prev[k]:          # 変わった鍵だけ書く(演奏も同じ: 押した・離したときだけ)
                kbd.set_force(k, f[k])
        f_prev = f
        out = step()
        us[i] = (pc() - a) * 1e6
        evs += [((e.t_sim - WARM_S), e.key_id + LOWEST, e.kind.value) for e in out]
        awake[i] = kbd.n_awake() if realtime else kbd.n
    close()
    return dict(scene=scene, realtime=realtime, us=us, awake=awake, events=evs, notes=notes,
                mean=float(us.mean()), p99=float(np.percentile(us, 99)), max=float(us.max()),
                over=float((us > 1000).mean() * 100), awake_mean=float(awake.mean()), awake_max=int(awake.max()))


# ====================================================================== 差 0 の基準(tests/data/h1_baseline.json)
# 基準は H1 の変更の前のコード(git の HEAD = R1)で作った: `.venv/bin/python tests/h1_common.py --write`(その版の作業フォルダで)
BASELINE = ROOT / "tests" / "data" / "h1_baseline.json"
DEMO_SECONDS = 8.0


def _h(*arrays) -> str:
    import hashlib
    m = hashlib.sha256()
    for a in arrays:
        m.update(np.ascontiguousarray(a).tobytes())
    return m.hexdigest()


def harp61_demo_hash(seconds: float = DEMO_SECONDS) -> dict:
    """61 鍵の動画の道(record.run_physics_harpsichord)で、試し弾き(score.harpsichord_demo_score)の最初の seconds 秒。"""
    from src.render.record import run_physics_harpsichord
    from src.render.score import harpsichord_demo_score, truncate
    rec = run_physics_harpsichord(truncate(harpsichord_demo_score(), seconds), fps=60.0)
    ev = np.array([(e.t_sim, e.key_id, sorted(type(e.kind).__members__).index(e.kind.name)) for e in rec.events],
                  np.float64)
    return dict(poses=_h(rec.poses), events=_h(ev), n_events=len(rec.events))


def harp13_hash(seconds: float = 3.0) -> dict:
    """演奏モードのハープシコード 13 鍵(dual.HarpsichordPart): ばらばらの打鍵を seconds 秒。"""
    import pybullet as p

    from src.input.commands import KeyCommand, Action
    from src.physics.dual import HarpsichordPart
    events = []
    cid = p.connect(p.DIRECT)
    try:
        part = HarpsichordPart(cid, sink=events.append)
        rng = np.random.default_rng(5)
        plan = []
        t = 0.05
        while t < seconds:
            k = int(rng.integers(0, 13))
            plan.append((t, k, float(rng.uniform(0.05, 0.3)), float(rng.choice([20.0, 50.0, 120.0]))))
            t += float(rng.uniform(0.03, 0.15))
        # 押す・離すのステップ番号(同じ鍵を押している間に押し直したコマンドは KeyboardInput が無視する。前後で同じ)
        cmds: dict[int, list] = {}
        for t0, k, hold, gf in plan:
            cmds.setdefault(int(round(t0 / part.dt)), []).append(KeyCommand(Action.PRESS, k, gf, t0, "test"))
            cmds.setdefault(int(round((t0 + hold) / part.dt)), []).append(KeyCommand(Action.RELEASE, k, None, t0, "test"))
        poses = []
        for s in range(int(round(seconds / part.dt))):
            for c in cmds.get(s, []):
                part.apply(c)
            part.step()
            row = []
            for a in part.kbd.keys:
                row.append(p.getJointState(a.key.body, 0, physicsClientId=cid)[0])
                row += [x[0] for x in p.getJointStates(a.jack, [0, 1, 2, 3], physicsClientId=cid)]
            poses.append(row)
    finally:
        p.disconnect(cid)
    ev = np.array([(e.t_sim, e.key_id, sorted(type(e.kind).__members__).index(e.kind.name)) for e in events], np.float64)
    return dict(poses=_h(np.array(poses, np.float64)), events=_h(ev), n_events=len(events))


if __name__ == "__main__":
    import json
    if "--write" in sys.argv:
        out = dict(harp61_demo=harp61_demo_hash(), harp13=harp13_hash())
        BASELINE.parent.mkdir(parents=True, exist_ok=True)
        BASELINE.write_text(json.dumps(out, indent=1), encoding="utf-8")
        print(json.dumps(out, indent=1))
    else:
        print(json.dumps(dict(harp61_demo=harp61_demo_hash(), harp13=harp13_hash()), indent=1))
