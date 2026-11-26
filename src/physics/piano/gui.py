"""P1 GUI: ピアノの鍵 1 本(C4、A キー)。音は出さない(key_bottom / key_rest はログに残すだけ)。

実行:  .venv/bin/python -m src.physics.keyboard_gui --instrument piano [--single-process] [--seconds N] [--speed 1.0]
                                                   [--view front|side] [--auto scale] [--log-keys] [--dt 0.001]
  既定は描画と物理を別のプロセスにする(ハプシコードの src/physics/keyboard_split.py と同じ構成)。
  --single-process  比較用: 1 つのプロセスで GUI 接続の物理を進める
  --auto            キーの代わりに「0.3 s 押す → 0.4 s 離す」を繰り返す(--auto の値は何でもよい。動作確認用)
  --mute            ピアノの P1 では音を出さないので効果なし(音声のプロセスも起動しない。P6 で仮の音を足す)
操作: A = 押す(押している間だけ)、↑↓ = 押す力を 1 段ずつ(30〜500 gf。ピアノのときだけハプシコードの 10〜200 gf より広い)、
      R = 休止位置へ。
ターミナル: 押す力 [gf]・押している/離している・前端の沈み・key_bottom / key_rest の回数と直前の速さ・1 ステップの計算時間・
            実時間からの遅れ を 10 Hz で 1 行に上書き表示(GUI に文字を出すと描画を待つので出さない。docs/pybullet_notes.md 2 節)。
終了時: tests/output/p1/gui_summary.txt(イベントの数・計算時間)、gui_events.csv(イベントの時刻・速さ)。

画面: 鍵(木の色 + 白鍵の頭)、バランスレール(支点の下)、フロントレール(前端の下)、バックレール(後端の下)、
      パンチング・クロス(緑)、仮のおもり(赤。キャプスタンの位置)。
"""
from __future__ import annotations

import csv
import multiprocessing as mp
import signal
import time

import numpy as np
import pybullet as p

from src.events.piano_key_events import PianoKeyContacts
from src.events.types import EventKind
from src.input.commands import GF, Action, KeyboardInput, KeyCommand

from ..key import KEY_LINK, PROJECT_ROOT
from ..key_gui import RESET_KEY, wait_until
from ..pose_share import HEADER
from .key import build_piano_key

OUT = PROJECT_ROOT / "tests" / "output" / "p1"
PC_KEYS = ("a",)   # C4 だけ(CLAUDE.md の割り当て)
# ↑↓ で選ぶ押す力 [gf]。DW(50 gf)の前後は細かく、強い側は粗く。ハプシコードの範囲(key_gui の 10〜200 gf)は変えない
FORCE_LEVELS_GF = (30, 40, 50, 60, 70, 80, 100, 120, 150, 200, 250, 300, 400, 500)
PUBLISH_EVERY_S = 0.002
RENDER_HZ = 60.0
KEY_POLL_S = 0.002
AUTO_PRESS_S, AUTO_PERIOD_S = 0.3, 0.7


def step_force(gf: float, sign: int) -> float:
    """↑↓ 1 回で次の段へ(今の値が段の間にあれば、その向きで一番近い段)。"""
    if sign > 0:
        return next((x for x in FORCE_LEVELS_GF if x > gf), FORCE_LEVELS_GF[-1])
    return next((x for x in reversed(FORCE_LEVELS_GF) if x < gf), FORCE_LEVELS_GF[0])


def set_camera(key, view: str) -> None:
    pz = key.sim.pivot_height
    if view == "side":   # 真横から(鍵の傾き・レールとの隙間が見える)
        p.resetDebugVisualizerCamera(cameraDistance=0.40, cameraYaw=0, cameraPitch=-5,
                                     cameraTargetPosition=[0.0, 0.0, pz - 0.01])
    else:                # 手前の斜め上から(鍵全体・レール・おもりが見える)
        p.resetDebugVisualizerCamera(cameraDistance=0.42, cameraYaw=-35, cameraPitch=-25,
                                     cameraTargetPosition=[0.0, 0.0, pz - 0.01])


# ====================================================================== 物理側(1 プロセス・3 プロセスで共通)
class PianoSession:
    """物理の 1 ステップ分の処理(入力の反映 → 力 → stepSimulation → イベント)と、表示・報告。"""

    def __init__(self, key, pk, force_gf: float):
        self.key, self.pk = key, pk
        self.dt = key.sim.time_step
        self.ki = KeyboardInput(1, default_gf=force_gf)
        self.force_gf = force_gf
        self.ev = PianoKeyContacts(key_id=0)
        self.ev.update(0.0, key.felt_fields())   # 1 回目は状態を読むだけ(休止時のバックレールはイベントにしない)
        self.n = 0
        self.rows: list[tuple] = []   # (入力, 物理, イベント) [s]
        self.n_press = 0

    def apply(self, cmd: KeyCommand) -> None:
        if self.ki.apply(cmd) and cmd.action == Action.PRESS:
            self.n_press += 1

    def reset(self) -> None:
        self.key.reset_to_rest()
        self.ev.reset()

    def tick(self) -> None:
        t0 = time.perf_counter()
        self.key.set_front_force(self.ki.force(0))
        t1 = time.perf_counter()
        self.key.step()
        self.n += 1
        t2 = time.perf_counter()
        self.ev.update(self.n * self.dt, self.key.felt_fields())
        t3 = time.perf_counter()
        self.rows.append((t1 - t0, t2 - t1, t3 - t2))

    def status(self, lag_s: float) -> str:
        ev = self.ev
        last = {k: next((e for e in reversed(ev.events) if e.kind == k), None)
                for k in (EventKind.KEY_BOTTOM, EventKind.KEY_REST)}
        sp = {k: (f"{e.data['speed_mm_s']:.0f}" if e else "-") for k, e in last.items()}
        recent = np.array(self.rows[-1000:]) if self.rows else np.zeros((1, 3))
        step_us = recent.sum(axis=1).mean() * 1e6
        return (f"\rforce {self.force_gf:3.0f} gf | {'DOWN' if self.ki.down[0] else 'up  '} | "
                f"dip {self.key.front_dip() * 1e3:6.2f} mm | key_bottom {ev.count(EventKind.KEY_BOTTOM)} "
                f"({sp[EventKind.KEY_BOTTOM]} mm/s) key_rest {ev.count(EventKind.KEY_REST)} ({sp[EventKind.KEY_REST]} mm/s)"
                f" | step {step_us:.0f} us  lag {max(0.0, lag_s) * 1e3:.0f} ms")

    def report(self, mode: str, wall: float, waits: np.ndarray, extra: list[str] | None = None) -> list[str]:
        ev = self.ev
        L = [f"P1 piano GUI mode={mode} stop after {wall:.1f} s wall, sim {self.n * self.dt:.2f} s",
             f"presses {self.n_press}, key_bottom {ev.count(EventKind.KEY_BOTTOM)}, key_rest {ev.count(EventKind.KEY_REST)}"]
        if self.rows:
            us = np.array(self.rows) * 1e6
            for j, nm in enumerate(("input", "physics step", "events")):
                L.append(f"  {nm:12s}: mean {us[:, j].mean():6.1f} us  p99 {np.percentile(us[:, j], 99):7.1f}  "
                         f"max {us[:, j].max():8.1f}")
            busy = us.sum(axis=1)
            L.append(f"  physics+events: mean {busy.mean():.1f} us = {busy.mean() / (self.dt * 1e6) * 100:.1f}% of 1 ms")
        if len(waits):
            L.append(f"  sim/wall {self.n * self.dt / wall:.3f}")
        L += extra or []
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "gui_summary.txt").write_text("\n".join(L) + "\n")
        with open(OUT / "gui_events.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["t_sim_s", "kind", "speed_mm_s"])
            for e in ev.events:
                w.writerow([f"{e.t_sim:.3f}", e.kind.value, f"{e.data['speed_mm_s']:.1f}"])
        L.append(f"-> {OUT / 'gui_summary.txt'}, {OUT / 'gui_events.csv'}")
        return L


def auto_down(t: float) -> bool:
    return t % AUTO_PERIOD_S < AUTO_PRESS_S


# ====================================================================== 3 プロセス(物理の子プロセス)
def physics_main(cfg: dict, pose_shared, in_conn, st_conn) -> None:
    """物理のプロセス(spawn)。ハプシコードの keyboard_split.physics_main と同じ流れ。P1 は音声のプロセスを起動しない。"""
    signal.signal(signal.SIGINT, signal.SIG_IGN)   # 止めるのは描画からの合図だけ(keyboard_split と同じ理由)
    cid = p.connect(p.DIRECT)
    key, pk, sim = build_piano_key(cid, time_step=cfg["dt"])
    key.settle()
    s = PianoSession(key, pk, pk.press_force / GF)
    dt = sim.time_step
    count = 0

    def publish(t_sim: float) -> None:
        nonlocal count
        count += 1
        ang = p.getJointState(key.body, KEY_LINK, physicsClientId=cid)[0]
        with pose_shared.get_lock():   # 最新の値だけ(src/physics/pose_share.py と同じ並び: 回数, t_sim, t_wall, 角度)
            pose_shared[0], pose_shared[1], pose_shared[2], pose_shared[HEADER] = float(count), t_sim, time.perf_counter(), ang

    publish(0.0)
    st_conn.send(("ready", dict(default_gf=s.force_gf, dt=dt)))
    every_pub = max(1, round(PUBLISH_EVERY_S / dt))
    every_disp = max(1, round(0.1 / dt))
    waits = []
    reason = "?"
    t_start = time.perf_counter()
    while True:
        stop = False
        try:
            while in_conn.poll():
                msg = in_conn.recv()
                if msg[0] == "key":
                    s.apply(msg[1])
                elif msg[0] == "force":
                    s.force_gf = msg[1]
                    s.ki.default_gf = msg[1]
                elif msg[0] == "reset":
                    s.reset()
                    print("\n[R] reset to rest", flush=True)
                elif msg[0] == "stop":
                    reason, stop = msg[1], True
        except EOFError:
            stop, reason = True, "render process gone"
        if stop:
            break
        s.tick()
        if s.n % every_pub == 0:
            publish(s.n * dt)
        if s.n % every_disp == 0:
            lag = (time.perf_counter() - t_start) - s.n * dt / cfg["speed"]
            print(f"{s.status(lag):<140.140}", end="", flush=True)
        tw = time.perf_counter()
        wait_until(t_start + s.n * dt / cfg["speed"])
        waits.append(time.perf_counter() - tw)
    wall = time.perf_counter() - t_start
    p.disconnect(cid)
    print()
    lines = s.report(f"split ({reason})", wall, np.array(waits))
    try:
        st_conn.send(("done", lines))
    except (BrokenPipeError, OSError):
        pass


def render_main(args) -> None:
    """描画のプロセス(起動したプロセスのメインスレッド。macOS の GUI はメインスレッドでしか動かない)。"""
    from src.input.pc_keyboard import PcKeyboardSource

    ctx = mp.get_context("spawn")
    pose = ctx.Array("d", HEADER + 1, lock=True)
    in_recv, in_send = ctx.Pipe(duplex=False)
    st_recv, st_send = ctx.Pipe(duplex=False)
    cfg = dict(dt=args.dt, speed=args.speed)
    proc = ctx.Process(target=physics_main, args=(cfg, pose, in_recv, st_send), daemon=False, name="piano-physics")
    proc.start()
    in_recv.close()
    st_send.close()

    cid = p.connect(p.GUI)
    p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 0)
    key, _, _ = build_piano_key(cid, time_step=args.dt)   # 物理と同じ組み立て(stepSimulation は呼ばない)
    p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 1)
    p.configureDebugVisualizer(p.COV_ENABLE_KEYBOARD_SHORTCUTS, 0)
    p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
    set_camera(key, args.view)
    src = PcKeyboardSource(PC_KEYS, raw_log=args.log_keys)

    def send(msg) -> bool:
        try:
            in_send.send(msg)
            return True
        except (BrokenPipeError, OSError):
            return False

    info = None
    while info is None and proc.is_alive() and p.isConnected(cid):
        if st_recv.poll(0.02):
            kind, val = st_recv.recv()
            if kind == "ready":
                info = val
        p.getKeyboardEvents()
    if info is None:
        print("physics process did not start")
        return
    force_gf = info["default_gf"]
    print(f"piano P1: A = C4 (hold to press) | ↑↓ force {FORCE_LEVELS_GF[0]}..{FORCE_LEVELS_GF[-1]} gf "
          f"(now {force_gf:.0f}) | R reset  [split: render + physics processes, no sound in P1]", flush=True)

    frame_dt = 1.0 / RENDER_HZ
    last_count = 0.0
    auto_prev = False
    reason = "window closed"
    t_start = time.perf_counter()
    next_frame = t_start
    try:
        while p.isConnected(cid):
            keys = p.getKeyboardEvents()
            t1 = time.perf_counter()
            ok = True
            if args.auto:
                want = auto_down(t1 - t_start)
                if want != auto_prev:
                    act = Action.PRESS if want else Action.RELEASE
                    ok &= send(("key", KeyCommand(act, 0, force_gf if want else None, t1, "auto")))
                    auto_prev = want
            else:
                for cmd in src.poll(keys, t1, force_gf):
                    ok &= send(("key", cmd))
            if keys.get(RESET_KEY, 0) & p.KEY_WAS_TRIGGERED:
                ok &= send(("reset",))
            for code, sign in ((p.B3G_UP_ARROW, +1), (p.B3G_DOWN_ARROW, -1)):
                if keys.get(code, 0) & p.KEY_WAS_TRIGGERED:
                    force_gf = step_force(force_gf, sign)
                    ok &= send(("force", force_gf))
            if not ok or not proc.is_alive():
                reason = "physics process gone"
                break
            t2 = time.perf_counter()
            if t2 >= next_frame:
                with pose.get_lock():
                    cnt, ang = pose[0], pose[HEADER]
                if cnt != last_count:
                    last_count = cnt
                    p.resetJointState(key.body, KEY_LINK, ang, physicsClientId=cid)
                next_frame += frame_dt
                if next_frame < t2:
                    next_frame = t2 + frame_dt
            if args.seconds and t2 - t_start >= args.seconds:
                reason = f"--seconds {args.seconds:g}"
                break
            wait_until(min(next_frame, time.perf_counter() + KEY_POLL_S))
    except KeyboardInterrupt:
        reason = "Ctrl+C"
    send(("stop", reason))
    if p.isConnected(cid):
        p.disconnect(cid)
    lines = None
    try:
        deadline = time.perf_counter() + 10.0
        while time.perf_counter() < deadline and proc.is_alive():
            if st_recv.poll(0.1):
                try:
                    kind, val = st_recv.recv()
                except EOFError:
                    break
                if kind == "done":
                    lines = val
                    break
        proc.join(timeout=5.0)
    except KeyboardInterrupt:
        pass
    if proc.is_alive():
        print("physics process did not stop; terminating")
        proc.terminate()
        proc.join(timeout=2.0)
    for line in lines or []:
        print(line)
    print(f"stopped: {reason}; physics exit code {proc.exitcode}")
    if args.log_keys:
        OUT.mkdir(parents=True, exist_ok=True)
        src.save_raw_log(OUT / "gui_keys.csv")


# ====================================================================== 1 プロセス(比較用)
def run_single(args) -> None:
    from src.input.pc_keyboard import PcKeyboardSource

    cid = p.connect(p.GUI)
    p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 0)
    key, pk, sim = build_piano_key(cid, time_step=args.dt)
    key.settle()
    p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 1)
    p.configureDebugVisualizer(p.COV_ENABLE_KEYBOARD_SHORTCUTS, 0)
    p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
    set_camera(key, args.view)
    s = PianoSession(key, pk, pk.press_force / GF)
    src = PcKeyboardSource(PC_KEYS, raw_log=args.log_keys)
    dt = sim.time_step
    print(f"piano P1: A = C4 (hold to press) | ↑↓ force {FORCE_LEVELS_GF[0]}..{FORCE_LEVELS_GF[-1]} gf "
          f"(now {s.force_gf:.0f}) | R reset  [single process, no sound in P1]", flush=True)
    waits = []
    reason = "window closed"
    auto_prev = False
    t_start = time.perf_counter()
    try:
        while p.isConnected(cid):
            keys = p.getKeyboardEvents()
            t1 = time.perf_counter()
            if args.auto:
                want = auto_down(s.n * dt)
                if want != auto_prev:
                    s.apply(KeyCommand(Action.PRESS if want else Action.RELEASE, 0, s.force_gf if want else None,
                                       t1, "auto"))
                    auto_prev = want
            else:
                for cmd in src.poll(keys, t1, s.force_gf):
                    s.apply(cmd)
            if keys.get(RESET_KEY, 0) & p.KEY_WAS_TRIGGERED:
                s.reset()
                print("\n[R] reset to rest", flush=True)
            for code, sign in ((p.B3G_UP_ARROW, +1), (p.B3G_DOWN_ARROW, -1)):
                if keys.get(code, 0) & p.KEY_WAS_TRIGGERED:
                    s.force_gf = step_force(s.force_gf, sign)
                    s.ki.default_gf = s.force_gf
            s.tick()
            if s.n % max(1, round(0.1 / dt)) == 0:
                lag = (time.perf_counter() - t_start) - s.n * dt / args.speed
                print(f"{s.status(lag):<140.140}", end="", flush=True)
            if args.seconds and time.perf_counter() - t_start >= args.seconds:
                reason = f"--seconds {args.seconds:g}"
                break
            tw = time.perf_counter()
            wait_until(t_start + s.n * dt / args.speed)
            waits.append(time.perf_counter() - tw)
    except KeyboardInterrupt:
        reason = "Ctrl+C"
    wall = time.perf_counter() - t_start
    if p.isConnected(cid):
        p.disconnect(cid)
    print()
    for line in s.report(f"single ({reason})", wall, np.array(waits)):
        print(line)
    if args.log_keys:
        OUT.mkdir(parents=True, exist_ok=True)
        src.save_raw_log(OUT / "gui_keys.csv")


def main_piano(args) -> None:
    """src/physics/keyboard_gui.py の --instrument piano から呼ばれる。"""
    if args.single_process:
        run_single(args)
    else:
        render_main(args)
