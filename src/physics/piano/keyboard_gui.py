"""P7 GUI: ピアノ 13 鍵(C4〜C5)を PC キーボードで弾く。音は PA4(1 音 3 本の弦 + 響板 + 打弦の雑音、spec/audio/piano.yaml)。
--synth pa3 で PA3 の音(打弦の雑音なし)、--synth pa2 で PA2 の音(響板なし)、--synth pa1 で PA1 の音(1 音 1 弦)、--synth piano_temp で P7 の仮の音。

実行:  .venv/bin/python -m src.physics.keyboard_gui --instrument piano [--single-process] [--seconds N] [--speed 1.0]
                                                   [--view front|side] [--auto scale|chord|gliss] [--mute] [--log-keys]
  既定は描画・物理・音声を別のプロセスにする(ハプシコードの keyboard_split、P6 の gui.py と同じ構成)。
  --single-process  比較用: 1 つのプロセスで GUI 接続の物理を進める
  --view      front(既定)= 手前の上から鍵盤全体 / side = 横から(アクションの動き。C4 が手前)
  --auto      キーの代わりに決まった弾き方(ハプシコードの keyboard_gui.auto_down と同じ: scale / chord / gliss)
操作: A W S E D F T G Y H U J K = C4 C#4 D4 D#4 E4 F4 F#4 G4 G#4 A4 A#4 B4 C5(押している間だけ押す)、
  Option(⌥)= サステインペダル(押している間だけ踏む。B1 でスペースから変えた)、↑↓ = 押す力(全鍵共通。60〜1000 gf、既定 200 gf)、R = 全鍵を休止位置へ。
ターミナル: 打弦ごとに 1 行(音名・速さ・押してからの時間)。10 Hz で状態の行(押している鍵・押す力・ペダル・打弦の数・
  鳴っている音の数・アンダーラン・1 ステップの計算時間・遅れ)。
終了時: tests/output/p7/gui_summary.txt(鍵ごとの押した回数とイベントの数、計算時間、音声、遅れの内訳)、gui_events.csv。

1 鍵の GUI(P6、src/physics/piano/gui.py)の部品(押す力の段、状態の行、音声の起動、関節の写し方)を使う。1 鍵の GUI そのものは残す
(テストと比較用。--instrument piano の入口だけを 13 鍵にした)。
"""
from __future__ import annotations

import csv
import multiprocessing as mp
import signal
import time

import numpy as np
import pybullet as p

from src.events.types import EventKind
from src.input.commands import Action, KeyboardInput, KeyCommand, PedalCommand, PedalInput

from ..key import KEY_LINK, PROJECT_ROOT
from ..key_gui import RESET_KEY, wait_until
from ..keyboard_gui import auto_down
from ..pose_share import HEADER
from .action import JACK_LINK, LINK, REP_LINK
from .damper import DAMPER_LINK
from .gui import (DEFAULT_FORCE_GF, FORCE_LEVELS_GF, KEY_POLL_S, N_POSE, PUBLISH_EVERY_S, RENDER_HZ, StatusLine,
                  audio_cfg, start_audio, step_force)
from .keyboard import PianoKeyboard

OUT = PROJECT_ROOT / "tests" / "output" / "p7"
PER_KEY = (EventKind.HAMMER_STRIKE, EventKind.DAMPER_LIFT, EventKind.DAMPER_TOUCH, EventKind.KEY_BOTTOM, EventKind.KEY_REST)


def set_camera(kbd: PianoKeyboard, view: str) -> None:
    y_mid = kbd.kb.key_y(kbd.n - 1) / 2
    pz = kbd.ap.sim.pivot_height
    if view == "front":
        # 奏者の側(−x)の上から奥を見下ろす(ハプシコードと同じ yaw −90 = 左が C4、右が C5)。鍵の頭からハンマー・ダンパーまで入る
        p.resetDebugVisualizerCamera(cameraDistance=0.48, cameraYaw=-90, cameraPitch=-42,
                                     cameraTargetPosition=[0.0, y_mid, pz + 0.05])
    else:
        # 横から。yaw 180 = 目の位置が +y(C4 の側)→ C4 が手前(computeViewMatrixFromYawPitchRoll で確かめた)
        p.resetDebugVisualizerCamera(cameraDistance=0.50, cameraYaw=180, cameraPitch=-3,
                                     cameraTargetPosition=[0.03, 0.0, pz + 0.07])


def apply_angles(kbd: PianoKeyboard, vals, last: list) -> None:
    """共有メモリの姿勢を模型に写す。前の値から変わった鍵だけ(休止して眠っている鍵は呼び出しなし。GUI の呼び出しは重い)。
    並びは PianoAction.pose_angles(鍵、ウィペン、ジャック、ハンマー、レバー、ダンパー、レールの高さ)。レールは 1 本(鍵 0 の値)。"""
    cid = kbd.cid
    for k, a in enumerate(kbd.acts):
        ang = tuple(vals[k * N_POSE:(k + 1) * N_POSE])
        if ang == last[k]:
            continue
        old = last[k]
        last[k] = ang
        p.resetJointState(a.key.body, KEY_LINK, ang[0], physicsClientId=cid)
        p.resetJointState(a.whippen, LINK, ang[1], physicsClientId=cid)
        p.resetJointState(a.whippen, JACK_LINK, ang[2], physicsClientId=cid)
        p.resetJointState(a.hammer, LINK, ang[3], physicsClientId=cid)
        p.resetJointState(a.whippen, REP_LINK, ang[4], physicsClientId=cid)
        p.resetJointState(a.damper.body, DAMPER_LINK, ang[5], physicsClientId=cid)
        if k == 0 and (old is None or old[6] != ang[6]):
            kbd.show_rail(ang[6])


# ====================================================================== 物理側(1 プロセス・3 プロセスで共通)
class KeyboardSession:
    """13 鍵の 1 ステップ(入力 → 力 → stepSimulation → イベント)と、表示・報告。"""

    def __init__(self, kbd: PianoKeyboard, force_gf: float, audio=None):
        self.kbd = kbd
        self.n_keys = kbd.n
        self.dt = kbd.dt
        self.names = [kbd.note_name(k) for k in range(kbd.n)]
        self.ki = KeyboardInput(kbd.n, default_gf=force_gf)
        self.pedal = PedalInput()
        self.force_gf = force_gf
        self.audio = audio
        self.press_wall: list[list[tuple[float, float]]] = [[] for _ in range(kbd.n)]   # 鍵ごと (入力元の時刻, 物理の時刻)
        self.n_press = [0] * kbd.n
        self.t_press = [0.0] * kbd.n
        self.strikes: list[tuple] = []   # (t_sim, 鍵, 押してからの時間, 速さ)
        self.rows: list[tuple] = []      # StepTimes の (力, step, イベント, 姿勢) [s]
        self.stats: dict = {}
        self.out = StatusLine()

    @property
    def n(self) -> int:
        return self.kbd.k

    def apply(self, cmd: KeyCommand) -> None:
        if self.ki.apply(cmd) and cmd.action == Action.PRESS:
            k = cmd.key
            self.n_press[k] += 1
            self.t_press[k] = self.kbd.t
            self.press_wall[k].append((cmd.t or time.perf_counter(), time.perf_counter()))

    def apply_pedal(self, cmd: PedalCommand) -> None:
        if self.pedal.apply(cmd):
            self.kbd.set_pedal(self.pedal.down)
            self.out.line(f"[pedal]  {'DOWN (sustain on)' if self.pedal.down else 'UP   (sustain off)'}  t {self.kbd.t:.3f} s")

    def set_force_gf(self, gf: float) -> None:
        self.force_gf = gf
        self.ki.default_gf = gf

    def reset(self) -> None:
        self.kbd.reset_to_rest()
        self.out.line("[R] reset all keys to rest")

    def tick(self) -> None:
        kbd = self.kbd
        for k in range(self.n_keys):
            kbd.set_force(k, self.ki.force(k))
        evs, st = kbd.step()          # イベントはこの中で音声へ送る(sink = audio.post)
        self.rows.append((st.forces, st.step, st.events, st.pose))
        for e in evs:
            if e.kind == EventKind.HAMMER_STRIKE:
                k = e.key_id
                self.strikes.append((e.t_sim, k, e.t_sim - self.t_press[k], e.data["velocity"]))
                self.out.line(f"[strike] {self.names[k]:3s} {e.data['velocity']:5.2f} m/s  "
                              f"{(e.t_sim - self.t_press[k]) * 1e3:4.0f} ms after press (force {self.ki.strength_gf[k]:.0f} gf)")

    def status(self, lag_s: float) -> str:
        recent = np.array(self.rows[-1000:]) if self.rows else np.zeros((1, 4))
        step_us = recent[:, :3].sum(axis=1).mean() * 1e6
        held = " ".join(self.names[k] for k in range(self.n_keys) if self.ki.down[k]) or "-"
        au = ""
        if self.audio is not None:
            self.stats = self.audio.poll_stats() or self.stats
            if self.stats:
                au = f" | voices {self.stats['voices']} xrun {self.stats['n_underflow']}"
        awake = sum(1 for a in self.kbd.acts if not a.asleep)
        return (f"[{held}] {self.force_gf:4.0f} gf pedal {'ON ' if self.pedal.down else 'off'} | strikes {len(self.strikes)}{au}"
                f" | awake {awake:2d} | {step_us:.0f} us lag {max(0.0, lag_s) * 1e3:.0f} ms")

    def report(self, mode: str, wall: float, final: dict | None = None) -> list[str]:
        ev = self.kbd.ev
        c = lambda kd, k=None: ev.count(kd, k)   # noqa: E731
        L = [f"P7 piano 13 keys GUI mode={mode} stop after {wall:.1f} s wall, sim {self.kbd.t:.2f} s",
             f"presses {sum(self.n_press)}, hammer_strike {c(EventKind.HAMMER_STRIKE)} (rejected {ev.n_rejected}), "
             f"pedal_down {c(EventKind.PEDAL_DOWN)}, pedal_up {c(EventKind.PEDAL_UP)}",
             "per key: name presses | " + " ".join(k.value for k in PER_KEY)]
        for k in range(self.n_keys):
            if self.n_press[k] or any(c(kd, k) for kd in PER_KEY):
                L.append(f"  {self.names[k]:3s} {self.n_press[k]:4d} | " + " ".join(f"{c(kd, k):4d}" for kd in PER_KEY))
        if self.rows:
            us = np.array(self.rows) * 1e6
            for j, nm in enumerate(("input+forces", "physics step", "events", "pose")):
                L.append(f"  {nm:14s}: mean {us[:, j].mean():6.1f} us  p99 {np.percentile(us[:, j], 99):7.1f}  "
                         f"max {us[:, j].max():8.1f}")
            busy = us.sum(axis=1)
            L.append(f"  total: mean {busy.mean():.1f} us p99 {np.percentile(busy, 99):.1f} us "
                     f"= {busy.mean() / (self.dt * 1e6) * 100:.1f}% of 1 ms; sim/wall {self.kbd.t / wall:.3f}")
        L += self.audio_report(final)
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "gui_summary.txt").write_text("\n".join(L) + "\n")
        with open(OUT / "gui_events.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["t_sim_s", "kind", "key_id", "note", "data"])
            for e in ev.events:
                w.writerow([f"{e.t_sim:.3f}", e.kind.value, e.key_id, self.names[e.key_id],
                            " ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in e.data.items())])
        L.append(f"-> {OUT / 'gui_summary.txt'}, {OUT / 'gui_events.csv'}")
        return L

    def audio_report(self, final: dict | None) -> list[str]:
        """音声の途切れと、押す → 音 の遅れ(P6 の gui.audio_report と同じ考え方。押した時刻は同じ鍵の直前の押下)。"""
        if not final:
            return ["audio: off (--mute)" if self.audio is None else "audio: no final stats"]
        st = final.get("stats") or {}
        L = [f"audio: underflow {st.get('n_underflow')}, DAC time jumps {st.get('n_dac_jump')}, late callbacks {st.get('n_late')}, "
             f"callback max {st.get('cb_max_s', 0) * 1e3:.2f} ms, max gap {st.get('cb_gap_max_s', 0) * 1e3:.1f} ms"]
        recs = {r.t_event: r for r in final.get("records", []) if r.kind == "hammer_strike"}
        cols = {"key->physics": [], "physics->strike": [], "strike->sound": [], "key->sound": []}
        for e in self.kbd.ev.events:
            if e.kind != EventKind.HAMMER_STRIKE:
                continue
            prev = [x for x in self.press_wall[e.key_id] if x[1] <= e.t_wall]
            r = recs.get(e.t_wall)
            if r is not None:
                cols["strike->sound"].append(r.t_dac - e.t_wall)
            if prev:
                t_key, t_phys = prev[-1]
                cols["key->physics"].append(t_phys - t_key)
                cols["physics->strike"].append(e.t_wall - t_phys)
                if r is not None:
                    cols["key->sound"].append(r.t_dac - t_key)
        L.append("latency [ms] (median / p95 / max, n):")
        for nm, v in cols.items():
            if v:
                a = np.array(v) * 1e3
                L.append(f"  {nm:16s}: {np.median(a):7.2f} / {np.percentile(a, 95):7.2f} / {a.max():7.2f}  (n={len(a)})")
        return L


def banner(force_gf: float, mode: str) -> str:
    return (f"piano P7 (13 keys C4..C5): A W S E D F T G Y H U J K = C4..C5 (hold to press) | OPTION = sustain pedal (hold) | "
            f"↑↓ force {FORCE_LEVELS_GF[0]}..{FORCE_LEVELS_GF[-1]} gf (now {force_gf:.0f}) | R reset all keys  "
            f"[{mode}]")


# ====================================================================== 3 プロセス(物理の子プロセス)
def physics_main(cfg: dict, pose_shared, in_conn, st_conn) -> None:
    """物理のプロセス(spawn)。P6 の gui.physics_main と同じ流れで、鍵を 13 本にした。"""
    signal.signal(signal.SIGINT, signal.SIG_IGN)   # 止めるのは描画からの合図だけ(P6 と同じ理由)
    audio = start_audio(cfg)
    # 見た目だけの部品は作らない(P0)。姿勢は描画から渡された共有メモリに書く(rack.step が 2 ms ごとに書く)
    kbd = PianoKeyboard(time_step=cfg["dt"], share_pose=False, visuals=False, sink=audio.post if audio else None)
    kbd.pose = pose_shared
    s = KeyboardSession(kbd, DEFAULT_FORCE_GF, audio)
    dt = kbd.dt
    kbd.publish()
    st_conn.send(("ready", dict(default_gf=s.force_gf, dt=dt)))
    every_disp = max(1, round(0.1 / dt))
    reason = "?"
    t_start = time.perf_counter()
    while True:
        stop = False
        try:
            while in_conn.poll():
                msg = in_conn.recv()
                if msg[0] == "key":
                    s.apply(msg[1])
                elif msg[0] == "pedal":
                    s.apply_pedal(msg[1])
                elif msg[0] == "force":
                    s.set_force_gf(msg[1])
                elif msg[0] == "reset":
                    s.reset()
                elif msg[0] == "stop":
                    reason, stop = msg[1], True
        except EOFError:
            stop, reason = True, "render process gone"
        if stop:
            break
        s.tick()
        if s.n % every_disp == 0:
            lag = (time.perf_counter() - t_start) - s.n * dt / cfg["speed"]
            s.out.write(s.status(lag))
        wait_until(t_start + s.n * dt / cfg["speed"])
    wall = time.perf_counter() - t_start
    kbd.close()
    print()
    final = audio.close() if audio is not None else None
    lines = s.report(f"split ({reason})", wall, final=final)
    try:
        st_conn.send(("done", lines))
    except (BrokenPipeError, OSError):
        pass


def setup_gui(args, settle: bool = False, sink=None) -> PianoKeyboard:
    """GUI に接続して、物理と同じ組み立てで 13 鍵を作る(見た目あり)。
    settle=False(3 プロセスの描画): 落ち着かせない = stepSimulation を呼ばない。True(1 プロセス): 物理もこの接続で進める。"""
    cid = p.connect(p.GUI)
    p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 0)
    kbd = PianoKeyboard(cid=cid, time_step=args.dt, share_pose=False, visuals=True, settle=settle, sink=sink)
    p.configureDebugVisualizer(p.COV_ENABLE_KEYBOARD_SHORTCUTS, 0)
    p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
    set_camera(kbd, args.view)
    p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 1)
    return kbd


class Inputs:
    """描画のプロセスの入力(キー・ペダル・R・↑↓・--auto)を、コマンドの列にする(1 プロセス・3 プロセスで共通)。"""

    def __init__(self, args, n_keys: int, pc_keys, force_gf: float):
        from src.input.pc_keyboard import PcKeyboardSource, PcPedalSource
        self.args, self.n_keys = args, n_keys
        self.src = PcKeyboardSource(pc_keys, raw_log=args.log_keys)
        self.pedal_src = PcPedalSource(raw_log=args.log_keys)
        self.force_gf = force_gf
        self.auto_prev: set[int] = set()

    def poll(self, keys: dict, t_now: float, t_auto: float) -> list[tuple]:
        out: list[tuple] = []
        if self.args.auto:
            want = auto_down(self.args.auto, t_auto, self.n_keys)
            for k in sorted(want - self.auto_prev):
                out.append(("key", KeyCommand(Action.PRESS, k, self.force_gf, t_now, "auto")))
            for k in sorted(self.auto_prev - want):
                out.append(("key", KeyCommand(Action.RELEASE, k, None, t_now, "auto")))
            self.auto_prev = want
        else:
            out += [("key", cmd) for cmd in self.src.poll(keys, t_now, self.force_gf)]
        out += [("pedal", cmd) for cmd in self.pedal_src.poll(keys, t_now)]
        if keys.get(RESET_KEY, 0) & p.KEY_WAS_TRIGGERED:
            out.append(("reset",))
        for code, sign in ((p.B3G_UP_ARROW, +1), (p.B3G_DOWN_ARROW, -1)):
            if keys.get(code, 0) & p.KEY_WAS_TRIGGERED:
                self.force_gf = step_force(self.force_gf, sign)
                out.append(("force", self.force_gf))
        return out

    def save(self) -> None:
        if self.args.log_keys:
            OUT.mkdir(parents=True, exist_ok=True)
            self.src.save_raw_log(OUT / "gui_keys.csv")


def render_main(args) -> None:
    """描画のプロセス(起動したプロセスのメインスレッド。macOS の GUI はメインスレッドでしか動かない)。"""
    ctx = mp.get_context("spawn")
    kbd = None
    n_keys = 13
    pose = ctx.Array("d", HEADER + n_keys * N_POSE, lock=True)   # 13 鍵 × 7 個の角度(最新の値だけ)
    in_recv, in_send = ctx.Pipe(duplex=False)
    st_recv, st_send = ctx.Pipe(duplex=False)
    cfg = dict(dt=args.dt, speed=args.speed, **audio_cfg(args))
    proc = ctx.Process(target=physics_main, args=(cfg, pose, in_recv, st_send), daemon=False, name="piano-physics")
    proc.start()
    in_recv.close()
    st_send.close()

    kbd = setup_gui(args)
    if kbd.n != n_keys:
        raise RuntimeError("keyboard.yaml の鍵の数と共有メモリの大きさが違う")
    cid = kbd.cid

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
    inputs = Inputs(args, kbd.n, kbd.kb.pc_keys, info["default_gf"])
    print(banner(inputs.force_gf, "split: render + physics + audio processes"), flush=True)
    frame_dt = 1.0 / RENDER_HZ
    last_count = 0.0
    last = [None] * kbd.n
    reason = "window closed"
    t_start = time.perf_counter()
    next_frame = t_start
    try:
        while p.isConnected(cid):
            keys = p.getKeyboardEvents()
            t1 = time.perf_counter()
            ok = all(send(m) for m in inputs.poll(keys, t1, t1 - t_start))
            if not ok or not proc.is_alive():
                reason = "physics process gone"
                break
            t2 = time.perf_counter()
            if t2 >= next_frame:
                with pose.get_lock():
                    cnt = pose[0]
                    vals = pose[HEADER:HEADER + kbd.n * N_POSE]
                if cnt != last_count:
                    last_count = cnt
                    apply_angles(kbd, vals, last)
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
        deadline = time.perf_counter() + 20.0   # 物理は音声を閉じてから報告する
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
    inputs.save()


# ====================================================================== 1 プロセス(比較用)
def run_single(args) -> None:
    audio = start_audio(audio_cfg(args))
    kbd = setup_gui(args, settle=True, sink=audio.post if audio else None)
    cid = kbd.cid
    s = KeyboardSession(kbd, DEFAULT_FORCE_GF, audio)
    rail_prev = 0.0
    inputs = Inputs(args, kbd.n, kbd.kb.pc_keys, s.force_gf)
    dt = kbd.dt
    print(banner(s.force_gf, "single process"), flush=True)
    reason = "window closed"
    t_start = time.perf_counter()
    try:
        while p.isConnected(cid):
            keys = p.getKeyboardEvents()
            t1 = time.perf_counter()
            for m in inputs.poll(keys, t1, s.n * dt):
                if m[0] == "key":
                    s.apply(m[1])
                elif m[0] == "pedal":
                    s.apply_pedal(m[1])
                elif m[0] == "force":
                    s.set_force_gf(m[1])
                elif m[0] == "reset":
                    s.reset()
            s.tick()
            rail = kbd.acts[0].damper.rail_offset()   # レールは 1 本(鍵ごとの短いレールは消してある)。動いたときだけ写す
            if rail != rail_prev:
                kbd.show_rail(rail)
                rail_prev = rail
            if s.n % max(1, round(0.1 / dt)) == 0:
                lag = (time.perf_counter() - t_start) - s.n * dt / args.speed
                s.out.write(s.status(lag))
            if args.seconds and time.perf_counter() - t_start >= args.seconds:
                reason = f"--seconds {args.seconds:g}"
                break
            wait_until(t_start + s.n * dt / args.speed)
    except KeyboardInterrupt:
        reason = "Ctrl+C"
    wall = time.perf_counter() - t_start
    if p.isConnected(cid):
        p.disconnect(cid)
    print()
    final = audio.close() if audio is not None else None
    for line in s.report(f"single ({reason})", wall, final=final):
        print(line)
    inputs.save()


def main_piano13(args) -> None:
    if args.single_process:
        run_single(args)
    else:
        render_main(args)
