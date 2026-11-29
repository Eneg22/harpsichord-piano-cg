"""K1 GUI: 1 つの起動で、演奏中にハプシコードとピアノを切り替える(Tab)。

実行:  .venv/bin/python -m src.physics.keyboard_gui [--instrument harpsichord|piano] [--seconds N] [--view front|side]
                                                   [--mute] [--preset 名前] [--auto scale|chord|gliss] [--auto-switch S]
  --instrument   起動したときに選んでいる楽器(既定 harpsichord)
  --auto-switch  S 秒ごとに楽器を切り替える(Tab の代わり。計算時間・切り替えの時間の測定用)
  --no-switch    K1 の前の動作(1 つの楽器だけ。--instrument で選ぶ)。--single-process も切り替えなし(下の説明)
操作: Tab = 楽器を切り替える(押すたびにハプシコード ⇔ ピアノ)。A〜K = 鍵(両方の楽器で同じ割り当て)、
  ↑↓ = 押す力(楽器ごとに持つ。ハプシコード 10〜200 gf・既定 50 gf、ピアノ 60〜1000 gf・既定 200 gf)、
  スペース = サステインペダル(ピアノだけ。ハプシコードでは何もしない)、R = 選んでいる楽器を休止位置へ。
  切り替えると、押したままの鍵とペダルはすべて離した扱いになる(押し直すと、新しい楽器が鳴る)。

プロセス(ハプシコード・ピアノの GUI と同じ 3 つ):
  描画(メイン、GUI 接続): 2 つの楽器を同じ世界の離れた場所に組み立てる(ピアノを y に PIANO_OFFSET_M ずらす)。
    切り替えのときはカメラを動かすだけ(resetDebugVisualizerCamera を 1 回)。見た目の色や形は変えない
    (changeVisualShape などをループの中で呼ばない。docs/pybullet_notes.md)。カメラは楽器の真横・正面から見るので、
    もう一方の楽器は画面の外(横、または後ろ)にある。
  物理(子プロセス): DIRECT 接続を 2 つ持ち、選んでいる楽器だけを進める(src/physics/dual.py)。
  音声(物理の子プロセス): 1 つの出力に 2 つの音源(src/audio/dual.py)。切り替えても止めない。
受け渡し: 入力は Pipe、姿勢は楽器ごとの共有メモリ(最新の値だけ)。止まっている楽器は書かないので、描画も写さない。
--single-process: 1 つの GUI 接続で物理も進める形では、2 つの楽器が同じ世界に入り、stepSimulation で両方が進んでしまう
  (選んでいない楽器を止められない)。だから切り替えは 3 プロセスだけ。--single-process は今までどおり 1 つの楽器。
終了時: tests/output/k1/gui_summary.txt(楽器ごとの押した回数とイベントの数、切り替えの時間、1 ステップの計算時間、音声)。
"""
from __future__ import annotations

import multiprocessing as mp
import signal
import time

import numpy as np
import pybullet as p

from src.audio.dual import HARPSICHORD, PIANO
from src.input.commands import Action, KeyCommand

from .key import PROJECT_ROOT
from .key_gui import FORCE_MAX_GF, FORCE_MIN_GF, FORCE_STEP_GF, RESET_KEY, wait_until
from .pose_share import HEADER

OUT = PROJECT_ROOT / "tests" / "output" / "k1"
TAB_KEY = 9                 # pybullet の getKeyboardEvents の Tab(文字コード 9。B3G_ の定数はない。K1 で確かめた)
PIANO_OFFSET_M = (0.0, -2.0, 0.0)   # 描画の世界でピアノを置く位置のずれ [m](ハプシコードは原点のまま)
RENDER_HZ = 60.0
KEY_POLL_S = 0.002
DISPLAY_EVERY_S = 0.1


# ====================================================================== 物理のプロセス
def harp_synth_name(name: str) -> str:
    from src.audio.synths import SYNTH_NAMES
    return name if name in SYNTH_NAMES else "waveguide"


def start_dual_audio(cfg: dict):
    """1 つの音声の出力に、ハプシコードとピアノの音源を入れる。--mute なら None。"""
    if cfg["mute"]:
        return None
    from src.audio.dual import DualParams
    from src.audio.process import AudioProcess, AudioThread
    from src.audio.stream import DEFAULT_BLOCKSIZE, DEFAULT_LATENCY
    from src.audio.synths import load_synth_params

    from .piano.gui import piano_synth_params
    hname = harp_synth_name(cfg["synth"])
    hp = load_synth_params(hname)
    pp, plabel = piano_synth_params(cfg)
    lat = cfg["latency"] or DEFAULT_LATENCY
    lat = lat if lat in ("low", "high") else float(lat)
    cls = AudioProcess if cfg["audio"] == "process" else AudioThread
    audio = cls(DualParams(hp, pp), blocksize=cfg["blocksize"] or DEFAULT_BLOCKSIZE, latency=lat)
    print(audio.describe() + f"  synth: harpsichord {hname} (全体の音量 {hp.master_gain_db:+.1f} dB + リミッター) / "
          f"piano {plabel}", flush=True)
    return audio


def physics_main(cfg: dict, harp_pose, piano_pose, in_conn, st_conn) -> None:
    """物理のプロセス(spawn)。ハプシコードの keyboard_split・ピアノの keyboard_gui と同じ流れで、楽器を 2 つにした。"""
    signal.signal(signal.SIGINT, signal.SIG_IGN)   # 止めるのは描画からの合図だけ(ハプシコードと同じ理由)
    from src.physics.piano.gui import StatusLine

    from .dual import DualSession
    audio = start_dual_audio(cfg)
    s = DualSession(start=cfg["instrument"], time_step=cfg["dt"], post=audio.post if audio else None,
                    harp_pose=harp_pose, piano_pose=piano_pose)
    out = StatusLine()
    s.piano.s.out = out            # ピアノの打弦の行と状態の行を同じ表示にまとめる
    dt = s.dt
    st_conn.send(("ready", dict(dt=dt, default_gf={HARPSICHORD: s.harp.default_gf, PIANO: s.piano.default_gf},
                                start=s.active)))
    every_disp = max(1, round(DISPLAY_EVERY_S / dt))
    rows: list[tuple] = []         # (選んでいる楽器 0/1, ハプシコード [µs], ピアノ [µs], 入力 [µs])
    stats: dict = {}
    reason = "?"
    t_start = time.perf_counter()
    while True:
        stop = False
        t0 = time.perf_counter()
        try:
            while in_conn.poll():
                msg = in_conn.recv()
                kind = msg[0]
                if kind == "key":
                    s.apply(msg[1])
                elif kind == "pedal":
                    s.apply_pedal(msg[1])
                elif kind == "force":
                    s.set_force_gf(msg[1])
                elif kind == "reset":
                    s.reset()
                    out.line(f"[R] reset {s.active} to rest")
                elif kind == "switch":
                    rec = s.switch(t_cmd=msg[1])
                    if rec:
                        out.line(f"[switch] {rec['frm']} -> {rec['to']}  (Tab -> physics "
                                 f"{(rec['t_recv'] - rec['t_cmd']) * 1e3:.2f} ms, switch {rec['cost_s'] * 1e6:.0f} us)")
                elif kind == "stop":
                    reason, stop = msg[1], True
        except EOFError:
            stop, reason = True, "render process gone"
        if stop:
            break
        t1 = time.perf_counter()
        s.tick()
        rows.append((0 if s.active == HARPSICHORD else 1, s.last_us[HARPSICHORD], s.last_us[PIANO], (t1 - t0) * 1e6))
        if s.n % every_disp == 0:
            lag = (time.perf_counter() - t_start) - s.n * dt / cfg["speed"]
            recent = np.array(rows[-1000:])
            step_us = recent[:, 1:].sum(axis=1).mean()
            au = ""
            if audio is not None:
                stats = audio.poll_stats() or stats
                if stats:
                    au = f" | voices {stats['voices']} xrun {stats['n_underflow']}"
            out.write(f"{s.status()}{au} | {step_us:.0f} us lag {max(0.0, lag) * 1e3:.0f} ms")
        wait_until(t_start + s.n * dt / cfg["speed"])
    wall = time.perf_counter() - t_start
    s.close()
    print()
    final = audio.close() if audio is not None else None
    lines = report(s, np.array(rows) if rows else np.zeros((0, 4)), wall, reason, final, cfg)
    try:
        st_conn.send(("done", lines))
    except (BrokenPipeError, OSError):
        pass


def report(s, rows: np.ndarray, wall: float, reason: str, final: dict | None, cfg: dict) -> list[str]:
    L = [f"K1 dual GUI: stop {reason}, wall {wall:.1f} s, steps {s.n} (sim/wall {s.n * s.dt / wall:.3f}), "
         f"start {cfg['instrument']}, switches {len(s.switches)}"]
    for name, part in s.parts.items():
        L.append(f"  {name:11s} sim {part.t:7.2f} s  " + ", ".join(f"{k} {v}" for k, v in part.counts().items()))
    if s.switches:
        tl = [(r["t_recv"] - r["t_cmd"]) * 1e3 for r in s.switches if r["t_cmd"]]
        cs = [r["cost_s"] * 1e6 for r in s.switches]
        if tl:
            L.append(f"switch: Tab -> physics median {np.median(tl):.2f} ms, max {max(tl):.2f} ms; "
                     f"switch itself median {np.median(cs):.0f} us, max {max(cs):.0f} us")
    if len(rows):
        wind = (rows[:, 1] > 0) & (rows[:, 2] > 0)   # 両方を進めたステップ(切り替えの直後)
        for code, name, col, ocol in ((0, HARPSICHORD, 1, 2), (1, PIANO, 2, 1)):
            sel = (rows[:, 0] == code)
            only = sel & ~wind
            if only.any():
                a = rows[only, col]
                L.append(f"  {name:11s} selected ({only.sum()} steps, not winding down): {name} mean {a.mean():6.1f} us "
                         f"p99 {np.percentile(a, 99):7.1f}; other instrument mean {rows[only, ocol].mean():.1f} us")
        if wind.any():
            tot = rows[wind, 1] + rows[wind, 2]
            L.append(f"  wind-down (both stepped, {wind.sum()} steps = {wind.sum() * s.dt:.2f} s): total mean "
                     f"{tot.mean():.1f} us p99 {np.percentile(tot, 99):.1f} max {tot.max():.1f}")
        busy = rows[:, 1:].sum(axis=1)
        L.append(f"  all steps: physics+input mean {busy.mean():.1f} us p99 {np.percentile(busy, 99):.1f} "
                 f"= {busy.mean() / (s.dt * 1e6) * 100:.0f}% of 1 ms")
    st = (final or {}).get("stats") or {}
    if st:
        L.append(f"audio: underflow {st.get('n_underflow')}, DAC time jumps {st.get('n_dac_jump')}, late callbacks "
                 f"{st.get('n_late')}, callback max {st.get('cb_max_s', 0) * 1e3:.2f} ms, mean "
                 f"{st.get('cb_sum_s', 0) / max(1, st.get('n_callbacks', 1)) * 1e3:.3f} ms "
                 f"(block {st.get('blocksize', 0) / max(1.0, st.get('fs', 1.0)) * 1e3:.2f} ms), voices max {st.get('voices_max')}")
    elif cfg["mute"]:
        L.append("audio: off (--mute)")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "gui_summary.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    L.append(f"-> {OUT / 'gui_summary.txt'}")
    return L


# ====================================================================== 描画のプロセス
def offset_bodies(cid: int, first_body: int, offset) -> None:
    """first_body 以降に作った物体(ピアノ)を、まとめて offset だけずらす(組み立てのあと 1 回だけ)。
    関節の角度は resetJointState で写すので、土台の位置をずらしても動きは同じ。"""
    for i in range(first_body, p.getNumBodies(physicsClientId=cid)):
        b = p.getBodyUniqueId(i, physicsClientId=cid)
        pos, orn = p.getBasePositionAndOrientation(b, physicsClientId=cid)
        p.resetBasePositionAndOrientation(b, [pos[0] + offset[0], pos[1] + offset[1], pos[2] + offset[2]], orn,
                                          physicsClientId=cid)


def camera_of(set_camera, kbd, view: str, offset=(0.0, 0.0, 0.0)) -> dict:
    """楽器の GUI のカメラ(set_camera)を一度置いて読み、ずらした位置の値として持つ(切り替えで 1 回呼ぶだけにする)。"""
    set_camera(kbd, view)
    cam = p.getDebugVisualizerCamera()
    yaw, pitch, dist, tgt = cam[8], cam[9], cam[10], cam[11]
    return dict(cameraDistance=dist, cameraYaw=yaw, cameraPitch=pitch,
                cameraTargetPosition=[tgt[0] + offset[0], tgt[1] + offset[1], tgt[2] + offset[2]])


def build_scene(cid: int, dt):
    """描画の世界に 2 つの楽器を作る(物理と同じ組み立て関数。stepSimulation は呼ばない)。"""
    from .keyboard import build_keyboard
    from .piano.keyboard import PianoKeyboard
    harp, _, _ = build_keyboard(cid, time_step=dt)
    for a in harp.keys:
        p.changeVisualShape(a.jack, 0, rgbaColor=[0.75, 0.55, 0.35, 0.35], physicsClientId=cid)   # 組み立て時の 1 回だけ
    first = p.getNumBodies(physicsClientId=cid)
    piano = PianoKeyboard(cid=cid, time_step=dt, share_pose=False, visuals=True, settle=False)
    offset_bodies(cid, first, PIANO_OFFSET_M)
    return harp, piano


class Forces:
    """押す力を楽器ごとに持つ(↑↓ は選んでいる楽器だけを変える)。"""

    def __init__(self, default_gf: dict):
        self.gf = dict(default_gf)

    def step(self, name: str, sign: int) -> float:
        from .piano.gui import step_force
        if name == PIANO:
            self.gf[name] = step_force(self.gf[name], sign)
        else:
            self.gf[name] = min(FORCE_MAX_GF, max(FORCE_MIN_GF, self.gf[name] + sign * FORCE_STEP_GF))
        return self.gf[name]


def render_main(args) -> None:
    from src.input.pc_keyboard import PcKeyboardSource, PcPedalSource

    from .keyboard_gui import auto_down
    from .keyboard_gui import set_camera as harp_camera
    from .piano.gui import N_POSE
    from .piano.keyboard_gui import apply_angles
    from .piano.keyboard_gui import set_camera as piano_camera
    from .pose_share import PoseReader, make_shared

    ctx = mp.get_context("spawn")
    n_keys = 13
    harp_pose = make_shared(n_keys, ctx)
    piano_pose = ctx.Array("d", HEADER + n_keys * N_POSE, lock=True)
    in_recv, in_send = ctx.Pipe(duplex=False)
    st_recv, st_send = ctx.Pipe(duplex=False)
    cfg = dict(dt=args.dt, speed=args.speed, mute=args.mute, synth=args.synth or "", preset=args.preset,
               blocksize=args.blocksize, latency=args.latency, audio=args.audio, instrument=args.instrument)
    proc = ctx.Process(target=physics_main, args=(cfg, harp_pose, piano_pose, in_recv, st_send), daemon=False,
                       name="dual-physics")
    proc.start()   # 物理の準備(音声の起動・numba・2 つの楽器の組み立て)は、窓を作っている間に並行して進む
    in_recv.close()
    st_send.close()

    cid = p.connect(p.GUI)
    p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 0)
    harp, piano = build_scene(cid, args.dt)
    if harp.n != n_keys or piano.n != n_keys:
        raise RuntimeError("鍵の数と共有メモリの大きさが違う")
    p.configureDebugVisualizer(p.COV_ENABLE_KEYBOARD_SHORTCUTS, 0)
    p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
    cams = {HARPSICHORD: camera_of(harp_camera, harp, args.view),
            PIANO: camera_of(piano_camera, piano, args.view, PIANO_OFFSET_M)}
    p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 1)
    harp_reader = PoseReader(harp_pose, harp)
    last_piano = [None] * n_keys
    last_piano_count = 0.0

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
    active = info["start"]
    p.resetDebugVisualizerCamera(**cams[active])
    forces = Forces(info["default_gf"])
    src = PcKeyboardSource(harp.kb.pc_keys, raw_log=args.log_keys)
    pedal_src = PcPedalSource(raw_log=args.log_keys)
    print(f"K1: Tab = switch harpsichord <-> piano (now {active}) | A W S E D F T G Y H U J K = C4..C5 | "
          f"↑↓ force (per instrument: harpsichord {FORCE_MIN_GF:.0f}..{FORCE_MAX_GF:.0f} gf, piano 60..1000 gf) | "
          f"SPACE = sustain (piano only) | R = reset selected instrument  [split: render + physics + audio]", flush=True)
    frame_dt = 1.0 / RENDER_HZ
    auto_prev: set[int] = set()
    cam_us: list[float] = []
    frame_gaps: list[float] = []
    reason = "window closed"
    t_start = time.perf_counter()
    next_frame = t_start
    next_switch = t_start + args.auto_switch if args.auto_switch else None
    last_frame = None
    try:
        while p.isConnected(cid):
            keys = p.getKeyboardEvents()
            t1 = time.perf_counter()
            msgs = []
            want_switch = bool(keys.get(TAB_KEY, 0) & p.KEY_WAS_TRIGGERED)
            if next_switch is not None and t1 >= next_switch:
                want_switch = True
                next_switch += args.auto_switch
            if want_switch:
                # 切り替えを先に送る(同じ読み取りで押した鍵は、新しい楽器で鳴らす)
                active = PIANO if active == HARPSICHORD else HARPSICHORD
                msgs.append(("switch", t1))
                msgs.append(("force", forces.gf[active]))
                tc = time.perf_counter()
                p.resetDebugVisualizerCamera(**cams[active])   # 切り替えで 1 回だけ
                cam_us.append((time.perf_counter() - tc) * 1e6)
            gf = forces.gf[active]
            if args.auto:
                want = auto_down(args.auto, t1 - t_start, n_keys)
                for k in sorted(want - auto_prev):
                    msgs.append(("key", KeyCommand(Action.PRESS, k, gf, t1, "auto")))
                for k in sorted(auto_prev - want):
                    msgs.append(("key", KeyCommand(Action.RELEASE, k, None, t1, "auto")))
                auto_prev = want
            else:
                msgs += [("key", cmd) for cmd in src.poll(keys, t1, gf)]
            msgs += [("pedal", cmd) for cmd in pedal_src.poll(keys, t1)]   # ハプシコードでは物理側で何もしない
            if keys.get(RESET_KEY, 0) & p.KEY_WAS_TRIGGERED:
                msgs.append(("reset",))
            for code, sign in ((p.B3G_UP_ARROW, +1), (p.B3G_DOWN_ARROW, -1)):
                if keys.get(code, 0) & p.KEY_WAS_TRIGGERED:
                    msgs.append(("force", forces.step(active, sign)))
            ok = all(send(m) for m in msgs)
            if not ok or not proc.is_alive():
                reason = "physics process gone"
                break
            t2 = time.perf_counter()
            if t2 >= next_frame:
                got = harp_reader.read()          # 止まっている楽器は書かれないので、写す呼び出しもない
                if got is not None:
                    harp_reader.apply(got[2])
                with piano_pose.get_lock():
                    cnt = piano_pose[0]
                    vals = piano_pose[HEADER:HEADER + n_keys * N_POSE]
                if cnt != last_piano_count:
                    last_piano_count = cnt
                    apply_angles(piano, vals, last_piano)
                now = time.perf_counter()
                if last_frame is not None:
                    frame_gaps.append(now - last_frame)
                last_frame = now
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
        deadline = time.perf_counter() + 20.0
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
    lines = list(lines or [])
    if cam_us:
        lines.insert(-1, f"render: camera move on switch mean {np.mean(cam_us):.0f} us, max {max(cam_us):.0f} us "
                         f"(n={len(cam_us)})")
    if frame_gaps:
        g = np.array(frame_gaps) * 1e3
        lines.insert(-1, f"render: frame gap median {np.median(g):.1f} ms, p99 {np.percentile(g, 99):.1f} ms, "
                         f"max {g.max():.1f} ms")
        try:   # 描画の値も要約に足す(物理が書いたあと)
            with open(OUT / "gui_summary.txt", "a", encoding="utf-8") as fh:
                fh.write("\n".join(x for x in lines if x.startswith("render:")) + "\n")
        except OSError:
            pass
    for line in lines:
        print(line)
    print(f"stopped: {reason}; physics exit code {proc.exitcode}")
    if args.log_keys:
        OUT.mkdir(parents=True, exist_ok=True)
        src.save_raw_log(OUT / "gui_keys.csv")


def main_dual(args) -> None:
    render_main(args)
