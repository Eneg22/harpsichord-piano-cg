"""H6 対策案1: 描画と物理を別のプロセスに分けた 13 鍵の GUI。

なぜ分けるか(H6 の測定): 1 つのプロセスで GUI 接続の物理を進めると、API 呼び出しのたびに描画の待ちに当たり、
  物理が実時間の 0.67〜0.76 倍でしか進まなかった。物理を DIRECT 接続(描画なし)の別プロセスにすれば、
  物理の 1 ステップは描画の影響を受けない。

プロセスの構成(すべて multiprocessing の spawn。依存追加なし):
  描画(起動したプロセス = メイン)
    ・PyBullet GUI 接続。同じ build_keyboard で模型を作るが、stepSimulation は呼ばない。
    ・macOS では GUI(Cocoa の窓)はプロセスのメインスレッドでしか動かないので、起動したプロセスを描画にする。
    ・キー入力(getKeyboardEvents)を読み、KeyCommand にして物理へ送る(Pipe)。
    ・約 60 Hz で共有メモリから最新の姿勢を読み、resetJointState で模型に写す。
  物理(描画が起動する子プロセス)
    ・PyBullet DIRECT 接続。1 ms ごとに実時間で進める(1 プロセスの GUI と同じ待ち方: key_gui.wait_until)。
    ・入力を受け取り、イベント層を通して、イベントを音声のプロセスへ直接送る(AudioProcess。今の音声のプロセスそのまま)。
    ・2 ms ごとに関節の位置を共有メモリへ書く(pose_share)。
  音声(物理が起動する孫プロセス): src/audio/process.py の AudioProcess のまま。

受け渡し:
  入力(描画 → 物理): Pipe。multiprocessing.Queue は送るのを別スレッドに任せるので、そのスレッドが描画のプロセスの
    GIL(GUI が握る)を待つと遅れる。Pipe は send を呼んだその場で書く(AudioProcess と同じ理由)。
  姿勢(物理 → 描画): 共有メモリ(最新の値だけ。pose_share の説明)。
  状態(物理 → 描画): Pipe。起動完了の合図と、終わったことの合図だけ。

終了:
  ・窓を閉じる / --seconds / Ctrl+C: 描画が ("stop", 描画の統計) を送り、物理の終了を待つ。物理は音声を閉じ、報告を書いて終わる。
  ・Ctrl+C はターミナルの同じプロセスグループ全体に届く。物理と音声で KeyboardInterrupt が出ると後片付けが途中で止まるので、
    物理のプロセスは最初に SIGINT を無視にする(無視の設定は spawn で起動した子にも引き継がれ、Python は無視のままにする)。
    止めるのは描画からの合図だけにする。
  ・描画のプロセスが落ちたとき: Pipe が閉じて EOFError になるので、物理も止まる。物理が落ちたとき: 音声は
    Pipe の EOFError で止まる(process.py)。描画は物理の終了を検出して止まる。
"""
from __future__ import annotations

import multiprocessing as mp
import signal
import time

import numpy as np
import pybullet as p

from src.events.press_log import Press, classify
from src.events.types import EventKind
from src.input.commands import Action, KeyboardInput, KeyCommand

from .key import PROJECT_ROOT
from .key_gui import FORCE_MAX_GF, FORCE_MIN_GF, FORCE_STEP_GF, RESET_KEY, wait_until
from .pose_share import PoseReader, PoseWriter, make_shared

OUT = PROJECT_ROOT / "tests" / "output"
PUBLISH_EVERY_S = 0.002   # 姿勢を共有メモリへ書く間隔(描画 60 Hz に対して十分細かく。1 回 約 30 µs)
RENDER_HZ = 60.0          # 姿勢を模型に写す頻度
KEY_POLL_S = 0.002        # 描画のプロセスがキーを読む間隔の目安(描画の合間に読む)
RSTATS_PERIOD_S = 0.5     # 描画の統計を物理へ送る間隔(状態の行に出す)
SLOW_LOOP_S = 0.005


# ====================================================================== 物理のプロセス
def physics_main(cfg: dict, pose_shared, in_conn, st_conn) -> None:
    """物理のプロセスの本体(spawn で起動)。cfg は描画のプロセスの引数(dict)。"""
    signal.signal(signal.SIGINT, signal.SIG_IGN)   # 止めるのは描画からの合図だけ(上の説明)。音声の子にも引き継がれる
    from src.events.keyboard_events import KeyboardEventLayer
    from src.input.commands import GF

    from .keyboard import build_keyboard

    audio = None
    if not cfg["mute"]:
        from src.audio.process import AudioProcess, AudioThread
        from src.audio.stream import DEFAULT_BLOCKSIZE, DEFAULT_LATENCY
        from src.audio.synths import load_synth_params
        lat = cfg["latency"] or DEFAULT_LATENCY
        lat = lat if lat in ("low", "high") else float(lat)
        cls = AudioProcess if cfg["audio"] == "process" else AudioThread
        audio = cls(load_synth_params(cfg["synth"]), blocksize=cfg["blocksize"] or DEFAULT_BLOCKSIZE, latency=lat)
        print(audio.describe() + f"  synth: {cfg['synth']}", flush=True)

    cid = p.connect(p.DIRECT)
    kbd, inp, _ = build_keyboard(cid, time_step=cfg["dt"])
    kbd.settle(0.3)
    n_keys, dt = kbd.n, kbd.sim.time_step
    names = [kbd.kb.note_name(k) for k in range(n_keys)]
    ki = KeyboardInput(n_keys, default_gf=inp.press_force / GF)
    ev = KeyboardEventLayer(n_keys, sink=audio.post if audio else None)
    writer = PoseWriter(pose_shared, kbd)
    writer.publish(0.0, time.perf_counter())
    st_conn.send(("ready", dict(n_keys=n_keys, dt=dt, default_gf=ki.default_gf)))

    presses: list[list[Press]] = [[] for _ in range(n_keys)]
    timing: list[list[tuple]] = [[] for _ in range(n_keys)]   # 押すごとの (描画で受け取った時刻, 物理で受け取った時刻)
    every_pub = max(1, round(PUBLISH_EVERY_S / dt))
    every_disp = max(1, round(0.1 / dt))
    loop_rows: list[tuple] = []   # (入力, 物理, イベント, 姿勢の書き込み, 表示, 待ち) [s]
    rstats: dict = {}
    render_final: dict = {}
    stats: dict = {}
    stats0: dict = {}   # ループが始まってから最初に届いた音声の統計(CPU 使用率の起点)
    stop_reason = "?"
    t_start = time.perf_counter()
    cpu_start = time.process_time()
    n = 0
    while True:
        t0 = time.perf_counter()
        t_sim = n * dt
        stop = False
        try:
            while in_conn.poll():
                msg = in_conn.recv()
                kind = msg[0]
                if kind == "key":
                    cmd: KeyCommand = msg[1]
                    if ki.apply(cmd):
                        k = cmd.key
                        if cmd.action == Action.PRESS:
                            presses[k].append(Press(t_sim, cmd.t, ev.detectors[k].plectrum_above,
                                                    bool(ev.detectors[k].damper_touching)))
                            timing[k].append((cmd.t, t0))
                        elif presses[k]:
                            presses[k][-1].t_release = t_sim
                elif kind == "reset":
                    kbd.reset_to_rest()
                    ev.reset()
                    print("\n[R] reset all keys to rest", flush=True)
                elif kind == "rstats":
                    rstats = msg[1]
                elif kind == "stop":
                    render_final, stop_reason, stop = msg[1], msg[2], True
        except EOFError:   # 描画のプロセスが落ちた
            stop, stop_reason = True, "render process gone"
        if stop:
            break
        for k in range(n_keys):
            kbd.set_force(k, ki.force(k))
        t1 = time.perf_counter()
        kbd.step()
        n += 1
        t2 = time.perf_counter()
        ev.update(n * dt, kbd.event_samples())   # イベントはこの中で audio.post(Pipe に書くだけ)まで済む
        t3 = time.perf_counter()
        if n % every_pub == 0:
            writer.publish(n * dt, t3)
        t4 = time.perf_counter()
        if n % every_disp == 0:
            recent = np.array(loop_rows[-1000:]) if loop_rows else np.zeros((1, 6))
            step_us = (recent[:, 1] + recent[:, 2]).mean() * 1e6
            behind = (t4 - t_start) - n * dt / cfg["speed"]
            held = " ".join(names[k] for k in ki.pressed_keys()) or "-"
            line = f"\rpressed [{held}] | pluck {ev.count(EventKind.PLUCK)} rej {ev.n_rejected} | "
            if audio is not None:
                stats = audio.poll_stats() or stats
                if stats and not stats0:
                    stats0 = dict(stats)
                if stats:
                    line += f"voices {stats['voices']} xrun {stats['n_underflow']} dropout {stats['n_dac_jump']} | "
            line += f"step {step_us:.0f} us  lag {max(0.0, behind) * 1e3:.0f} ms"
            if rstats:
                line += f" | draw {rstats['fps']:.0f} fps"
            print(f"{line:<130.130}", end="", flush=True)
        t5 = time.perf_counter()
        wait_until(t_start + n * dt / cfg["speed"])
        t6 = time.perf_counter()
        loop_rows.append((t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4, t6 - t5))
    wall = time.perf_counter() - t_start
    cpu_pct = (time.process_time() - cpu_start) / wall * 100
    p.disconnect(cid)
    final = audio.close() if audio is not None else {}
    print()
    lines = report_split(kbd, ev, presses, timing, names, np.array(loop_rows), dt, wall, n, cfg, cpu_pct,
                         final, render_final, stop_reason, stats0)
    try:
        st_conn.send(("done", lines))
    except (BrokenPipeError, OSError):
        pass


# ====================================================================== 描画のプロセス
def render_main(args) -> None:
    """描画のプロセス(起動したプロセスのメインスレッド)。物理のプロセスを起動し、キーを送り、姿勢を写す。"""
    from src.input.pc_keyboard import PcKeyboardSource

    from .keyboard import build_keyboard, load_keyboard_params
    from .keyboard_gui import auto_down, set_camera

    kb, _ = load_keyboard_params()
    ctx = mp.get_context("spawn")   # macOS の既定。fork は GUI・オーディオのライブラリと相性が悪い
    pose = make_shared(kb.n_keys, ctx)
    in_recv, in_send = ctx.Pipe(duplex=False)
    st_recv, st_send = ctx.Pipe(duplex=False)
    cfg = dict(dt=args.dt, speed=args.speed, mute=args.mute, synth=args.synth, blocksize=args.blocksize,
               latency=args.latency, audio=args.audio)
    # daemon=False: 物理のプロセスが音声のプロセスを起動する(daemon のプロセスは子を持てない)。終了は下の finally で待つ
    proc = ctx.Process(target=physics_main, args=(cfg, pose, in_recv, st_send), daemon=False, name="physics")
    proc.start()   # 物理の準備(音声の起動・numba・13 鍵の組み立て)は、窓を作っている間に並行して進む
    in_recv.close()
    st_send.close()

    cid = p.connect(p.GUI)
    p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 0)
    kbd, _, _ = build_keyboard(cid, time_step=args.dt)   # 物理と同じ組み立て(settle はしない。姿勢は物理から写す)
    for a in kbd.keys:
        p.changeVisualShape(a.jack, 0, rgbaColor=[0.75, 0.55, 0.35, 0.35])   # タングが見えるように(1 プロセスと同じ)
    p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 1)
    p.configureDebugVisualizer(p.COV_ENABLE_KEYBOARD_SHORTCUTS, 0)
    p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
    set_camera(kbd, args.view)
    reader = PoseReader(pose, kbd)
    n_keys = kbd.n
    names = [kbd.kb.note_name(k) for k in range(n_keys)]
    src = PcKeyboardSource(kbd.kb.pc_keys, raw_log=args.log_keys)

    def send(msg) -> bool:
        try:
            in_send.send(msg)
            return True
        except (BrokenPipeError, OSError):
            return False

    # 物理の準備ができるまで待つ(窓が固まって見えないよう、キーの通知は読み捨てる)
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
    print("keys: " + "  ".join(f"{c.upper()}={nm}" for c, nm in zip(kbd.kb.pc_keys, names))
          + "  | ↑↓ force, R reset  [split: render + physics processes]",
          flush=True)

    frame_dt = 1.0 / RENDER_HZ
    loop_rows: list[tuple] = []   # (キー読み取り, 送る, 姿勢を写す, 待ち) [s]
    frames: list[tuple] = []      # (写した時刻, 姿勢の古さ = 写した時刻 − 物理が書いた時刻, 写すのにかかった時間)
    auto_down_prev: set[int] = set()
    reason = "window closed"
    t_start = time.perf_counter()
    cpu_start = time.process_time()
    next_frame = t_start
    next_rstats = t_start + RSTATS_PERIOD_S
    try:
        while p.isConnected(cid):
            t0 = time.perf_counter()
            keys = p.getKeyboardEvents()
            t1 = time.perf_counter()
            ok = True
            if args.auto:
                want = auto_down(args.auto, t1 - t_start, n_keys)
                for k in sorted(want - auto_down_prev):
                    ok &= send(("key", KeyCommand(Action.PRESS, k, force_gf, t1, "auto")))
                for k in sorted(auto_down_prev - want):
                    ok &= send(("key", KeyCommand(Action.RELEASE, k, None, t1, "auto")))
                auto_down_prev = want
            else:
                for cmd in src.poll(keys, t1, force_gf):   # t = perf_counter(物理側で遅れを測る)
                    ok &= send(("key", cmd))
            if keys.get(RESET_KEY, 0) & p.KEY_WAS_TRIGGERED:
                ok &= send(("reset",))
            for code, sign in ((p.B3G_UP_ARROW, +1), (p.B3G_DOWN_ARROW, -1)):
                if keys.get(code, 0) & p.KEY_WAS_TRIGGERED:
                    force_gf = min(FORCE_MAX_GF, max(FORCE_MIN_GF, force_gf + sign * FORCE_STEP_GF))
            t2 = time.perf_counter()
            if not ok or not proc.is_alive():
                reason = "physics process gone"
                break
            if t2 >= next_frame:
                got = reader.read()
                if got is not None:
                    _, t_wall_pose, q = got
                    reader.apply(q)
                    t_ap = time.perf_counter()
                    frames.append((t_ap, t_ap - t_wall_pose, t_ap - t2))
                next_frame += frame_dt
                if next_frame < t2:   # 描画が大きく遅れたら追いつこうとせず、次の枠から数え直す
                    next_frame = t2 + frame_dt
            t3 = time.perf_counter()
            if t3 >= next_rstats:
                recent = [f for f in frames if f[0] > t3 - 1.0]
                send(("rstats", dict(fps=len(recent))))
                next_rstats += RSTATS_PERIOD_S
            if args.seconds and t3 - t_start >= args.seconds:
                reason = f"--seconds {args.seconds:g}"
                break
            wait_until(min(next_frame, t3 + KEY_POLL_S))
            t4 = time.perf_counter()
            loop_rows.append((t1 - t0, t2 - t1, t3 - t2, t4 - t3))
    except KeyboardInterrupt:
        reason = "Ctrl+C"
    wall = time.perf_counter() - t_start
    cpu_pct = (time.process_time() - cpu_start) / wall * 100
    rfinal = render_summary(np.array(loop_rows), np.array(frames), wall, cpu_pct)
    send(("stop", rfinal, reason))
    if p.isConnected(cid):
        p.disconnect(cid)
    # 物理の報告を待つ(音声を閉じるのに最大数秒)。Ctrl+C をもう一度押されても待ち続けないよう、最後は terminate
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
    print(f"stopped: {reason}; physics exit code {proc.exitcode}")
    if args.log_keys:
        OUT.mkdir(parents=True, exist_ok=True)
        src.save_raw_log(OUT / "h6_gui_keys.csv")
        print(f"key log: {OUT / 'h6_gui_keys.csv'}")


def render_summary(rows: np.ndarray, frames: np.ndarray, wall: float, cpu_pct: float) -> dict:
    """描画のプロセスの統計(物理のプロセスの報告にまとめて書く)。"""
    out = dict(wall=wall, cpu_pct=cpu_pct, n_loops=len(rows), n_frames=len(frames))
    if len(rows):
        us = rows * 1e6
        out["loop_hz"] = len(rows) / wall
        for j, nm in enumerate(("kbd_read", "send", "apply_pose", "wait")):
            out[nm] = (us[:, j].mean(), np.percentile(us[:, j], 99), us[:, j].max())
    if len(frames):
        out["fps"] = len(frames) / wall
        gaps = np.diff(frames[:, 0]) * 1e3
        out["frame_gap_ms"] = (np.median(gaps), np.percentile(gaps, 99), gaps.max()) if len(gaps) else (0, 0, 0)
        out["pose_age_ms"] = (np.median(frames[:, 1]) * 1e3, np.percentile(frames[:, 1], 99) * 1e3)
        out["apply_us"] = (frames[:, 2].mean() * 1e6, frames[:, 2].max() * 1e6)
    return out


# ====================================================================== 報告
def latency_table(ev, timing, final: dict) -> tuple[list[str], dict]:
    """押す → pluck → 音 の遅れの内訳。pluck ごとに、同じ鍵で直前に押したときの時刻と組にする。

    timing[k] = [(t_key, t_phys)](t_key = キーを読んだ時刻、t_phys = 物理が受け取った時刻。どちらも perf_counter)。
    1 プロセスでは t_key = t_phys(同じループで読んで使う)。
    音の時刻は音声のプロセスの記録(t_event = pluck を作った時刻 で組にする)。
    """
    recs = {r.t_event: r for r in (final or {}).get("records", []) if r.kind == "pluck"}
    cols = {"key->physics": [], "physics->pluck": [], "pluck->callback": [], "callback->DAC": [], "key->sound": []}
    for k, det in enumerate(ev.detectors):
        tk = timing[k]
        for e in det.events:
            if e.kind != EventKind.PLUCK:
                continue
            prev = [x for x in tk if x[1] <= e.t_wall]
            if not prev:
                continue
            t_key, t_phys = prev[-1]
            cols["key->physics"].append(t_phys - t_key)
            cols["physics->pluck"].append(e.t_wall - t_phys)
            r = recs.get(e.t_wall)
            if r is not None:
                cols["pluck->callback"].append(r.t_callback - e.t_wall)
                cols["callback->DAC"].append(r.t_dac - r.t_callback)
                cols["key->sound"].append(r.t_dac - t_key)
    L = ["latency [ms] (median / p95 / max, n):"]
    summ = {}
    for nm, v in cols.items():
        if not v:
            continue
        a = np.array(v) * 1e3
        summ[nm] = (np.median(a), np.percentile(a, 95), a.max(), len(a))
        L.append(f"  {nm:16s}: {summ[nm][0]:7.2f} / {summ[nm][1]:7.2f} / {summ[nm][2]:7.2f}  (n={len(a)})")
    return L, summ


def audio_lines(final: dict, wall: float) -> list[str]:
    st = (final or {}).get("stats")
    if not st:
        return []
    return [f"audio: underflow {st['n_underflow']}, DAC time jumps {st['n_dac_jump']}, late callbacks {st['n_late']}, "
            f"max gap {st['cb_gap_max_s'] * 1e3:.1f} ms, voices max {st['voices_max']}"]


def per_key_lines(ev, presses, names) -> list[str]:
    L = []
    for k, prs in enumerate(presses):
        if not prs:
            continue
        det = ev.detectors[k]
        counts = classify(prs, det.events, det.rejected_log, [], [], 0.0)
        L.append(f"  {names[k]:4s} presses {len(prs):3d}  pluck {det.count(EventKind.PLUCK):3d}  "
                 + ", ".join(f"{kk} {v}" for kk, v in counts.most_common()))
    return L or ["  (no presses)"]


def report_split(kbd, ev, presses, timing, names, rows: np.ndarray, dt: float, wall: float, n: int, cfg: dict,
                 cpu_pct: float, final: dict, rf: dict, reason: str, stats0: dict) -> list[str]:
    L = [f"mode=split speed={cfg['speed']:g} mute={int(cfg['mute'])} stop={reason}", "per key:"]
    L += per_key_lines(ev, presses, names)
    L += audio_lines(final, wall)
    st = (final or {}).get("stats")
    if len(rows):
        us = rows * 1e6
        parts = ["input", "physics step", "events", "pose publish", "display", "wait"]
        L.append(f"physics process: loops {len(rows)}, dt {dt * 1e6:.0f} us, wall {wall:.2f} s, sim {n * dt:.2f} s "
                 f"(sim/wall {n * dt / wall:.3f}), CPU {cpu_pct:.0f}% of one core (incl. busy-wait)")
        for j, nm in enumerate(parts):
            L.append(f"  {nm:14s}: mean {us[:, j].mean():7.1f} us  p99 {np.percentile(us[:, j], 99):8.1f}  "
                     f"max {us[:, j].max():9.1f}")
        busy = us[:, :5].sum(axis=1)
        L.append(f"  busy (all but wait): mean {busy.mean():.1f} us = {busy.mean() / (dt * 1e6) * 100:.0f}% of budget; "
                 f"loops > {SLOW_LOOP_S * 1e3:.0f} ms: {(busy > SLOW_LOOP_S * 1e6).sum()}")
        np.savetxt(OUT / "h6_split_loop.csv", us, fmt="%.1f", delimiter=",", comments="",
                   header="input_us,physics_us,events_us,publish_us,display_us,wait_us")
    if rf:
        L.append(f"render process: CPU {rf['cpu_pct']:.0f}% of one core, loop {rf.get('loop_hz', 0):.0f} Hz, "
                 f"pose applied {rf.get('fps', 0):.1f} /s")
        for nm in ("kbd_read", "send", "apply_pose", "wait"):
            if nm in rf:
                m, p99, mx = rf[nm]
                L.append(f"  {nm:14s}: mean {m:7.1f} us  p99 {p99:8.1f}  max {mx:9.1f}")
        if "frame_gap_ms" in rf:
            g, a = rf["frame_gap_ms"], rf["pose_age_ms"]
            L.append(f"  frame gap [ms]: median {g[0]:.1f}, p99 {g[1]:.1f}, max {g[2]:.1f};"
                     f"  pose age at apply [ms]: median {a[0]:.1f}, p99 {a[1]:.1f}")
    if st:
        a_cpu = audio_cpu(stats0, final)
        if a_cpu is not None:
            L.append(f"audio process: CPU {a_cpu:.0f}% of one core")
    lat, _ = latency_table(ev, timing, final)
    L += lat
    for line in L:
        print(line)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "h6_split_summary.txt").write_text("\n".join(L) + "\n")
    print(f"summary: {OUT / 'h6_split_summary.txt'}", flush=True)
    return L


def audio_cpu(stats0: dict, final: dict) -> float | None:
    """音声のプロセスの CPU 使用率 [% of one core]。物理のループが始まってから最初に届いた統計と、最後の統計の差で測る
    (起動時の numba のコンパイルを含めないため)。proc_cpu_s はそのプロセスの全スレッドの合計。"""
    st = (final or {}).get("stats")
    if not st or not stats0:
        return None
    d_wall = st["wall_s"] - stats0["wall_s"]
    return (st["proc_cpu_s"] - stats0["proc_cpu_s"]) / d_wall * 100 if d_wall > 0 else None
