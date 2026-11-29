"""H6 GUI: 13 鍵(C4〜C5)を PC キーボードで弾く。A W S E D F T G Y H U J K = C4 C#4 D4 D#4 E4 F4 F#4 G4 G#4 A4 A#4 B4 C5。

実行:  .venv/bin/python -m src.physics.keyboard_gui [--speed 1.0] [--seconds N] [--mute] [--synth waveguide|8ft|...]
                                                   [--log-keys] [--auto scale|chord|gliss] [--view front|side]
                                                   [--single-process] [--instrument harpsichord|piano]
                                                   [--preset 名前](ピアノだけ。音色のプリセット。既定 piano_human_v1、pa4 で PA4 の音色)
  K1: 既定は、演奏中に Tab でハプシコード ⇔ ピアノを切り替える(src/physics/dual_gui.py)。--instrument = 起動したときの楽器。
      --no-switch で K1 の前の動作(1 つの楽器だけ。下の説明はその動作)。--single-process は切り替えなし。
  切り替えなしの既定は「描画と物理を別プロセス」(src/physics/keyboard_split.py。H6 の対策案1)。
  --single-process  比較用: 今までの 1 プロセスの GUI(GUI 接続で物理も進める)
  --speed     実時間に対する進み方の倍率(0.1 なら 10 倍のスローモーション)。物理の 1 ステップは変えず、待ち時間だけ延ばす
  --seconds   実時間で N 秒たったら自動終了(動作確認用)
  --mute      音を出さない(イベントは作って数える)
  --synth     音源(key_gui と同じ選択肢。既定 waveguide = human_v1)
  --log-keys  PC キーボードから受け取ったキーの通知(時刻・キー・TRIG/DOWN/REL)をすべて tests/output/h6_gui_keys.csv に残す。
              同時押しで鳴らない鍵があったとき: その鍵の TRIG がログに無ければキーボード(機種の同時押しの制限)か OS の段階で
              落ちている。TRIG があるのに鳴らなければ、こちらの処理の問題。
  --auto      キーボードの代わりに決まった弾き方を繰り返す(計算時間・遅れの測定用)
              scale = C4 → C5 を 1 鍵ずつ(0.25 s ごと)/ chord = 13 鍵を同時に押す → 離す / gliss = 30 ms 間隔の順番押し
  --view      front(既定)= 手前の上から 13 鍵全体 / side = 横から(鍵の傾きとジャックの上下が見える)
操作: 鍵盤のキー = 押す(押している間だけ)、↑↓ = 押す力を 10 gf ずつ(全鍵共通。10〜200 gf)、R = 全鍵を休止位置に戻す。
ターミナル: 押されている鍵・pluck の合計(安全網で捨てた数)・鳴っている音の数・アンダーラン・1 ステップの計算時間・実時間からの遅れ を
            10 Hz で 1 行に上書き表示(13 鍵分の状態は出さない)。
終了時: 鍵ごとの押した回数と pluck の回数、計算時間の内訳(キーの読み取り・物理・イベント・待ち)を表示し、
        tests/output/h6_gui_summary.txt と h6_gui_loop.csv(毎ループの内訳)に書く。

PyBullet 標準のキーボードショートカット(w = ワイヤーフレーム、s = 影、g = グリッド など)は無効にしている
(鍵盤のキーと重なるため。key_gui と同じ)。
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pybullet as p

from src.events.keyboard_events import KeyboardEventLayer
from src.events.press_log import Press, classify
from src.events.types import EventKind
from src.input.commands import GF, KeyboardInput
from src.input.pc_keyboard import PcKeyboardSource

from .key import PROJECT_ROOT
from .key_gui import FORCE_MAX_GF, FORCE_MIN_GF, FORCE_STEP_GF, RESET_KEY, wait_until
from .keyboard import build_keyboard

OUT = PROJECT_ROOT / "tests" / "output"
SLOW_LOOP_S = 0.005   # これより長いループ(GUI の描画待ちなど)を数える


def auto_down(mode: str, t: float, n: int) -> set[int]:
    """--auto のとき、時刻 t に押されているべき鍵。"""
    if mode == "scale":       # 0.25 s ごとに次の鍵。各鍵 0.2 s 押す。最後の鍵のあと 0.5 s 休む
        period = 0.25 * n + 0.5
        tr = t % period
        k = int(tr // 0.25)
        return {k} if k < n and tr - k * 0.25 < 0.2 else set()
    if mode == "chord":       # 全鍵を 0.3 s 押して 0.5 s 休む
        return set(range(n)) if t % 0.8 < 0.3 else set()
    if mode == "gliss":       # 30 ms 間隔で順に押し、各鍵 0.15 s。周期 1.2 s
        tr = t % 1.2
        return {k for k in range(n) if k * 0.03 <= tr < k * 0.03 + 0.15}
    raise ValueError(mode)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dt", type=float, default=None)
    ap.add_argument("--seconds", type=float, default=None)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--mute", action="store_true")
    ap.add_argument("--synth", default="waveguide")
    ap.add_argument("--blocksize", type=int, default=None)
    ap.add_argument("--latency", default=None)
    ap.add_argument("--audio", choices=["process", "thread"], default="process")
    ap.add_argument("--log-keys", action="store_true")
    ap.add_argument("--auto", choices=["scale", "chord", "gliss"], default=None)
    ap.add_argument("--view", choices=["front", "side"], default="front")
    ap.add_argument("--camera", type=int, choices=[1, 2, 3], default=1)   # K2: 切り替えありのときの最初のカメラ(spec/view.yaml)
    ap.add_argument("--single-process", action="store_true")
    # P1: 楽器の選択。既定はハプシコード(今までの動作のまま)。piano は src/physics/piano/gui.py(同じ 3 プロセス構成)
    # K1: 既定は 2 つの楽器を演奏中に Tab で切り替える(src/physics/dual_gui.py)。--instrument は起動したときに選んでいる楽器
    ap.add_argument("--instrument", choices=["harpsichord", "piano"], default="harpsichord")
    # PA5: ピアノの音色のプリセット(tools/tone_presets/<名前>.yaml、音色調整ツールで保存したもの)。指定しなければ PA4 の音
    ap.add_argument("--preset", default=None)
    # K1: 切り替えなし(K1 の前の動作。--instrument の楽器だけ)。--single-process も切り替えなし(dual_gui.py の説明)
    ap.add_argument("--no-switch", action="store_true")
    ap.add_argument("--auto-switch", type=float, default=None)   # K1: S 秒ごとに切り替える(測定用)
    args = ap.parse_args()
    if not args.speed > 0:
        ap.error("--speed は正の数")
    switching = not (args.single_process or args.no_switch)
    if args.auto_switch is not None and (not switching or not args.auto_switch > 0):
        ap.error("--auto-switch は正の数で、切り替えあり(--single-process・--no-switch なし)のときだけ")
    if args.preset and args.instrument != "piano" and not switching:
        ap.error("--preset はピアノ(--instrument piano)だけ")   # ハプシコードの動作は変えない
    if args.preset:
        # 物理・音声のプロセスを起動する前に確かめる(見つからないときに子プロセスの Traceback にしない)
        from src.audio.piano_preset import check_preset
        msg = check_preset(args.preset)
        if msg:
            ap.error(msg)
    if switching:
        from .dual_gui import main_dual
        main_dual(args)
        return
    if args.instrument == "piano":
        from .piano.gui import main_piano
        main_piano(args)
        return
    if args.single_process:
        run_single(args)
    else:
        from .keyboard_split import render_main
        render_main(args)


def run_single(args) -> None:
    """比較用: 1 つのプロセスで GUI 接続の物理を進める(H6 の最初の形)。"""

    audio = None
    if not args.mute:
        from src.audio.process import AudioProcess, AudioThread
        from src.audio.stream import DEFAULT_BLOCKSIZE, DEFAULT_LATENCY
        from src.audio.synths import load_synth_params
        lat = args.latency or DEFAULT_LATENCY
        lat = lat if lat in ("low", "high") else float(lat)
        cls = AudioProcess if args.audio == "process" else AudioThread
        audio = cls(load_synth_params(args.synth), blocksize=args.blocksize or DEFAULT_BLOCKSIZE, latency=lat)
        print(audio.describe() + f"  synth: {args.synth}")
        print("  遅れの評価は Mac 内蔵スピーカーか有線イヤホンで(Bluetooth は遅れが大きい)。")

    cid = p.connect(p.GUI)
    p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 0)
    kbd, inp, _ = build_keyboard(cid, time_step=args.dt)
    for a in kbd.keys:
        # タングはジャックの溝の中にあるので、ジャックを半透明にする(生成時の 1 回だけ。key_gui と同じ)
        p.changeVisualShape(a.jack, 0, rgbaColor=[0.75, 0.55, 0.35, 0.35])
    kbd.settle(0.3)
    p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 1)
    p.configureDebugVisualizer(p.COV_ENABLE_KEYBOARD_SHORTCUTS, 0)
    p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)   # 右のパネルは描画を遅くするので出さない(key_gui と同じ理由)
    set_camera(kbd, args.view)

    n_keys, dt = kbd.n, kbd.sim.time_step
    names = [kbd.kb.note_name(k) for k in range(n_keys)]
    ki = KeyboardInput(n_keys, default_gf=inp.press_force / GF)
    src = PcKeyboardSource(kbd.kb.pc_keys, raw_log=args.log_keys)
    ev = KeyboardEventLayer(n_keys, sink=audio.post if audio else None)
    presses: list[list[Press]] = [[] for _ in range(n_keys)]
    timing: list[list[tuple]] = [[] for _ in range(n_keys)]   # 遅れの内訳用(keyboard_split.latency_table と同じ形)
    force_gf = ki.default_gf
    print("keys: " + "  ".join(f"{c.upper()}={nm}" for c, nm in zip(kbd.kb.pc_keys, names))
          + "  | ↑↓ force, R reset")

    loop_rows: list[tuple] = []   # (キー読み取り, 入力処理, 物理, イベント, 表示, 待ち) [s]
    stats: dict = {}
    stats0: dict = {}
    t_start = time.perf_counter()
    cpu_start = time.process_time()
    n = 0
    while p.isConnected(cid):
        t0 = time.perf_counter()
        keys = p.getKeyboardEvents()
        t1 = time.perf_counter()
        t_sim = n * dt
        if args.auto:
            want = auto_down(args.auto, t_sim, n_keys)
            for k in range(n_keys):
                if k in want and not ki.down[k]:
                    ki.press(k, force_gf, t=t_sim, source="auto")
                    presses[k].append(Press(t_sim, t1, ev.detectors[k].plectrum_above,
                                            bool(ev.detectors[k].damper_touching)))
                    timing[k].append((t1, t1))
                elif k not in want and ki.down[k]:
                    ki.release(k, t=t_sim, source="auto")
                    presses[k][-1].t_release = t_sim
        else:
            for cmd in src.poll(keys, t1 - t_start, force_gf):
                if ki.apply(cmd):
                    k = cmd.key
                    if cmd.action.value == "press":
                        presses[k].append(Press(t_sim, t1, ev.detectors[k].plectrum_above,
                                                bool(ev.detectors[k].damper_touching)))
                        timing[k].append((t1, t1))   # 1 プロセスでは キーを読んだ時刻 = 物理が使う時刻
                    elif presses[k]:
                        presses[k][-1].t_release = t_sim
        if keys.get(RESET_KEY, 0) & p.KEY_WAS_TRIGGERED:
            kbd.reset_to_rest()
            ev.reset()
            print("\n[R] reset all keys to rest")
        for code, sign in ((p.B3G_UP_ARROW, +1), (p.B3G_DOWN_ARROW, -1)):
            if keys.get(code, 0) & p.KEY_WAS_TRIGGERED:
                force_gf = min(FORCE_MAX_GF, max(FORCE_MIN_GF, force_gf + sign * FORCE_STEP_GF))
        for k in range(n_keys):
            kbd.set_force(k, ki.force(k))
        t2 = time.perf_counter()
        kbd.step()
        n += 1
        t3 = time.perf_counter()
        ev.update(n * dt, kbd.event_samples())   # イベントはこの中で audio.post(キューに入れるだけ)まで済む
        t4 = time.perf_counter()
        if n % max(1, round(0.1 / dt)) == 0:
            recent = np.array(loop_rows[-1000:]) if loop_rows else np.zeros((1, 6))
            step_us = (recent[:, 2] + recent[:, 3]).mean() * 1e6
            behind = (time.perf_counter() - t_start) - n * dt / args.speed
            held = " ".join(names[k] for k in ki.pressed_keys()) or "-"
            line = (f"\rforce {force_gf:3.0f} gf | pressed [{held}] | pluck {ev.count(EventKind.PLUCK)}"
                    f" rej {ev.n_rejected} | ")
            if audio is not None:
                stats = audio.poll_stats() or stats
                if stats and not stats0:
                    stats0 = dict(stats)
                if stats:
                    line += f"voices {stats['voices']} xrun {stats['n_underflow']} dropout {stats['n_dac_jump']} | "
            line += f"step {step_us:.0f} us / {dt * 1e6:.0f} us  lag {max(0.0, behind) * 1e3:.0f} ms"
            print(f"{line:<130.130}", end="", flush=True)
        t5 = time.perf_counter()
        wait_until(t_start + n * dt / args.speed)
        t6 = time.perf_counter()
        loop_rows.append((t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4, t6 - t5))
        if args.seconds and time.perf_counter() - t_start >= args.seconds:
            break
    wall = time.perf_counter() - t_start
    cpu_pct = (time.process_time() - cpu_start) / wall * 100
    if p.isConnected(cid):
        p.disconnect(cid)
    final = audio.close() if audio is not None else {}
    print()
    report(kbd, ev, presses, names, np.array(loop_rows), dt, wall, n, args, cpu_pct, final, timing, stats0)
    if args.log_keys:
        OUT.mkdir(parents=True, exist_ok=True)
        src.save_raw_log(OUT / "h6_gui_keys.csv")
        print(f"key log: {OUT / 'h6_gui_keys.csv'}")


def set_camera(kbd, view: str) -> None:
    """13 鍵全体が見える視点。中心 = 鍵盤の横の中央、鍵の前端とジャックの間。"""
    y_mid = kbd.kb.key_y(kbd.n - 1) / 2
    pz = kbd.sim.pivot_height
    if view == "front":
        # 奏者の側(−x)の上から、奥(+x)を見下ろす。鍵の前端・黒鍵・ジャックの列・弦が入る
        # yaw −90: 目の位置が −x、画面の右 = −y(computeViewMatrixFromYawPitchRoll で確認)→ 左が C4、右が C5
        # (DIRECT の getCameraImage で数通り比べて選んだ)
        p.resetDebugVisualizerCamera(cameraDistance=0.50, cameraYaw=-90, cameraPitch=-35,
                                     cameraTargetPosition=[-0.06, y_mid, pz + 0.05])
    else:
        p.resetDebugVisualizerCamera(cameraDistance=0.75, cameraYaw=0, cameraPitch=-10,
                                     cameraTargetPosition=[0.05, y_mid, pz + 0.08])


def report(kbd, ev: KeyboardEventLayer, presses, names, rows: np.ndarray, dt: float, wall: float, n: int,
           args, cpu_pct: float, final: dict, timing=None, stats0=None) -> None:
    from .keyboard_split import audio_cpu, latency_table
    L = []
    for k in range(kbd.n):
        prs = presses[k]
        if not prs:
            continue
        det = ev.detectors[k]
        counts = classify(prs, det.events, det.rejected_log, [], [], 0.0)   # 物理側の切り分け(音声側の記録は使わない)
        L.append(f"  {names[k]:4s} presses {len(prs):3d}  pluck {det.count(EventKind.PLUCK):3d}  "
                 + ", ".join(f"{kk} {v}" for kk, v in counts.most_common()))
    print("per key:" if L else "per key: (no presses)")
    for line in L:
        print(line)
    st = (final or {}).get("stats")
    if st:
        L.append(f"audio: underflow {st['n_underflow']}, DAC time jumps {st['n_dac_jump']}, late callbacks {st['n_late']}, "
                 f"max gap {st['cb_gap_max_s'] * 1e3:.1f} ms")
        print(L[-1])
    if len(rows):
        us = rows * 1e6
        parts = ["keyboard read", "input", "physics step", "events", "display", "wait"]
        L.append(f"loops {len(rows)}, dt {dt * 1e6:.0f} us, wall {wall:.2f} s, sim {n * dt:.2f} s "
                 f"(speed x{args.speed:g}, sim/wall {n * dt / wall:.3f}), CPU {cpu_pct:.0f}% of one core")
        for j, nm in enumerate(parts):
            L.append(f"  {nm:14s}: mean {us[:, j].mean():7.1f} us  p99 {np.percentile(us[:, j], 99):8.1f}  "
                     f"max {us[:, j].max():9.1f}")
        busy = us[:, :5].sum(axis=1)
        L.append(f"  busy (all but wait): mean {busy.mean():.1f} us = {busy.mean() / (dt * 1e6) * 100:.0f}% of budget; "
                 f"loops > {SLOW_LOOP_S * 1e3:.0f} ms: {(busy > SLOW_LOOP_S * 1e6).sum()}")
        for line in L[-(len(parts) + 2):]:
            print(line)
    a_cpu = audio_cpu(stats0, final)
    if a_cpu is not None:
        L.append(f"audio process: CPU {a_cpu:.0f}% of one core")
        print(L[-1])
    if timing is not None:
        lat, _ = latency_table(ev, timing, final)
        L += lat
        print("\n".join(lat))
        OUT.mkdir(parents=True, exist_ok=True)
        np.savetxt(OUT / "h6_gui_loop.csv", us, fmt="%.1f", delimiter=",", comments="",
                   header="kbd_read_us,input_us,physics_us,events_us,display_us,wait_us")
    tag = f"auto={args.auto} speed={args.speed:g} mute={int(args.mute)}"
    (OUT / "h6_gui_summary.txt").write_text(tag + "\n" + "\n".join(L) + "\n")
    print(f"summary: {OUT / 'h6_gui_summary.txt'}")


if __name__ == "__main__":
    main()
