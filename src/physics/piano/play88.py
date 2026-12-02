"""R1b・R1c: ピアノ 88 鍵のリアルタイム演奏(--mode full --instrument piano)。

実行:  .venv/bin/python -m src.physics.piano.play88 [--camera 1|2|3] [--seconds N] [--mute] [--auto-octave]
  H1: keyboard_gui --mode full は 88 / 61 鍵の Tab の切り替え(src/physics/full_dual.py)になった。ピアノの側の動き・キー・帯・
  数値はここと同じ(OctaveKeys・Band・音声の子プロセスを使う)。この入口はピアノだけの演奏(測定・比較用)として残す。
キー:  A W S E D F T G Y H U J K = 今のオクターブの C〜上の C(既定 C4〜C5)
       ← / → = オクターブ(A の音 C0〜C7)。ピアノにない音(A0 より下)のキーは何もしない
       ↑ / ↓ = 押す力(13 鍵のピアノと同じ段。既定 200 gf、60〜1000 gf)
       Option(⌥)= サステインペダル(押している間)、R = 全鍵を休止位置へ
       1・2・3 = カメラ(spec/view.yaml の piano.keys88)、V = 今のカメラの値を端末に出す
       Space・Tab・Shift + Tab ほかは何もしない(PyBullet の標準のショートカットも無効)
押したままオクターブを変えたとき: 押していた鍵は押したときの音のまま、離すまで保つ(OctaveKeys)。
  2 つのキーが同じ鍵になったとき(A を押したまま 1 つ下げて K を押す など)は、両方を離したときに鍵を離す。

プロセス(演奏モード(13 鍵)と同じ 3 つ。dual_gui.py は変えず、共通の部品だけを使う):
  描画(メイン、GUI 接続): 88 鍵を見た目ありで組み立て(src/render/scene.py、約 30 秒)、共有メモリの姿勢を約 60 Hz で写す。
    キーを読んで、鍵の番号 0〜87 の KeyCommand に直して物理へ送る(Pipe)。
    キーを読んだら物理へ先に送り、そのあとで描画を変える(input_step。R1c)。
    弾ける 13 鍵の範囲は薄い色の帯(1 つの物体、Band)。オクターブを変えたら位置だけ動かす(呼び出し 1 回。R1c)。
    物理と音の準備が終わるまで描画を止め、88 鍵が見えたら弾ける状態にする(R1c)。
    オクターブ・押す力を変えたら端末に 1 行出す(R1c で隅の文字を外した。小さくて読めなかった)。
  物理(子プロセス、DIRECT): PianoKeyboard88(kinematic_idle_dampers=True。R1a)を 1 ms ごとに実時間で進める。
    イベントは音声へ直接送る。
  音声(物理の子プロセス): 88 鍵の音源(src/audio/piano88.py、動画と同じ。リミッター込み)。組み立てに約 30 秒。
    Ctrl+C は端末から 3 つのプロセスすべてに届くので、物理と音声は SIGINT を無視し、描画からの合図だけで止まる
    (音声が先に死ぬと、終わりの数値(アンダーラン)が取れない)。
窓を閉じたとき: 物理の遅れたステップの割合と最大の遅れ、音のアンダーラン、窓の更新の速さを端末と tests/output/r1c/summary.txt に出す(R1c: 起動の待ちの内訳、押す → 打弦の時間も)。
  遅れ = 1 ステップの計算が終わった時刻 − そのステップの予定の時刻(tests/test_piano_p0.py の実時間のテストと同じ定義)。
"""
from __future__ import annotations

import multiprocessing as mp
import signal
import threading
import time
from array import array

import pybullet as p

from src.input.commands import Action, KeyboardInput, KeyCommand, PedalInput
from src.input.pc_keyboard import RESET_KEY

from ..key import PROJECT_ROOT
from ..pose_share import HEADER
from ..realtime import wait_until
from .gui import N_POSE, StatusLine, step_force

OUT = PROJECT_ROOT / "tests" / "output" / "r1c"
N_KEYS = 88
LOWEST_MIDI = 21                 # A0(spec/piano/keyboard88.yaml の lowest_midi と同じ。起動時に確かめる)
OCTAVE_MIN, OCTAVE_MAX = 0, 7    # A のキーの音 C0〜C7(C7 なら K = C8)
OCTAVE_DEFAULT = 4
RENDER_HZ = 60.0
KEY_POLL_S = 0.002
DISPLAY_EVERY_S = 0.1
WARMUP_MAX_STEPS = 2000          # 実時間に入る前に進める上限 [ステップ](ふつうは 約 300 で全鍵が計算の側に移る。R1a の smoke)
CAMERA_KEYS = {ord("1"): 1, ord("2"): 2, ord("3"): 3}
V_KEY = ord("v")
NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")

# R1c: 弾ける 13 鍵の範囲を示す帯(仮置き。人間が見て決める)。鍵の頭の手前に、上の端を鍵の上面にそろえて立てる
BAND_RGBA = (0.35, 0.65, 1.00, 0.45)   # 薄い青(半透明。GUI の OpenGL は半透明を描ける)
BAND_GAP_M = 0.004                     # 鍵の前端との隙間 [m]
BAND_DEPTH_M = 0.010                   # 奥行き [m]
BAND_HEIGHT_M = 0.020                  # 高さ [m]
BAND_MARGIN_M = 0.001                  # 両端を少し内側へ(隣のオクターブの帯と区別しやすく)[m]


def midi_name(midi: int) -> str:
    return f"{NOTE_NAMES[midi % 12]}{midi // 12 - 1}"


# ====================================================================== 入力(GUI を呼ばない部分。テストする)
class OctaveKeys:
    """PC キーボードの 13 個のキー(j = 0〜12)→ 88 鍵の番号(k = 0〜87)。オクターブ o のとき j の音 = MIDI 12(o+1) + j。

    押したときの鍵を held に覚え、離すときはその鍵を離す(押したままオクターブを変えても、押したときの音のまま)。
    同じ鍵を 2 つのキーで押しているときは、数を数え、最初の押下で PRESS、最後の離しで RELEASE を出す。"""

    def __init__(self, octave: int = OCTAVE_DEFAULT, n_keys: int = N_KEYS, lowest_midi: int = LOWEST_MIDI,
                 n_pc: int = 13, omin: int = OCTAVE_MIN, omax: int = OCTAVE_MAX):
        """omin / omax: オクターブの範囲(H1: ハープシコード 61 鍵は 1〜6。既定はピアノの 0〜7)。"""
        self.octave = octave
        self.n_keys = n_keys
        self.lowest_midi = lowest_midi
        self.omin, self.omax = omin, omax
        self.held: list[int | None] = [None] * n_pc   # キー j で押している鍵(ピアノにない音を押したときは None)
        self.count = [0] * n_keys

    def key_of(self, j: int, octave: int | None = None) -> int | None:
        o = self.octave if octave is None else octave
        k = 12 * (o + 1) + j - self.lowest_midi
        return k if 0 <= k < self.n_keys else None

    def playable(self) -> list[int]:
        """今のオクターブで弾ける鍵(ピアノにない音を除く)。"""
        return [k for k in (self.key_of(j) for j in range(len(self.held))) if k is not None]

    def shift(self, d: int) -> bool:
        o = min(self.omax, max(self.omin, self.octave + d))
        if o == self.octave:
            return False
        self.octave = o
        return True

    def label(self) -> str:
        return f"C{self.octave}"

    def press(self, j: int, gf: float | None, t: float, source: str = "pc") -> list[KeyCommand]:
        if self.held[j] is not None:      # 念のため(PcKeyboardSource は押したままの PRESS を出さない)
            return []
        k = self.key_of(j)
        if k is None:                     # ピアノにない音: 何もしない(離したときも何もしない)
            return []
        self.held[j] = k
        self.count[k] += 1
        return [KeyCommand(Action.PRESS, k, gf, t, source)] if self.count[k] == 1 else []

    def release(self, j: int, t: float, source: str = "pc") -> list[KeyCommand]:
        k = self.held[j]
        if k is None:
            return []
        self.held[j] = None
        self.count[k] -= 1
        return [KeyCommand(Action.RELEASE, k, None, t, source)] if self.count[k] == 0 else []


class Controls:
    """描画のプロセスのキーの扱い(GUI の呼び出しなし)。poll(keys, t) → (物理へ送るメッセージ, 変わったもの)。
    変わったもの: "octave"(帯を動かす)/ "force"(端末に 1 行)、("camera", n)、"print_camera"。"""

    def __init__(self, pc_chars, default_gf: float, octave: int = OCTAVE_DEFAULT, raw_log: bool = False):
        from src.input.pc_keyboard import PcKeyboardSource, PcPedalSource
        self.src = PcKeyboardSource(pc_chars, raw_log=raw_log)      # B1 の安全網(0.3 s)込み。13 鍵と同じもの
        self.pedal_src = PcPedalSource(raw_log=raw_log)
        self.oct = OctaveKeys(octave, n_pc=len(pc_chars))
        self.gf = float(default_gf)
        self.n_press = 0
        self.n_out_of_range = 0          # ピアノにない音のキーを押した回数(ログ用)

    def poll(self, keys: dict[int, int], t: float) -> tuple[list, list]:
        msgs: list = []
        changed: list = []
        trig = p.KEY_WAS_TRIGGERED
        # オクターブを先に変える(同じ読み取りで押したキーは、新しいオクターブで鳴らす)
        for code, d in ((p.B3G_LEFT_ARROW, -1), (p.B3G_RIGHT_ARROW, +1)):
            if keys.get(code, 0) & trig and self.oct.shift(d):
                changed.append("octave")
        for code, sign in ((p.B3G_UP_ARROW, +1), (p.B3G_DOWN_ARROW, -1)):
            if keys.get(code, 0) & trig:
                gf = step_force(self.gf, sign)
                if gf != self.gf:
                    self.gf = gf
                    changed.append("force")
        for cmd in self.src.poll(keys, t, self.gf):
            if cmd.action == Action.PRESS:
                out = self.oct.press(cmd.key, cmd.strength_gf, t, cmd.source)
                if self.oct.held[cmd.key] is None:
                    self.n_out_of_range += 1
                self.n_press += 1
            else:
                out = self.oct.release(cmd.key, t, cmd.source)
            msgs += [("key", c) for c in out]
        msgs += [("pedal", c) for c in self.pedal_src.poll(keys, t)]
        if keys.get(RESET_KEY, 0) & trig:
            msgs.append(("reset",))
        for code, n in CAMERA_KEYS.items():
            if keys.get(code, 0) & trig:
                changed.append(("camera", n))
        if keys.get(V_KEY, 0) & trig:
            changed.append("print_camera")
        return msgs, changed



# ====================================================================== 音声(物理の子プロセス)
def _sd_child(params, blocksize, latency, ev_conn, st_conn) -> None:
    """sounddevice で鳴らす(src/audio/process.py の _child と同じ)。Ctrl+C は描画が受け持つので無視する。"""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    from src.audio.process import _child
    _child(params, blocksize, latency, ev_conn, st_conn)


def _null_child(params, blocksize, latency, ev_conn, st_conn) -> None:
    """テスト用: デバイスを開かず、同じ音源を実時間の速さでブロックごとに回す(_child と同じやり取り)。
    出力のピークと、ブロックの処理時間を数える(アンダーランは起きないので 0)。"""
    import queue

    import numpy as np

    from src.audio.synths import make_synth
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    fs = 48000.0
    syn = make_synth(fs, params)
    q: queue.SimpleQueue = queue.SimpleQueue()
    stop = threading.Event()
    st = dict(n_callbacks=0, n_underflow=0, n_other_status=0, cb_max_s=0.0, cb_gap_max_s=0.0, n_late=0, n_dac_jump=0,
              voices=0, voices_max=0, cb_sum_s=0.0, blocksize=blocksize, fs=fs, peak=0.0, n_events=0)
    st_conn.send(("ready", f"audio: null driver (no device), {fs:.0f} Hz, blocksize {blocksize}"))

    def reader() -> None:
        while True:
            try:
                ev = ev_conn.recv()
            except EOFError:
                ev = None
            if ev is None:
                stop.set()
                return
            q.put(ev)

    threading.Thread(target=reader, daemon=True).start()
    block_s = blocksize / fs
    t0 = time.perf_counter()
    next_stats = t0
    n = 0
    while not stop.is_set():
        c0 = time.perf_counter()
        while True:
            try:
                syn.handle(q.get_nowait())
                st["n_events"] += 1
            except queue.Empty:
                break
        y = syn.render(blocksize)
        st["peak"] = max(st["peak"], float(np.abs(y).max()))
        dt_cb = time.perf_counter() - c0
        st["n_callbacks"] += 1
        st["cb_sum_s"] += dt_cb
        st["cb_max_s"] = max(st["cb_max_s"], dt_cb)
        st["voices"] = syn.n_active
        st["voices_max"] = max(st["voices_max"], syn.n_active)
        n += 1
        if time.perf_counter() >= next_stats:
            st_conn.send(("stats", dict(st)))
            next_stats += 0.1
        wait_until(t0 + n * block_s)
    st_conn.send(("final", dict(stats=dict(st), records=[], late_log=[], jump_log=[])))


def start_audio(cfg: dict, wait: bool = True):
    """88 鍵の音源の音声プロセス(--mute なら None)。cfg["audio"] = "sounddevice"(既定)/ "null"(テスト)。
    R1c: wait=False なら起動だけして戻る(音源の組み立て 約 30 秒の間に 88 鍵を組み立てるため)。あとで wait_ready() を呼ぶ。"""
    if cfg.get("mute"):
        return None
    from src.audio.piano88 import load_piano88_params
    from src.audio.process import AudioProcess
    from src.audio.stream import DEFAULT_BLOCKSIZE, DEFAULT_LATENCY

    class Audio88(AudioProcess):
        """AudioProcess と同じ使い方。子プロセスの本体だけを替える(SIGINT を無視する / null)。"""

        def __init__(self, params, blocksize, latency, driver):
            ctx = mp.get_context("spawn")
            ev_recv, self._ev_send = ctx.Pipe(duplex=False)
            self._st_recv, st_send = ctx.Pipe(duplex=False)
            target = _null_child if driver == "null" else _sd_child
            self.proc = ctx.Process(target=target, args=(params, blocksize, latency, ev_recv, st_send), daemon=True,
                                    name="play88-audio")
            self.proc.start()
            self.description = None
            self.last_stats = {}
            self.final = None

        def wait_ready(self) -> None:
            """音源の組み立て(約 30 秒)が終わるまで待つ。その前に post したイベントは Pipe に溜まり、あとで鳴る。"""
            if self.description is None:
                kind, self.description = self._st_recv.recv()
                assert kind == "ready"

    lat = cfg.get("latency") or DEFAULT_LATENCY
    lat = lat if lat in ("low", "high") else float(lat)
    a = Audio88(load_piano88_params(), cfg.get("blocksize") or DEFAULT_BLOCKSIZE, lat, cfg.get("audio", "sounddevice"))
    if wait:
        a.wait_ready()
    return a


# ====================================================================== 物理のプロセス
def physics_main(cfg: dict, pose_shared, in_conn, st_conn) -> None:
    """物理のプロセス(spawn)。演奏モードの dual_gui.physics_main と同じ流れで、鍵盤を PianoKeyboard88 にした。"""
    import numpy as np

    from src.events.types import EventKind

    from .keyboard88 import PianoKeyboard88
    signal.signal(signal.SIGINT, signal.SIG_IGN)   # 止めるのは描画からの合図だけ
    tm = dict(t_physics_start=time.perf_counter())   # R1c: 準備の時刻(perf_counter はプロセスをまたいで共通。process.py)
    # R1c: 音源の組み立て(音声プロセスで 約 30 秒)を待たずに 88 鍵を組み立てる(R1b は待ってから組み立てて 約 5 秒遅れた)
    audio = start_audio(cfg, wait=False)
    kbd = PianoKeyboard88(time_step=cfg.get("dt"), share_pose=False, visuals=False,
                          sink=audio.post if audio is not None else None, kinematic_idle_dampers=True)
    tm["t_keyboard_built"] = time.perf_counter()
    if kbd.n != N_KEYS or kbd.kb.lowest_midi != LOWEST_MIDI:
        raise RuntimeError("88 鍵の並びが play88 の前提(A0〜C8)と違う")
    # 実時間に入る前に、全鍵が眠って計算の側(R1a)に移るまで進める(組み立ての直後は 88 鍵とも物理で解くので
    # 1 ステップ 約 5 ms かかり、実時間で始めると 約 0.3 s 分の遅れが統計に入る。入力はまだないので音は変わらない)
    n_warm = 0
    while kbd.idle.n_on < kbd.n and n_warm < WARMUP_MAX_STEPS:
        kbd.step()
        n_warm += 1
    tm["t_warm_done"] = time.perf_counter()
    if audio is not None:
        audio.wait_ready()
        print(audio.describe(), flush=True)
    tm["t_audio_ready"] = time.perf_counter()
    if pose_shared is not None:
        kbd.pose = pose_shared        # step が 2 ms ごとに書く
        kbd.publish()
    dt = kbd.dt
    ki = KeyboardInput(kbd.n, default_gf=200.0)
    pedal = PedalInput()
    names = [kbd.note_name(k) for k in range(kbd.n)]
    t_press = [0.0] * kbd.n
    n_press = 0
    pending = [False] * kbd.n         # 押して、まだ打弦していない鍵(押す → 打弦の時間を数える)
    strike_ms = array("d")            # 押す → hammer_strike [ms](シミュレーション時刻)
    pipe_ms = array("d")              # 描画がキーを読んだ時刻 → 物理が受け取った時刻 [ms](鍵のコマンドだけ)
    out = StatusLine()
    tm["t_ready"] = time.perf_counter()
    st_conn.send(("ready", dict(dt=dt, warmup_steps=n_warm, idle_on=kbd.idle.n_on, **tm)))
    # 窓の組み立て(約 30 秒、CPU を多く使う)が終わって「go」が来てから実時間に入る(終わりの遅れの数値を演奏の間だけにする)
    reason = None
    while reason is None:
        try:
            msg = in_conn.recv()
        except EOFError:
            reason = "render process gone"
            break
        if msg[0] == "go":
            break
        if msg[0] == "stop":
            reason = msg[1]
    every_disp = max(1, round(DISPLAY_EVERY_S / dt))
    step_us = array("d")              # 1 ステップ(入力 + 物理 + イベント)の計算時間 [µs]
    n_late = 0
    max_lag = 0.0
    last_lag = array("d")             # 最後の 100 ステップの遅れ(最後に遅れが残っていないか)
    stats: dict = {}
    speed = float(cfg.get("speed", 1.0))
    n = 0
    t_start = time.perf_counter()
    while reason is None:
        stop = False
        t0 = time.perf_counter()
        try:
            while in_conn.poll():
                msg = in_conn.recv()
                kind = msg[0]
                if kind == "key":
                    cmd = msg[1]
                    if cmd.t > 0:
                        pipe_ms.append((time.perf_counter() - cmd.t) * 1e3)
                    if ki.apply(cmd):
                        kbd.set_force(cmd.key, ki.force(cmd.key))   # 変わった鍵だけ書く(88 鍵を毎ステップ書かない)
                        if cmd.action == Action.PRESS:
                            n_press += 1
                            t_press[cmd.key] = kbd.t
                            pending[cmd.key] = True
                elif kind == "pedal":
                    if pedal.apply(msg[1]):
                        kbd.set_pedal(pedal.down)
                elif kind == "reset":
                    kbd.reset_to_rest()
                    out.line("[R] reset 88 keys to rest")
                elif kind == "stop":
                    reason, stop = msg[1], True
        except EOFError:
            stop, reason = True, "render process gone"
        if stop:
            break
        evs, _ = kbd.step()
        n += 1
        for e in evs:
            if e.kind == EventKind.HAMMER_STRIKE:
                k = e.key_id
                if pending[k]:
                    pending[k] = False
                    strike_ms.append((e.t_sim - t_press[k]) * 1e3)
                out.line(f"[strike] {names[k]:4s} {e.data['velocity']:5.2f} m/s  "
                         f"{(e.t_sim - t_press[k]) * 1e3:4.0f} ms after press (force {ki.strength_gf[k]:.0f} gf)")
        t1 = time.perf_counter()
        step_us.append((t1 - t0) * 1e6)
        target = t_start + n * dt / speed
        lag = t1 - target
        if lag > 0:
            n_late += 1
            if lag > max_lag:
                max_lag = lag
        else:
            lag = 0.0
        if len(last_lag) >= 100:
            del last_lag[0]
        last_lag.append(lag)
        if n % every_disp == 0:
            au = ""
            if audio is not None:
                stats = audio.poll_stats() or stats
                if stats:
                    au = f" | voices {stats['voices']} xrun {stats['n_underflow']}"
            held = " ".join(names[k] for k in ki.pressed_keys()) or "-"
            awake = sum(1 for a in kbd.acts if not a.asleep)
            recent = step_us[-100:]
            out.write(f"[{held}] pedal {'ON ' if pedal.down else 'off'} | strikes {kbd.ev.count(EventKind.HAMMER_STRIKE)} "
                      f"| awake {awake:2d}{au} | {sum(recent) / len(recent):.0f} us lag {lag * 1e3:.0f} ms")
        wait_until(target)
    wall = time.perf_counter() - t_start
    print()
    final = None
    audio_pid = None
    audio_alive = False
    if audio is not None:
        audio_pid = audio.proc.pid
        try:
            final = audio.close()
        except (BrokenPipeError, OSError):
            final = None
        if audio.proc.is_alive():
            audio.proc.terminate()
            audio.proc.join(timeout=2.0)
        audio_alive = audio.proc.is_alive()
    c = kbd.ev.count
    counts = dict(presses=n_press, hammer_strike=c(EventKind.HAMMER_STRIKE), damper_lift=c(EventKind.DAMPER_LIFT),
                  damper_touch=c(EventKind.DAMPER_TOUCH), key_bottom=c(EventKind.KEY_BOTTOM),
                  key_rest=c(EventKind.KEY_REST), pedal_down=c(EventKind.PEDAL_DOWN), pedal_up=c(EventKind.PEDAL_UP),
                  rejected=kbd.ev.n_rejected)
    kbd.close()
    su = np.frombuffer(step_us, dtype=np.float64) if len(step_us) else np.zeros(1)

    def summ(a) -> dict:
        x = np.frombuffer(a, dtype=np.float64)
        return dict(n=len(x), median=float(np.median(x)) if len(x) else None, max=float(x.max()) if len(x) else None)
    st = (final or {}).get("stats") or stats or {}
    res = dict(reason=reason, wall=wall, steps=n, dt=dt, n_late=n_late, late_pct=100.0 * n_late / max(1, n),
               max_lag_ms=max_lag * 1e3, last_lag_ms=max(last_lag, default=0.0) * 1e3,
               step_mean_us=float(su.mean()), step_p99_us=float(np.percentile(su, 99)), step_max_us=float(su.max()),
               warmup_steps=n_warm, startup=tm, press_to_strike_ms=summ(strike_ms), input_to_physics_ms=summ(pipe_ms),
               counts=counts, audio=st, audio_pid=audio_pid, audio_alive=audio_alive, mute=bool(cfg.get("mute")))
    res["lines"] = report_lines(res)
    try:
        st_conn.send(("done", res))
    except (BrokenPipeError, OSError):
        pass


def report_lines(r: dict) -> list[str]:
    L = [f"R1c 88 keys: stop {r['reason']}, wall {r['wall']:.1f} s, steps {r['steps']} "
         f"(sim/wall {r['steps'] * r['dt'] / max(r['wall'], 1e-9):.3f}; warm-up before real time {r['warmup_steps']} steps)",
         f"physics: late steps {r['n_late']} ({r['late_pct']:.3f} %), max lag {r['max_lag_ms']:.1f} ms, "
         f"lag in last 100 steps {r['last_lag_ms']:.1f} ms | step mean {r['step_mean_us']:.0f} us, "
         f"p99 {r['step_p99_us']:.0f} us, max {r['step_max_us']:.0f} us",
         "events: " + ", ".join(f"{k} {v}" for k, v in r["counts"].items())]
    ps, ip = r["press_to_strike_ms"], r["input_to_physics_ms"]
    if ps["n"]:
        L.append(f"latency: press -> hammer_strike median {ps['median']:.0f} ms, max {ps['max']:.0f} ms (n={ps['n']}, sim time) | "
                 f"key read -> physics median {ip['median']:.2f} ms, max {ip['max']:.2f} ms")
    st = r["audio"]
    if st:
        L.append(f"audio: underflow {st.get('n_underflow')}, DAC time jumps {st.get('n_dac_jump')}, late callbacks "
                 f"{st.get('n_late')}, callback max {st.get('cb_max_s', 0) * 1e3:.2f} ms, mean "
                 f"{st.get('cb_sum_s', 0) / max(1, st.get('n_callbacks', 1)) * 1e3:.3f} ms "
                 f"(block {st.get('blocksize', 0) / max(1.0, st.get('fs', 1.0)) * 1e3:.2f} ms), "
                 f"voices max {st.get('voices_max')}")
    elif r["mute"]:
        L.append("audio: off (--mute)")
    else:
        L.append("audio: no stats")
    return L


# ====================================================================== 描画のプロセス
def band_y(kb, octave: int) -> tuple[float, float]:
    """オクターブ o の帯の (中心の y, 幅) [m]。C(o) の頭の左端〜C(o+1) の頭の右端 = 白鍵 8 本分。
    頭の並べ方(KeyboardParams._y_of_u。オクターブの C の左端 u = (o+1) × 白鍵 7 本)から計算するので、
    ピアノにない鍵(C0 など)の位置も同じ式で決まる。"""
    w = kb.white_width
    return kb._y_of_u((octave + 1) * 7 * w + 4 * w), 8 * w


class Band:
    """弾ける 13 鍵の範囲を示す薄い色の帯(見た目だけの 1 つの物体。衝突なし)。鍵の頭の手前に立てて置く。
    R1c: オクターブを変えたら resetBasePositionAndOrientation で位置だけ動かす(呼び出し 1 回)。
    R1b の鍵の色の塗り替え(changeVisualShape を最大 26 回)は、GUI では 1 回ごとに描き直しを待つので、
    色が 1 鍵ずつ変わって見え、その間キーも読まれなかった。"""

    def __init__(self, kbd, octave: int):
        self.cid = kbd.cid
        self.kb = kbd.kb
        g = kbd.acts[0].key.kp                       # 88 鍵とも同じ形(C4 の値)
        piv = kbd.acts[0].key.pivot_world
        self.x = piv[0] + g.front_x - BAND_GAP_M - BAND_DEPTH_M / 2   # 鍵の前端より手前(押しても当たらない。見た目だけ)
        self.z = piv[2] + g.front_top - BAND_HEIGHT_M / 2              # 上の端を鍵の上面にそろえる
        _, width = band_y(self.kb, octave)
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[BAND_DEPTH_M / 2, width / 2 - BAND_MARGIN_M,
                                                           BAND_HEIGHT_M / 2],
                                  rgbaColor=list(BAND_RGBA), physicsClientId=self.cid)
        self.body = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=-1, baseVisualShapeIndex=vis,
                                      basePosition=self.position(octave), physicsClientId=self.cid)

    def position(self, octave: int) -> list[float]:
        return [self.x, band_y(self.kb, octave)[0], self.z]

    def move(self, octave: int) -> None:
        p.resetBasePositionAndOrientation(self.body, self.position(octave), [0, 0, 0, 1], physicsClientId=self.cid)


def input_step(ctl: "Controls", keys: dict, t: float, send, on_change) -> bool:
    """1 回のキーの読み取り: 物理へ送ってから(send)、描画を変える(on_change)。描画の重い処理で送るのを待たせない。
    戻り値 = 送れたか。"""
    msgs, changed = ctl.poll(keys, t)
    ok = all(send(m) for m in msgs)
    if changed:
        on_change(changed)
    return ok


class AutoOctave:
    """測定用(--auto-octave): 1 s ごとにオクターブを 1 つ動かし(4→7→0→7 …)、同じ読み取りで A を押して 0.4 s で離す。
    PC キーボードの通知と同じ形(KEY_WAS_TRIGGERED / KEY_IS_DOWN / KEY_WAS_RELEASED)を作って足す。"""
    PERIOD_S, HOLD_S = 1.0, 0.4

    def __init__(self, t0: float, octave: int = OCTAVE_DEFAULT):
        self.t0 = t0
        self.i = -1
        self.octave = octave
        self.d = +1
        self.held = False

    def keys(self, t: float) -> dict:
        out: dict = {}
        i = int((t - self.t0) // self.PERIOD_S)
        a = ord("a")
        if i > self.i and i >= 1:
            self.i = i
            if not OCTAVE_MIN <= self.octave + self.d <= OCTAVE_MAX:
                self.d = -self.d
            self.octave += self.d
            out[p.B3G_RIGHT_ARROW if self.d > 0 else p.B3G_LEFT_ARROW] = p.KEY_WAS_TRIGGERED
            out[a] = p.KEY_WAS_TRIGGERED
            self.held = True
        elif self.held:
            if (t - self.t0) - self.i * self.PERIOD_S >= self.HOLD_S:
                out[a] = p.KEY_WAS_RELEASED
                self.held = False
            else:
                out[a] = p.KEY_IS_DOWN
        return out


def term_line(text: str) -> None:
    """端末に 1 行(物理の状態の行を消してから。次の状態の表示で描き直される)。"""
    print("\r\x1b[K" + text, flush=True)


def main_play88(args) -> None:
    """描画のプロセス(メイン)。"""
    import numpy as np

    from src.render import scene
    from src.render.frames import GUI_WINDOW

    from ..dual import PIANO_DEFAULT_GF
    from .keyboard import load_piano_keyboard
    from .keyboard_gui import apply_angles

    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    pose = ctx.Array("d", HEADER + N_KEYS * N_POSE, lock=True)
    in_recv, in_send = ctx.Pipe(duplex=False)
    st_recv, st_send = ctx.Pipe(duplex=False)
    cfg = dict(dt=getattr(args, "dt", None), speed=1.0, mute=bool(getattr(args, "mute", False)),
               blocksize=getattr(args, "blocksize", None), latency=getattr(args, "latency", None), audio="sounddevice")
    proc = ctx.Process(target=physics_main, args=(cfg, pose, in_recv, st_send), daemon=False, name="play88-physics")
    proc.start()   # 物理の準備(音源の組み立て 約 30 秒と、並行して 88 鍵の組み立て)は、窓の組み立てと並行して進む
    in_recv.close()
    st_send.close()

    cid = p.connect(p.GUI, options=f"--width={GUI_WINDOW[0]} --height={GUI_WINDOW[1]}")
    for flag in (p.COV_ENABLE_GUI, p.COV_ENABLE_KEYBOARD_SHORTCUTS, p.COV_ENABLE_RGB_BUFFER_PREVIEW,
                 p.COV_ENABLE_DEPTH_BUFFER_PREVIEW, p.COV_ENABLE_SEGMENTATION_MARK_PREVIEW):
        p.configureDebugVisualizer(flag, 0)
    p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 0)
    print("R1c: building 88 piano keys and the sound (about 35 s; the keyboard appears when everything is ready) ...",
          flush=True)
    kbd = scene.build_full_scene(cid, "piano")
    view = scene.load_full_view(instrument="piano")
    pc_keys = load_piano_keyboard()[1].pc_keys
    ctl = Controls(pc_keys, PIANO_DEFAULT_GF)
    band = Band(kbd, ctl.oct.octave)                 # 起動のときから C4〜C5 の位置
    cam = int(getattr(args, "camera", 1) or 1)
    p.resetDebugVisualizerCamera(**scene.gui_camera(view, cam))
    t_window_built = time.perf_counter()

    def send(msg) -> bool:
        try:
            in_send.send(msg)
            return True
        except (BrokenPipeError, OSError):
            return False

    # R1c: 物理と音の準備が終わるまで描画を止めておく(88 鍵が見えたら、もう弾ける。R1b は窓が先に見えて、
    # 音源の準備の 約 5〜9 s の間、キーを押しても鳴らなかった)
    info = None
    while info is None and proc.is_alive() and p.isConnected(cid):
        if st_recv.poll(0.02):
            kind, val = st_recv.recv()
            if kind == "ready":
                info = val
        p.getKeyboardEvents()     # 待っている間に押したキーは捨てる
    if info is None:
        print("physics process did not start")
        send(("stop", "no start"))
        proc.join(timeout=5.0)
        if p.isConnected(cid):
            p.disconnect(cid)
        return
    send(("go",))
    p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 1)
    t_shown = time.perf_counter()
    startup = [
        f"startup (s from launch): window built {t_window_built - t0:.1f} | physics: keyboard88 built "
        f"{info['t_keyboard_built'] - t0:.1f}, warm-up done {info['t_warm_done'] - t0:.1f} ({info['warmup_steps']} steps), "
        f"sound ready {info['t_audio_ready'] - t0:.1f} | keyboard shown + playable {t_shown - t0:.1f}"]
    print(startup[0], flush=True)
    print(f"準備完了 (ready). A W S E D F T G Y H U J K = {ctl.oct.label()}..C{ctl.oct.octave + 1} | <- -> octave (C0..C7) | "
          f"up/down force {ctl.gf:.0f} gf (60..1000) | OPTION = sustain | R = reset | 1 2 3 = camera | V = print camera",
          flush=True)
    auto = AutoOctave(time.perf_counter()) if getattr(args, "auto_octave", False) else None
    last = [None] * N_KEYS
    last_count = 0.0
    frame_dt = 1.0 / RENDER_HZ
    frame_gaps: list[float] = []
    move_ms: list[float] = []         # ← / → を読んでから帯を動かし終わるまで [ms]
    read_gaps: list[float] = []       # キーの読み取りの間隔 [ms](描画で待たされると延びる)
    n_frames = 0
    reason = "window closed"
    seconds = getattr(args, "seconds", None)
    t_start = time.perf_counter()
    next_frame = t_start
    last_frame = None
    last_read = None

    def on_change(changed) -> None:
        nonlocal cam
        for c in changed:
            if isinstance(c, tuple):                # カメラ 1・2・3
                cam = c[1]
                p.resetDebugVisualizerCamera(**scene.gui_camera(view, cam))
            elif c == "print_camera":
                term_line("camera (copy into spec/view.yaml, piano.keys88):  " + scene.camera_line(cam, "piano"))
            elif c == "octave":
                band.move(ctl.oct.octave)
                move_ms.append((time.perf_counter() - t_read) * 1e3)
                term_line(f"[octave] {ctl.oct.label()}..C{ctl.oct.octave + 1}")
            elif c == "force":
                term_line(f"[force] {ctl.gf:.0f} gf")

    try:
        while p.isConnected(cid):
            keys = p.getKeyboardEvents()
            t_read = time.perf_counter()
            if last_read is not None:
                read_gaps.append((t_read - last_read) * 1e3)
            last_read = t_read
            if auto is not None:
                keys = dict(keys)
                keys.update(auto.keys(t_read))
            if not input_step(ctl, keys, t_read, send, on_change) or not proc.is_alive():
                reason = "physics process gone"
                break
            t2 = time.perf_counter()
            if t2 >= next_frame:
                with pose.get_lock():
                    cnt = pose[0]
                    vals = pose[HEADER:HEADER + N_KEYS * N_POSE]
                if cnt != last_count:
                    last_count = cnt
                    apply_angles(kbd, vals, last)
                now = time.perf_counter()
                if last_frame is not None:
                    frame_gaps.append(now - last_frame)
                last_frame = now
                n_frames += 1
                next_frame += frame_dt
                if next_frame < t2:
                    next_frame = t2 + frame_dt
            if seconds and t2 - t_start >= seconds:
                reason = f"--seconds {seconds:g}"
                break
            wait_until(min(next_frame, time.perf_counter() + KEY_POLL_S))
    except KeyboardInterrupt:
        reason = "Ctrl+C"
    except p.error:
        reason = "window closed"
    wall = time.perf_counter() - t_start
    send(("stop", reason))
    if p.isConnected(cid):
        try:
            p.disconnect(cid)
        except p.error:
            pass
    res = None
    try:
        # 物理は報告を送るとすぐ終わるので、「生きている間だけ読む」にしない(Pipe に残った報告を読み落とす)
        deadline = time.perf_counter() + 20.0
        while time.perf_counter() < deadline:
            alive = proc.is_alive()
            if st_recv.poll(0.1):
                try:
                    kind, val = st_recv.recv()
                except EOFError:
                    break
                if kind == "done":
                    res = val
                    break
            elif not alive:       # 終わっていて、Pipe にも何も残っていない
                break
        proc.join(timeout=5.0)
    except KeyboardInterrupt:
        pass
    if proc.is_alive():
        print("physics process did not stop; terminating")
        proc.terminate()
        proc.join(timeout=2.0)
    lines = startup + list((res or {}).get("lines") or ["(no report from physics)"])
    if frame_gaps:
        g = np.array(frame_gaps) * 1e3
        lines.append(f"render: {n_frames / max(wall, 1e-9):.1f} Hz (frames {n_frames} / {wall:.1f} s), frame gap median "
                     f"{np.median(g):.1f} ms, p99 {np.percentile(g, 99):.1f} ms, max {g.max():.1f} ms")
    if read_gaps:
        r = np.array(read_gaps)
        lines.append(f"render: key read gap median {np.median(r):.1f} ms, p99 {np.percentile(r, 99):.1f} ms, "
                     f"max {r.max():.1f} ms")
    if move_ms:
        lines.append(f"render: octave key read -> band moved mean {np.mean(move_ms):.2f} ms, max {max(move_ms):.2f} ms "
                     f"(n={len(move_ms)})")
    lines.append(f"input: key presses {ctl.n_press} (keys outside the piano ignored {ctl.n_out_of_range}), "
                 f"released by safety net {ctl.src.n_forced()}" + (" [--auto-octave]" if auto is not None else ""))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for line in lines:
        print(line)
    print(f"-> {OUT / 'summary.txt'}")
    print(f"stopped: {reason}; physics exit code {proc.exitcode}")


if __name__ == "__main__":
    # 測定用の入口(人間の演奏は src.physics.keyboard_gui --mode full --instrument piano)。
    #   --auto-octave: 1 s ごとにオクターブを動かして A を押す(帯の移動の時間、押す → 打弦の時間を測る)
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=None)
    ap.add_argument("--mute", action="store_true")
    ap.add_argument("--camera", type=int, choices=[1, 2, 3], default=1)
    ap.add_argument("--auto-octave", action="store_true")
    main_play88(ap.parse_args())
