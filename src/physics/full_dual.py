"""H1: ピアノ 88 鍵とハープシコード 61 鍵(F1〜F6)を PC キーボードで弾き、Tab で切り替える(--mode full)。

実行:  .venv/bin/python -m src.physics.keyboard_gui --mode full [--instrument piano|harpsichord] [--camera 1|2|3]
                                                                [--seconds N] [--mute]
  既定はピアノから始まる。--instrument harpsichord でハープシコードから。
キー(どちらの楽器も):
  A W S E D F T G Y H U J K = 今のオクターブの C〜上の C、← / → = オクターブ、↑ / ↓ = 押す力、R = 全鍵を休止位置へ、
  1・2・3 = カメラ、V = 今のカメラの値を端末に出す(spec/view.yaml に書ける値。楽器の置き場所のずれを引いた値)、Tab = 楽器の切り替え
  ピアノ:        A = C0〜C7(既定 C4)、押す力 既定 200 gf・60〜1000 gf(13 鍵のピアノと同じ段)、Option = サステインペダル
  ハープシコード: A = C1〜C6(既定 C4)、押す力 既定 50 gf・10〜200 gf(13 鍵と同じ)、Option は何もしない
  楽器にない音のキーは何もしない。Shift + Tab・Space ほかは何もしない(PyBullet の標準のショートカットも無効)。
  押したままオクターブを変えても、押したときの音のまま(play88.OctaveKeys)。オクターブと押す力は楽器ごとに覚えておく。
Tab: 楽器を切り替える。前の楽器の押したままの鍵とペダルは離した扱い(13 鍵の演奏モードの K1 と同じ)。鳴っている音は自然に消える。
  前の楽器は WIND_DOWN_S(0.3 s)だけ進めてから止める(離した鍵が戻り、ダンパーが下りるまで。K1 と同じ)。
  まだ押しているキーをあとで離しても、新しい楽器では何もしない(押したときの楽器の鍵は、切り替えのときに離してある)。

プロセス(演奏モード(13 鍵)の K1 と R1c と同じ 3 つ):
  描画(メイン、GUI 接続): 2 つの楽器を同じ世界の離れた場所に組み立てる(ハープシコードを HARP_OFFSET_M ずらす。ピアノは
    R1c と同じ場所)。切り替えのときはカメラだけを動かす(もう一方の楽器は画面に入らない)。弾ける 13 鍵は楽器ごとの帯(1 つの物体)。
    キーを読んだら物理へ先に送り、そのあとで描画を変える(R1c と同じ)。姿勢は楽器ごとの共有メモリから約 60 Hz で写す。
  物理(子プロセス): DIRECT の接続を楽器ごとに 2 つ持ち、選んでいる楽器だけを 1 ms ごとに実時間で進める。
    ピアノ: PianoKeyboard88(kinematic_idle_dampers=True。R1a〜R1c のまま)
    ハープシコード: HarpsichordKeyboard61(realtime=True。H1 の速い進め方。src/physics/keyboard61_rt.py)
    イベントは Routed(楽器の名前, イベント)に包んで音声へ直接送る。
  音声(物理の子プロセス): 1 つの出力に 2 つの音源(ピアノ 88 鍵 src/audio/piano88.py、ハープシコード 61 鍵
    src/audio/harpsichord61.py。どちらも動画と同じ。それぞれのリミッター)+ 和の安全のリミッター(src/audio/dual.py の DualSynth)。
窓を閉じたとき: 楽器ごとの物理の遅れたステップの割合と最大の遅れ、押す → 打弦 / pluck の時間、音のアンダーラン、窓の更新の速さ、
  起動の内訳を端末と tests/output/h1/summary.txt に出す。
"""
from __future__ import annotations

import multiprocessing as mp
import signal
import time
from array import array

import pybullet as p

from src.audio.dual import HARPSICHORD, INSTRUMENTS, PIANO, Routed
from src.input.commands import (FORCE_MAX_GF, FORCE_MIN_GF, FORCE_STEP_GF, Action, KeyboardInput, PedalAction,
                                PedalCommand, PedalInput)
from src.input.pc_keyboard import RESET_KEY

from .key import PROJECT_ROOT
from .pose_share import HEADER
from .realtime import wait_until
from .view import SHIFT_KEY, TAB_KEY

OUT = PROJECT_ROOT / "tests" / "output" / "h1"
HARP_OFFSET_M = (2.5, 3.0, 6.0)  # 描画の世界でハープシコードを置く位置のずれ [m](ピアノは R1c と同じ場所)。
                                 #   横(y)にずらすだけでは、鍵盤に沿って +y を向くピアノのカメラ 2・3 に写った。両方の楽器の
                                 #   カメラ 1・2・3(spec/view.yaml)のどれからも、もう一方の楽器が画面の端から十分外になる位置を
                                 #   計算で選んだ(画面の端を ±1 とした座標で 0.5 以上外。test_h1_full_dual の test_bands_and_cameras)
WIND_DOWN_S = 0.3                # 切り替えたあと、前の楽器を進める時間 [s](K1 と同じ)
PUBLISH_EVERY = 2                # ハープシコードの姿勢を書く間隔 [ステップ](ピアノと同じ 2 ms)
RENDER_HZ = 60.0
KEY_POLL_S = 0.002
DISPLAY_EVERY_S = 0.1
WARMUP_MAX_STEPS = 3000
CAMERA_KEYS = {ord("1"): 1, ord("2"): 2, ord("3"): 3}
V_KEY = ord("v")
NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


# ====================================================================== 楽器ごとの決まり
class Spec:
    """楽器ごとの鍵の数・最低音・オクターブの範囲・押す力。"""

    def __init__(self, name, n_keys, lowest_midi, omin, omax, default_gf, offset):
        self.name, self.n_keys, self.lowest_midi = name, n_keys, lowest_midi
        self.omin, self.omax, self.default_gf, self.offset = omin, omax, default_gf, offset

    def step_force(self, gf: float, sign: int) -> float:
        if self.name == PIANO:
            from .piano.gui import step_force
            return step_force(gf, sign)                  # 13 鍵のピアノと同じ段(60〜1000 gf)
        return min(FORCE_MAX_GF, max(FORCE_MIN_GF, gf + sign * FORCE_STEP_GF))   # 13 鍵のハープシコードと同じ(10〜200 gf)

    def note(self, midi: int) -> str:
        return f"{NOTE_NAMES[midi % 12]}{midi // 12 - 1}"


def piano_default_gf() -> float:
    from .dual import PIANO_DEFAULT_GF
    return PIANO_DEFAULT_GF


def harp_default_gf() -> float:
    from src.input.commands import GF
    from .key import load_params
    return load_params()[2].press_force / GF        # key.yaml の input.press_force(50 gf)


SPECS = {PIANO: Spec(PIANO, 88, 21, 0, 7, 200.0, (0.0, 0.0, 0.0)),
         HARPSICHORD: Spec(HARPSICHORD, 61, 29, 1, 6, 50.0, HARP_OFFSET_M)}
OCTAVE_DEFAULT = 4


# ====================================================================== 入力(GUI を呼ばない部分。テストする)
class DualControls:
    """描画のプロセスのキーの扱い(GUI の呼び出しなし)。poll(keys, t) → (物理へ送るメッセージ, 変わったもの)。

    PC キーボードの読み取り(B1 の安全網込み)とペダルは 1 つ。オクターブ(OctaveKeys)と押す力は楽器ごとに持つ。
    メッセージ: ("switch", 楽器, t)、("key", 楽器, KeyCommand)、("pedal", 楽器, PedalCommand)、("reset", 楽器)。
    変わったもの: "switch"(カメラと端末)/ "octave"(帯を動かす)/ "force"(端末)/ ("camera", n) / "print_camera"。"""

    def __init__(self, pc_chars, start: str = PIANO, raw_log: bool = False):
        from src.input.pc_keyboard import PcKeyboardSource, PcPedalSource

        from .piano.play88 import OctaveKeys
        self.src = PcKeyboardSource(pc_chars, raw_log=raw_log)
        self.pedal_src = PcPedalSource(raw_log=raw_log)
        n_pc = len(pc_chars)
        self.oct = {name: OctaveKeys(OCTAVE_DEFAULT, s.n_keys, s.lowest_midi, n_pc, s.omin, s.omax)
                    for name, s in SPECS.items()}
        self.gf = {PIANO: piano_default_gf(), HARPSICHORD: harp_default_gf()}
        if start not in INSTRUMENTS:
            raise ValueError(start)
        self.active = start
        self.shift_down = False
        self.n_press = {name: 0 for name in INSTRUMENTS}
        self.n_out_of_range = {name: 0 for name in INSTRUMENTS}
        self.n_switch = 0

    @property
    def spec(self) -> Spec:
        return SPECS[self.active]

    def label(self, name: str | None = None) -> str:
        name = name or self.active
        o = self.oct[name].octave
        return f"{name} C{o}..C{o + 1}"

    def switch(self, t: float) -> list:
        """楽器を替える。前の楽器の押していた鍵は離した扱い(物理側でまとめて離す)。ここでは覚えている鍵を消すだけ
        (まだ押しているキーをあとで離しても、どちらの楽器にも何もしない)。"""
        old = self.oct[self.active]
        old.held = [None] * len(old.held)
        old.count = [0] * old.n_keys
        self.active = HARPSICHORD if self.active == PIANO else PIANO
        self.n_switch += 1
        return [("switch", self.active, t)]

    def poll(self, keys: dict[int, int], t: float) -> tuple[list, list]:
        msgs: list = []
        changed: list = []
        trig = p.KEY_WAS_TRIGGERED
        st = keys.get(SHIFT_KEY, 0)
        shift = self.shift_down or bool(st & (p.KEY_IS_DOWN | trig))
        if st & p.KEY_WAS_RELEASED:
            self.shift_down = False
        elif st & (trig | p.KEY_IS_DOWN):
            self.shift_down = True
        # 切り替えを先に(同じ読み取りで押したキーは、新しい楽器で鳴らす。K1 と同じ)。Shift + Tab は何もしない
        if keys.get(TAB_KEY, 0) & trig and not shift:
            msgs += self.switch(t)
            changed.append("switch")
        name = self.active
        ok = self.oct[name]
        for code, d in ((p.B3G_LEFT_ARROW, -1), (p.B3G_RIGHT_ARROW, +1)):
            if keys.get(code, 0) & trig and ok.shift(d):
                changed.append("octave")
        for code, sign in ((p.B3G_UP_ARROW, +1), (p.B3G_DOWN_ARROW, -1)):
            if keys.get(code, 0) & trig:
                gf = self.spec.step_force(self.gf[name], sign)
                if gf != self.gf[name]:
                    self.gf[name] = gf
                    changed.append("force")
        for cmd in self.src.poll(keys, t, self.gf[name]):
            if cmd.action == Action.PRESS:
                out = ok.press(cmd.key, cmd.strength_gf, t, cmd.source)
                if ok.held[cmd.key] is None:
                    self.n_out_of_range[name] += 1
                self.n_press[name] += 1
            else:
                out = ok.release(cmd.key, t, cmd.source)
            msgs += [("key", name, c) for c in out]
        for c in self.pedal_src.poll(keys, t):
            if name == PIANO:                 # ハープシコードでは Option は何もしない
                msgs.append(("pedal", name, c))
        if keys.get(RESET_KEY, 0) & trig:
            msgs.append(("reset", name))
        for code, n in CAMERA_KEYS.items():
            if keys.get(code, 0) & trig:
                changed.append(("camera", n))
        if keys.get(V_KEY, 0) & trig:
            changed.append("print_camera")
        return msgs, changed


# ====================================================================== 音声(物理の子プロセス)
def start_audio(cfg: dict):
    """2 つの音源の音声プロセス(--mute なら None)。起動だけして戻る(音源の組み立て 約 35 秒の間に鍵盤を組み立てる)。
    あとで wait_ready() を呼ぶ。cfg["audio"] = "sounddevice"(既定)/ "null"(テスト。デバイスを開かない)。"""
    if cfg.get("mute"):
        return None
    from src.audio.dual import DualParams
    from src.audio.harpsichord61 import load_harpsichord61_params
    from src.audio.piano88 import load_piano88_params
    from src.audio.process import AudioProcess
    from src.audio.stream import DEFAULT_BLOCKSIZE, DEFAULT_LATENCY

    from .piano.play88 import _null_child, _sd_child

    class DualAudio(AudioProcess):
        def __init__(self, params, blocksize, latency, driver):
            ctx = mp.get_context("spawn")
            ev_recv, self._ev_send = ctx.Pipe(duplex=False)
            self._st_recv, st_send = ctx.Pipe(duplex=False)
            target = _null_child if driver == "null" else _sd_child
            self.proc = ctx.Process(target=target, args=(params, blocksize, latency, ev_recv, st_send), daemon=True,
                                    name="h1-audio")
            self.proc.start()
            self.description = None
            self.last_stats = {}
            self.final = None

        def wait_ready(self) -> None:
            if self.description is None:
                kind, self.description = self._st_recv.recv()
                assert kind == "ready"

    lat = cfg.get("latency") or DEFAULT_LATENCY
    lat = lat if lat in ("low", "high") else float(lat)
    params = DualParams(harpsichord=load_harpsichord61_params(), piano=load_piano88_params())
    return DualAudio(params, cfg.get("blocksize") or DEFAULT_BLOCKSIZE, lat, cfg.get("audio", "sounddevice"))


# ====================================================================== 物理(楽器ごと)
class PianoRT:
    """ピアノ 88 鍵(R1c の物理のプロセスと同じ進め方)。"""
    name = PIANO

    def __init__(self, sink, pose_shared=None, dt=None):
        from .piano.keyboard88 import PianoKeyboard88
        self.kbd = PianoKeyboard88(time_step=dt, share_pose=False, visuals=False, sink=sink,
                                   kinematic_idle_dampers=True)
        self.n, self.dt = self.kbd.n, self.kbd.dt
        self.ki = KeyboardInput(self.n, default_gf=SPECS[PIANO].default_gf)
        self.pedal = PedalInput()
        self.pose_shared = pose_shared
        self._init_common()

    def _init_common(self):
        self.t_press = [0.0] * self.n
        self.pending = [False] * self.n
        self.strike_ms = array("d")
        self.n_press = 0

    def warm(self) -> int:
        """全鍵が眠って計算の側(R1a)に移るまで進める(R1c と同じ。入力はまだないので音は変わらない)。"""
        n = 0
        while self.kbd.idle.n_on < self.n and n < WARMUP_MAX_STEPS:
            self.kbd.step()
            n += 1
        if self.pose_shared is not None:
            self.kbd.pose = self.pose_shared
            self.kbd.publish()
        return n

    @property
    def t(self) -> float:
        return self.kbd.t

    def apply(self, cmd) -> bool:
        if not self.ki.apply(cmd):
            return False
        self.kbd.set_force(cmd.key, self.ki.force(cmd.key))
        if cmd.action == Action.PRESS:
            self.n_press += 1
            self.t_press[cmd.key] = self.t
            self.pending[cmd.key] = True
        return True

    def apply_pedal(self, cmd) -> bool:
        if self.pedal.apply(cmd):
            self.kbd.set_pedal(self.pedal.down)
            return True
        return False

    def release_all(self, t: float) -> None:
        for k in self.ki.pressed_keys():
            self.apply(_release(k, t))
        self.apply_pedal(PedalCommand(PedalAction.UP, "sustain", t, "switch"))

    def reset(self) -> None:
        self.kbd.reset_to_rest()

    def step(self, strike_kind) -> list:
        evs, _ = self.kbd.step()
        self._strikes(evs, strike_kind)
        return evs

    def _strikes(self, evs, kind) -> None:
        for e in evs:
            if e.kind == kind and self.pending[e.key_id]:
                self.pending[e.key_id] = False
                self.strike_ms.append((e.t_sim - self.t_press[e.key_id]) * 1e3)

    def awake(self) -> int:
        return sum(1 for a in self.kbd.acts if not a.asleep)

    def note_name(self, k: int) -> str:
        return self.kbd.note_name(k)

    def counts(self) -> dict:
        from src.events.types import EventKind as K
        c = self.kbd.ev.count
        return dict(presses=self.n_press, hammer_strike=c(K.HAMMER_STRIKE), damper_lift=c(K.DAMPER_LIFT),
                    damper_touch=c(K.DAMPER_TOUCH), key_bottom=c(K.KEY_BOTTOM), key_rest=c(K.KEY_REST),
                    pedal_down=c(K.PEDAL_DOWN), pedal_up=c(K.PEDAL_UP), rejected=self.kbd.ev.n_rejected)

    def close(self) -> None:
        self.kbd.close()


class HarpRT(PianoRT):
    """ハープシコード 61 鍵(HarpsichordKeyboard61(realtime=True))。"""
    name = HARPSICHORD

    def __init__(self, sink, pose_shared=None, dt=None):
        from .keyboard61 import HarpsichordKeyboard61
        self.cid = p.connect(p.DIRECT)
        self.kbd = HarpsichordKeyboard61(self.cid, time_step=dt, realtime=True, sink=sink)
        self.kbd.settle(0.3)                       # 13 鍵・動画と同じ(このあとで速い進め方を用意する)
        self.n, self.dt = self.kbd.n, self.kbd.sim.time_step
        self.ki = KeyboardInput(self.n, default_gf=SPECS[HARPSICHORD].default_gf)
        self.pedal = None
        self.pose_shared = pose_shared
        self._pub = 0
        self._dirty = True
        self._init_common()

    def warm(self) -> int:
        n = 0
        rt = self.kbd.rt
        while rt.n_awake() > 0 and n < WARMUP_MAX_STEPS:
            rt.step()
            n += 1
        self.publish()
        return n

    @property
    def t(self) -> float:
        return self.kbd.rt.t

    def apply_pedal(self, cmd) -> bool:
        return False                            # ハープシコードにペダルはない

    def release_all(self, t: float) -> None:
        for k in self.ki.pressed_keys():
            self.apply(_release(k, t))

    def reset(self) -> None:
        self.kbd.rt.reset_to_rest()
        self._dirty = True

    def step(self, strike_kind) -> list:
        rt = self.kbd.rt
        evs = rt.step()
        self._strikes(evs, strike_kind)
        # 姿勢は 2 ms ごと。全鍵が眠っている間は変わらないので書かない(眠ったあとの 1 回は書く = 最後の姿勢)
        awake = rt.n_awake()
        if awake:
            self._dirty = True
        if self._dirty and rt.n_steps % PUBLISH_EVERY == 0:
            self.publish()
            self._dirty = awake > 0
        return evs

    def publish(self) -> None:
        if self.pose_shared is None:
            return
        rt = self.kbd.rt
        vals = [x for k in range(self.n) for x in rt.pose(k)]
        self._pub += 1
        with self.pose_shared.get_lock():
            self.pose_shared[0], self.pose_shared[1], self.pose_shared[2] = float(self._pub), rt.t, time.perf_counter()
            self.pose_shared[HEADER:HEADER + len(vals)] = vals

    def awake(self) -> int:
        return self.kbd.rt.n_awake()

    def counts(self) -> dict:
        from src.events.types import EventKind as K
        c = self.kbd.rt.ev.count
        return dict(presses=self.n_press, pluck=c(K.PLUCK), pass_down=c(K.PASS_DOWN), damper_lift=c(K.DAMPER_LIFT),
                    damper_touch=c(K.DAMPER_TOUCH), key_bottom=c(K.KEY_BOTTOM), jack_rail=c(K.JACK_RAIL),
                    key_rest=c(K.KEY_REST), rejected=self.kbd.rt.ev.n_rejected)

    def close(self) -> None:
        if p.isConnected(self.cid):
            p.disconnect(self.cid)


def _release(k: int, t: float):
    from src.input.commands import KeyCommand
    return KeyCommand(Action.RELEASE, k, None, t, "switch")


N_POSE = {PIANO: 7, HARPSICHORD: 5}       # 鍵ごとの姿勢の数(piano.gui.N_POSE、keyboard61.N_POSE)


def physics_main(cfg: dict, poses: dict, in_conn, st_conn) -> None:
    """物理のプロセス(spawn)。poses = {楽器: 共有メモリ}(テストでは None でもよい)。"""
    import numpy as np

    from src.events.types import EventKind

    from .piano.gui import StatusLine
    signal.signal(signal.SIGINT, signal.SIG_IGN)   # 止めるのは描画からの合図だけ(R1c と同じ)
    tm = dict(t_physics_start=time.perf_counter())
    audio = start_audio(cfg)                       # 音源の組み立て(音声プロセスで 約 35 秒)を待たずに鍵盤を組み立てる
    tm["t_audio_started"] = time.perf_counter()
    clock = dict(t=0.0)

    def sink_for(name):
        if audio is None:
            return None
        post = audio.post
        return lambda ev: post(Routed(name, ev, clock["t"]))
    poses = poses or {}
    piano = PianoRT(sink_for(PIANO), poses.get(PIANO), cfg.get("dt"))
    tm["t_piano_built"] = time.perf_counter()
    harp = HarpRT(sink_for(HARPSICHORD), poses.get(HARPSICHORD), cfg.get("dt"))
    tm["t_harp_built"] = time.perf_counter()
    parts = {PIANO: piano, HARPSICHORD: harp}
    if abs(piano.dt - harp.dt) > 1e-12:
        raise ValueError("2 つの楽器のタイムステップが違う")
    dt = piano.dt
    warm = {name: part.warm() for name, part in parts.items()}
    # 組み立てで作った多数のオブジェクトを、ガベージコレクションの対象から外す(標準ライブラリの gc.freeze)。
    #   外さないと、世代 2 の回収が演奏中に 1 回 約 5 ms かかり、その分だけ物理が遅れた(H1 で測った。外したあとは 20 秒で回収 0 回)
    import gc
    gc.collect()
    gc.freeze()
    tm["t_warm_done"] = time.perf_counter()
    if audio is not None:
        audio.wait_ready()
        print(audio.describe(), flush=True)
    tm["t_audio_ready"] = time.perf_counter()
    strike_kind = {PIANO: EventKind.HAMMER_STRIKE, HARPSICHORD: EventKind.PLUCK}
    active = cfg.get("instrument", PIANO)
    wind = {name: 0 for name in INSTRUMENTS}
    wind_steps = max(1, round(WIND_DOWN_S / dt))
    out = StatusLine()
    st_conn.send(("ready", dict(dt=dt, warmup_steps=warm, **tm)))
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
    step_us = {name: array("d") for name in INSTRUMENTS}   # 選んでいる楽器ごとの 1 ステップの時間 [µs]
    n_steps = {name: 0 for name in INSTRUMENTS}
    n_late = {name: 0 for name in INSTRUMENTS}
    max_lag = {name: 0.0 for name in INSTRUMENTS}
    last_lag = array("d")
    switches: list[dict] = []
    n_dropped = 0                       # 前の楽器あての鍵のコマンド(切り替えと行き違い)。捨てる
    pipe_ms = array("d")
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
                    name, cmd = msg[1], msg[2]
                    if name != active:
                        n_dropped += 1
                        continue
                    if cmd.t > 0:
                        pipe_ms.append((time.perf_counter() - cmd.t) * 1e3)
                    parts[name].apply(cmd)
                elif kind == "pedal":
                    if msg[1] == active:
                        parts[active].apply_pedal(msg[2])
                elif kind == "reset":
                    if msg[1] == active:
                        parts[active].reset()
                        out.line(f"[R] reset {active} to rest")
                elif kind == "switch":
                    new, t_cmd = msg[1], msg[2]
                    if new != active:
                        tr = time.perf_counter()
                        old = active
                        parts[old].release_all(tr)
                        wind[old] = wind_steps
                        wind[new] = 0
                        active = new
                        switches.append(dict(t=clock["t"], frm=old, to=new, tab_to_physics_ms=(tr - t_cmd) * 1e3))
                        out.line(f"[switch] {old} -> {new} (Tab -> physics {(tr - t_cmd) * 1e3:.2f} ms)")
                elif kind == "stop":
                    reason, stop = msg[1], True
        except EOFError:
            stop, reason = True, "render process gone"
        if stop:
            break
        for name in INSTRUMENTS:
            if name == active or wind[name] > 0:
                part = parts[name]
                for e in part.step(strike_kind[name]):
                    if e.kind == strike_kind[name]:
                        k = e.key_id
                        what = "strike" if name == PIANO else "pluck"
                        extra = f"{e.data['velocity']:5.2f} m/s  " if name == PIANO else ""
                        out.line(f"[{what}] {part.note_name(k):4s} {extra}{(e.t_sim - part.t_press[k]) * 1e3:4.0f} ms "
                                 f"after press (force {part.ki.strength_gf[k]:.0f} gf)")
                if name != active:
                    wind[name] -= 1
        n += 1
        clock["t"] = n * dt
        t1 = time.perf_counter()
        step_us[active].append((t1 - t0) * 1e6)
        n_steps[active] += 1
        target = t_start + n * dt / speed
        lag = t1 - target
        if lag > 0:
            n_late[active] += 1
            max_lag[active] = max(max_lag[active], lag)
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
            part = parts[active]
            held = " ".join(part.note_name(k) for k in part.ki.pressed_keys()) or "-"
            ped = f" pedal {'ON ' if piano.pedal.down else 'off'}" if active == PIANO else ""
            recent = step_us[active][-100:]
            out.write(f"{active.upper():11s} [{held}]{ped} | awake {part.awake():2d}{au} | "
                      f"{sum(recent) / max(1, len(recent)):.0f} us lag {lag * 1e3:.0f} ms")
        wait_until(target)
    wall = time.perf_counter() - t_start
    print()
    final, audio_pid, audio_alive = None, None, False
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

    def summ(a) -> dict:
        x = np.frombuffer(a, dtype=np.float64) if len(a) else np.zeros(0)
        return dict(n=len(x), median=float(np.median(x)) if len(x) else None, max=float(x.max()) if len(x) else None,
                    mean=float(x.mean()) if len(x) else None, p99=float(np.percentile(x, 99)) if len(x) else None)
    per = {}
    for name, part in parts.items():
        per[name] = dict(steps=n_steps[name], n_late=n_late[name], late_pct=100.0 * n_late[name] / max(1, n_steps[name]),
                         max_lag_ms=max_lag[name] * 1e3, step_us=summ(step_us[name]),
                         press_to_strike_ms=summ(part.strike_ms), counts=part.counts(), warmup_steps=warm[name])
        part.close()
    st = (final or {}).get("stats") or stats or {}
    res = dict(reason=reason, wall=wall, steps=n, dt=dt, last_lag_ms=max(last_lag, default=0.0) * 1e3, per=per,
               switches=switches, n_dropped=n_dropped, input_to_physics_ms=summ(pipe_ms), startup=tm, audio=st,
               audio_pid=audio_pid, audio_alive=audio_alive, mute=bool(cfg.get("mute")), active_at_stop=active)
    res["lines"] = report_lines(res)
    try:
        st_conn.send(("done", res))
    except (BrokenPipeError, OSError):
        pass


def report_lines(r: dict) -> list[str]:
    L = [f"H1 88/61 keys: stop {r['reason']}, wall {r['wall']:.1f} s, steps {r['steps']} "
         f"(sim/wall {r['steps'] * r['dt'] / max(r['wall'], 1e-9):.3f}), switches {len(r['switches'])}, "
         f"lag in last 100 steps {r['last_lag_ms']:.1f} ms"]
    for name, x in r["per"].items():
        su, ps = x["step_us"], x["press_to_strike_ms"]
        what = "hammer_strike" if name == PIANO else "pluck"
        line = (f"physics {name}: steps {x['steps']}, late steps {x['n_late']} ({x['late_pct']:.3f} %), max lag "
                f"{x['max_lag_ms']:.1f} ms")
        if su["n"]:
            line += f" | step mean {su['mean']:.0f} us, p99 {su['p99']:.0f} us, max {su['max']:.0f} us"
        L.append(line)
        if ps["n"]:
            L.append(f"latency {name}: press -> {what} median {ps['median']:.0f} ms, max {ps['max']:.0f} ms "
                     f"(n={ps['n']}, sim time)")
        L.append(f"events {name}: " + ", ".join(f"{k} {v}" for k, v in x["counts"].items()))
    sw = r["switches"]
    if sw:
        tl = sorted(s["tab_to_physics_ms"] for s in sw)
        L.append(f"switch: Tab -> physics median {tl[len(tl) // 2]:.2f} ms, max {tl[-1]:.2f} ms; "
                 f"key commands dropped (sent to the previous instrument) {r['n_dropped']}")
    ip = r["input_to_physics_ms"]
    if ip["n"]:
        L.append(f"input: key read -> physics median {ip['median']:.2f} ms, max {ip['max']:.2f} ms")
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
class HarpBand:
    """ハープシコードの弾ける 13 鍵の帯(play88.Band と同じ作り: 見た目だけの 1 つの物体、オクターブで位置だけ動かす)。
    鍵の頭(白鍵の前端)の手前に、上の端を頭の上面にそろえて立てる。描画の世界のずれ(HARP_OFFSET_M)を足す。"""

    def __init__(self, kbd, octave: int, offset=HARP_OFFSET_M):
        from .piano.play88 import BAND_DEPTH_M, BAND_GAP_M, BAND_HEIGHT_M, BAND_MARGIN_M, BAND_RGBA, band_y
        self.band_y = band_y
        self.cid, self.kb, self.off = kbd.cid, kbd.kb, offset
        a = kbd.keys[0]                                  # F1(白鍵)
        kp = a.key.kp
        piv = a.key.pivot_world
        self.x = piv[0] + kp.front_x - BAND_GAP_M - BAND_DEPTH_M / 2 + offset[0]
        self.z = piv[2] + kp.thickness / 2 + self.kb.head_thickness - BAND_HEIGHT_M / 2 + offset[2]
        _, width = band_y(self.kb, octave)
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[BAND_DEPTH_M / 2, width / 2 - BAND_MARGIN_M,
                                                           BAND_HEIGHT_M / 2],
                                  rgbaColor=list(BAND_RGBA), physicsClientId=self.cid)
        self.body = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=-1, baseVisualShapeIndex=vis,
                                      basePosition=self.position(octave), physicsClientId=self.cid)

    def position(self, octave: int) -> list[float]:
        return [self.x, self.band_y(self.kb, octave)[0] + self.off[1], self.z]

    def move(self, octave: int) -> None:
        p.resetBasePositionAndOrientation(self.body, self.position(octave), [0, 0, 0, 1], physicsClientId=self.cid)


def gui_camera(view: dict, n: int, offset) -> dict:
    c = view[n]
    t = c["target"]
    return dict(cameraDistance=c["distance"], cameraYaw=c["yaw"], cameraPitch=c["pitch"],
                cameraTargetPosition=[t[0] + offset[0], t[1] + offset[1], t[2] + offset[2]])


def camera_line(n: int, name: str, offset) -> str:
    """今の GUI のカメラを spec/view.yaml の 1 行の形にする(楽器の置き場所のずれを引く)。"""
    from src.render.scene import VIEW_KEY
    cam = p.getDebugVisualizerCamera()
    yaw, pitch, dist, t = cam[8], cam[9], cam[10], cam[11]
    t = [t[0] - offset[0], t[1] - offset[1], t[2] - offset[2]]
    return (f"{name} {VIEW_KEY[name]} camera {n}:  {n}: {{target: [{t[0]:.3f}, {t[1]:.4f}, {t[2]:.3f}], "
            f"distance: {dist:.3f}, yaw: {yaw:.0f}, pitch: {pitch:.0f}}}")


def offset_bodies(cid: int, first_body: int, offset) -> None:
    from .dual_gui import offset_bodies as ob
    ob(cid, first_body, offset)


def term_line(text: str) -> None:
    print("\r\x1b[K" + text, flush=True)


def main_full_dual(args) -> None:
    """描画のプロセス(メイン)。"""
    import numpy as np

    from src.render import scene
    from src.render.frames import GUI_WINDOW

    from .piano.keyboard import load_piano_keyboard
    from .piano.keyboard_gui import apply_angles
    from .piano.play88 import Band

    start = getattr(args, "instrument", None) or PIANO
    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    poses = {name: ctx.Array("d", HEADER + SPECS[name].n_keys * N_POSE[name], lock=True) for name in INSTRUMENTS}
    in_recv, in_send = ctx.Pipe(duplex=False)
    st_recv, st_send = ctx.Pipe(duplex=False)
    cfg = dict(dt=getattr(args, "dt", None), speed=1.0, mute=bool(getattr(args, "mute", False)),
               blocksize=getattr(args, "blocksize", None), latency=getattr(args, "latency", None), audio="sounddevice",
               instrument=start)
    proc = ctx.Process(target=physics_main, args=(cfg, poses, in_recv, st_send), daemon=False, name="h1-physics")
    proc.start()   # 物理の準備(音源の組み立てと、並行して 2 つの鍵盤の組み立て)は、窓の組み立てと並行して進む
    in_recv.close()
    st_send.close()

    cid = p.connect(p.GUI, options=f"--width={GUI_WINDOW[0]} --height={GUI_WINDOW[1]}")
    for flag in (p.COV_ENABLE_GUI, p.COV_ENABLE_KEYBOARD_SHORTCUTS, p.COV_ENABLE_RGB_BUFFER_PREVIEW,
                 p.COV_ENABLE_DEPTH_BUFFER_PREVIEW, p.COV_ENABLE_SEGMENTATION_MARK_PREVIEW):
        p.configureDebugVisualizer(flag, 0)
    p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 0)
    print("H1: building 88 piano keys + 61 harpsichord keys and the sound (the keyboard appears when everything is "
          "ready) ...", flush=True)
    kbd_p = scene.build_full_scene(cid, PIANO)
    t_piano_built = time.perf_counter()
    first = p.getNumBodies(physicsClientId=cid)
    kbd_h = scene.build_full_scene(cid, HARPSICHORD)
    offset_bodies(cid, first, HARP_OFFSET_M)
    t_harp_built = time.perf_counter()
    views = {name: scene.load_full_view(instrument=name) for name in INSTRUMENTS}
    pc_keys = load_piano_keyboard()[1].pc_keys
    ctl = DualControls(pc_keys, start)
    bands = {PIANO: Band(kbd_p, ctl.oct[PIANO].octave), HARPSICHORD: HarpBand(kbd_h, ctl.oct[HARPSICHORD].octave)}
    cam = int(getattr(args, "camera", 1) or 1)

    def set_camera() -> None:
        p.resetDebugVisualizerCamera(**gui_camera(views[ctl.active], cam, SPECS[ctl.active].offset))
    set_camera()
    t_window_built = time.perf_counter()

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
        f"startup (s from launch): window: piano built {t_piano_built - t0:.1f}, harpsichord built "
        f"{t_harp_built - t0:.1f}, all {t_window_built - t0:.1f} | physics: piano built {info['t_piano_built'] - t0:.1f}, "
        f"harpsichord built {info['t_harp_built'] - t0:.1f}, warm-up done {info['t_warm_done'] - t0:.1f} "
        f"({info['warmup_steps']}), sound ready {info['t_audio_ready'] - t0:.1f} | keyboard shown + playable "
        f"{t_shown - t0:.1f}"]
    print(startup[0], flush=True)
    print(f"準備完了 (ready). now {ctl.label()} | A W S E D F T G Y H U J K | <- -> octave (piano C0..C7, "
          f"harpsichord C1..C6) | up/down force | OPTION = sustain (piano) | R = reset | 1 2 3 = camera | "
          f"V = print camera | TAB = piano <-> harpsichord", flush=True)
    last = {PIANO: [None] * SPECS[PIANO].n_keys, HARPSICHORD: [None] * SPECS[HARPSICHORD].n_keys}
    last_count = {name: 0.0 for name in INSTRUMENTS}
    n_vals = {name: SPECS[name].n_keys * N_POSE[name] for name in INSTRUMENTS}
    frame_dt = 1.0 / RENDER_HZ
    frame_gaps: list[float] = []
    move_ms: list[float] = []
    switch_ms: list[float] = []
    read_gaps: list[float] = []
    n_frames = 0
    reason = "window closed"
    seconds = getattr(args, "seconds", None)
    t_start = time.perf_counter()
    next_frame = t_start
    last_frame = None
    last_read = None
    t_read = t_start

    def on_change(changed) -> None:
        nonlocal cam
        name = ctl.active
        for c in changed:
            if isinstance(c, tuple):                # カメラ 1・2・3
                cam = c[1]
                set_camera()
            elif c == "switch":
                set_camera()                        # 切り替えはカメラを動かすだけ(物体は動かさない)
                switch_ms.append((time.perf_counter() - t_read) * 1e3)
                term_line(f"[switch] -> {ctl.label()} | force {ctl.gf[name]:.0f} gf")
            elif c == "print_camera":
                from src.render.scene import VIEW_KEY
                term_line(f"camera (copy into spec/view.yaml, {name}.{VIEW_KEY[name]}):  "
                          + camera_line(cam, name, SPECS[name].offset))
            elif c == "octave":
                bands[name].move(ctl.oct[name].octave)
                move_ms.append((time.perf_counter() - t_read) * 1e3)
                term_line(f"[octave] {ctl.label()}")
            elif c == "force":
                term_line(f"[force] {name} {ctl.gf[name]:.0f} gf")

    try:
        while p.isConnected(cid):
            keys = p.getKeyboardEvents()
            t_read = time.perf_counter()
            if last_read is not None:
                read_gaps.append((t_read - last_read) * 1e3)
            last_read = t_read
            msgs, changed = ctl.poll(keys, t_read)
            if not all(send(m) for m in msgs) or not proc.is_alive():   # 物理へ先に送り、そのあとで描画を変える(R1c)
                reason = "physics process gone"
                break
            if changed:
                on_change(changed)
            t2 = time.perf_counter()
            if t2 >= next_frame:
                for name in INSTRUMENTS:
                    sh = poses[name]
                    with sh.get_lock():
                        cnt = sh[0]
                        vals = sh[HEADER:HEADER + n_vals[name]] if cnt != last_count[name] else None
                    if vals is not None:
                        last_count[name] = cnt
                        if name == PIANO:
                            apply_angles(kbd_p, vals, last[name])
                        else:
                            kbd_h.set_pose(vals, last[name])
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
            elif not alive:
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
    if switch_ms:
        lines.append(f"render: Tab read -> camera moved mean {np.mean(switch_ms):.2f} ms, max {max(switch_ms):.2f} ms "
                     f"(n={len(switch_ms)})")
    lines.append("input: key presses " + ", ".join(
        f"{n} {ctl.n_press[n]} (outside the instrument ignored {ctl.n_out_of_range[n]})" for n in INSTRUMENTS)
        + f"; switches {ctl.n_switch}; released by safety net {ctl.src.n_forced()}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for line in lines:
        print(line)
    print(f"-> {OUT / 'summary.txt'}")
    print(f"stopped: {reason}; physics exit code {proc.exitcode}")
