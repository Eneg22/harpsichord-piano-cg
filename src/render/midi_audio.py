"""M1b: 再生の窓(midi_player)の音を、別のプロセスで鳴らす。

なぜ分けるか: M1 では音のコールバックが GUI と同じプロセスにあり、PyBullet の GUI が描画中に GIL を握るため、コールバックが
  待たされて音が途切れた(曲の全体にノイズ。演奏モードの H5 と同じ原因。src/audio/process.py)。プロセスを分けると GIL も別になる。
受け渡し(標準ライブラリだけ):
  GUI --Pipe("toggle" / "reset" / "stop")--> 音のプロセス
  音のプロセス --共有メモリ(RawArray、最新値のみ)--> GUI: 再生した位置(サンプル)、状態、アンダーランの回数、曲の終わりの回数
  GUI はその位置を時計にして姿勢を映す(M1 と同じ)。曲の終わりは音のプロセスの中で判定する(最初に戻って止まる)。
終わり方: GUI が "stop" を送る。GUI が落ちて Pipe が切れたときも(EOFError)止まる。Ctrl+C は親が受ける(子は SIGINT を無視)。
  子は daemon にして、親が join(timeout)のあとも生きていれば terminate する。
driver="null": 音の装置を開かず、スレッドがコールバックを決まった速さで呼ぶ(テスト用。GUI も音の装置も要らない)。
"""
from __future__ import annotations

import multiprocessing as mp
import threading
import time

import numpy as np

from .midi_player import PAUSED, PLAYING, START, PlayerState

# 共有メモリの並び(int64)
POS, STATE, UNDERFLOW, ENDED, CALLBACKS = range(5)
STATE_CODE = {START: 0, PLAYING: 1, PAUSED: 2}
CODE_STATE = {v: k for k, v in STATE_CODE.items()}
BLOCK = 128          # コールバックの長さ [サンプル](演奏モードと同じ)


def make_callback(st: PlayerState, y: np.ndarray, shared):
    """sounddevice の OutputStream に渡すコールバック。テストでも同じ関数を使う(音の経路の確かめ)。"""
    def cb(outdata, frames, time_info, status):
        if status and status.output_underflow:
            shared[UNDERFLOW] += 1
        outdata[:, 0] = st.pull(frames, y)
        shared[POS] = st.pos
        shared[STATE] = STATE_CODE[st.state]
        shared[ENDED] = st.ended
        shared[CALLBACKS] += 1
    return cb


def _open_stream(cb, fs: float):
    import sounddevice as sd
    return sd.OutputStream(samplerate=fs, channels=1, dtype="float32", callback=cb, latency="low", blocksize=BLOCK)


def _resample(y48: np.ndarray, fs_from: float, fs_to: float) -> np.ndarray:
    from fractions import Fraction

    from scipy.signal import resample_poly
    fr = Fraction(int(round(fs_to)), int(round(fs_from))).limit_denominator(1000)
    return resample_poly(y48, fr.numerator, fr.denominator).astype(np.float32)


class _NullStream:
    """音の装置の代わり(テスト用)。speed 倍の速さで BLOCK ずつコールバックを呼ぶ。"""

    def __init__(self, cb, fs: float, speed: float):
        self.cb, self.fs, self.speed = cb, fs, speed
        self.latency = 0.0
        self.out = np.zeros((BLOCK, 1), np.float32)
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        dt = BLOCK / self.fs / self.speed
        while not self._stop.is_set():
            self.cb(self.out, BLOCK, None, None)
            time.sleep(dt)

    def start(self):
        self._t.start()

    def stop(self):
        self._stop.set()
        self._t.join(1.0)

    def close(self):
        pass


def _child(wav_path: str, conn, shared, driver: str, null_speed: float) -> None:
    import signal
    signal.signal(signal.SIGINT, signal.SIG_IGN)      # Ctrl+C は親が受けて "stop" を送る
    from .audio_export import read_wav24
    y, fs = read_wav24(wav_path)
    y = y.astype(np.float32)
    resampled = False
    if driver == "null":
        st = PlayerState(len(y))
        stream = _NullStream(make_callback(st, y, shared), fs, null_speed)
    else:
        try:
            st = PlayerState(len(y))
            stream = _open_stream(make_callback(st, y, shared), fs)
        except Exception as ex:        # 48 kHz で開けない装置 → 装置の既定に変換する
            import sounddevice as sd
            dev = float(sd.query_devices(kind="output")["default_samplerate"])
            conn.send(("log", f"48 kHz で開けない({ex})。装置の既定 {dev:g} Hz に変換する"))
            y = _resample(y, fs, dev)
            fs, resampled = dev, True
            st = PlayerState(len(y))
            stream = _open_stream(make_callback(st, y, shared), fs)
    stream.start()
    conn.send(("ready", dict(fs=fs, latency=float(stream.latency), resampled=resampled, n=len(y))))
    try:
        while True:
            try:
                msg = conn.recv()
            except EOFError:           # 親が落ちた
                break
            if msg == "toggle":
                st.toggle()
            elif msg == "reset":
                st.reset()
            elif msg == "stop":
                break
            shared[POS] = st.pos
            shared[STATE] = STATE_CODE[st.state]
    finally:
        stream.stop()
        stream.close()
    try:
        conn.send(("final", dict(underflow=int(shared[UNDERFLOW]), callbacks=int(shared[CALLBACKS]))))
    except (BrokenPipeError, OSError):
        pass


class AudioProcess:
    """GUI 側の窓口。start() で子を起こし、ready を待つ。toggle / reset / state / pos。close() で必ず止める。"""

    def __init__(self, wav_path, driver: str = "sounddevice", null_speed: float = 1.0):
        ctx = mp.get_context("spawn")
        self.shared = ctx.RawArray("q", 5)
        self.conn, child_conn = ctx.Pipe()
        self.proc = ctx.Process(target=_child, args=(str(wav_path), child_conn, self.shared, driver, null_speed),
                                daemon=True, name="midi_audio")
        self.info: dict = {}
        self.final: dict = {}
        self.logs: list[str] = []

    def start(self, timeout: float = 20.0) -> dict:
        self.proc.start()
        t_end = time.perf_counter() + timeout
        while time.perf_counter() < t_end:
            if self.conn.poll(0.05):
                kind, val = self.conn.recv()
                if kind == "ready":
                    self.info = val
                    return val
                self.logs.append(val)
            if not self.proc.is_alive():
                break
        self.close()
        raise RuntimeError("音のプロセスが起動しなかった")

    def toggle(self):
        self.conn.send("toggle")

    def reset(self):
        self.conn.send("reset")

    @property
    def pos(self) -> int:
        return int(self.shared[POS])

    @property
    def state(self) -> str:
        return CODE_STATE[int(self.shared[STATE])]

    @property
    def underflow(self) -> int:
        return int(self.shared[UNDERFLOW])

    @property
    def ended(self) -> int:
        return int(self.shared[ENDED])

    def close(self, timeout: float = 3.0) -> None:
        try:
            self.conn.send("stop")
        except (BrokenPipeError, OSError):
            pass
        try:
            t_end = time.perf_counter() + timeout
            while not self.final and self.conn.poll(max(0.0, t_end - time.perf_counter())):
                kind, val = self.conn.recv()
                if kind == "final":
                    self.final = val
                else:
                    self.logs.append(val)
        except (EOFError, OSError):
            pass
        self.proc.join(timeout)
        if self.proc.is_alive():
            self.proc.terminate()
            self.proc.join(1.0)
        self.conn.close()
