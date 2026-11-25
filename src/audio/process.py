"""H5: 音声を別プロセスで動かす(GIL を物理と分けるため)。

なぜ別プロセスか: macOS の pybullet GUI は、API 呼び出しの中で(呼んだスレッドで)画面を描き、その間 GIL を持ったまま。
  同じプロセスの音声コールバック(Python)は GIL を待たされ、音が途切れた(H5 の測定。src/audio/stream.py)。
  プロセスを分けると GIL も別になるので、物理側がいくら止まっても音声コールバックは待たされない。

受け渡し(標準ライブラリの multiprocessing だけ。依存追加なし):
  物理(メインプロセス)--Pipe--> 受け取りスレッド(音声プロセス)--SimpleQueue--> 音声コールバック(get_nowait)
  ・メイン側は conn.send(ev) を物理ループから直接呼ぶ(数十 µs。pipe のバッファに書くだけで、相手を待たない)。
    multiprocessing.Queue は送るのを別のスレッドに任せるので、そのスレッドがメインの GIL を待つと遅れる。だから Pipe を使う。
  ・音声プロセスの中は、今までと同じ AudioOutput(コールバック + SimpleQueue)。
  ・統計(アンダーランなど)は音声プロセス → メインへ、別の Pipe で 10 Hz 送る。
時刻: macOS の time.perf_counter はシステム全体で共通の単調時計(mach_absolute_time)なので、
  プロセスをまたいで「イベントを作った時刻」と「スピーカーから出る時刻」を引き算してよい。
"""
from __future__ import annotations

import multiprocessing as mp
import threading
import time

from src.events.types import Event

from .toy_synth import VoiceParams
from .waveguide import WaveguideParams

STATS_PERIOD_S = 0.1


def _child(params: VoiceParams | WaveguideParams, blocksize: int, latency, ev_conn, st_conn) -> None:
    """音声プロセスの本体。"""
    from .stream import AudioOutput  # sounddevice はこのプロセスでだけ開く

    audio = AudioOutput(params, blocksize=blocksize, latency=latency)
    st_conn.send(("ready", audio.describe()))
    audio.start()
    stop = threading.Event()

    def reader() -> None:
        # イベントを受け取って、コールバックが読むキューに入れるだけ(判定はしない)
        while True:
            try:
                ev = ev_conn.recv()
            except EOFError:
                ev = None
            if ev is None:   # 終わりの合図(またはメインが落ちた)
                stop.set()
                return
            audio.post(ev)

    threading.Thread(target=reader, daemon=True).start()
    def stats() -> dict:
        # このプロセスの CPU 時間(全スレッドの合計)も送る。A1 の負荷の測定用
        return dict(audio.stats(), proc_cpu_s=time.process_time(), wall_s=time.perf_counter())

    while not stop.wait(STATS_PERIOD_S):
        st_conn.send(("stats", stats()))
    time.sleep(0.05)  # 最後のイベントがコールバックで反映されるのを待つ
    audio.close()
    st_conn.send(("final", dict(stats=stats(), records=audio.drain_records(), late_log=audio.late_log,
                                jump_log=audio.jump_log)))


class AudioProcess:
    """メインプロセス側。AudioOutput と同じように post() で渡す。"""

    def __init__(self, params: VoiceParams | WaveguideParams, blocksize: int, latency):
        ctx = mp.get_context("spawn")  # macOS の既定。fork は GUI・オーディオのライブラリと相性が悪い
        ev_recv, self._ev_send = ctx.Pipe(duplex=False)
        self._st_recv, st_send = ctx.Pipe(duplex=False)
        self.proc = ctx.Process(target=_child, args=(params, blocksize, latency, ev_recv, st_send), daemon=True)
        self.proc.start()
        kind, self.description = self._st_recv.recv()   # デバイスを開き終わるまで待つ(起動時に 1 回だけ)
        assert kind == "ready"
        self.last_stats: dict = {}
        self.final: dict | None = None

    def describe(self) -> str:
        return self.description + "  [separate process]"

    def post(self, ev: Event) -> None:
        self._ev_send.send(ev)

    def poll_stats(self) -> dict:
        """届いている統計を読む(待たない)。表示の更新(10 Hz)のときに呼ぶ。"""
        while self._st_recv.poll():
            kind, val = self._st_recv.recv()
            if kind == "stats":
                self.last_stats = val
        return self.last_stats

    def close(self) -> dict:
        """止めて、最後の統計と測定値を受け取る。"""
        self._ev_send.send(None)
        deadline = time.perf_counter() + 5.0
        while time.perf_counter() < deadline:
            if self._st_recv.poll(0.1):
                kind, val = self._st_recv.recv()
                if kind == "final":
                    self.final = val
                    break
        self.proc.join(timeout=2.0)
        return self.final or {}


class AudioThread:
    """比較用: 同じプロセスのスレッド(H5 の最初の形)。AudioProcess と同じ使い方にそろえる。"""

    def __init__(self, params: VoiceParams | WaveguideParams, blocksize: int, latency):
        from .stream import AudioOutput
        self.audio = AudioOutput(params, blocksize=blocksize, latency=latency)
        self.audio.start()
        self.final: dict | None = None

    def describe(self) -> str:
        return self.audio.describe() + "  [thread in physics process]"

    def post(self, ev: Event) -> None:
        self.audio.post(ev)

    def poll_stats(self) -> dict:
        return self.audio.stats()

    def close(self) -> dict:
        time.sleep(0.05)
        self.audio.close()
        a = self.audio
        self.final = dict(stats=a.stats(), records=a.drain_records(), late_log=a.late_log, jump_log=a.jump_log)
        return self.final


