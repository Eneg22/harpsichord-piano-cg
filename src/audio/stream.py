"""H5: sounddevice の OutputStream(コールバック方式)で音を鳴らす(音源は src/audio/synths.py の make_synth)。

スレッド:
  物理ループ(メインスレッド)… post(ev) で queue.SimpleQueue に入れるだけ(待たない)
  音声コールバック(PortAudio のスレッド)… キューを get_nowait で空になるまで取り出して synth に反映し、
                                          1 ブロック合成して返す。判定や重い処理はしない。
遅れの測定: コールバックの time 情報から、そのブロックの先頭がスピーカー(DAC)から出る時刻を推定する。
  dac_wall = perf_counter() + (outputBufferDacTime − currentTime)
  (PortAudio のストリーム時計と perf_counter は別の時計なので、差だけを使って perf_counter の時刻に直す)
  イベントはブロックの先頭で反映するので、その音の最初のフレームが出る時刻 = dac_wall。
"""
from __future__ import annotations

import queue
import time
from dataclasses import dataclass

import numpy as np
import sounddevice as sd

from src.events.types import Event, EventKind

from .synths import make_synth

# 既定: ブロック 128 フレーム(48 kHz で 2.7 ms)+ latency "low"(デバイスが示す低遅延の値。決め打ちしない)。
#   前提: 音声は別プロセス(src/audio/process.py、GUI の既定)。GUI の --auto で測った結果:
#   方式      設定           音声の遅れ(平均)  DAC 時刻の飛び(途切れの推定)
#   別プロセス 128, "low"     7 ms               0 / 12 s(内蔵スピーカー)
#   別プロセス  64, "low"     5 ms               1 / 12 s(無音の間)
#   スレッド   128, "low"     -                  245 / 8 s(有線イヤホン)
#   スレッド   128, 0.02 s    30 ms              3〜4 / 15 s
#   スレッドで途切れる理由: macOS の pybullet GUI は API 呼び出しの中で(呼んだスレッドで)画面を描き、その間 GIL を持ったまま。
#   同じプロセスの Python の音声コールバックが数 ms〜100 ms 待たされる。別プロセスなら GIL が別なので待たされない。
#   64 は遅れが 2 ms 短いが余裕が少ないので、128 にした。
DEFAULT_BLOCKSIZE = 128
# 遅れを記録するイベント(P6: ピアノの hammer_strike を足した。ハプシコードでは出ないので、ハプシコードの記録は変わらない)
RECORD_KINDS = (EventKind.PLUCK, EventKind.DAMPER_TOUCH, EventKind.HAMMER_STRIKE)
DEFAULT_LATENCY: str | float = "low"


@dataclass
class LatencyRecord:
    kind: str
    t_sim: float
    t_event: float     # イベントを作った perf_counter [s]
    t_callback: float  # コールバックがキューから取り出した perf_counter [s]
    t_dac: float       # そのブロックがスピーカーから出る推定時刻(perf_counter に直した値)[s]


class AudioOutput:
    def __init__(self, params, blocksize: int = DEFAULT_BLOCKSIZE, latency: str | float = DEFAULT_LATENCY,
                 device: int | str | None = None):
        # params: 音源のパラメータ(WaveguideParams / UnisonParams / DualParams。型で make_synth が音源を選ぶ)
        info = sd.query_devices(device, kind="output")
        self.device_name = info["name"]
        self.hostapi = sd.query_hostapis(info["hostapi"])["name"]
        self.fs = float(info["default_samplerate"])   # デバイス既定のレートを起動時に読む(CLAUDE.md)
        self.device_low_latency = float(info["default_low_output_latency"])
        self.blocksize = blocksize
        # 音源はパラメータの型で選ぶ(A1: 導波管 / H5: 仮の音)。導波管は numba のコンパイルをここで済ませる
        self.synth = make_synth(self.fs, params)
        self.events: queue.SimpleQueue[Event] = queue.SimpleQueue()
        self.records: queue.SimpleQueue[LatencyRecord] = queue.SimpleQueue()  # コールバック → メイン(測定値)
        # コールバックの中で数える(int の足し算だけ)。メインスレッドからは読むだけ
        self.n_callbacks = 0
        self.n_underflow = 0       # status.output_underflow(音が途切れた)
        self.n_other_status = 0    # それ以外の status(priming など)
        self.cb_max_s = 0.0        # コールバック 1 回の処理時間の最大
        self.cb_sum_s = 0.0        # コールバックの処理時間の合計(A1: 合成の負荷 = 合計 / 経過時間)
        self.voices_max = 0        # 同時に鳴っていた音(弦)の数の最大
        self.cb_gap_max_s = 0.0    # コールバックの間隔の最大(GIL を待たされると延びる)
        # status だけでは途切れを取りこぼすことがある(H5 の測定: underflow 0 なのに間隔 40 ms 以上があった)ので、別に 2 つ数える
        self.n_late = 0            # 間隔が 2 ブロック分を超えたコールバック(出力バッファを使い切った可能性が高い)
        self.n_dac_jump = 0        # 前のブロックから DAC 時刻が「1 ブロック分」より半ブロック以上ずれた(途切れて時刻が飛んだ)
        self.late_log: list[tuple[float, float]] = []  # (perf_counter, 間隔)。まれにしか起きないので append でよい
        self.jump_log: list[float] = []                # DAC 時刻が飛んだブロックの、DAC から出る推定時刻(perf_counter)
        self._cb_last = 0.0
        self._dac_last = 0.0
        self.stream = sd.OutputStream(samplerate=self.fs, blocksize=blocksize, latency=latency, channels=1,
                                      dtype="float32", device=device, callback=self._callback)

    # ------------------------------------------------------------------ メインスレッド側
    def post(self, ev: Event) -> None:
        """物理ループから呼ぶ。SimpleQueue.put は待たない(上限なし)。"""
        self.events.put(ev)

    def start(self) -> None:
        self.stream.start()

    def close(self) -> None:
        self.stream.stop()
        self.stream.close()

    @property
    def stream_latency(self) -> float:
        """PortAudio が報告する出力の遅れ [s](出力バッファ + デバイス)。"""
        return float(self.stream.latency)

    def drain_records(self) -> list[LatencyRecord]:
        out = []
        while True:
            try:
                out.append(self.records.get_nowait())
            except queue.Empty:
                return out

    def stats(self) -> dict:
        """表示・報告用の数(別プロセスからも同じ形で返す)。"""
        return dict(n_callbacks=self.n_callbacks, n_underflow=self.n_underflow, n_other_status=self.n_other_status,
                    cb_max_s=self.cb_max_s, cb_gap_max_s=self.cb_gap_max_s, n_late=self.n_late,
                    n_dac_jump=self.n_dac_jump, voices=self.synth.n_active, voices_max=self.voices_max,
                    cb_sum_s=self.cb_sum_s, blocksize=self.blocksize, fs=self.fs)

    def describe(self) -> str:
        return (f"audio: '{self.device_name}' ({self.hostapi}), {self.fs:.0f} Hz, blocksize {self.blocksize} "
                f"({self.blocksize / self.fs * 1e3:.1f} ms), stream latency {self.stream_latency * 1e3:.1f} ms "
                f"(device low-latency default {self.device_low_latency * 1e3:.1f} ms)")

    # ------------------------------------------------------------------ 音声スレッド側
    def _callback(self, outdata: np.ndarray, frames: int, time_info, status: sd.CallbackFlags) -> None:
        now = time.perf_counter()
        block_s = frames / self.fs
        if self._cb_last:
            gap = now - self._cb_last
            self.cb_gap_max_s = max(self.cb_gap_max_s, gap)
            if gap > 2 * block_s:
                self.n_late += 1
                self.late_log.append((now, gap))
        self._cb_last = now
        self.n_callbacks += 1
        if status.output_underflow:
            self.n_underflow += 1
        elif status:
            self.n_other_status += 1
        if time_info.currentTime > 0:
            t_dac = now + (time_info.outputBufferDacTime - time_info.currentTime)
        else:
            t_dac = now + self.stream.latency  # 時計の値が得られないホスト API 用の近似
        if self._dac_last and abs(time_info.outputBufferDacTime - self._dac_last - block_s) > 0.5 * block_s:
            self.n_dac_jump += 1
            self.jump_log.append(t_dac)
        self._dac_last = time_info.outputBufferDacTime
        # 待たずに取り出す(get_nowait)。空になったら終わり
        while True:
            try:
                ev = self.events.get_nowait()
            except queue.Empty:
                break
            self.synth.handle(ev)
            if ev.kind in RECORD_KINDS:
                self.records.put(LatencyRecord(ev.kind.value, ev.t_sim, ev.t_wall, now, t_dac))
        outdata[:, 0] = self.synth.render(frames)
        self.voices_max = max(self.voices_max, self.synth.n_active)
        dt = time.perf_counter() - now
        self.cb_sum_s += dt
        self.cb_max_s = max(self.cb_max_s, dt)
