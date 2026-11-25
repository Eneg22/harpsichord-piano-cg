"""H5: 仮の音。pluck で減衰する音(数本の倍音の正弦波)を始め、damper_touch で短く消す。

本格的な音色(導波管・うなり・響板)ではない。イベントが正しい時刻に届くかを耳で確かめるためのもの。
パラメータは spec/audio/toy_voice.yaml(Hz・秒)。サンプリング周波数 fs はコンストラクタで受け取り、
時間はすべて「秒 × fs」でフレーム数に直す(特定のレートに依存させない)。

リアルタイム(src/audio/stream.py のコールバック)とオフライン(render_offline、テスト用)で同じクラスを使う。
handle() はイベントを「次に render() する先頭」で反映する(状態を書き換えるだけで、重い計算はしない)。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.events.types import Event, EventKind
from src.physics.key import PROJECT_ROOT
from src.physics.units import load_spec

VOICE_SPEC = PROJECT_ROOT / "spec" / "audio" / "toy_voice.yaml"
SILENT_ENV = 1e-5  # 減衰の包絡がこれより小さくなった音は鳴り終わったとみなして空ける(−100 dB)


@dataclass(frozen=True)
class VoiceParams:
    frequency: float          # [Hz]
    amplitude: float          # 1 音のピーク(無次元)
    harmonics: tuple[float, ...]
    decay: float              # [s] 基音の時定数
    attack: float             # [s]
    damper_release: float     # [s]
    retrigger_release: float  # [s]
    max_voices: int


def load_voice_params(path: str | Path = VOICE_SPEC) -> tuple[VoiceParams, list[str]]:
    si, assumed = load_spec(path)
    v = si["voice"]
    vp = VoiceParams(frequency=v["frequency"], amplitude=v["amplitude"], harmonics=tuple(v["harmonics"]),
                     decay=v["decay"], attack=v["attack"], damper_release=v["damper_release"],
                     retrigger_release=v["retrigger_release"], max_voices=int(v["max_voices"]))
    return vp, assumed


class ToySynth:
    def __init__(self, fs: float, params: VoiceParams):
        self.fs = float(fs)
        self.p = params
        n = params.max_voices
        # 音ごとの状態を固定長の配列で持つ(コールバックの中でリストやオブジェクトを作らないため)
        self.active = np.zeros(n, bool)
        self.key = np.full(n, -1, int)
        self.age = np.zeros(n, np.int64)        # 鳴り始めてからのフレーム数
        self.rel_left = np.full(n, -1, np.int64)  # 消し終わるまでの残りフレーム(−1 = 消していない)
        self.rel_len = np.ones(n, np.int64)
        self.rel_g0 = np.ones(n)                # 消し始めたときの音量の倍率
        self.serial = np.zeros(n, np.int64)     # 鳴らした順番(いちばん古い音を探す用)
        self._serial = 0
        h = np.arange(1, len(params.harmonics) + 1, dtype=float)
        self._w = 2 * math.pi * params.frequency * h / self.fs        # 倍音ごとの角周波数 [rad/フレーム]
        self._k = h / (params.decay * self.fs)                         # 倍音ごとの減衰率 [1/フレーム](n 倍音は n 倍速い)
        self._a = np.array(params.harmonics) * params.amplitude / sum(params.harmonics)  # 合計のピーク = amplitude
        self._att = max(1.0, params.attack * self.fs)
        # 基音の包絡が SILENT_ENV を下回るフレーム数(これを過ぎた音は空ける)
        self._max_age = int(params.decay * self.fs * math.log(1 / SILENT_ENV))
        self._ramp: np.ndarray = np.arange(0)

    # ------------------------------------------------------------------ イベント
    def _release(self, i: int, seconds: float) -> None:
        """i 番の音を、今の音量から seconds で直線的に 0 にする。すでにそれより早く消える途中なら何もしない。"""
        frames = max(1, int(round(seconds * self.fs)))
        if 0 <= self.rel_left[i] <= frames:
            return  # すでに消える途中で、残りのほうが短い(damper_touch のあとに retrigger より長い消し方で上書きしない)
        g = self._gain_now(i)
        self.rel_g0[i], self.rel_len[i], self.rel_left[i] = g, frames, frames

    def _gain_now(self, i: int) -> float:
        if self.rel_left[i] < 0:
            return 1.0
        return float(self.rel_g0[i] * self.rel_left[i] / self.rel_len[i])

    def note_on(self, key_id: int) -> None:
        # 同じ鍵で鳴っている音は短く消す(重ねると音量が足し算になり、実物の 1 本の弦とも合わない)
        for i in np.nonzero(self.active & (self.key == key_id))[0]:
            self._release(int(i), self.p.retrigger_release)
        free = np.nonzero(~self.active)[0]
        if len(free):
            i = int(free[0])
        else:
            # 空きがない(max_voices を超えた): いちばん古い音を上書きする。その音は急に切れる(クリック音が出うる)。
            # 1 鍵の H5 では、retrigger で消える途中の音を含めても 2 つまでなので起きない。13 鍵で見直す
            i = int(np.argmin(self.serial))
        self._serial += 1
        self.active[i], self.key[i], self.age[i] = True, key_id, 0
        self.rel_left[i], self.rel_g0[i], self.serial[i] = -1, 1.0, self._serial

    def note_off(self, key_id: int) -> None:
        for i in np.nonzero(self.active & (self.key == key_id))[0]:
            self._release(int(i), self.p.damper_release)

    def handle(self, ev: Event) -> None:
        """イベントを反映する。音を変えるのは pluck と damper_touch だけ(damper_lift と pass_down は何もしない)。"""
        if ev.kind == EventKind.PLUCK:
            self.note_on(ev.key_id)
        elif ev.kind == EventKind.DAMPER_TOUCH:
            self.note_off(ev.key_id)

    @property
    def n_active(self) -> int:
        return int(self.active.sum())

    # ------------------------------------------------------------------ 合成
    def render(self, n: int) -> np.ndarray:
        """次の n フレームを返す(float32、モノラル)。"""
        if len(self._ramp) != n:
            self._ramp = np.arange(n, dtype=float)
        out = np.zeros(n)
        r = self._ramp
        for i in np.nonzero(self.active)[0]:
            t = self.age[i] + r                                   # 鳴り始めからのフレーム
            # 倍音 × フレームの表(倍音 4 本 × n)。各倍音 = 振幅 · e^(−k t) · sin(ω t)
            y = (self._a[:, None] * np.exp(-self._k[:, None] * t) * np.sin(self._w[:, None] * t)).sum(axis=0)
            y *= np.minimum(1.0, (t + 1) / self._att)             # 立ち上がり
            if self.rel_left[i] >= 0:
                left = self.rel_left[i] - r                        # 消し終わるまでの残り
                y *= self.rel_g0[i] * np.clip(left, 0, None) / self.rel_len[i]
                self.rel_left[i] -= n
                if self.rel_left[i] <= 0:
                    self.active[i] = False
            out += y
            self.age[i] += n
            if self.age[i] > self._max_age:
                self.active[i] = False
        return np.clip(out, -1.0, 1.0).astype(np.float32)


def render_offline(events: list[Event], fs: float, duration: float, params: VoiceParams) -> np.ndarray:
    """イベントを t_sim の位置(フレーム単位)で反映しながら、全体を合成する(テスト用。デバイスを使わない)。

    リアルタイムではイベントはコールバックの先頭(ブロック単位)で反映されるが、ここはフレーム単位で正確に置く。
    """
    syn = ToySynth(fs, params)
    total = int(round(duration * fs))
    out = np.zeros(total, np.float32)
    pos = 0
    for ev in sorted(events, key=lambda e: e.t_sim):
        at = min(total, max(pos, int(round(ev.t_sim * fs))))
        if at > pos:
            out[pos:at] = syn.render(at - pos)
            pos = at
        syn.handle(ev)
    if total > pos:
        out[pos:] = syn.render(total - pos)
    return out
