"""A4: 機構音(鍵・ジャックがフェルトに当たる「ゴトッ」と、爪が弦を外れる「カチッ」)。仕様: spec/audio/waveguide_string.yaml の mechanism。

物理のイベントで鳴らす:
  key_bottom(鍵の前端が最下点のフェルト)/ jack_rail(ジャックの頭がレールのフェルト)/ key_rest(鍵の後端がバックタッチ)
    … 当たる速さ speed_mm_s で音量を変える(弦の音と違い、強く押すほど大きい)
  pluck(爪が弦を外れた)… カチッ。速さの情報はないので一定の音量

1 つの音の形: 「フェルトに当たる力のパルス(半周期の正弦、長さ contact_s)」で、減衰する共鳴(機構と胴の低い固有振動。
  周波数・T60・強さ)をいくつか鳴らした音 + 短い帯域雑音(木が当たる「コツ」)。
  なぜこの形か: 参照音の発音直後の 1 kHz 未満・倍音の外の成分(tests/diag_a4.py〔C1 で削除。Git の履歴に残る〕)は、125〜250 Hz が最も強く、
  ピークから −20 dB まで 150〜200 ms。短い雑音だけでは低い「ゴトッ」の長さが出ないので、減衰する共鳴で作る。
  フェルトの接触は数 ms の柔らかい当たりなので、力のパルスが高い周波数を落とす(長いほど鈍い音)。

音量: gain = 10^(level_db/20) · rms · (speed / ref_speed)^speed_exp(上限 max_gain)· 10^(strength_db/20)。
  rms は弦の音量の基準(spec の pluck.rms_coef)。速さに比例(exp = 1)は線形のばね + 減衰のフェルトなら
  当たる力のピークが速さに比例する、という仮定(assumed)。
鍵ごとの違い: 共鳴の周波数を鍵ごとに ±key_spread ずらす(13 鍵が全く同じ音にならないように。種は MIDI 番号)。

計算: 起動時に、鍵 × 種類ごとの音の形(長さ ir_len_s)を作っておき、イベントでそれを読み出して足すだけ。
  音声コールバックの中では配列の足し算だけ(フィルタ設計・乱数なし)。
出力は WaveguideSynth.body_sources から、弦と同じバッファに足されて響板を通る。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, sosfilt

from src.events.types import Event, EventKind

KIND_OF_EVENT = {EventKind.KEY_BOTTOM: "key_bottom", EventKind.JACK_RAIL: "jack_rail",
                 EventKind.KEY_REST: "key_rest", EventKind.PLUCK: "pluck_click"}
MAX_VOICES = 48      # 同時に鳴らす機構音の上限(13 鍵 × 3〜4 種類。超えたら古いものから捨てる)


@dataclass(frozen=True)
class MechSound:
    level_db: float                       # 基準の速さでの、形の最大値(弦の rms に対する dB)
    speed_dependent: bool = True
    contact_s: float = 0.002              # 当たる力のパルスの長さ
    modes_hz: tuple[float, ...] = ()
    T60_s: tuple[float, ...] = ()
    amps_db: tuple[float, ...] = ()
    noise_db: float = -120.0              # 雑音の強さ(共鳴の部分の最大値に対する dB)
    noise_lo_hz: float = 500.0
    noise_hi_hz: float = 3000.0
    noise_decay_s: float = 0.005


@dataclass(frozen=True)
class MechanismParams:
    enabled: bool = False
    strength_db: float = 0.0              # 聞き比べ用(弱め = −6 dB)。spec には書かない
    ref_speed: float = 0.4                # [m/s] この速さで level_db
    speed_exp: float = 1.0
    max_gain: float = 4.0
    key_spread: float = 0.04
    seed: int = 4
    ir_len_s: float = 0.5
    sounds: tuple[tuple[str, MechSound], ...] = ()


def mech_params_from_spec(mc: dict) -> MechanismParams:
    """spec の mechanism(SI に変換済み)→ MechanismParams。ピアノの spec/audio/piano.yaml の mechanism を読む。
    C2: src/audio/piano_temp.py(P6 の仮の音。削除)から移した。中身は変えていない。"""
    snd = tuple((name, MechSound(level_db=d["level"], speed_dependent=bool(d["speed_dependent"]), contact_s=d["contact"],
                                 modes_hz=tuple(d["modes"]), T60_s=tuple(d["T60"]), amps_db=tuple(d["amps"]),
                                 noise_db=d["noise"], noise_lo_hz=d["noise_low"], noise_hi_hz=d["noise_high"],
                                 noise_decay_s=d["noise_decay"]))
                for name, d in mc["sounds"].items())
    return MechanismParams(enabled=bool(mc["enabled"]), ref_speed=mc["ref_speed"], speed_exp=mc["speed_exponent"],
                           max_gain=mc["max_gain"], key_spread=mc["key_spread"], seed=int(mc["seed"]),
                           ir_len_s=mc["shape_length"], sounds=snd)


def mech_shape(fs: float, s: MechSound, rng: np.random.Generator, spread: float, length_s: float) -> np.ndarray:
    """1 つの音の形(最大値が 10^(level_db/20) になるように)。"""
    n = int(length_s * fs)
    t = np.arange(n) / fs
    y = np.zeros(n)
    for f, T, a in zip(s.modes_hz, s.T60_s, s.amps_db):
        f = f * (1.0 + spread * rng.uniform(-1, 1))
        y += 10 ** (a / 20) * np.exp(-6.907755 * t / T) * np.sin(2 * math.pi * f * t + rng.uniform(0, 2 * math.pi))
    nc = max(1, int(round(s.contact_s * fs)))
    pulse = np.sin(math.pi * (np.arange(nc) + 0.5) / nc)       # 当たる力(半周期の正弦)。長いほど高い周波数が落ちる
    y = np.convolve(y, pulse / pulse.sum())[:n]
    if np.abs(y).max() > 0:
        y /= np.abs(y).max()
    if s.noise_db > -100:
        sos = butter(2, [s.noise_lo_hz, min(s.noise_hi_hz, 0.45 * fs)], btype="band", fs=fs, output="sos")
        nz = sosfilt(sos, rng.standard_normal(n))
        env = np.exp(-t / s.noise_decay_s) * np.minimum(1.0, t / 0.0005)
        nz *= env
        nz /= np.abs(nz).max()
        y += 10 ** (s.noise_db / 20) * nz
    y *= 10 ** (s.level_db / 20) / max(np.abs(y).max(), 1e-12)
    # 末尾の聞こえない部分を切る(読み出しを短くする)
    keep = np.nonzero(np.abs(y) > 1e-4 * np.abs(y).max())[0]
    return y[: keep[-1] + 1] if len(keep) else y[:1]


class MechanismSource:
    """機構音。handle(ev) でイベントを受け、render_into(buf) で buf に足す(WaveguideSynth.body_sources の形)。"""

    def __init__(self, fs: float, p: MechanismParams, n_keys: int, lowest_midi: int, rms: float):
        self.p = p
        self.n_keys = n_keys
        self.shapes: dict[tuple[str, int], np.ndarray] = {}
        for k in range(n_keys):
            rng = np.random.default_rng([p.seed, lowest_midi + k])
            for name, s in p.sounds:
                self.shapes[(name, k)] = rms * mech_shape(fs, s, rng, p.key_spread, p.ir_len_s)
        self.speed_dep = {name: s.speed_dependent for name, s in p.sounds}
        self.voices: list[list] = []    # [形, 読み出し位置, 倍率]
        self.strength = 10 ** (p.strength_db / 20)

    def gain_for(self, name: str, speed: float | None) -> float:
        if not self.speed_dep[name]:
            return self.strength
        if speed is None:
            return 0.0
        return self.strength * min(self.p.max_gain, (max(0.0, speed) / self.p.ref_speed) ** self.p.speed_exp)

    def handle(self, ev: Event) -> None:
        name = KIND_OF_EVENT.get(ev.kind)
        if name is None or name not in self.speed_dep or not 0 <= ev.key_id < self.n_keys:
            return
        sp = ev.data.get("speed_mm_s")
        g = self.gain_for(name, None if sp is None else sp * 1e-3)
        if g <= 0:
            return
        if len(self.voices) >= MAX_VOICES:
            self.voices.pop(0)
        self.voices.append([self.shapes[(name, ev.key_id)], 0, g])

    def render_into(self, buf: np.ndarray) -> None:
        n = len(buf)
        alive = []
        for v in self.voices:
            shape, pos, g = v
            m = min(n, len(shape) - pos)
            buf[:m] += g * shape[pos:pos + m]
            v[1] = pos + m
            if v[1] < len(shape):
                alive.append(v)
        self.voices = alive
