"""PA4: 打弦の雑音(ハンマーが弦に当たった瞬間の「コツッ」)。仕様: spec/audio/piano.yaml の strike_noise。

なぜこの形か:
  録音(PA0)の打弦直後 20 ms の「倍音以外の部分」は、500 Hz のオクターブ帯が最も強く、そこから高い方へ下がる
  (C4 v8: 1 kHz −10、2 kHz −16、4 kHz −27、8 kHz −40 dB)。全体に対する比は強さによらず −9〜−12 dB。
  ハンマーの力(接触 約 2 ms の滑らかなパルス)で共鳴を鳴らすだけでは、力のスペクトルが 1 kHz より上で急に落ちるため
  2 kHz 以上が録音より 10 dB 以上足りない(PA4 で確かめた)。実物の雑音には、ハンマーの芯・シャンク・フレームなど
  フェルトより硬い部分の音も入っていると考えられる(断定しない)。そこで、オクターブ帯ごとの「短く減衰する帯域雑音」の和にした。

形: 帯 b(中心 fc_b、幅 1 オクターブの 2 次 Butterworth)の雑音 × 包絡(立ち上がり attack_s の直線、T60_b で減衰)× 10^(g_b/20)。
  帯を「低い組(< hf_split_hz)」と「高い組」に分けて別に持つ(高い組は強く打つほど大きくする。下の音量)。
  全体を「はじめの 20 ms の RMS = 1」にそろえてから level_db を掛ける(帯の高さ g_b は形だけを決める)。
  雑音の種は鍵ごとに違う(13 鍵が同じ音にならないように)。録音の波形は使わない(測定専用)。

音量: gain_low = 10^(level_db/20)·rms·min(max_gain, (v/v_ref)^speed_exp)、gain_high = gain_low·(v/v_ref)^hf_extra_exp
  rms は弦の音量の基準(C4 を v_ref で打った 1 周期の RMS。UnisonSynth.ref_rms)。
  speed_exp: 弦の音のはじめの 20 ms の大きさが、打弦の速さの約 1.1 乗で増える(PA4 で測った。C4 1.07、F#4 1.11、C5 1.15)
  → 雑音も同じ指数にすると、全体に対する比が強さによらずほぼ一定になる(録音の性質)。
  hf_extra_exp: 録音は強いほど 2 kHz 以上が増える(C4 v8 → v16 で 4 kHz 帯 +12 dB、2 kHz 帯 +3 dB)。

計算: 起動時に鍵ごとの形を作っておき、hammer_strike で読み出して足すだけ(A4 の機構音 src/audio/mechanism.py と同じ)。
  出力は UnisonSynth.board_sources から、弦と同じバッファに足されて響板(PA3)を通る。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, sosfilt

from src.events.types import Event, EventKind

MAX_VOICES = 32          # 同時に鳴らす雑音の上限(1 つは 0.1 s 程度で消える。超えたら古いものから捨てる)
NORM_WIN_S = 0.020       # 形の大きさをそろえる区間(PA0 で雑音を測る長さと同じ)


@dataclass(frozen=True)
class StrikeNoiseParams:
    enabled: bool = False
    bands_hz: tuple[float, ...] = ()       # オクターブ帯の中心
    gains_db: tuple[float, ...] = ()       # 帯ごとの高さ(形だけ。全体は level_db)
    T60_s: tuple[float, ...] = ()          # 帯ごとの減衰
    attack_s: float = 0.0003
    hf_split_hz: float = 1414.0            # これ以上の帯を「高い組」にする
    level_db: float = -20.0                # v_ref での、はじめの 20 ms の RMS(弦の rms に対する dB)
    v_ref: float = 2.0                     # [m/s]
    speed_exp: float = 1.1
    hf_extra_exp: float = 0.0
    max_gain: float = 4.0
    seed: int = 11
    length_s: float = 0.25


def noise_shapes(fs: float, p: StrikeNoiseParams, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """1 つの鍵の形(低い組, 高い組)。2 つの和のはじめの 20 ms の RMS が 1。"""
    n = int(p.length_s * fs)
    t = np.arange(n) / fs
    ramp = np.minimum(1.0, (t + 0.5 / fs) / max(p.attack_s, 1.0 / fs))
    lo, hi = np.zeros(n), np.zeros(n)
    nw = int(NORM_WIN_S * fs)
    for fc, g, T in zip(p.bands_hz, p.gains_db, p.T60_s):
        f1, f2 = fc / math.sqrt(2.0), min(fc * math.sqrt(2.0), 0.45 * fs)
        if f1 >= f2:
            continue
        sos = butter(2, [f1, f2], btype="band", fs=fs, output="sos")
        # 先に雑音を流しておく(フィルタの立ち上がりを捨てる)→ 包絡を掛ける(立ち上がりの鋭さは包絡で決める)
        nz = sosfilt(sos, rng.standard_normal(n + 2048))[2048:]
        y = nz * ramp * np.exp(-6.907755 * t / T)
        y *= 10.0 ** (g / 20.0) / max(np.sqrt(np.mean(y[:nw] ** 2)), 1e-30)   # 帯ごとに「はじめの 20 ms の RMS」をそろえる
        if fc >= p.hf_split_hz:
            hi += y
        else:
            lo += y
    s = max(np.sqrt(np.mean((lo + hi)[:nw] ** 2)), 1e-30)
    lo, hi = lo / s, hi / s
    # 末尾の聞こえない部分を切る(−80 dB)
    a = np.abs(lo) + np.abs(hi)
    keep = np.nonzero(a > 1e-4 * a.max())[0]
    m = keep[-1] + 1 if len(keep) else 1
    return lo[:m].copy(), hi[:m].copy()


class StrikeNoiseSource:
    """打弦の雑音。handle(ev) で hammer_strike を受け、render_into(buf) で buf に足す(UnisonSynth.board_sources の形)。"""

    def __init__(self, fs: float, p: StrikeNoiseParams, n_keys: int, lowest_midi: int, rms: float):
        self.p = p
        self.n_keys = n_keys
        self.shapes = []
        for k in range(n_keys):
            lo, hi = noise_shapes(fs, p, np.random.default_rng([p.seed, lowest_midi + k]))
            self.shapes.append((rms * lo, rms * hi))
        self.level = 10.0 ** (p.level_db / 20.0)
        self.voices: list[list] = []     # [低い組, 高い組, 読み出し位置, 倍率(低), 倍率(高)]

    def gains_for(self, v: float) -> tuple[float, float]:
        r = max(0.0, v) / self.p.v_ref
        gl = self.level * min(self.p.max_gain, r ** self.p.speed_exp)
        return gl, gl * r ** self.p.hf_extra_exp

    def handle(self, ev: Event) -> None:
        if ev.kind != EventKind.HAMMER_STRIKE or not 0 <= ev.key_id < self.n_keys:
            return
        v = float(ev.data.get("velocity", 0.0))
        if v <= 0:
            return
        gl, gh = self.gains_for(v)
        if len(self.voices) >= MAX_VOICES:
            self.voices.pop(0)
        lo, hi = self.shapes[ev.key_id]
        self.voices.append([lo, hi, 0, gl, gh])

    def render_into(self, buf: np.ndarray) -> None:
        n = len(buf)
        alive = []
        for v in self.voices:
            lo, hi, pos, gl, gh = v
            m = min(n, len(lo) - pos)
            buf[:m] += gl * lo[pos:pos + m] + gh * hi[pos:pos + m]
            v[2] = pos + m
            if v[2] < len(lo):
                alive.append(v)
        self.voices = alive
