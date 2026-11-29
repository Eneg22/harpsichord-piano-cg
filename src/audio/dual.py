"""K1: ハプシコードとピアノの音を 1 つの音声の出力にまとめる(演奏中に楽器を切り替えるため)。

なぜ 1 つの出力か: 楽器ごとに音声のプロセス(デバイス)を開くと、切り替えのたびに開き直しになり、鳴っている音が切れる・
  ぷつっと鳴る。1 つの出力の中に 2 つの音源を持ち、毎ブロック両方を合成して足す。切り替えても音源はそのまま鳴り続け、
  前の楽器の音は自然に(離した鍵のダンパーで、または減衰で)消える。
イベントの宛先: 2 つの楽器は同じ種類のイベント(damper_lift / damper_touch / key_bottom / key_rest)を使うので、
  物理のプロセスで Routed(楽器の名前, イベント)に包んで送る。音声のコールバックは今までと同じく handle(ev) を呼ぶだけ
  (AudioOutput は ev.kind / ev.t_sim / ev.t_wall を読むので、Routed はそれを中のイベントから返す)。
出力の段:
  ハプシコード: 弦 + 機構音 → 響板 → 全体の音量 → リミッター(K1。spec/audio/waveguide_string.yaml の output)
  ピアノ:       PA6 のまま(piano_human_v1 → 全体の音量 → リミッター)
  和: 2 つを足してから、先読みなしの安全のリミッター(上限は同じ −1 dBFS)を通す。片方だけが鳴っているときは、
      それぞれのリミッターで −1 dBFS 以下になっているので、何もしない(先読みなし = 遅れも足さない)。
      切り替えの直後に 2 つの音が重なって上限を超えたときだけ、その瞬間を下げる。
計算: 毎ブロック 2 つの音源を合成する(鳴っていない弦は止めてあるので軽い。響板のフィルタは毎回通す)。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from src.events.types import Event

from .limiter import Limiter, LimiterParams

HARPSICHORD = "harpsichord"
PIANO = "piano"
INSTRUMENTS = (HARPSICHORD, PIANO)


@dataclass(frozen=True, slots=True)
class Routed:
    """楽器の名前を付けたイベント。t = 物理のプロセスの共通の時刻 [s](オフラインの合成で並べるため。楽器ごとの
    シミュレーション時刻 ev.t_sim は、選んでいない間は止まるので、2 つの楽器で揃わない)。"""
    instrument: str
    ev: Event
    t: float = 0.0

    @property
    def kind(self):
        return self.ev.kind

    @property
    def t_sim(self) -> float:
        return self.ev.t_sim

    @property
    def t_wall(self) -> float:
        return self.ev.t_wall

    @property
    def key_id(self) -> int:
        return self.ev.key_id


@dataclass(frozen=True)
class DualParams:
    """音声のプロセスへ渡す値(pickle できる)。楽器ごとの音源のパラメータ + 和の安全のリミッター。"""
    harpsichord: object
    piano: object
    mix_limiter: LimiterParams = field(default_factory=lambda: LimiterParams(enabled=True, ceiling_db=-1.0,
                                                                             lookahead_s=0.0, release_s=0.2))


class DualSynth:
    """handle(ev) / render(n) / n_active(ほかの音源と同じ使い方)。"""

    def __init__(self, fs: float, params: DualParams):
        from .synths import make_synth
        self.fs = float(fs)
        self.p = params
        self.synths = {HARPSICHORD: make_synth(fs, params.harpsichord), PIANO: make_synth(fs, params.piano)}
        self._h, self._p = self.synths[HARPSICHORD], self.synths[PIANO]
        self.mix_limiter = Limiter(self.fs, params.mix_limiter)
        self._out = np.zeros(4096)
        self.n_unrouted = 0

    def handle(self, ev) -> None:
        if isinstance(ev, Routed):
            self.synths[ev.instrument].handle(ev.ev)
        else:
            self.n_unrouted += 1      # 宛先のないイベントは鳴らさない(数えるだけ)

    @property
    def n_active(self) -> int:
        return self._h.n_active + self._p.n_active

    def render(self, n: int) -> np.ndarray:
        if len(self._out) < n:
            self._out = np.zeros(n)
        out = self._out[:n]
        out[:] = self._h.render(n)
        out += self._p.render(n)
        self.mix_limiter.process(out)
        return np.clip(out, -1.0, 1.0).astype(np.float32)


def render_offline(events: list[Routed], fs: float, duration: float, params: DualParams,
                   synth_out: list | None = None) -> np.ndarray:
    """Routed の列を、共通の時刻 r.t のフレームに置いて合成する(テスト用。waveguide.render_offline と同じ置き方)。"""
    syn = DualSynth(fs, params)
    if synth_out is not None:
        synth_out.append(syn)
    total = int(round(duration * fs))
    out = np.zeros(total, np.float32)
    pos = 0
    for r in sorted(events, key=lambda r: r.t):
        at = min(total, max(pos, int(round(r.t * fs))))
        while at > pos:
            m = min(4096, at - pos)
            out[pos:pos + m] = syn.render(m)
            pos += m
        syn.handle(r)
    while total > pos:
        m = min(4096, total - pos)
        out[pos:pos + m] = syn.render(m)
        pos += m
    return out
