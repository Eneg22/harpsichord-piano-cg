"""H6: 13 鍵のイベント層。鍵ごとに KeyEventDetector(H5 の状態機械)を 1 つずつ持つ。

鍵 k の検出器には鍵 k の物理の値だけを渡すので、イベントの key_id は必ずその鍵の番号になる。
string_id: 弦の番号。物理の弦は 1 鍵 1 本(8')なので、鍵 k の弦 = 弦 k。
  音の 4' は同じイベントで音側が鳴らす(物理の 4' のジャックは作らない)。
音側(src/audio/waveguide.py)は key_id k を「C4 + k 半音」の弦として鳴らす(H5 の時点で 13 本を用意済み)。
"""
from __future__ import annotations

import time
from typing import Callable

from .detector import KeyEventDetector
from .types import Event, EventKind


class KeyboardEventLayer:
    def __init__(self, n_keys: int, sink: Callable[[Event], None] | None = None,
                 clock: Callable[[], float] = time.perf_counter):
        self.detectors = [KeyEventDetector(key_id=k, string_id=k, sink=sink, clock=clock) for k in range(n_keys)]

    def update(self, t_sim: float, samples: list) -> list[Event]:
        """samples[k] = 鍵 k の event_sample()。このステップで出たイベントを返す。"""
        out: list[Event] = []
        for det, smp in zip(self.detectors, samples):
            out += det.update(t_sim, smp)
        return out

    def reset(self) -> None:
        for d in self.detectors:
            d.reset()

    @property
    def events(self) -> list[Event]:
        """全部の鍵のイベント(時刻順)。"""
        return sorted((e for d in self.detectors for e in d.events), key=lambda e: e.t_sim)

    def count(self, kind: EventKind, key: int | None = None) -> int:
        dets = self.detectors if key is None else [self.detectors[key]]
        return sum(d.count(kind) for d in dets)

    @property
    def n_rejected(self) -> int:
        return sum(d.n_rejected for d in self.detectors)
