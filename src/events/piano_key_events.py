"""P1: ピアノの鍵の機構の接触イベント(key_bottom / key_rest)。P1 ではログに残すだけで、音は出さない。

規則はハプシコード(src/events/detector.py の A4 の部分)と同じ:
  フェルトの縮みが「0 以下 → 正」に変わったステップで出す。data = speed_mm_s(縮む向きの速さ)。
  いったん当たったら REARM_M(0.02 mm)以上離れるまで次を出さない。起動直後(と R)の 1 回目は状態を読むだけ。
ハプシコードの KeyEventDetector は爪とダンパーの状態機械を含むので、ピアノでは接触の部分だけをここに持つ。
P6(hammer_strike など)でピアノのイベント層を作るときに、この中身を取り込む。
"""
from __future__ import annotations

import time
from typing import Callable

from .detector import REARM_M
from .types import Event, EventKind

# (PianoKey.felt_fields の名前, イベント)
PIANO_CONTACTS = (("key_felt", EventKind.KEY_BOTTOM), ("back_felt", EventKind.KEY_REST))


class PianoKeyContacts:
    def __init__(self, key_id: int = 0, sink: Callable[[Event], None] | None = None,
                 clock: Callable[[], float] = time.perf_counter):
        self.key_id = key_id
        self.sink = sink
        self.clock = clock
        self.events: list[Event] = []
        self.armed: dict[str, bool | None] = {name: None for name, _ in PIANO_CONTACTS}

    def update(self, t_sim: float, fields: dict[str, float]) -> list[Event]:
        out: list[Event] = []
        for name, kind in PIANO_CONTACTS:
            comp, rate = fields[name + "_comp"], fields[name + "_rate"]
            armed = self.armed[name]
            if armed is None:
                self.armed[name] = comp <= 0
            elif armed and comp > 0:
                self.armed[name] = False
                ev = Event(kind, t_sim, self.clock(), self.key_id, 0, dict(speed_mm_s=1e3 * max(0.0, rate)))
                self.events.append(ev)
                if self.sink is not None:
                    self.sink(ev)
                out.append(ev)
            elif not armed and comp < -REARM_M:
                self.armed[name] = True
        return out

    def reset(self) -> None:
        self.armed = {name: None for name, _ in PIANO_CONTACTS}

    def count(self, kind: EventKind) -> int:
        return sum(1 for e in self.events if e.kind == kind)
