"""P1: ピアノの鍵の機構の接触イベント(key_bottom / key_rest)だけを数える(鍵 1 本の P1 のテスト、P4b のテスト用)。

規則はハプシコード(src/events/detector.py の A4 の部分)と同じ:
  フェルトの縮みが「0 以下 → 正」に変わったステップで出す。data = speed_mm_s(縮む向きの速さ)。
  いったん当たったら rearm(離れの量)以上離れるまで次を出さない。起動直後(と R)の 1 回目は状態を読むだけ。
P6: 中身はピアノのイベント層(src/events/piano_events.py。GUI はこちらを使う)に取り込んだ。離れの量はハプシコードの
  REARM_M(0.02 mm)から、ピアノの値(spec/piano/events.yaml の contacts.rearm_separation = 0.5 mm)に変えた
  (鍵の小さな跳ね返りで key_bottom / key_rest が 2 回出ていた。P4b の xfail。根拠は spec のコメント)。
"""
from __future__ import annotations

import time
from typing import Callable

from .types import Event, EventKind

# (PianoKey.felt_fields の名前, イベント)
PIANO_CONTACTS = (("key_felt", EventKind.KEY_BOTTOM), ("back_felt", EventKind.KEY_REST))


class PianoKeyContacts:
    def __init__(self, key_id: int = 0, sink: Callable[[Event], None] | None = None,
                 clock: Callable[[], float] = time.perf_counter, rearm: float | None = None):
        from .piano_events import load_piano_event_params
        self.rearm = load_piano_event_params().rearm_separation if rearm is None else rearm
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
            elif not armed and comp < -self.rearm:
                self.armed[name] = True
        return out

    def reset(self) -> None:
        self.armed = {name: None for name, _ in PIANO_CONTACTS}

    def count(self, kind: EventKind) -> int:
        return sum(1 for e in self.events if e.kind == kind)
