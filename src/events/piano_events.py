"""P6: ピアノのイベント層(鍵ごとの状態機械)。物理の 1 ステップ分の値(PianoSample)からイベントを作る。

形はハプシコードと同じ Event(src/events/types.py)。値は spec/piano/events.yaml、意味は docs/events.md。
二度打ちの主たる抑制は物理(P4a・P4b で 0)。ここは物理が不安定なときの安全網と、小さな跳ね返りの抑制。

  hammer_strike  物理の打弦(ハンマーの食い込みが 0 → 正)のうち、「ジャックがナックルの下に戻ってから」の最初の 1 回。
                 戻る前の打弦は捨てて数える(rejected)。data: velocity(当たる直前の打点の速さ [m/s]。P2 の検出のまま)、
                 contact_pos(弦の上の打点。spec の値)
  damper_lift    触れていた頭が lift_separation 以上 弦から離れた(弦に戻ったときの跳ね返りでは出さない)
  damper_touch   頭が弦に触れた(食い込み > 0)。離れている状態からだけ
  key_bottom / key_rest   フェルトの縮みが 0 以下 → 正。いったん当たったら rearm_separation 以上離れるまで出さない
  pedal_down / pedal_up   入力(ペダル)から。pedal() で渡す
  backcheck / damper_stop 機構音の候補。ログ(events)にだけ残し、sink(音声)には送らない

ハプシコードの検出(src/events/detector.py の KeyEventDetector)は爪・ジャックの状態機械を持つので、ピアノは別のクラスにした。
受け渡しの形(sink に Event を渡す、events に残す、count)は同じ。P1 の PianoKeyContacts(piano_key_events.py)はこれに取り込んだ。
"""
from __future__ import annotations

import math
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from src.physics.key import PROJECT_ROOT
from src.physics.units import load_spec

from .types import Event, EventKind

EVENTS_SPEC = PROJECT_ROOT / "spec" / "piano" / "events.yaml"
CONTACTS = (("key_felt", EventKind.KEY_BOTTOM), ("back_felt", EventKind.KEY_REST))
LOG_ONLY = (EventKind.BACKCHECK, EventKind.DAMPER_STOP)   # 音声に送らない種類

REJECT_JACK_NOT_HOME = "jack_not_home"   # 捨てた hammer_strike の理由


@dataclass(frozen=True)
class PianoEventParams:
    jack_home_deg: float = 0.5
    contact_pos: float = 0.12
    rearm_separation: float = 0.5e-3   # [m]
    lift_separation: float = 0.3e-3    # [m]


def load_piano_event_params(path: str | Path = EVENTS_SPEC) -> PianoEventParams:
    si, _ = load_spec(path)
    return PianoEventParams(jack_home_deg=math.degrees(si["hammer"]["jack_home"]),   # spec は deg → rad に変換されるので戻す
                            contact_pos=si["hammer"]["contact_pos"],
                            rearm_separation=si["contacts"]["rearm_separation"],
                            lift_separation=si["damper"]["lift_separation"])


class PianoKeyEventDetector:
    """鍵 1 本の状態機械。毎ステップ update(t_sim, smp) を呼ぶ(smp = PianoAction.event_sample())。"""

    def __init__(self, key_id: int = 0, string_id: int = 0, sink: Callable[[Event], None] | None = None,
                 params: PianoEventParams | None = None, clock: Callable[[], float] = time.perf_counter):
        self.key_id, self.string_id = key_id, string_id
        self.sink = sink
        self.p = params or load_piano_event_params()
        self.clock = clock
        self.events: list[Event] = []
        self.rejected: Counter[str] = Counter()
        self.rejected_log: list[tuple[float, str, float]] = []   # (t_sim, 理由, 速さ)
        self.strike_armed = True          # 次の hammer_strike を出してよい(起動時・R のあとはジャックが戻っている)
        self.damper_on: bool | None = None   # None = 最初の update で読む(起動時にイベントを出さない)
        self.contact_armed: dict[str, bool | None] = {name: None for name, _ in CONTACTS}
        self.stop_on = False

    # ------------------------------------------------------------------
    def _emit(self, kind: EventKind, t_sim: float, **data) -> Event:
        ev = Event(kind, t_sim, self.clock(), self.key_id, self.string_id, data)
        self.events.append(ev)
        if self.sink is not None and kind not in LOG_ONLY:
            self.sink(ev)
        return ev

    def update(self, t_sim: float, smp) -> list[Event]:
        out: list[Event] = []
        p = self.p
        # --- ダンパー(状態の切り替え。離れるのは lift_separation 以上離れたときだけ = 跳ね返りを無視する)
        pen = smp.damper_pen
        if pen is not None:
            if self.damper_on is None:
                self.damper_on = pen > 0
            elif self.damper_on and pen < -p.lift_separation:
                self.damper_on = False
                out.append(self._emit(EventKind.DAMPER_LIFT, t_sim))
            elif not self.damper_on and pen > 0:
                self.damper_on = True
                out.append(self._emit(EventKind.DAMPER_TOUCH, t_sim))
        # --- ハンマー: ジャックがナックルの下に戻ったら、次の打弦を許す
        if not self.strike_armed and smp.on_jack and smp.jack_rot_deg is not None \
                and abs(smp.jack_rot_deg) < p.jack_home_deg:
            self.strike_armed = True
        s = smp.strike
        if s is not None:
            if self.strike_armed:
                self.strike_armed = False
                out.append(self._emit(EventKind.HAMMER_STRIKE, t_sim, velocity=s.speed, contact_pos=p.contact_pos))
            else:
                self.rejected[REJECT_JACK_NOT_HOME] += 1
                self.rejected_log.append((t_sim, REJECT_JACK_NOT_HOME, s.speed))
        # --- 鍵のフェルト(ハプシコードと同じ規則。離れのしきい値だけピアノの値)
        f = smp.felt
        for name, kind in CONTACTS:
            comp, rate = f[name + "_comp"], f[name + "_rate"]
            armed = self.contact_armed[name]
            if armed is None:
                self.contact_armed[name] = comp <= 0
            elif armed and comp > 0:
                self.contact_armed[name] = False
                out.append(self._emit(kind, t_sim, speed_mm_s=1e3 * max(0.0, rate)))
            elif not armed and comp < -p.rearm_separation:
                self.contact_armed[name] = True
        # --- ログだけの機構音の候補
        if smp.check is not None:
            c = smp.check
            out.append(self._emit(EventKind.BACKCHECK, t_sim, gap_mm=1e3 * c.check_gap,
                                  ms_after_strike=1e3 * (c.check_t - c.t)))
        if smp.damper_stop and not self.stop_on:
            out.append(self._emit(EventKind.DAMPER_STOP, t_sim))
        self.stop_on = smp.damper_stop
        return out

    def pedal(self, t_sim: float, down: bool) -> Event:
        """ペダルを踏んだ / 離した(状態が変わったときだけ呼ぶ)。"""
        return self._emit(EventKind.PEDAL_DOWN if down else EventKind.PEDAL_UP, t_sim)

    def reset(self) -> None:
        """休止位置に戻したとき(GUI の R)。接触とダンパーは次の update で読み直す。
        ダンパーは「離れている」とみなしておく: 戻した直後に触れていれば damper_touch が出て、音が止まる(ハプシコードと同じ)。"""
        self.strike_armed = True
        self.damper_on = False if self.damper_on is not None else None
        self.contact_armed = {name: None for name, _ in CONTACTS}
        self.stop_on = False

    def count(self, kind: EventKind, t0: float = float("-inf"), t1: float = float("inf")) -> int:
        return sum(1 for e in self.events if e.kind == kind and t0 <= e.t_sim < t1)

    @property
    def n_rejected(self) -> int:
        return sum(self.rejected.values())


class PianoEventLayer:
    """鍵ごとの検出器の束(P6 は 1 鍵。P7 で 13 鍵にする。ハプシコードの KeyboardEventLayer と同じ形)。"""

    def __init__(self, n_keys: int = 1, sink: Callable[[Event], None] | None = None,
                 params: PianoEventParams | None = None, clock: Callable[[], float] = time.perf_counter):
        params = params or load_piano_event_params()
        # string_id: 物理の弦は 1 鍵 1 本なので、鍵 k の弦 = k。音側で 1 音に複数の弦を持つのは PA2(同じイベントで全部の弦を鳴らす)
        self.detectors = [PianoKeyEventDetector(k, k, sink, params, clock) for k in range(n_keys)]

    def update(self, t_sim: float, samples: list) -> list[Event]:
        out: list[Event] = []
        for det, smp in zip(self.detectors, samples):
            out += det.update(t_sim, smp)
        return out

    def pedal(self, t_sim: float, down: bool) -> None:
        # ペダルは全部の鍵に効く。イベントは鍵 0 の検出器から 1 回だけ出す(音側はペダルの状態を使わない。ダンパーのイベントで鳴り方が決まる)
        self.detectors[0].pedal(t_sim, down)

    def reset(self) -> None:
        for d in self.detectors:
            d.reset()

    @property
    def events(self) -> list[Event]:
        return sorted((e for d in self.detectors for e in d.events), key=lambda e: e.t_sim)

    def count(self, kind: EventKind, key: int | None = None, t0: float = float("-inf"), t1: float = float("inf")) -> int:
        dets = self.detectors if key is None else [self.detectors[key]]
        return sum(d.count(kind, t0, t1) for d in dets)

    @property
    def n_rejected(self) -> int:
        return sum(d.n_rejected for d in self.detectors)
