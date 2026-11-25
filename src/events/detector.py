"""H5: 物理の状態の変化からイベントを作る(鍵ごとの状態機械)。

毎ステップ update(t_sim, smp) を呼ぶ。smp は KeyJackAssembly.event_sample()(または sample())の戻り値。
  ダンパー: 弦との接触の有無の「変化」だけを見る(触れている → 離れた = damper_lift、逆 = damper_touch)。
  爪:       H3〜H4 の PlectrumMonitor(接触の区間と「弦の反対側へ出たか」)をそのまま使う。

安全網(CLAUDE.md: 主たる抑制は物理のタング。ここは物理が不安定なときの保険):
  pluck は次の 3 つがそろったときだけ出す。そろわない pluck は捨てて、理由ごとに数える。
    1. damper_lift のあと(ダンパーが弦から離れている)
    2. ジャックが上昇中(接触が切れたときのジャックの速度 > rise_vel_min)
    3. この damper_lift のあと、まだ pluck を出していない(重複を防ぐ。次の damper_lift で再び許可)

A4: 機構の接触(key_bottom / jack_rail / key_rest)。フェルトの縮みが「0 以下 → 正」に変わったステップで出す。
  data: speed_mm_s(そのステップの縮む向きの速さ [mm/s])。安全網はない(音の大きさは速さで決まるので、
  遅い接触は小さく鳴るだけ)。境目で縮みが 0 の前後を行き来して何度も出ないよう、いったん当たったら
  REARM_M(0.02 mm)以上離れるまで次を出さない。
"""
from __future__ import annotations

import time
from collections import Counter
from typing import Callable

from src.physics.plectrum import PlectrumMonitor

from .types import Event, EventKind

# 捨てた pluck の理由
REJECT_NOT_LIFTED = "damper_not_lifted"
REJECT_NOT_RISING = "jack_not_rising"
REJECT_DUPLICATE = "duplicate"


REARM_M = 2e-5     # 接触イベントを再び許可する離れの量 [m]
# (縮みの名前, イベント)。名前は KeyJackAssembly.felt_fields の項目(*_comp, *_rate)
CONTACTS = (("key_felt", EventKind.KEY_BOTTOM), ("rail_felt", EventKind.JACK_RAIL), ("back_felt", EventKind.KEY_REST))


class KeyEventDetector:
    def __init__(self, key_id: int = 0, string_id: int = 0, sink: Callable[[Event], None] | None = None,
                 rise_vel_min: float = 0.0, clock: Callable[[], float] = time.perf_counter):
        """sink: イベントを渡す先(queue.SimpleQueue.put など)。None なら返すだけ。
        rise_vel_min: 「上昇中」とみなすジャックの速度の下限 [m/s]。0 = 上向きならよい(仮置き)。"""
        self.key_id, self.string_id = key_id, string_id
        self.sink = sink
        self.rise_vel_min = rise_vel_min
        self.clock = clock
        self.mon = PlectrumMonitor()
        self.damper_touching: bool | None = None  # 最初の update で現在の状態を読んで決める(起動時にイベントを出さない)
        self.plucked_since_lift = False
        self.events: list[Event] = []      # 出したイベント(記録用。GUI の表示とテストで数える)
        self.rejected: Counter[str] = Counter()  # 捨てた pluck の数(理由ごと)
        self.rejected_log: list[tuple[float, str]] = []  # (t_sim, 理由)。打鍵ごとの切り分け用
        # 爪が弦の上にいる(上りで弦を越えたあと、下りでまだ通過していない)。この間に押しても弾けない(連打の限界)
        self.plectrum_above = False
        # A4: 接触ごとの状態。None = 最初の update で読む(起動時・休止時に当たっているものはイベントにしない)
        self.contact_armed: dict[str, bool | None] = {name: None for name, _ in CONTACTS}

    # ------------------------------------------------------------------
    def _emit(self, kind: EventKind, t_sim: float, **data) -> Event:
        ev = Event(kind, t_sim, self.clock(), self.key_id, self.string_id, data)
        self.events.append(ev)
        if self.sink is not None:
            self.sink(ev)
        return ev

    def update(self, t_sim: float, smp) -> list[Event]:
        """このステップで出たイベントを返す(ふつうは 0 個、まれに 1 個)。"""
        out: list[Event] = []
        touching = bool(smp.ds_contact)
        if self.damper_touching is None:
            self.damper_touching = touching
        elif touching != self.damper_touching:
            # 状態が変わったときだけ出す(同じイベントが続けて出ない)
            self.damper_touching = touching
            if touching:
                out.append(self._emit(EventKind.DAMPER_TOUCH, t_sim, jack_rise=smp.jack_rise, jack_vel=smp.jack_vel))
            else:
                self.plucked_since_lift = False   # 新しい打鍵: pluck を 1 回だけ許可する
                out.append(self._emit(EventKind.DAMPER_LIFT, t_sim, jack_rise=smp.jack_rise, jack_vel=smp.jack_vel))

        for name, kind in CONTACTS:
            comp, rate = getattr(smp, name + "_comp", None), getattr(smp, name + "_rate", None)
            if comp is None or rate is None:      # 縮みの速さがない標本(sample() の Sample など)では出さない
                continue
            armed = self.contact_armed[name]
            if armed is None:
                self.contact_armed[name] = comp <= 0
            elif armed and comp > 0:
                self.contact_armed[name] = False
                out.append(self._emit(kind, t_sim, speed_mm_s=1e3 * max(0.0, rate)))
            elif not armed and comp < -REARM_M:
                self.contact_armed[name] = True

        pe = self.mon.update(t_sim, smp)
        if pe is not None and pe.name == "pluck":
            self.plectrum_above = True   # 捨てるかどうかに関係なく、物の上では爪は弦の上に出た
            reason = (REJECT_NOT_LIFTED if self.damper_touching
                      else REJECT_NOT_RISING if not pe.jack_vel > self.rise_vel_min
                      else REJECT_DUPLICATE if self.plucked_since_lift else None)
            if reason is not None:
                self.rejected[reason] += 1
                self.rejected_log.append((pe.t, reason))
            else:
                self.plucked_since_lift = True
                # t_sim は接触が切れた時刻(弦が実際に放された瞬間)。反対側へ出たと分かったのが後のステップでも、こちらを使う
                out.append(self._emit(EventKind.PLUCK, pe.t, t_detect_sim=t_sim, release_speed=pe.jack_vel,
                                      max_force=pe.max_force, max_plectrum_angle=pe.max_angle,
                                      front_dip=pe.front_dip, pluck_pos=None))
        elif pe is not None and pe.name == "pass_down":
            self.plectrum_above = False
            out.append(self._emit(EventKind.PASS_DOWN, pe.t, t_detect_sim=t_sim, max_force=pe.max_force))
        return out

    def reset(self) -> None:
        """物体を休止位置に戻したとき(GUI の R)。接触中の区間を捨て、ダンパーの状態は次の update で読み直す。"""
        self.mon.reset()
        self.plectrum_above = False
        # 戻した直後にダンパーが触れていれば、次の update で damper_touch が出て音が止まる(touching を「離れている」とみなしておく)
        self.damper_touching = False
        self.contact_armed = {name: None for name, _ in CONTACTS}

    def count(self, kind: EventKind) -> int:
        return sum(1 for e in self.events if e.kind == kind)

    @property
    def n_rejected(self) -> int:
        return sum(self.rejected.values())
