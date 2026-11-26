"""H5: イベントの型。物理(src/physics)→ イベント層(ここ)→ 音(src/audio)の受け渡しに使う。

意味・発生条件は docs/events.md。ここは「形」だけを決める(物理にも音にも依存しない)。
ピアノの hammer_strike も同じ Event に kind を足して差し込めるようにしてある(付加情報は data に入れる)。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class EventKind(str, Enum):
    # str を継承: CSV やログにそのまま "pluck" などと書けるようにするため
    DAMPER_LIFT = "damper_lift"    # ダンパーが弦から離れた(状態の切り替え)
    PLUCK = "pluck"                # 爪が弦を外れた瞬間(音を始める)
    DAMPER_TOUCH = "damper_touch"  # ダンパーが弦に再び触れた(音を止める)
    PASS_DOWN = "pass_down"        # 下りで爪が弦を通過した(記録用。音には使わない)
    # A4: 機構の接触(当たり始めた瞬間。data に当たる速さ speed_mm_s)。音は機構音(src/audio/mechanism.py)
    KEY_BOTTOM = "key_bottom"      # 鍵の前端が最下点のフェルトに当たった(押したとき)
    JACK_RAIL = "jack_rail"        # ジャックの頭がジャックレールのフェルトに当たった
    KEY_REST = "key_rest"          # 鍵の後端がバックタッチのフェルトに当たった(離したとき)
    # P6: ピアノ(src/events/piano_events.py)。damper_lift / damper_touch / key_bottom / key_rest はハプシコードと同じ種類を使う
    HAMMER_STRIKE = "hammer_strike"  # ハンマーが弦に当たった瞬間(data: velocity [m/s], contact_pos [弦長に対する比])
    PEDAL_DOWN = "pedal_down"        # サステインペダルを踏んだ
    PEDAL_UP = "pedal_up"            # サステインペダルを離した
    BACKCHECK = "backcheck"          # 機構音の候補(ログだけ。音にしない): 落ちてきたハンマーがバックチェックに捕まった
    DAMPER_STOP = "damper_stop"      # 機構音の候補(ログだけ): ダンパーのアンダーレバーがストップレールに当たった


@dataclass(frozen=True, slots=True)
class Event:
    """1 つのイベント。frozen: スレッドをまたいで渡すので、渡したあとに書き換えられないようにする。"""
    kind: EventKind
    t_sim: float        # その出来事が起きたシミュレーション時刻 [s](pluck は接触が切れたステップの時刻)
    t_wall: float       # イベントを作った実時間 time.perf_counter() [s](遅れの測定用。t_sim より後のステップで決まることがある)
    key_id: int         # 鍵の番号(H5 は 1 鍵なので 0)
    string_id: int      # 弦の番号(H5 は 1 本なので 0。8'+4' など 1 鍵に複数の弦が付いたときに区別する)
    data: dict[str, Any] = field(default_factory=dict)  # 種類ごとの付加情報(docs/events.md)
