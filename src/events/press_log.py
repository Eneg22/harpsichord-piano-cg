"""H5: 打鍵ごとの切り分け(GUI の終了時に使う)。「鳴らない」「プツッ」が物理側か音声側かを分ける。

1 回の打鍵 = 押し始めから次の押し始めまで。その区間のイベント・捨てた pluck・音声側の記録から、結果を 1 つ決める。
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from .types import Event, EventKind

# 結果(上から順に判定する)
OK = "sounded"                         # pluck が出て、音声側で音を始めた。途切れなし
OK_DROPOUT = "sounded_with_dropout"    # 音は始めたが、鳴っている間に出力が途切れた(DAC 時刻の飛び)→ プツッの候補
NO_SOUND_AUDIO = "pluck_but_no_sound"  # pluck は出たが、音声側に届いた記録がない(音声側の問題)
REJECTED = "rejected"                  # 物理は弾いたが、安全網で捨てた(理由は別欄)
PHYS_ABOVE = "no_pluck_plectrum_above"  # 押したとき爪がまだ弦の上(前の打鍵の下りで通過する前に押した = 連打の限界)
PHYS_NO_LIFT = "no_pluck_no_damper_lift"  # ダンパーが上がらなかった(ジャックが戻りきらず、ダンパーが弦から離れたまま等)
PHYS_SHORT = "no_pluck_after_lift"     # ダンパーは上がったが、爪が弦を外れなかった(押しが短い・浅い)

PHYSICS_SIDE = (PHYS_ABOVE, PHYS_NO_LIFT, PHYS_SHORT, REJECTED)
AUDIO_SIDE = (NO_SOUND_AUDIO, OK_DROPOUT)


@dataclass
class Press:
    t_sim: float                # 押し始めのシミュレーション時刻
    t_wall: float
    plectrum_above: bool        # 押し始めたとき、爪が弦の上にいたか(KeyEventDetector.plectrum_above)
    damper_touching: bool       # 押し始めたとき、ダンパーが弦に触れていたか
    t_release: float | None = None
    result: str = ""
    reason: str = ""            # REJECTED の理由、OK_DROPOUT の途切れの数 など
    hold_ms: float = float("nan")
    extra: dict = field(default_factory=dict)


def classify(presses: list[Press], events: list[Event], rejected_log: list[tuple[float, str]],
             records: list, jump_log: list[float], damper_release: float) -> Counter:
    """presses の result を埋め、結果ごとの数を返す。

    records: 音声側でイベントを反映した記録(LatencyRecord。kind, t_sim, t_dac)。ミュートなら空。
    jump_log: 出力が途切れた(DAC 時刻が飛んだ)ブロックの、スピーカーから出る推定時刻(perf_counter)。
    「鳴っている間」= その pluck の音が出始めた時刻 〜 次の damper_touch の音 + damper_release(または次の pluck)。
    """
    rec = {(r.kind, r.t_sim): r for r in records}
    audio_on = bool(records) or bool(jump_log)
    touches = [r for r in records if r.kind == "damper_touch"]
    for i, pr in enumerate(presses):
        t1 = presses[i + 1].t_sim if i + 1 < len(presses) else float("inf")
        if pr.t_release is not None:
            pr.hold_ms = (pr.t_release - pr.t_sim) * 1e3
        evs = [e for e in events if pr.t_sim <= e.t_sim < t1]
        pl = [e for e in evs if e.kind == EventKind.PLUCK]
        rj = [r for t, r in rejected_log if pr.t_sim <= t < t1]
        if pl:
            r = rec.get(("pluck", pl[0].t_sim))
            if audio_on and r is None:
                pr.result = NO_SOUND_AUDIO
                continue
            if r is None:   # ミュート
                pr.result = OK
                continue
            later = [x.t_dac for x in touches if x.t_sim > pl[0].t_sim]
            end = later[0] + damper_release if later else float("inf")
            nxt = [x.t_dac for x in records if x.kind == "pluck" and x.t_sim > pl[0].t_sim]
            end = min(end, nxt[0]) if nxt else end
            n_drop = sum(1 for t in jump_log if r.t_dac <= t < end)
            pr.result, pr.reason = (OK_DROPOUT, f"{n_drop} dropouts") if n_drop else (OK, "")
        elif rj:
            pr.result, pr.reason = REJECTED, ",".join(rj)
        elif pr.plectrum_above:
            pr.result = PHYS_ABOVE
        elif not any(e.kind == EventKind.DAMPER_LIFT for e in evs):
            # 押し始めにダンパーがもう弦から離れていた = 前の打鍵からジャックが戻りきっていない(前の音も止まっていない)
            pr.result = PHYS_NO_LIFT
            pr.reason = "" if pr.damper_touching else "damper already off the string (jack not returned)"
        else:
            pr.result = PHYS_SHORT
    return Counter(p.result for p in presses)


def dropouts_while_sounding(records: list, jump_log: list[float], damper_release: float) -> tuple[int, int]:
    """途切れを「音が鳴っている間」と「無音の間」に分けて数える(無音の間の途切れは聞こえない)。"""
    spans, start = [], None
    for r in sorted(records, key=lambda x: x.t_dac):
        if r.kind == "pluck":
            start = r.t_dac if start is None else start
        elif r.kind == "damper_touch" and start is not None:
            spans.append((start, r.t_dac + damper_release))
            start = None
    if start is not None:
        spans.append((start, float("inf")))
    inside = sum(1 for t in jump_log if any(a <= t < b for a, b in spans))
    return inside, len(jump_log) - inside
