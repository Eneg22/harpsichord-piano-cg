"""H5 追加: 打鍵ごとの切り分け(src/events/press_log.py)と、別プロセスへのイベントの受け渡しの形。

デバイスは使わない(音声プロセスそのものは GUI の --auto で確かめる)。
pytest: .venv/bin/python -m pytest tests/test_press_log_h5.py
"""
from __future__ import annotations

import pytest

import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.audio.stream import LatencyRecord  # noqa: E402
from src.events.press_log import (NO_SOUND_AUDIO, OK, OK_DROPOUT, PHYS_ABOVE, PHYS_NO_LIFT,  # noqa: E402
                                  PHYS_SHORT, REJECTED, Press, classify, dropouts_while_sounding)
from src.events.types import Event, EventKind  # noqa: E402

K = EventKind


def ev(kind, t):
    return Event(kind, t, 0.0, 0, 0)


def rec(kind, t_sim, t_dac):
    return LatencyRecord(kind, t_sim, 0.0, 0.0, t_dac)


def test_classify_each_result():
    presses = [Press(0.0, 0, False, True), Press(1.0, 0, False, True), Press(2.0, 0, False, True),
               Press(3.0, 0, True, False), Press(4.0, 0, False, True), Press(5.0, 0, False, True),
               Press(6.0, 0, False, False)]
    events = [ev(K.DAMPER_LIFT, 0.01), ev(K.PLUCK, 0.03), ev(K.DAMPER_TOUCH, 0.3),       # 0: 鳴った
              ev(K.DAMPER_LIFT, 1.01), ev(K.PLUCK, 1.03), ev(K.DAMPER_TOUCH, 1.3),       # 1: 途切れ
              ev(K.DAMPER_LIFT, 2.01), ev(K.PLUCK, 2.03), ev(K.DAMPER_TOUCH, 2.3),       # 2: 音声に届かず
              ev(K.DAMPER_LIFT, 4.01),                                                   # 4: 上がったが弾かず
              ev(K.DAMPER_LIFT, 5.01)]                                                   # 5: 捨てた
    records = [rec("pluck", 0.03, 10.0), rec("damper_touch", 0.3, 10.3),
               rec("pluck", 1.03, 11.0), rec("damper_touch", 1.3, 11.3)]
    jumps = [11.1, 20.0]   # 1 つ目は 2 回目の音の途中、2 つ目は無音
    counts = classify(presses, events, [(5.03, "jack_not_rising")], records, jumps, damper_release=0.05)
    assert [p.result for p in presses] == [OK, OK_DROPOUT, NO_SOUND_AUDIO, PHYS_ABOVE, PHYS_SHORT, REJECTED,
                                           PHYS_NO_LIFT]
    assert presses[5].reason == "jack_not_rising"
    assert sum(counts.values()) == len(presses)
    assert dropouts_while_sounding(records, jumps, 0.05) == (1, 1)


def test_muted_counts_pluck_as_sounded():
    presses = [Press(0.0, 0, False, True)]
    classify(presses, [ev(K.DAMPER_LIFT, 0.01), ev(K.PLUCK, 0.03)], [], [], [], 0.05)
    assert presses[0].result == OK


@pytest.mark.smoke
def test_event_survives_pickle():
    """別プロセスへは Pipe(pickle)で送る。種類・時刻・付加情報がそのまま届くこと。"""
    e = Event(K.PLUCK, 1.234, 5.678, 0, 0, dict(release_speed=0.1, pluck_pos=None))
    assert pickle.loads(pickle.dumps(e)) == e
