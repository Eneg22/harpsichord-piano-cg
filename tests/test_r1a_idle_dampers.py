"""R1a: 88 鍵のリアルタイム用の切り替え kinematic_idle_dampers(src/physics/piano/idle_dampers.py)。

1. 無効のとき: 88 鍵(MIDI の demo の姿勢とイベント)と演奏モードの 13 鍵が、R1a の前のコードと差 0(tests/data/r1a_baseline.json)
2. 有効のとき: 弾いた鍵の hammer_strike の速さが無効のときと ±0.5% 以内、イベントの数が同じ
3. 物理に戻す・計算に戻すステップで、表示のダンパーの角度が飛ばない
4. 弾いていない 88 鍵で、ペダルを踏む・離すで damper_lift / damper_touch が 88 回ずつ
台本は tests/r1a_measure.py の場面(短く 3 秒)。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from r1a_common import BASELINE, demo88_hash, keys13_hash  # noqa: E402
from r1a_measure import compare, run_scene  # noqa: E402

SECONDS = 3.0


@pytest.mark.smoke
def test_smoke_pedal_does_not_wake():
    """smoke: 有効のとき、ペダルを踏んでも休止の鍵が起きず、88 鍵のダンパーが上がる。押した鍵は物理に戻って鳴る。"""
    from src.events.types import EventKind
    from src.input.commands import GF
    from src.physics.piano.keyboard88 import PianoKeyboard88
    evs = []
    kb = PianoKeyboard88(share_pose=False, sink=evs.append, kinematic_idle_dampers=True)
    try:
        for _ in range(300):
            kb.step()
        assert kb.idle.n_on == kb.n
        kb.set_pedal(True)
        for _ in range(150):
            kb.step()
            assert all(a.asleep for a in kb.acts)
        assert sum(1 for e in evs if e.kind == EventKind.DAMPER_LIFT) == kb.n
        kb.set_force(39, 200 * GF)            # C4
        for _ in range(150):
            kb.step()
        assert not kb.idle.on[39]
        assert sum(1 for e in evs if e.kind == EventKind.HAMMER_STRIKE and e.key_id == 39) == 1
    finally:
        kb.close()


@pytest.fixture(scope="module")
def pairs():
    """場面ごとの (無効, 有効, 比較)。"""
    out = {}
    for sc in ("pedal", "passage", "pc_worst", "octaves"):
        r0, r1 = run_scene(sc, SECONDS, False), run_scene(sc, SECONDS, True)
        out[sc] = (r0, r1, compare(r0, r1))
    return out


@pytest.mark.slow
def test_disabled_is_unchanged():
    ref = json.loads(BASELINE.read_text(encoding="utf-8"))
    assert keys13_hash() == ref["keys13"]
    assert demo88_hash() == ref["demo88"]


@pytest.mark.slow
@pytest.mark.parametrize("scene", ["passage", "pc_worst", "octaves"])
def test_strikes_match(pairs, scene):
    r0, r1, c = pairs[scene]
    for kind in ("n_hammer_strike", "n_damper_lift", "n_damper_touch"):
        assert c[kind][0] == c[kind][1], (kind, c[kind])
    assert c["n_hammer_strike"][0] > 0
    # 休止から押した打弦は ±0.5% 以内。押し直し(鍵がまだ動いている)は、前(全部を物理)でも回ごとに ばらつくので、
    #   そのばらつきの範囲に入ることを確かめる(R1a の報告: ペダルで起こすかどうかの 1 ms の違いが、そのあとの押し直しに残る)
    print(scene, "rest", c["strike_dv_rest_pct_max"], "quick", c["strike_dv_quick_pct_max"],
          "self spread", c["strike_quick_self_spread_pct"])
    assert c["strike_dv_rest_pct_max"] <= 0.5, c["strike_dv_rest_pct_max"]
    assert c["strike_dv_quick_pct_max"] <= max(0.5, c["strike_quick_self_spread_pct"]), c


@pytest.mark.slow
@pytest.mark.parametrize("scene", ["passage", "pc_worst", "octaves"])
def test_no_jump_on_switch(pairs, scene):
    """切り替えたステップの表示の角度の変化が、切り替えていないステップの最大(ペダル・鍵でダンパーが動く速さ)を超えない。"""
    _, r1, c = pairs[scene]
    assert c["jump_adopt_n"] > 0 and c["jump_release_n"] > 0
    print(scene, "switch", c["disp_jump_switch_rad"], "other", c["disp_jump_all_rad"],
          "after_release", c["jump_after_release_max_rad"])
    assert c["disp_jump_switch_rad"] <= c["disp_jump_all_rad"] + 1e-12
    assert c["jump_adopt_max_rad"] < 1e-4         # 計算の側へ移るとき、物理の角度と計算の角度がほぼ同じ
    assert c["jump_after_release_max_rad"] < 5e-3  # 物理へ戻した 2 ステップ後(起こすステップの 1 ms の遅れ分だけ)


@pytest.mark.slow
def test_pedal_lifts_all(pairs):
    r0, r1, c = pairs["pedal"]
    assert r1["awake_max"] == 0                   # ペダルで鍵が起きない
    lift = [e for e in r1["events"] if e[2] == "damper_lift"]
    touch = [e for e in r1["events"] if e[2] == "damper_touch"]
    assert len(lift) == 88 and len({e[1] for e in lift}) == 88
    assert len(touch) == 88 and len({e[1] for e in touch}) == 88
    assert c["damper_lift_idle_dt_ms_max"] == 0 and c["damper_touch_idle_dt_ms_max"] == 0
