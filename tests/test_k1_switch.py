"""K1: 2 つの楽器の切り替え(演奏中)の検収テスト。

  1) 切り替えると、同じ鍵の入力から、切り替えた先の楽器のイベントが出る(ハプシコードは pluck、ピアノは hammer_strike)。
     押したままの鍵・ペダルは離した扱い。前の楽器は少し進めてから止まる(選んでいない楽器は計算しない)
  2) 音が鳴っている最中に切り替えても、出力に急な段差(ぷつっという音)が出ない(オフライン):
     a) 切り替えの音は、切り替えずに同じ時刻に離した音と同じ(切り替えが余計なものを足さない)
     b) 切り替えの直後のサンプルの差 |y[n] − y[n−1]| が、その前の鳴っている間の最大以下
  3) ハプシコードの音階(C4〜C5、1 音 0.5 s、物理のイベント)が −24 ± 1 LUFS(既定の 50 gf と 200 gf)。
     ピアノは PA6 のまま(値が PA6 の既定と同じ。音階も −24 ± 1 LUFS)
  4) 両方の楽器で、13 鍵を同時に強く弾いて(ハプシコード 200 gf、ピアノ 1000 gf・ペダルあり)ピークが −1 dBFS 以下。
     2 つを同時に鳴らした和(切り替えの直後に重なる場合)も −1 dBFS 以下
実行: pytest tests/test_k1_switch.py(約 2 分)
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import k1_loudness as K  # noqa: E402

from src.audio.dual import HARPSICHORD, PIANO, DualParams, render_offline  # noqa: E402
from src.events.types import EventKind  # noqa: E402
from src.input.commands import Action, KeyCommand, PedalAction, PedalCommand  # noqa: E402
from src.physics.dual import DualSession  # noqa: E402

FS = K.FS


def press(s, k, gf=None):
    s.apply(KeyCommand(Action.PRESS, k, gf))


def release(s, k):
    s.apply(KeyCommand(Action.RELEASE, k, None))


def kinds(routed, inst, kind, t0=-1.0, t1=1e9):
    return [r for r in routed if r.instrument == inst and r.kind == kind and t0 <= r.t < t1]


@pytest.fixture(scope="module")
def dual_params():
    from src.audio.piano_preset import load_with_preset
    from src.audio.synths import load_synth_params
    return DualParams(load_synth_params("waveguide"), load_with_preset(None))


def peak_db(y) -> float:
    return 20 * math.log10(max(float(np.abs(y).max()), 1e-12))


# ====================================================================== 1) イベントの宛先
def test_same_key_gives_events_of_selected_instrument():
    s = DualSession(record=True)
    try:
        assert s.active == HARPSICHORD
        press(s, 0)
        s.run(0.3)
        release(s, 0)
        s.run(0.4)
        t_sw = s.t
        s.switch()
        assert s.active == PIANO
        press(s, 0)                    # 同じ鍵 A = C4
        s.run(0.3)
        release(s, 0)
        s.run(0.4)
        R = s.routed
        assert len(kinds(R, HARPSICHORD, EventKind.PLUCK)) == 1
        assert len(kinds(R, HARPSICHORD, EventKind.PLUCK, t_sw)) == 0
        assert len(kinds(R, PIANO, EventKind.HAMMER_STRIKE, t_sw)) == 1
        assert len(kinds(R, PIANO, EventKind.HAMMER_STRIKE, -1.0, t_sw)) == 0
        # 戻すと、またハプシコード
        s.switch()
        t_back = s.t
        press(s, 4)
        s.run(0.3)
        assert len(kinds(R, HARPSICHORD, EventKind.PLUCK, t_back)) == 1
        assert len(kinds(R, PIANO, EventKind.HAMMER_STRIKE, t_back)) == 0
        assert kinds(R, HARPSICHORD, EventKind.PLUCK, t_back)[0].key_id == 4
    finally:
        s.close()


def test_held_keys_and_pedal_released_and_old_instrument_stops():
    s = DualSession(start=PIANO, record=True)
    try:
        s.apply_pedal(PedalCommand(PedalAction.DOWN))
        press(s, 0)
        press(s, 7)
        s.run(0.4)
        t_sw = s.t
        s.switch()                                   # 押したまま・ペダルを踏んだままで切り替える
        assert not any(s.piano.ki.down) and not s.piano.s.pedal.down
        n_piano = s.piano.n
        s.run(0.6)
        R = s.routed
        # 離した扱い: ペダルは pedal_up。ペダルで上がっていた 13 鍵すべて(押していた 0・7 を含む)のダンパーが下りる
        assert {r.key_id for r in kinds(R, PIANO, EventKind.DAMPER_TOUCH, t_sw)} == set(range(13))
        assert len(kinds(R, PIANO, EventKind.PEDAL_UP, t_sw)) == 1
        # 前の楽器は WIND_DOWN_S だけ進めて止まる(そのあとは計算しない)
        assert s.piano.n == n_piano + s.wind_steps
        assert s.last_us[PIANO] == 0.0
        # ハプシコードではスペース(ペダル)は何もしない
        assert s.apply_pedal(PedalCommand(PedalAction.DOWN)) is False
        # R は選んでいる楽器だけ(ピアノは止まったまま)
        s.reset()
        s.run(0.05)
        assert s.piano.n == n_piano + s.wind_steps
    finally:
        s.close()


# ====================================================================== 2) ぷつっという音
def run_case(start: str, prepare, finish, t_hold: float, t_after: float, switch: bool):
    """prepare(s) → t_hold 進める → 切り替える(または finish(s) で同じ操作を切り替えずに)→ t_after 進める。"""
    s = DualSession(start=start, record=True)
    try:
        prepare(s)
        s.run(t_hold)
        t_sw = s.t
        if switch:
            s.switch()
        else:
            finish(s)
        s.run(t_after)
        return s.routed, t_sw
    finally:
        s.close()


@pytest.mark.parametrize("case", ["harpsichord_held", "piano_pedal"])
def test_no_click_on_switch(case, dual_params):
    if case == "harpsichord_held":       # ハプシコードの C4 を押したまま鳴らし、0.5 s で切り替える
        start, t_hold = HARPSICHORD, 0.5
        prepare = lambda s: press(s, 0)                                    # noqa: E731
        finish = lambda s: release(s, 0)                                   # noqa: E731
    else:                                # ピアノの C-E-G をペダルで鳴らしたまま(鍵は離した)、1.0 s で切り替える
        start, t_hold = PIANO, 1.0

        def prepare(s):
            s.apply_pedal(PedalCommand(PedalAction.DOWN))
            for k in (0, 4, 7):
                press(s, k)
            s.run(0.4)
            for k in (0, 4, 7):
                release(s, k)
        finish = lambda s: s.apply_pedal(PedalCommand(PedalAction.UP))    # noqa: E731
    ra, t_sw = run_case(start, prepare, finish, t_hold, 0.6, switch=True)
    rb, _ = run_case(start, prepare, finish, t_hold, 0.6, switch=False)
    dur = t_sw + 0.7
    ya = render_offline(ra, FS, dur, dual_params).astype(float)
    yb = render_offline(rb, FS, dur, dual_params).astype(float)
    i = lambda t: int(round(t * FS))                                      # noqa: E731
    # a) 切り替えずに離したのと同じ音
    diff = float(np.abs(ya - yb).max())
    # b) 切り替えの直後(−5 ms〜+200 ms)の段差が、その前の鳴っている間(−200 ms〜−5 ms)の最大以下
    d = np.abs(np.diff(ya))
    before = float(d[i(t_sw - 0.2):i(t_sw - 0.005)].max())
    after = float(d[i(t_sw - 0.005):i(t_sw + 0.2)].max())
    print(f"{case}: max |switch − release| {diff:.2e}; max step before {before:.4f}, around switch {after:.4f}, "
          f"peak {peak_db(ya):.1f} dBFS")
    assert peak_db(ya[i(t_sw - 0.2):i(t_sw)]) > -40.0       # 切り替えのときに音が鳴っている
    assert diff < 1e-6
    assert after <= before


# ====================================================================== 3) 音量
@pytest.mark.parametrize("gf", [K.HARP_DEFAULT_GF, K.HARP_MAX_GF])
def test_harpsichord_scale_loudness(gf):
    assert K.check_default_gf() == K.HARP_DEFAULT_GF
    y, red = K.harp_render(K.harp_scale_events(gf), K.scale_dur(), K.harp_params())
    st = K.stats(y, red)
    print(f"harpsichord scale {gf:.0f} gf: {st['lufs']:.2f} LUFS, peak {st['peak_dbfs']:.2f} dBFS, limiter −{red:.2f} dB")
    assert abs(st["lufs"] - K.TARGET_LUFS) <= 1.0


def test_harpsichord_tone_unchanged_except_output():
    """変えたのは全体の音量とリミッターだけ(音色 human_v1 の値は K1 の前と同じ)。"""
    from dataclasses import replace

    from src.audio.waveguide import LimiterParams, load_waveguide_params
    before, _ = load_waveguide_params()             # k1=False = K1 の前の読み込み
    after = K.harp_params()
    assert after.master_gain_db == pytest.approx(6.6) and after.limiter.enabled
    assert after.limiter.ceiling_db == -1.0 and after.limiter.lookahead_s == 0.001
    assert replace(after, master_gain_db=0.0, limiter=LimiterParams()) == before


def test_piano_unchanged_from_pa6(dual_params):
    from src.audio.piano_preset import load_with_preset
    from src.physics.piano.gui import piano_synth_params
    assert dual_params.piano == load_with_preset(None)
    assert piano_synth_params(dict(synth="waveguide", preset=None))[0] == load_with_preset(None)   # GUI の既定
    y, red = K.piano_scale()
    st = K.stats(y, red)
    print(f"piano scale 200 gf: {st['lufs']:.2f} LUFS")
    assert abs(st["lufs"] - K.TARGET_LUFS) <= 1.0


# ====================================================================== 4) ピーク
def test_13_keys_strong_peak_below_minus1_dbfs(dual_params):
    from src.audio.dual import Routed
    ev_h = K.harp_chord_events(K.HARP_MAX_GF)
    yh, red_h = K.harp_render(ev_h, 2.5, K.harp_params())
    yp, red_p = K.piano_chord()
    print(f"harpsichord 13 keys 200 gf: peak {peak_db(yh):.3f} dBFS (limiter −{red_h:.2f} dB); "
          f"piano 13 keys 1000 gf pedal: peak {peak_db(yp):.3f} dBFS (limiter −{red_p:.2f} dB)")
    assert peak_db(yh) <= -1.0 + 1e-6
    assert peak_db(yp) <= -1.0 + 1e-6
    # 2 つが重なったとき(和の安全のリミッター)
    import piano_pa1 as A
    ev_p = A.chord_events(list(range(13)), 1000.0, pedal=True)
    both = [Routed(HARPSICHORD, e, e.t_sim) for e in ev_h] + [Routed(PIANO, e, e.t_sim) for e in ev_p]
    y = render_offline(both, FS, 2.5, dual_params)
    print(f"both together: peak {peak_db(y):.3f} dBFS")
    assert peak_db(y) <= -1.0 + 1e-6
