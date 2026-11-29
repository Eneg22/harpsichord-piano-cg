"""K2: カメラの切り替えと 1 鍵の表示の検収テスト(GUI なし)。

  1) キーの処理: 1・2・3 でカメラの番号が変わる。Tab で楽器が変わり、カメラの番号はそのまま。
     Shift + Tab で 13 鍵 / 1 鍵が切り替わり、Tab をはさんでも保たれる。既存のキーとぶつからない。
     あわせて、見せる物体(1 鍵のときは C4 の部品だけ、選んでいない楽器は見せない)を DIRECT で確かめる
  2) 1 鍵のとき、A の入力でだけ C4 のイベントが出て、ほかの鍵の入力ではイベントが出ない(両方の楽器)
  3) K1 の検収テスト(tests/test_k1_switch.py)は別に流す
実行: pytest tests/test_k2_view.py(約 20 秒)
"""
from __future__ import annotations

import pybullet as p
import pytest

from src.audio.dual import HARPSICHORD, PIANO
from src.events.types import EventKind
from src.input.commands import Action, KeyCommand
from src.physics.dual import DualSession
from src.physics.view import CAMERA_KEYS, SHIFT_KEY, TAB_KEY, ViewKeys, load_view_spec

TRIG = p.KEY_WAS_TRIGGERED | p.KEY_IS_DOWN     # 押した瞬間の通知(pybullet は 3 を返す)
TAP = p.KEY_WAS_TRIGGERED | p.KEY_WAS_RELEASED  # 1 回の取得の間に押して離した(6)
REL = p.KEY_WAS_RELEASED
DOWN = p.KEY_IS_DOWN


def vk() -> ViewKeys:
    return ViewKeys((HARPSICHORD, PIANO), HARPSICHORD)


# ====================================================================== 1) キーの処理
def test_camera_keys():
    v = vk()
    assert v.cam == 1 and not v.single
    assert v.handle({ord("2"): TAP}) == ["camera"] and v.cam == 2
    assert v.handle({ord("3"): TRIG}) == ["camera"] and v.cam == 3
    assert v.handle({ord("3"): REL}) == [] and v.cam == 3       # 離しただけでは変わらない
    assert v.handle({ord("1"): TAP}) == ["camera"] and v.cam == 1
    # 同じ番号をもう一度押しても "camera"(マウスで動かしたあとに、決まった位置へ戻す)
    assert v.handle({ord("1"): TAP}) == ["camera"] and v.cam == 1
    assert v.instrument == HARPSICHORD and not v.single


def test_tab_switches_instrument_and_keeps_camera():
    v = vk()
    v.handle({ord("3"): TAP})
    assert v.handle({TAB_KEY: TAP}) == ["switch"]
    assert v.instrument == PIANO and v.cam == 3 and not v.single
    assert v.handle({TAB_KEY: TAP}) == ["switch"]
    assert v.instrument == HARPSICHORD and v.cam == 3


def test_shift_tab_toggles_single_and_survives_tab():
    v = vk()
    v.handle({ord("2"): TAP})
    # Shift と Tab が同じ取得に入る場合(K2 で GUI から確かめた形: {65306: 6, 9: 6})
    assert v.handle({SHIFT_KEY: TAP, TAB_KEY: TAP}) == ["single"]
    assert v.single and v.instrument == HARPSICHORD and v.cam == 2
    # Tab(Shift なし)をはさんでも 1 鍵のまま。もう一方の楽器も 1 鍵
    assert v.handle({TAB_KEY: TAP}) == ["switch"]
    assert v.single and v.instrument == PIANO and v.cam == 2
    # Shift を押し続けて、あとから Tab(押し続けている間、Shift の通知が来ない取得があっても Shift ありとみなす)
    assert v.handle({SHIFT_KEY: TRIG}) == []
    assert v.handle({}) == []
    assert v.handle({TAB_KEY: TAP}) == ["single"]
    assert not v.single and v.instrument == PIANO
    assert v.handle({SHIFT_KEY: DOWN, TAB_KEY: TAP}) == ["single"] and v.single
    # Shift を離したら、Tab は楽器の切り替えに戻る
    assert v.handle({SHIFT_KEY: REL}) == []
    assert v.handle({TAB_KEY: TAP}) == ["switch"]
    assert v.single and v.instrument == HARPSICHORD and v.cam == 2
    assert v.label() == "cam 2 | 1 key (C4)"


def test_new_keys_do_not_collide_with_existing_ones():
    from src.input.pc_keyboard import PEDAL_KEY
    from src.physics.key_gui import RESET_KEY
    from src.physics.keyboard import build_keyboard
    cid = p.connect(p.DIRECT)
    try:
        kbd, _, _ = build_keyboard(cid)
        letters = {ord(c.lower()) for c in kbd.kb.pc_keys}
    finally:
        p.disconnect(cid)
    assert letters == {ord(c) for c in "awsedftgyhujk"}
    old = letters | {RESET_KEY, PEDAL_KEY, p.B3G_UP_ARROW, p.B3G_DOWN_ARROW, TAB_KEY}
    new = set(CAMERA_KEYS) | {SHIFT_KEY}
    assert set(CAMERA_KEYS) == {ord("1"), ord("2"), ord("3")}
    assert not (old & new)
    # 鍵のキーは、K2 のキー(1・2・3)を押しても何も起きない(ViewKeys は鍵のキーを見ない)
    v = vk()
    assert v.handle({c: TAP for c in letters}) == [] and v.cam == 1


def test_view_spec_has_all_cameras():
    spec = load_view_spec()
    for inst in (HARPSICHORD, PIANO):
        for mode in ("keys13", "keys1"):
            for n in (1, 2, 3):
                c = spec[inst][mode][n]
                assert len(c["target"]) == 3 and c["distance"] > 0


def test_stage_shows_only_selected_instrument_and_c4():
    """描画と同じ組み立て(DIRECT)で、見せる物体の組を確かめる。"""
    from src.physics.dual_gui import build_scene
    from src.physics.view import HIDE_OFFSET_M
    cid = p.connect(p.DIRECT)
    try:
        harp, piano, stage = build_scene(cid, None)
        g = stage.groups
        assert sum(1 for k in g[HARPSICHORD].values() if k == 0) == 7     # ハプシコード 1 鍵の物体
        assert sum(1 for k in g[PIANO].values() if k == 0) == 15          # ピアノ 1 鍵の物体
        assert [b for b, k in g[PIANO].items() if k is None] == [piano.rail]
        assert harp.keys[0].key.body in g[HARPSICHORD] and g[HARPSICHORD][harp.keys[0].key.body] == 0
        assert g[PIANO][piano.acts[0].hammer] == 0
        for inst in (HARPSICHORD, PIANO):
            other = PIANO if inst == HARPSICHORD else HARPSICHORD
            stage.show(inst, False)
            vis = set(stage.visible())
            assert vis == set(g[inst])
            stage.show(inst, True)
            vis = set(stage.visible())
            assert vis == {b for b, k in g[inst].items() if k == 0}
            assert not vis & set(g[other])
            # 見せない物体は遠く(真下 100 m)にある
            b_hidden = next(b for b, k in g[inst].items() if k == 5)
            z = p.getBasePositionAndOrientation(b_hidden, physicsClientId=cid)[0][2]
            assert z < HIDE_OFFSET_M[2] / 2
        # 13 鍵へ戻すと元の位置
        stage.show(HARPSICHORD, False)
        for b in g[HARPSICHORD]:
            assert p.getBasePositionAndOrientation(b, physicsClientId=cid)[0] == pytest.approx(stage.home[b][0])
    finally:
        p.disconnect(cid)


# ====================================================================== 2) 1 鍵のときの入力
def strikes(s, inst, t0):
    kind = EventKind.PLUCK if inst == HARPSICHORD else EventKind.HAMMER_STRIKE
    return [r for r in s.routed if r.instrument == inst and r.kind == kind and r.t >= t0]


@pytest.mark.parametrize("start", [HARPSICHORD, PIANO])
def test_single_key_mode_only_c4_makes_events(start):
    s = DualSession(start=start, record=True)
    try:
        s.set_single(True)
        t0 = s.t
        for k in range(1, 13):                       # W〜K: 何もしない
            assert s.apply(KeyCommand(Action.PRESS, k, None)) is False
        s.run(0.3)
        for k in range(1, 13):
            s.apply(KeyCommand(Action.RELEASE, k, None))
        s.run(0.3)
        assert [r for r in s.routed if r.t >= t0] == []       # イベントは 1 つも出ない(機構音も)
        assert not any(s.part.ki.down)
        assert s.n_ignored == 24
        t1 = s.t
        assert s.apply(KeyCommand(Action.PRESS, 0, None)) is True   # A = C4
        s.run(0.3)
        s.apply(KeyCommand(Action.RELEASE, 0, None))
        s.run(0.4)
        st = strikes(s, start, t1)
        assert len(st) == 1 and st[0].key_id == 0
        assert {r.key_id for r in s.routed if r.t >= t1} == {0}
        # Tab をはさんでも 1 鍵のまま(もう一方の楽器でも C4 だけ)
        s.switch()
        other = s.active
        t2 = s.t
        s.apply(KeyCommand(Action.PRESS, 4, None))
        s.apply(KeyCommand(Action.PRESS, 0, None))
        s.run(0.3)
        st = strikes(s, other, t2)
        assert len(st) == 1 and st[0].key_id == 0
        assert {r.key_id for r in s.routed if r.t >= t2 and r.instrument == other} == {0}
    finally:
        s.close()


def test_entering_single_releases_held_non_c4_keys_and_13_keys_restores():
    s = DualSession(start=PIANO, record=True)
    try:
        s.apply(KeyCommand(Action.PRESS, 0, None))
        s.apply(KeyCommand(Action.PRESS, 7, None))
        s.run(0.3)
        s.set_single(True)
        assert s.piano.ki.down[0] and not s.piano.ki.down[7]    # C4 は押したまま、G4 は離した扱い
        s.set_single(False)
        t0 = s.t
        s.apply(KeyCommand(Action.PRESS, 9, None))              # 13 鍵に戻すと、ほかの鍵も鳴る
        s.run(0.3)
        assert [r.key_id for r in strikes(s, PIANO, t0)] == [9]
    finally:
        s.close()
