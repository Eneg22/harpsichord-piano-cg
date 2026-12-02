"""R1c: 88 鍵の演奏の使い勝手(src/physics/piano/play88.py)の検収テスト(GUI なしで確かめられる部分)。

1. 入力(smoke): 起動直後の既定が C4〜C5 で、最初のキーから鍵が押される
2. オクターブの移動(smoke): 帯の位置が、各オクターブの C〜上の C の頭に合う(C0〜C7 の全部)。DIRECT で組んだ帯の物体も
   同じ位置に動く。1 回の読み取りで、物理への送信が描画の更新より先
3. R1b のテストと smoke の合格、演奏モード(13 鍵)・MIDI の再生・動画の差 0 は、tests/test_r1b_play88.py と全体の smoke で確かめる
"""
from __future__ import annotations

import pybullet as p
import pytest

from src.input.commands import Action
from src.physics.piano.play88 import OCTAVE_MAX, OCTAVE_MIN, AutoOctave, Band, Controls, band_y, input_step

PC = ("a", "w", "s", "e", "d", "f", "t", "g", "y", "h", "u", "j", "k")
TRIG = p.KEY_WAS_TRIGGERED


@pytest.fixture(scope="module")
def kb():
    from src.physics.piano.keyboard88 import load_keyboard88
    return load_keyboard88()[1]


# ====================================================================== 1) 起動直後
@pytest.mark.smoke
def test_default_is_c4_and_first_key_plays():
    ctl = Controls(PC, 200.0)
    assert ctl.oct.octave == 4 and ctl.oct.playable() == list(range(39, 52))     # C4〜C5(A0 = 0)
    msgs, _ = ctl.poll({ord("a"): TRIG}, 0.0)                                    # 最初のキー
    assert [(m[0], m[1].action, m[1].key, m[1].strength_gf) for m in msgs] == [("key", Action.PRESS, 39, 200.0)]


# ====================================================================== 2) オクターブの移動
def _head_edges(kb, k):
    """鍵 k の頭(手前の全幅の部分)の左右の端の y(白鍵だけ)。"""
    _, _, y, width = kb.head_boxes(k)[0]
    return y + width / 2 + kb.head_gap / 2, y - width / 2 - kb.head_gap / 2     # 隙間の中央まで = 白鍵の境目


@pytest.mark.smoke
def test_band_matches_c_to_c_for_every_octave(kb):
    w = kb.white_width
    for o in range(OCTAVE_MIN, OCTAVE_MAX + 1):
        yc, width = band_y(kb, o)
        assert width == pytest.approx(8 * w)
        left, right = yc + width / 2, yc - width / 2           # 高い音ほど −y
        upper_c = 12 * (o + 2) - kb.lowest_midi                # 上の C(C1〜C8 はどのオクターブでもある)
        assert right == pytest.approx(_head_edges(kb, upper_c)[1], abs=1e-9)
        c = upper_c - 12
        if c >= 0:                                             # C0 はピアノにない(式だけで決まる)
            assert left == pytest.approx(_head_edges(kb, c)[0], abs=1e-9)


@pytest.mark.smoke
def test_band_body_moves_with_one_call():
    from src.render import scene
    cid = p.connect(p.DIRECT)
    try:
        kbd = scene.build_full_scene(cid, "piano")
        band = Band(kbd, 4)
        for o in (0, 3, 7, 4):
            band.move(o)
            pos, _ = p.getBasePositionAndOrientation(band.body, physicsClientId=cid)
            assert pos[1] == pytest.approx(band_y(kbd.kb, o)[0], abs=1e-9)
        # 鍵の前端より手前、上の端は鍵の上面
        g, piv = kbd.acts[0].key.kp, kbd.acts[0].key.pivot_world
        assert pos[0] < piv[0] + g.front_x
    finally:
        p.disconnect(cid)


@pytest.mark.smoke
def test_send_before_render_update():
    ctl = Controls(PC, 200.0)
    log = []
    keys = {p.B3G_RIGHT_ARROW: TRIG, ord("a"): TRIG}           # オクターブを上げて、同じ読み取りで A
    ok = input_step(ctl, keys, 0.0, lambda m: log.append(("send", m)) or True,
                    lambda ch: log.append(("render", tuple(ch))))
    assert ok
    assert [x[0] for x in log] == ["send", "render"]
    assert log[0][1][1].key == 51                              # 新しいオクターブの C5
    assert log[1][1] == ("octave",)


@pytest.mark.smoke
def test_auto_octave_script_stays_in_range():
    a = AutoOctave(0.0)
    seen = []
    t = 0.0
    while t < 20.0:
        k = a.keys(t)
        if p.B3G_RIGHT_ARROW in k or p.B3G_LEFT_ARROW in k:
            seen.append(a.octave)
        t += 0.002
    assert min(seen) == OCTAVE_MIN and max(seen) == OCTAVE_MAX
