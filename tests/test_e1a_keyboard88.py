"""E1a: ピアノ 88 鍵(A0〜C8)の物理。spec/piano/keyboard88.yaml、src/physics/piano/keyboard88.py。

  1) 88 鍵が組み上がる。白鍵 52・黒鍵 36 の頭が正しい位置に並ぶ(白鍵の中心は 23.5 mm おき、黒鍵は隣の白鍵の間)。
     休止の姿勢が全鍵で 13 鍵の鍵盤と同じ(許容 REST_TOL_RAD)。比べる相手は「接触の記憶を消すステップのずらし方」
     ((ステップ + key_index) % 4。action.py の MANIFOLD_EVERY)が同じ 13 鍵の鍵(C4〜D#4)。
     このずらし方だけで、13 鍵の中でもハンマーの休止の角度が 最大 1.5e-4 rad(頭で 約 20 µm)違う(E1a で確かめた。P0 からのもの)
  2) A0・C4・C8 を同じ押す力(200 gf)で押す → hammer_strike がちょうど 1 回、速さが 13 鍵の C4 と ±0.5 %
  3) ペダルを踏む → 88 本のダンパーが上がる(damper_lift 88 回)。離す → 戻る(damper_touch 88 回)。レールの高さは全鍵で同じ
計算時間の測定(判定しない、参考値)は tests/e1a_step_time.py。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pybullet as p
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.events.types import EventKind as K  # noqa: E402
from src.physics.piano.keyboard import PianoKeyboard  # noqa: E402
from src.physics.piano.keyboard88 import PianoKeyboard88  # noqa: E402
from test_piano_keyboard_p7 import press_cycles  # noqa: E402

REST_TOL_RAD = 1e-5       # 休止の角度の差(鍵の前端で 約 3 µm。並べる位置 y は力学に入らないので、ほぼ 0 のはず)
MANIFOLD_EVERY = 4        # action.py の MANIFOLD_EVERY(休止の比べる相手を選ぶ)
SPEED_TOL = 0.005         # 打弦の速さ ±0.5 %(E1a の指示)
A0, C4, C8 = 0, 39, 87    # 鍵の番号(MIDI 21・60・108)


@pytest.fixture(scope="module")
def kbd():
    kb = PianoKeyboard88(share_pose=False)
    yield kb
    kb.close()


@pytest.fixture(scope="module")
def c4_13():
    """13 鍵の鍵盤(演奏モードと同じ組み立て)。(鍵 0〜3 の休止の姿勢, C4 の打弦の速さ)。"""
    kb = PianoKeyboard(share_pose=False)
    v0 = len(kb.acts[0].log.strikes)
    rest = [(a.rest_pose, a.rep_rest, a.damper.rest_phi) for a in kb.acts[:MANIFOLD_EVERY]]
    press_cycles(kb, [0], 1)
    v = kb.acts[0].log.strikes[v0].speed
    kb.close()
    return rest, v


# ====================================================================== 1) 組み上がり・並び・休止
def test_layout_52_white_36_black():
    cid = p.connect(p.DIRECT)
    try:
        kb = PianoKeyboard88(cid=cid, share_pose=False, visuals=True, settle=False)   # 描画のプロセスと同じ組み立て
        assert kb.n == 88 and kb.note_name(0) == "A0" and kb.note_name(87) == "C8"
        assert (kb.midi(0), kb.midi(87), kb.index(21), kb.index(108), kb.index(20), kb.index(109)) == (21, 108, 0, 87, None, None)
        lay = kb.kb
        sharp = [k for k in range(88) if lay.is_sharp(k)]
        white = [k for k in range(88) if not lay.is_sharp(k)]
        assert (len(white), len(sharp)) == (52, 36)
        # 白鍵: 手前の全幅の部分の中心が 23.5 mm おき(高い音ほど −y)
        wy = np.array([lay.head_boxes(k)[0][2] for k in white])
        assert np.allclose(np.diff(wy), -lay.white_width, atol=1e-9)
        # 黒鍵: 隣の白鍵 2 本の中心の間にある
        for k in sharp:
            y = lay.head_boxes(k)[0][2]
            lo, hi = lay.head_boxes(k - 1)[0][2], lay.head_boxes(k + 1)[0][2]   # 黒鍵の両隣は必ず白鍵
            assert hi < y < lo, (kb.note_name(k), y, lo, hi)
        # アクション(支点)は半音ごとに等間隔。A0 の頭の中心 = A0 の胴の中心。オクターブ = 白鍵 7 本 = 半音 12 なので、
        # A1〜A7 も一致する(その間の鍵は、13 鍵と同じく頭と胴が少しずれる。C8 は 5.9 mm)
        for o in range(8):
            k = 12 * o
            assert abs(lay.head_boxes(k)[0][2] - kb.key_y(k)) < 1e-9, kb.note_name(k)
        assert kb.rail is not None   # リフトレールは 88 鍵で 1 本(見た目)
    finally:
        p.disconnect(cid)


def test_rest_pose_same_as_13_keys(kbd, c4_13):
    rests, _ = c4_13
    d = d_rep = d_phi = 0.0
    for x in kbd.acts:
        rest, rep, phi = rests[x.key_index % MANIFOLD_EVERY]
        d = max(d, max(abs(a - b) for a, b in zip(x.rest_pose, rest)))
        d_rep, d_phi = max(d_rep, abs(x.rep_rest - rep)), max(d_phi, abs(x.damper.rest_phi - phi))
    print(f"rest pose max diff vs 13-key keyboard: {d:.2e} rad, lever {d_rep:.2e}, damper {d_phi:.2e}")
    assert max(d, d_rep, d_phi) < REST_TOL_RAD


# ====================================================================== 2) A0・C4・C8 の打弦
def test_strike_a0_c4_c8(kbd, c4_13):
    _, v13 = c4_13
    out = {}
    for k in (A0, C4, C8):
        n0 = {j: kbd.ev.count(K.HAMMER_STRIKE, j) for j in range(kbd.n)}
        s0 = len(kbd.acts[k].log.strikes)
        press_cycles(kbd, [k], 1)
        got = {j: kbd.ev.count(K.HAMMER_STRIKE, j) - n0[j] for j in range(kbd.n)}
        assert got[k] == 1, (kbd.note_name(k), got[k])
        assert sum(got.values()) == 1          # ほかの鍵は鳴らない
        out[kbd.note_name(k)] = kbd.acts[k].log.strikes[s0].speed
    print("strike speed [m/s]:", {n: round(v, 4) for n, v in out.items()}, "13-key C4:", round(v13, 4))
    for v in out.values():
        assert abs(v / v13 - 1) < SPEED_TOL


# ====================================================================== 3) ペダル
def test_pedal_88_dampers(kbd):
    t0 = kbd.t
    kbd.set_pedal(True)
    for _ in range(300):
        kbd.step()
    t1 = kbd.t
    lifted = [kbd.ev.count(K.DAMPER_LIFT, k, t0, t1) for k in range(kbd.n)]
    up = [a.damper.state()[0] - a.damper.rest_phi for a in kbd.acts]
    assert lifted == [1] * 88, lifted
    assert len(set(kbd.rail_heights())) == 1
    assert min(up) > 0 or max(up) < 0          # 全部同じ向きに回った
    kbd.set_pedal(False)
    for _ in range(400):
        kbd.step()
    t2 = kbd.t
    touched = [kbd.ev.count(K.DAMPER_TOUCH, k, t1, t2) for k in range(kbd.n)]
    assert touched == [1] * 88, touched
    back = max(abs(a.damper.state()[0] - a.damper.rest_phi) for a in kbd.acts)
    print(f"damper angle at pedal down: {np.mean(up):.4f} rad, after release max diff {back:.2e} rad, "
          f"asleep after release {sum(a.asleep for a in kbd.acts)}/88")
    assert back < 1e-3


# ====================================================================== 計算時間(記録。判定しない)
@pytest.mark.realtime
@pytest.mark.slow
def test_88_keys_step_time_record():
    """4 つの場面(休止・和音・ペダル・ペダル + パッセージ)の 1 ステップの時間を測り、tests/output/e1a/ に書く(判定しない)。
    正式な値は、他のアプリを閉じて Terminal.app から流す。打弦の取りこぼし・二度出しだけは確かめる。"""
    import e1a_step_time as E
    kb = PianoKeyboard88(share_pose=True)
    try:
        for _ in range(500):
            kb.step()
        res = [E.run(kb, s, 10.0) for s in E.SCENES]
    finally:
        kb.close()
    print("\n" + "\n".join(E.stats_line(r) for r in res))
    E.OUT.mkdir(parents=True, exist_ok=True)
    E.plot(res, 1e-3)
    for r in res:
        assert r["n_strike"] == r["n_notes"], (r["scene"], r["n_strike"], r["n_notes"])
