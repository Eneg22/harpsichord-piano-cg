"""E1b: ハプシコード 61 鍵(F1〜F6)。spec/harpsichord/keyboard61.yaml・spec/audio/harpsichord61.yaml。

  1) 61 鍵が組み上がる。白鍵 36・黒鍵 25 の頭が正しい位置に並ぶ。休止の姿勢が全鍵で 13 鍵の鍵と同じ
     (白鍵は 13 鍵の C4、黒鍵は 13 鍵の C#4 と比べる。黒鍵は形と釣り合いが白鍵と違うため)
  2) F1・C4・F6 を押す → pluck がちょうど 1 回。押してから pluck までの時間と、鍵の沈みの動きが 13 鍵の C4 と同じ
  3) 音高: 61 鍵すべてで、合成の第 1 倍音(8')が目標(平均律 × √(1+B))の ±2 セント以内(合成の音から測る)
  4) 試し弾き(score.harpsichord_demo_score)をヘッドレスで流す → 楽譜の音の数だけ pluck(鍵ごとに数える)。
     C4〜C5 の鍵の音が 13 鍵の音源(演奏の既定)と差 0
  5) 演奏モード(13 鍵)の音源の値が今までと同じ(61 鍵の規則は既定で無効)。演奏モードの動き・ピアノ 88 鍵は
     既存のテスト(test_keyboard_h6・test_k1_switch・test_e1a_*・test_e2b_piano88 など)で確かめる
出力は作らない(tests/e1b_outputs.py が tests/output/e1b/ に作る)。
"""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pybullet as p
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.events.keyboard_events import KeyboardEventLayer  # noqa: E402
from src.events.types import Event, EventKind  # noqa: E402
from src.input.commands import GF, KeyboardInput  # noqa: E402
from src.physics.keyboard import build_keyboard  # noqa: E402
from src.physics.keyboard61 import HarpsichordKeyboard61  # noqa: E402

REST_TOL_RAD = 1e-6       # 休止の角度・位置の差(並べる位置 y と弦の長さは力学に入らないので、ほぼ 0 のはず)
MOTION_TOL_RAD = 1e-6     # 押したときの鍵の角度の差(全ステップの最大)
CENT_TOL = 2.0            # 指示の ±2 セント
FS = 48000.0
F1, C4, F6 = 0, 31, 60    # 61 鍵の鍵の番号(MIDI 29・60・89)
PRESS_GF = 50.0           # 13 鍵の既定の押す力


def settled61(cid: int) -> HarpsichordKeyboard61:
    k = HarpsichordKeyboard61(cid)
    k.settle(0.3)
    return k


def run_press(kbd, keys: list[int], seconds: float = 0.6, hold: float = 0.3, watch: int | None = None):
    """keys を同時に hold 秒押して離す。(イベントの列, 鍵 watch の角度の列)。"""
    dt = kbd.sim.time_step
    ev = KeyboardEventLayer(kbd.n)
    ev.update(0.0, kbd.event_samples())
    ki = KeyboardInput(kbd.n, default_gf=PRESS_GF)
    for k in keys:
        ki.press(k)
    ang = []
    for i in range(int(round(seconds / dt))):
        if abs(i * dt - hold) < dt / 2:
            for k in keys:
                ki.release(k)
        for k in range(kbd.n):
            kbd.set_force(k, ki.force(k))
        kbd.step()
        ev.update((i + 1) * dt, kbd.event_samples())
        if watch is not None:
            ang.append(p.getJointState(kbd.keys[watch].key.body, 0, physicsClientId=kbd.cid)[0])
    return ev.events, np.array(ang)


@pytest.fixture(scope="module")
def ref13():
    """13 鍵の鍵盤(演奏モードと同じ組み立て)。(C4 の休止の姿勢, C#4 の休止の姿勢, C4 を押したときの (pluck の時刻, 角度の列))。"""
    cid = p.connect(p.DIRECT)
    try:
        kb, _, _ = build_keyboard(cid)
        kb.settle(0.3)
        from src.physics.pose_share import joint_map
        jm = joint_map(kb)
        rest = []
        for kb_, kj, jb, jj in jm[:2]:
            rest.append([p.getJointState(kb_, kj[0], physicsClientId=cid)[0]]
                        + [s[0] for s in p.getJointStates(jb, jj, physicsClientId=cid)])
        evs, ang = run_press(kb, [0], watch=0)
        t_pl = [e.t_sim for e in evs if e.kind == EventKind.PLUCK]
        return rest[0], rest[1], t_pl, ang
    finally:
        p.disconnect(cid)


# ====================================================================== 1) 組み上がり・並び・休止
def test_layout_36_white_25_black():
    cid = p.connect(p.DIRECT)
    try:
        kb = HarpsichordKeyboard61(cid)
        assert kb.n == 61 and kb.note_name(0) == "F1" and kb.note_name(60) == "F6" and kb.note_name(31) == "C4"
        assert (kb.midi(0), kb.midi(60), kb.index(29), kb.index(89), kb.index(28), kb.index(90)) == (29, 89, 0, 60, None, None)
        lay = kb.kb
        sharp = [k for k in range(61) if lay.is_sharp(k)]
        white = [k for k in range(61) if not lay.is_sharp(k)]
        assert (len(white), len(sharp)) == (36, 25)
        wy = np.array([lay.head_boxes(k)[0][2] for k in white])        # 白鍵: 手前の部分の中心が 23.5 mm おき
        assert np.allclose(np.diff(wy), -lay.white_width, atol=1e-9)
        for k in sharp:                                                 # 黒鍵: 隣の白鍵 2 本の中心の間
            y = lay.head_boxes(k)[0][2]
            lo, hi = lay.head_boxes(k - 1)[0][2], lay.head_boxes(k + 1)[0][2]
            assert hi < y < lo, (kb.note_name(k), y, lo, hi)
        for o in range(6):                                              # F の頭の中心 = F の胴の中心(オクターブごと)
            k = 12 * o
            assert abs(lay.head_boxes(k)[0][2] - lay.key_y(k)) < 1e-9, kb.note_name(k)
        # 機構は半音ごとに等間隔(支点の y)
        ys = [p.getBasePositionAndOrientation(a.key.body, physicsClientId=cid)[0][1] for a in kb.keys]
        assert np.allclose(np.diff(ys), -lay.pitch, atol=1e-9)
        # C4 から上の弦の長さは 13 鍵と同じ式(C4 = 700 mm、C5 = 350 mm)
        assert abs(kb.keys[C4].jp.string_length - 0.700) < 1e-9 and abs(kb.keys[C4 + 12].jp.string_length - 0.350) < 1e-9
    finally:
        p.disconnect(cid)


def test_rest_pose_same_as_13_keys(ref13):
    rest_c4, rest_cs4, _, _ = ref13
    cid = p.connect(p.DIRECT)
    try:
        kb = settled61(cid)
        q = np.array(kb.pose_angles()).reshape(kb.n, 5)
        worst = 0.0
        for k in range(kb.n):
            ref = rest_cs4 if kb.kb.is_sharp(k) else rest_c4
            d = float(np.max(np.abs(q[k] - np.array(ref))))
            worst = max(worst, d)
            assert d < REST_TOL_RAD, (kb.note_name(k), d)
        print(f"rest pose: max diff {worst:.2e}")
    finally:
        p.disconnect(cid)


# ====================================================================== 2) F1・C4・F6 を押す
@pytest.mark.parametrize("key", [F1, C4, F6], ids=["F1", "C4", "F6"])
def test_press_one_pluck_same_motion(ref13, key):
    _, _, t_ref, ang_ref = ref13
    assert len(t_ref) == 1
    cid = p.connect(p.DIRECT)
    try:
        kb = settled61(cid)
        evs, ang = run_press(kb, [key], watch=key)
        plucks = [e for e in evs if e.kind == EventKind.PLUCK]
        assert len(plucks) == 1 and plucks[0].key_id == key
        assert abs(plucks[0].t_sim - t_ref[0]) < 1e-9, (plucks[0].t_sim, t_ref[0])
        assert all(e.key_id == key for e in evs)            # ほかの鍵のイベントは出ない
        assert float(np.max(np.abs(ang - ang_ref))) < MOTION_TOL_RAD
        for kind in (EventKind.DAMPER_LIFT, EventKind.DAMPER_TOUCH):
            assert sum(1 for e in evs if e.kind == kind) == 1
    finally:
        p.disconnect(cid)


# ====================================================================== 3) 音高
def first_partial_hz(y: np.ndarray, fs: float, f_guess: float) -> float:
    """f_guess の近く(±3 %)のスペクトルの山の周波数(Hann 窓、ゼロ詰め、放物線の補間)。"""
    w = y * np.hanning(len(y))
    nfft = 1 << 22
    S = np.abs(np.fft.rfft(w, nfft))
    f = np.fft.rfftfreq(nfft, 1 / fs)
    band = np.nonzero((f > f_guess * 0.97) & (f < f_guess * 1.03))[0]
    i = band[np.argmax(S[band])]
    a, b, c = np.log(S[i - 1:i + 2])
    return float(f[i] + 0.5 * (a - c) / (a - 2 * b + c) * (f[1] - f[0]))


@pytest.fixture(scope="module")
def synth61_params():
    from src.audio.harpsichord61 import load_harpsichord61_params
    return load_harpsichord61_params()


def test_pitch_all_61_within_2_cents(synth61_params):
    from src.audio.waveguide import WaveguideSynth
    prm = synth61_params
    syn = WaveguideSynth(FS, prm)
    seg = int(3.5 * FS)
    bad, worst = [], 0.0
    for k in range(prm.n_keys):
        for kind in (EventKind.DAMPER_LIFT, EventKind.PLUCK):
            syn.handle(Event(kind, 0.0, 0.0, k, k))
        y = syn.render(seg).astype(np.float64)
        syn.handle(Event(EventKind.DAMPER_TOUCH, 0.0, 0.0, k, k))
        syn.render(int(1.0 * FS))                         # ダンパーで止める(次の鍵の窓に残さない)
        d = syn.designs[k * syn.n_per_key]
        target = d.partial_f_target[0] - d.shift_hz        # V の目標から 2 本のずらし分を戻す = 平均律 × √(1+B)
        f0_et = prm.a4 * 2 ** ((prm.lowest_midi + k - 69) / 12)
        assert abs(target / (f0_et * np.sqrt(1 + prm.B(f0_et))) - 1) < 1e-9
        f = first_partial_hz(y[int(0.2 * FS):], FS, target)
        c = 1200 * np.log2(f / target)
        worst = max(worst, abs(c))
        if abs(c) > CENT_TOL:
            bad.append((d.name, round(c, 2)))
    print(f"pitch: worst {worst:.2f} cents")
    assert not bad, bad


# ====================================================================== 4) 試し弾き
@pytest.fixture(scope="module")
def demo_rec():
    from src.render.record import run_physics_harpsichord
    from src.render.score import harpsichord_demo_score
    sc = harpsichord_demo_score()
    return sc, run_physics_harpsichord(sc, fps=30.0)


def test_demo_one_pluck_per_note(demo_rec):
    sc, rec = demo_rec
    want: dict[int, int] = {}
    for n in sc.notes:
        want[n.midi] = want.get(n.midi, 0) + 1
    got: dict[int, int] = {}
    for e in rec.events:
        if e.kind == EventKind.PLUCK:
            got[e.key_id] = got.get(e.key_id, 0) + 1
    assert got == want, {m: (want.get(m), got.get(m)) for m in set(want) | set(got) if want.get(m) != got.get(m)}
    assert rec.poses.shape[1:] == (61, 5) and np.isfinite(rec.poses).all()


def test_demo_c4_c5_same_as_13_key_synth(demo_rec, synth61_params):
    """C4〜C5(MIDI 60〜72)のイベントだけを、61 鍵の音源と 13 鍵の音源(演奏の既定)で鳴らす → 同じ音(差 0)。
    61 鍵の全体の音量が 13 鍵と違う値になったときは、13 鍵の値にそろえて比べる(音色の差 0 を確かめるため)。"""
    from src.audio.synths import load_synth_params
    from src.render import audio_export as A
    sc, rec = demo_rec
    evs = [e for e in rec.events if 60 <= e.key_id <= 72]
    p13 = load_synth_params()
    p61 = replace(synth61_params, master_gain_db=p13.master_gain_db)
    y61 = A.render(A.to_keys61(evs)[0], sc.length, params=p61)
    y13 = A.render([replace(e, key_id=e.key_id - 60, string_id=e.key_id - 60) for e in evs], sc.length, params=p13)
    assert np.abs(y13).max() > 0.05
    assert np.array_equal(y61, y13), float(np.abs(y61 - y13).max())


# ====================================================================== 5) 13 鍵の音源は今までと同じ値
def test_13_key_synth_rules_disabled():
    from src.audio.synths import load_synth_params
    p13 = load_synth_params()
    assert (p13.lowest_midi, p13.n_keys, p13.ref_lo_midi, p13.ref_hi_midi, p13.T60_max, p13.bass_fast_T60_exp,
            p13.beat_follow_pitch, p13.fir_follow_pitch, p13.polarity_by_midi) == (60, 13, None, None, 0.0, 0.0,
                                                                                   False, False, False)
    assert all(p13.fir_half_for(k) == p13.fir_half and p13.pitch_ratio(k) == 1.0 for k in range(13))
