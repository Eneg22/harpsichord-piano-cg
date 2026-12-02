"""H1: ハープシコード 61 鍵のリアルタイム演奏と、88 / 61 鍵の Tab の切り替え(src/physics/full_dual.py)の検収テスト。
GUI なしで確かめられる部分。

1. 切り替え(realtime)が無効のとき: 61 鍵の動画の道(試し弾きの姿勢とイベント)と、演奏モードのハープシコード 13 鍵が今と差 0
   (基準 tests/data/h1_baseline.json は H1 の変更の前のコードで作った)。ピアノの演奏モード・MIDI の再生・動画の差 0 は
   tests/test_r1b_play88.py::test_play_mode_and_midi_unchanged(R1a の基準)で確かめる
2. 有効のとき: pluck などのイベントの数が無効のときと同じ、時刻の差が 1 ms 以内
3. 入力: ハープシコードのオクターブの範囲(C1〜C6)、ないキーは何もしない、押したままオクターブを変えても離したときに元の鍵が離れる
4. 切り替え: Tab で押したままの鍵とペダルが離した扱い、オクターブと押す力が楽器ごとに残る、帯とカメラが楽器ごとに正しい位置
5. 物理と音のプロセスを GUI なしで立ち上げ、決まった入力を流すと hammer_strike と pluck が出る。終わったあと子のプロセスが残らない
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import pybullet as p
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

from src.audio.dual import HARPSICHORD, PIANO  # noqa: E402
from src.input.commands import Action, KeyCommand, PedalAction, PedalCommand  # noqa: E402
from src.physics.full_dual import HARP_OFFSET_M, DualControls  # noqa: E402

PC = tuple("awsedftgyhujk")
TRIG, DOWN, REL = p.KEY_WAS_TRIGGERED | p.KEY_IS_DOWN, p.KEY_IS_DOWN, p.KEY_WAS_RELEASED
TAB = 9


def _keys(msgs, name=None):
    return [(m[2].action, m[2].key) for m in msgs if m[0] == "key" and (name is None or m[1] == name)]


# ====================================================================== 1) 差 0
@pytest.mark.slow
def test_realtime_off_unchanged():
    from h1_common import BASELINE, harp13_hash, harp61_demo_hash
    base = json.loads(BASELINE.read_text(encoding="utf-8"))
    assert harp13_hash() == base["harp13"]
    assert harp61_demo_hash() == base["harp61_demo"]


# ====================================================================== 2) 有効のときのイベント
@pytest.mark.slow
@pytest.mark.parametrize("scene", ["passage", "pc_worst"])
def test_realtime_same_events_within_1ms(scene):
    from h1_common import run_scene
    from h1_measure import KINDS, compare
    r0 = run_scene(scene, 3.0, False)
    r1 = run_scene(scene, 3.0, True)
    d = compare(r0["events"], r1["events"])
    assert d["pluck"]["n0"] > 10
    for k in KINDS:
        assert d[k]["n0"] == d[k]["n1"] and d[k]["miss"] == 0, (k, d[k])
        assert d[k]["dt_max_ms"] <= 1.0 + 1e-6, (k, d[k])
    assert r1["awake_mean"] < 15 and r0["awake_mean"] == 61


# ====================================================================== 3) 入力
def test_harpsichord_octave_range_and_missing_notes():
    ctl = DualControls(PC, HARPSICHORD)
    o = ctl.oct[HARPSICHORD]
    assert o.octave == 4 and o.key_of(0) == 60 - 29            # 既定 C4、A = C4(鍵 31)
    for _ in range(10):
        ctl.poll({p.B3G_LEFT_ARROW: TRIG}, 0.0)
    assert o.octave == 1                                       # C1 で止まる
    msgs, _ = ctl.poll({ord("a"): TRIG}, 0.1)                  # C1(ハープシコードにない)= 何もしない
    assert _keys(msgs) == [] and ctl.n_out_of_range[HARPSICHORD] == 1
    msgs, _ = ctl.poll({ord("a"): REL, ord("f"): TRIG}, 0.2)   # F = F1(鍵 0)
    assert _keys(msgs) == [(Action.PRESS, 0)]
    ctl.poll({ord("f"): REL}, 0.3)
    for _ in range(10):
        ctl.poll({p.B3G_RIGHT_ARROW: TRIG}, 0.4)
    assert o.octave == 6                                       # C6 で止まる
    msgs, _ = ctl.poll({ord("f"): TRIG}, 0.5)                  # F6(鍵 60)= 最高音
    assert _keys(msgs) == [(Action.PRESS, 60)]
    msgs, _ = ctl.poll({ord("f"): DOWN, ord("t"): TRIG}, 0.6)  # F#6 = ない
    assert _keys(msgs) == []
    # Option はハープシコードでは何も送らない
    msgs, _ = ctl.poll({ord("f"): DOWN, p.B3G_ALT: TRIG}, 0.7)
    assert [m for m in msgs if m[0] == "pedal"] == []


def test_held_key_released_after_octave_change():
    ctl = DualControls(PC, HARPSICHORD)
    msgs, _ = ctl.poll({ord("a"): TRIG}, 0.0)                  # C4 = 鍵 31
    assert _keys(msgs) == [(Action.PRESS, 31)]
    ctl.poll({ord("a"): DOWN, p.B3G_RIGHT_ARROW: TRIG}, 0.1)   # 押したまま C5 へ
    msgs, _ = ctl.poll({ord("a"): REL}, 0.2)
    assert _keys(msgs) == [(Action.RELEASE, 31)]               # 押したときの鍵が離れる
    msgs, _ = ctl.poll({ord("a"): TRIG}, 0.3)
    assert _keys(msgs) == [(Action.PRESS, 43)]                 # 新しいオクターブ(C5)


def test_force_steps_per_instrument():
    ctl = DualControls(PC, HARPSICHORD)
    assert ctl.gf == {PIANO: 200.0, HARPSICHORD: 50.0}
    for _ in range(30):
        ctl.poll({p.B3G_UP_ARROW: TRIG}, 0.0)
    assert ctl.gf[HARPSICHORD] == 200.0                        # 上限 200 gf(13 鍵と同じ)
    for _ in range(30):
        ctl.poll({p.B3G_DOWN_ARROW: TRIG}, 0.0)
    assert ctl.gf[HARPSICHORD] == 10.0                         # 下限 10 gf
    assert ctl.gf[PIANO] == 200.0


# ====================================================================== 4) 切り替え
def test_tab_releases_and_keeps_octave_and_force_per_instrument():
    ctl = DualControls(PC, PIANO)
    ctl.poll({p.B3G_LEFT_ARROW: TRIG}, 0.0)                    # ピアノ: C3
    ctl.poll({p.B3G_UP_ARROW: TRIG}, 0.0)                      # ピアノ: 押す力を 1 段上げる
    gf_p = ctl.gf[PIANO]
    msgs, _ = ctl.poll({ord("a"): TRIG, p.B3G_ALT: TRIG}, 0.1)
    assert _keys(msgs, PIANO) == [(Action.PRESS, 48 - 21)]
    assert [m[2].action for m in msgs if m[0] == "pedal"] == [PedalAction.DOWN]
    msgs, ch = ctl.poll({ord("a"): DOWN, p.B3G_ALT: DOWN, TAB: TRIG}, 0.2)
    assert msgs[0][:2] == ("switch", HARPSICHORD) and "switch" in ch and ctl.active == HARPSICHORD
    assert ctl.oct[PIANO].held == [None] * 13                   # 押していた鍵は離した扱い(物理側で離す)
    # 押したままのキーを離しても、どちらの楽器にも何もしない。Option もハープシコードでは何もしない
    msgs, _ = ctl.poll({ord("a"): REL, p.B3G_ALT: REL}, 0.3)
    assert _keys(msgs) == [] and [m for m in msgs if m[0] == "pedal"] == []
    ctl.poll({p.B3G_RIGHT_ARROW: TRIG}, 0.4)                   # ハープシコード: C5
    ctl.poll({p.B3G_DOWN_ARROW: TRIG}, 0.4)                    # ハープシコード: 40 gf
    msgs, _ = ctl.poll({ord("a"): TRIG}, 0.5)
    assert _keys(msgs, HARPSICHORD) == [(Action.PRESS, 72 - 29)] and msgs[0][2].strength_gf == 40.0
    ctl.poll({ord("a"): DOWN, TAB: TRIG}, 0.6)                 # ピアノへ戻る
    assert ctl.active == PIANO and ctl.oct[PIANO].octave == 3 and ctl.gf[PIANO] == gf_p
    assert ctl.oct[HARPSICHORD].octave == 5 and ctl.gf[HARPSICHORD] == 40.0
    # Shift + Tab は何もしない
    msgs, ch = ctl.poll({p.B3G_SHIFT: TRIG, TAB: TRIG}, 0.7)
    assert ctl.active == PIANO and "switch" not in ch


def test_physics_release_all_on_switch():
    """物理の側: 切り替えのとき、前の楽器の押したままの鍵(とピアノのペダル)を離す。"""
    from src.physics.full_dual import HarpRT, PianoRT
    h = HarpRT(sink=None)
    try:
        h.apply(KeyCommand(Action.PRESS, 31, 50.0, 0.0, "t"))
        assert h.kbd.keys[31].key._front_force > 0
        h.release_all(0.0)
        assert h.ki.pressed_keys() == [] and h.kbd.keys[31].key._front_force == 0
    finally:
        h.close()
    pr = PianoRT(sink=None)
    try:
        pr.apply(KeyCommand(Action.PRESS, 39, 200.0, 0.0, "t"))
        pr.apply_pedal(PedalCommand(PedalAction.DOWN, "sustain", 0.0, "t"))
        assert pr.pedal.down
        pr.release_all(0.0)
        assert pr.ki.pressed_keys() == [] and not pr.pedal.down and not pr.kbd.pedal
    finally:
        pr.close()


def test_bands_and_cameras_per_instrument():
    """帯は楽器ごとに、C(o) の頭の左端〜C(o+1) の頭の右端(ハープシコードは描画のずれ込み)。カメラはずれを足した注視点。"""
    from src.physics.full_dual import HarpBand, gui_camera
    from src.physics.keyboard61 import HarpsichordKeyboard61
    from src.physics.piano.play88 import BAND_MARGIN_M, band_y
    from src.render import scene
    cid = p.connect(p.DIRECT)
    try:
        kbd = HarpsichordKeyboard61(cid)
        band = HarpBand(kbd, 4)
        kb = kbd.kb
        for o in (1, 4, 6):
            band.move(o)
            pos, _ = p.getBasePositionAndOrientation(band.body, physicsClientId=cid)
            k_c = 12 * (o + 1) - 29                                 # C(o) の鍵(C1 はない → 頭の並び方の式で同じ位置)
            # C(o) の頭の左端は、F1 の頭の中心から (C(o) の u − F1 の u) だけ右(−y)。帯の中心 = その先 4 白鍵
            y_c = kb._y_of_u((o + 1) * 7 * kb.white_width + 4 * kb.white_width)
            assert abs(pos[1] - (y_c + HARP_OFFSET_M[1])) < 1e-9
            assert abs(band_y(kb, o)[1] - 8 * kb.white_width) < 1e-12
            if 0 <= k_c < kbd.n:
                head = kb.head_boxes(k_c)[0]                         # C の頭(手前の全幅の板)の中心と幅
                left = head[2] + head[3] / 2 + kb.head_gap / 2      # C の頭の左端(+y)
                assert abs((pos[1] - HARP_OFFSET_M[1]) + 4 * kb.white_width - left) < 1e-9
        vis = p.getVisualShapeData(band.body, physicsClientId=cid)[0]
        assert abs(vis[3][1] - (8 * kb.white_width - 2 * BAND_MARGIN_M)) < 1e-9
        # 帯は鍵の頭の手前(押しても当たらない。見た目だけ)
        a = kbd.keys[0]
        assert pos[0] < a.key.pivot_world[0] + a.key.kp.front_x + HARP_OFFSET_M[0]
    finally:
        p.disconnect(cid)
    for name, off in ((PIANO, (0.0, 0.0, 0.0)), (HARPSICHORD, HARP_OFFSET_M)):
        view = scene.load_full_view(instrument=name)
        for n in (1, 2, 3):
            c = gui_camera(view, n, off)
            assert c["cameraTargetPosition"] == [view[n]["target"][i] + off[i] for i in range(3)]
    # もう一方の楽器が画面に入らない: 楽器の外形の点を、両方の楽器のカメラ 1・2・3 に投影して、画面の外(端を ±1 として 0.3 以上外)
    import numpy as np
    box = {PIANO: ((-0.35, 0.45), (-1.23, 0.04), (0.0, 0.25)), HARPSICHORD: ((-0.35, 0.8), (-0.84, 0.01), (0.0, 0.25))}
    offs = {PIANO: (0.0, 0.0, 0.0), HARPSICHORD: HARP_OFFSET_M}
    for name, other in ((PIANO, HARPSICHORD), (HARPSICHORD, PIANO)):
        (x0, x1), (y0, y1), (z0, z1) = box[other]
        o = offs[other]
        pts = np.array([[x + o[0], y + o[1], z + o[2], 1] for x in np.linspace(x0, x1, 6) for y in np.linspace(y0, y1, 25)
                        for z in (z0, z1)])
        view = scene.load_full_view(instrument=name)
        proj = np.array(scene.projection_matrix(view)).reshape(4, 4).T
        for n in (1, 2, 3):
            c = gui_camera(view, n, offs[name])
            V = np.array(p.computeViewMatrixFromYawPitchRoll(c["cameraTargetPosition"], c["cameraDistance"], c["cameraYaw"],
                                                             c["cameraPitch"], 0, 2)).reshape(4, 4).T
            clip = (proj @ V @ pts.T).T
            front = clip[:, 3] > 0
            ndc = np.abs(clip[front, :2] / clip[front, 3:4]).max(axis=1)
            assert (ndc > 1.3).all(), (name, n, float(ndc.min()))


# ====================================================================== 5) 物理と音のプロセス(GUI なし)
def _run_headless(script, start=PIANO, timeout=240.0) -> dict:
    from src.physics.full_dual import N_POSE, SPECS, physics_main
    from src.physics.pose_share import HEADER
    ctx = mp.get_context("spawn")
    poses = {n: ctx.Array("d", HEADER + SPECS[n].n_keys * N_POSE[n], lock=True) for n in (PIANO, HARPSICHORD)}
    in_recv, in_send = ctx.Pipe(duplex=False)
    st_recv, st_send = ctx.Pipe(duplex=False)
    cfg = dict(dt=None, speed=1.0, mute=False, blocksize=None, latency=None, audio="null", instrument=start)
    proc = ctx.Process(target=physics_main, args=(cfg, poses, in_recv, st_send), daemon=False)
    proc.start()
    in_recv.close()
    st_send.close()
    try:
        assert st_recv.poll(timeout), "physics did not get ready"
        kind, _ = st_recv.recv()
        assert kind == "ready"
        in_send.send(("go",))
        t0 = time.perf_counter()
        for t, msg in script:
            while time.perf_counter() - t0 < t:
                time.sleep(0.001)
            if msg[0] == "switch":
                msg = ("switch", msg[1], time.perf_counter())
            in_send.send(msg)
        in_send.send(("stop", "test"))
        assert st_recv.poll(30.0), "no report"
        kind, res = st_recv.recv()
        assert kind == "done"
        proc.join(timeout=10.0)
        res["exitcode"] = proc.exitcode
        res["pose_count"] = {n: poses[n][0] for n in poses}
        return res
    finally:
        if proc.is_alive():
            proc.terminate()
            proc.join(2.0)


def _k(t, name, action, k, gf=None):
    return (t, ("key", name, KeyCommand(action, k, gf, 0.0, "test")))


@pytest.mark.slow
def test_headless_switch_piano_harpsichord():
    P, H, PR, RL = PIANO, HARPSICHORD, Action.PRESS, Action.RELEASE
    pch, hch = (39, 43, 46, 51), (31, 35, 38, 43)               # C4 E4 G4 C5(ピアノ / ハープシコードの番号)
    script = [_k(0.3, P, PR, 39, 200.0), _k(0.6, P, RL, 39),                                  # ピアノ 単音
              *[_k(1.0, P, PR, k, 400.0) for k in pch], *[_k(1.4, P, RL, k) for k in pch],    # ピアノ 和音
              (1.6, ("pedal", P, PedalCommand(PedalAction.DOWN, "sustain", 0.0, "test"))),
              _k(1.7, P, PR, 20, 300.0),                                                       # 押したまま Tab
              (1.9, ("switch", H)),
              _k(1.95, P, RL, 20),                                                             # 前の楽器あて = 捨てる
              _k(2.2, H, PR, 31, 50.0), _k(2.5, H, RL, 31),                                    # ハープシコード 単音
              *[_k(2.8, H, PR, k, 80.0) for k in hch], *[_k(3.2, H, RL, k) for k in hch],     # 和音
              _k(3.4, H, PR, 0, 50.0), _k(3.4, H, PR, 60, 50.0),                               # F1・F6
              (3.6, ("switch", P)),                                                            # 押したまま Tab
              _k(4.0, P, PR, 39, 200.0), _k(4.2, P, RL, 39), (4.6, ("reset", P))]
    res = _run_headless(script)
    out = ROOT / "tests" / "output" / "h1"
    out.mkdir(parents=True, exist_ok=True)
    (out / "headless.json").write_text(json.dumps({k: v for k, v in res.items() if k != "lines"}, indent=1,
                                                  default=str), encoding="utf-8")
    print("\n".join(res["lines"]))
    cp, ch = res["per"][P]["counts"], res["per"][H]["counts"]
    assert res["exitcode"] == 0
    assert cp["presses"] == 7 and cp["hammer_strike"] == 7, cp
    assert ch["presses"] == 7 and ch["pluck"] == 7, ch                 # 1 打鍵 1 回
    assert ch["pass_down"] == 7 and ch["damper_touch"] == 7, ch        # 押したままの F1・F6 も Tab で離れた
    assert cp["pedal_down"] == 1 and cp["pedal_up"] == 1, cp           # ペダルも Tab で離れた
    assert len(res["switches"]) == 2 and res["n_dropped"] == 1
    for n in (P, H):
        assert res["per"][n]["press_to_strike_ms"]["n"] == 7
    a = res["audio"]
    assert a["n_events"] > 0 and a["peak"] > 0.01 and a["n_underflow"] == 0, a
    assert res["pose_count"][P] > 100 and res["pose_count"][H] > 10
    assert not res["audio_alive"]
    time.sleep(0.2)
    with pytest.raises(ProcessLookupError):
        os.kill(res["audio_pid"], 0)
    assert mp.active_children() == []


@pytest.mark.smoke
def test_entry_routes_full_mode(monkeypatch):
    import src.physics.dual_gui as dg
    import src.physics.full_dual as fd
    import src.physics.keyboard_gui as kg
    called = []
    monkeypatch.setattr(fd, "main_full_dual", lambda a: called.append(("full", a.instrument)))
    monkeypatch.setattr(dg, "main_dual", lambda a: called.append(("play", a.instrument)))
    for argv in (["--mode", "full"], ["--mode", "full", "--instrument", "harpsichord"], [], ["--instrument", "piano"]):
        monkeypatch.setattr(sys, "argv", ["keyboard_gui", *argv])
        kg.main()
    assert called == [("full", "piano"), ("full", "harpsichord"), ("play", "harpsichord"), ("play", "piano")]
