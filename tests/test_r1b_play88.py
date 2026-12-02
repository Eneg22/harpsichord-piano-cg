"""R1b: ピアノ 88 鍵のリアルタイム演奏(src/physics/piano/play88.py)の検収テスト(GUI なしで確かめられる部分)。

1. 入力の割り当て(smoke): オクターブの範囲(C0〜C7 で止まる)、ピアノにない音のキーは何もしない、
   押したままオクターブを変えても離したときに元の鍵が離れる、押す力の範囲(60〜1000 gf)
2. 物理と音のプロセスを GUI なしで立ち上げ(音は null の出力 = デバイスを開かず同じ音源を実時間で回す)、
   単音・和音・ペダルの踏み替えを流すと、hammer_strike と音が出る。終わったあと子のプロセスが残らない(slow、約 1 分)
3. 演奏モード(13 鍵)と MIDI の再生・動画の物理は差 0(tests/data/r1a_baseline.json。slow)
4. ハープシコードの --mode full は今のまま開ける(組み立ての関数を DIRECT で)。入口の振り分け(smoke)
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
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from src.input.commands import Action, KeyCommand, PedalAction, PedalCommand  # noqa: E402
from src.physics.piano.play88 import Controls, OctaveKeys  # noqa: E402

PC = ("a", "w", "s", "e", "d", "f", "t", "g", "y", "h", "u", "j", "k")
TRIG, REL, DOWN = p.KEY_WAS_TRIGGERED, p.KEY_WAS_RELEASED, p.KEY_IS_DOWN


def code(c: str) -> int:
    return ord(c)


# ====================================================================== 1) 入力の割り当て
@pytest.mark.smoke
def test_octave_range_and_out_of_piano_keys():
    o = OctaveKeys()
    assert o.label() == "C4" and o.key_of(0) == 39 and o.key_of(12) == 51      # C4〜C5(A0 = 0)
    for _ in range(10):
        o.shift(-1)
    assert o.octave == 0 and not o.shift(-1)
    # C0: A0(H)・A#0(U)・B0(J)・C1(K)だけがピアノにある
    assert [o.key_of(j) for j in range(13)] == [None] * 9 + [0, 1, 2, 3]
    assert o.press(0, 200.0, 0.0) == [] and o.release(0, 0.1) == []              # ピアノにない音: 何もしない
    assert o.press(9, 200.0, 0.0)[0].key == 0
    for _ in range(10):
        o.shift(+1)
    assert o.octave == 7 and not o.shift(+1)
    assert [o.key_of(j) for j in range(13)] == list(range(75, 88))               # C7〜C8(C8 = 87)


@pytest.mark.smoke
def test_held_key_keeps_its_note_across_octave_change():
    o = OctaveKeys()
    (c,) = o.press(0, 300.0, 0.0)                    # A = C4
    assert c.action == Action.PRESS and c.key == 39 and c.strength_gf == 300.0
    o.shift(+1)
    (r,) = o.release(0, 0.5)                         # 離したときは C4(押したときの音)
    assert r.action == Action.RELEASE and r.key == 39
    # 2 つのキーが同じ鍵: A(C4)を押したまま 1 つ下げて K(C4)を押す → 両方を離したときに離す
    o = OctaveKeys()
    assert len(o.press(0, 200.0, 0.0)) == 1
    o.shift(-1)
    assert o.press(12, 200.0, 0.1) == []             # すでに押している鍵
    assert o.release(0, 0.2) == []                   # まだ K で押している
    (r,) = o.release(12, 0.3)
    assert r.key == 39


@pytest.mark.smoke
def test_controls_keys_octave_force_and_safety_net():
    ctl = Controls(PC, 200.0)
    msgs, ch = ctl.poll({code("a"): TRIG}, 0.0)
    assert msgs == [("key", KeyCommand(Action.PRESS, 39, 200.0, 0.0, "pc"))] and ch == []
    msgs, ch = ctl.poll({p.B3G_RIGHT_ARROW: TRIG, code("a"): DOWN}, 0.01)
    assert msgs == [] and ch == ["octave"] and ctl.oct.label() == "C5"
    msgs, _ = ctl.poll({code("a"): REL}, 0.02)
    assert msgs[0][1].action == Action.RELEASE and msgs[0][1].key == 39       # 押したときの C4
    # 同じ読み取りでオクターブを変えて押したキーは、新しいオクターブで鳴る
    msgs, _ = ctl.poll({p.B3G_LEFT_ARROW: TRIG, code("s"): TRIG}, 0.03)
    assert msgs[0][1].key == 41                                                # D4
    # 押す力: 13 鍵のピアノと同じ段で 60〜1000 gf に止まる。変わったときだけ "force"
    for _ in range(30):
        ctl.poll({p.B3G_UP_ARROW: TRIG, code("s"): DOWN}, 0.04)
    assert ctl.gf == 1000.0
    _, ch = ctl.poll({p.B3G_UP_ARROW: TRIG, code("s"): DOWN}, 0.05)
    assert ch == []
    for _ in range(30):
        ctl.poll({p.B3G_DOWN_ARROW: TRIG, code("s"): DOWN}, 0.06)
    assert ctl.gf == 60.0
    # ペダル・R・カメラ・V。Space・Tab は何もしない
    msgs, ch = ctl.poll({p.B3G_ALT: TRIG, ord("r"): TRIG, ord("2"): TRIG, ord("v"): TRIG, ord(" "): TRIG,
                         p.B3G_TAB if hasattr(p, "B3G_TAB") else 9: TRIG, code("s"): DOWN}, 0.07)
    assert ("reset",) in msgs and any(m[0] == "pedal" and m[1].action == PedalAction.DOWN for m in msgs)
    assert ("camera", 2) in ch and "print_camera" in ch and len(msgs) == 2
    # B1 の安全網: S の「押している」が 0.3 s 返らなければ離す(押したときの鍵 D4)
    msgs, _ = ctl.poll({p.B3G_ALT: DOWN}, 0.5)
    assert [(m[1].action, m[1].key, m[1].source) for m in msgs if m[0] == "key"] == [(Action.RELEASE, 41, "pc-safety")]


# ====================================================================== 2) 物理と音のプロセス(GUI なし)
def _run_headless(script, cfg_extra=None, timeout=180.0) -> dict:
    from src.physics.piano.gui import N_POSE
    from src.physics.piano.play88 import N_KEYS, physics_main
    from src.physics.pose_share import HEADER
    ctx = mp.get_context("spawn")
    pose = ctx.Array("d", HEADER + N_KEYS * N_POSE, lock=True)
    in_recv, in_send = ctx.Pipe(duplex=False)
    st_recv, st_send = ctx.Pipe(duplex=False)
    cfg = dict(dt=None, speed=1.0, mute=False, blocksize=None, latency=None, audio="null")
    cfg.update(cfg_extra or {})
    proc = ctx.Process(target=physics_main, args=(cfg, pose, in_recv, st_send), daemon=False)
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
            in_send.send(msg)
        in_send.send(("stop", "test"))
        assert st_recv.poll(30.0), "no report"
        kind, res = st_recv.recv()
        assert kind == "done"
        proc.join(timeout=10.0)
        res["exitcode"] = proc.exitcode
        res["pose_count"] = pose[0]
        return res
    finally:
        if proc.is_alive():
            proc.terminate()
            proc.join(2.0)


def _press(t, k, gf=200.0):
    return (t, ("key", KeyCommand(Action.PRESS, k, gf, t, "test")))


def _release(t, k):
    return (t, ("key", KeyCommand(Action.RELEASE, k, None, t, "test")))


def _pedal(t, down):
    return (t, ("pedal", PedalCommand(PedalAction.DOWN if down else PedalAction.UP, "sustain", t, "test")))


@pytest.mark.slow
def test_headless_physics_and_sound():
    chord = (39, 43, 46, 51)                         # C4 E4 G4 C5
    script = [_press(0.3, 39), _release(0.6, 39),                       # 単音
              *[_press(1.0, k, 400.0) for k in chord], *[_release(1.4, k) for k in chord],   # 和音
              _pedal(1.8, True), _press(1.9, 20), _press(2.0, 70, 600.0),                    # ペダルの踏み替え
              _release(2.2, 20), _release(2.2, 70), _pedal(2.5, False), _pedal(2.55, True),
              _press(2.6, 0, 1000.0), _press(2.6, 87, 1000.0), _release(2.9, 0), _release(2.9, 87),
              _pedal(3.2, False), (3.8, ("reset",))]
    res = _run_headless(script)
    out = ROOT / "tests" / "output" / "r1b"
    out.mkdir(parents=True, exist_ok=True)
    (out / "headless.json").write_text(json.dumps({k: v for k, v in res.items() if k != "lines"}, indent=1,
                                                  default=str), encoding="utf-8")
    print("\n".join(res["lines"]))
    c = res["counts"]
    assert res["exitcode"] == 0
    assert c["presses"] == 9 and c["hammer_strike"] == 9, c          # 1 打鍵 1 回
    assert c["pedal_down"] == 2 and c["pedal_up"] == 2
    assert c["damper_lift"] >= 88 and c["damper_touch"] >= 88, c       # ペダルで 88 鍵のダンパーが上がり、下りる
    a = res["audio"]
    assert a["n_events"] > 0 and a["peak"] > 0.01, a                  # 音が出る
    assert a["n_underflow"] == 0
    assert res["pose_count"] > 100                                     # 姿勢を共有メモリに書いている
    assert res["warmup_steps"] < 2000                                  # 実時間の前に全鍵が計算の側に移った
    # 子のプロセスが残らない(物理は終了、音声は物理が止めた)
    assert not res["audio_alive"]
    time.sleep(0.2)
    with pytest.raises(ProcessLookupError):
        os.kill(res["audio_pid"], 0)
    assert mp.active_children() == []


# ====================================================================== 3) 差 0
@pytest.mark.slow
def test_play_mode_and_midi_unchanged():
    from r1a_common import BASELINE, demo88_hash, keys13_hash
    base = json.loads(BASELINE.read_text(encoding="utf-8"))
    assert keys13_hash() == base["keys13"]
    assert demo88_hash() == base["demo88"]


# ====================================================================== 4) ハープシコードの --mode full と入口
@pytest.mark.smoke
def test_harpsichord_full_still_builds():
    from src.render import scene
    cid = p.connect(p.DIRECT)
    try:
        kbd = scene.build_full_scene(cid, "harpsichord")
        assert kbd.n == 61
        view = scene.load_full_view(instrument="harpsichord")
        assert set(view) >= {1, 2, 3}
    finally:
        p.disconnect(cid)


@pytest.mark.smoke
def test_entry_routes_full_mode(monkeypatch):
    """H1 で --mode full は 88 / 61 鍵の演奏(src/physics/full_dual.py)に置き換えた(ピアノ・ハープシコードとも)。
    R1c のピアノだけの演奏(play88.main_play88)と E1b の 61 鍵の表示(full_view.main_full)には行かない。"""
    import src.physics.full_dual as fd
    import src.physics.keyboard_gui as kg
    import src.physics.piano.play88 as play88
    import src.render.full_view as fv
    called = []
    monkeypatch.setattr(fd, "main_full_dual", lambda a: called.append(("full_dual", a.instrument)))
    monkeypatch.setattr(play88, "main_play88", lambda a: called.append(("play88", a.instrument)))
    monkeypatch.setattr(fv, "main_full", lambda a: called.append(("full", a.instrument)))
    for inst in ("piano", "harpsichord"):
        monkeypatch.setattr(sys, "argv", ["keyboard_gui", "--mode", "full", "--instrument", inst])
        kg.main()
    assert called == [("full_dual", "piano"), ("full_dual", "harpsichord")]
