"""H6 対策案1(描画と物理の分離)のヘッドレステスト。GUI は使わない。

1. 姿勢の共有: 物理(DIRECT)で鍵を押した途中の姿勢を PoseWriter で書き、別の DIRECT 接続の模型に PoseReader で写すと、
   関節の位置が一致する。新しい値がないときは read() が None(古い値を二度使わない)。
2. 物理のプロセス: physics_main を spawn で起動し(音なし)、描画の代わりにこのテストが Pipe で押す/離すを送る。
   13 鍵の和音とグリッサンドで、押した数 = pluck の数、実時間に対して 1.00 倍で進む、止める合図で終わる。
"""
from __future__ import annotations

import pytest

import multiprocessing as mp
import time

import pybullet as p

from src.input.commands import Action, KeyCommand
from src.physics.keyboard import build_keyboard
from src.physics.keyboard_split import physics_main
from src.physics.pose_share import HEADER, PoseReader, PoseWriter, make_shared

GF50 = 50 * 9.80665e-3


@pytest.mark.smoke
def test_pose_roundtrip():
    src = p.connect(p.DIRECT)
    dst = p.connect(p.DIRECT)
    try:
        kbd, _, _ = build_keyboard(src)
        kbd.settle(0.1)
        for k in (0, 5, 12):
            kbd.set_force(k, GF50)
        for _ in range(40):           # 押している途中(爪が弦に当たっているあたり)
            kbd.step()
        view, _, _ = build_keyboard(dst)
        shared = make_shared(kbd.n)
        w, r = PoseWriter(shared, kbd), PoseReader(shared, view)
        assert r.read() is None           # 書く前(count 0)は None
        w.publish(0.04, time.perf_counter())
        got = r.read()
        assert got is not None and abs(got[0] - 0.04) < 1e-12
        r.apply(got[2])
        assert r.read() is None           # 同じ値は二度返さない
        for (kb, kj, jb, jj), (vb, vj, vjb, vjj) in zip(w.jmap, r.jmap):
            a = [p.getJointState(kb, kj[0], physicsClientId=src)[0]] + \
                [s[0] for s in p.getJointStates(jb, jj, physicsClientId=src)]
            b = [p.getJointState(vb, vj[0], physicsClientId=dst)[0]] + \
                [s[0] for s in p.getJointStates(vjb, vjj, physicsClientId=dst)]
            assert max(abs(x - y) for x, y in zip(a, b)) < 1e-12
        assert len(shared) == HEADER + kbd.n * 5
    finally:
        p.disconnect(src)
        p.disconnect(dst)


@pytest.mark.realtime
def test_physics_process_chord_and_gliss():
    ctx = mp.get_context("spawn")
    n_keys = 13
    shared = make_shared(n_keys, ctx)
    in_recv, in_send = ctx.Pipe(duplex=False)
    st_recv, st_send = ctx.Pipe(duplex=False)
    cfg = dict(dt=None, speed=1.0, mute=True, synth="waveguide", blocksize=None, latency=None, audio="process")
    proc = ctx.Process(target=physics_main, args=(cfg, shared, in_recv, st_send), daemon=False)
    proc.start()
    try:
        assert st_recv.poll(60), "物理のプロセスが起動しない"
        kind, info = st_recv.recv()
        assert kind == "ready" and info["n_keys"] == n_keys

        def send(action, k):
            in_send.send(("key", KeyCommand(action, k, 50.0, time.perf_counter(), "test")))

        n_press = 0
        for _ in range(3):                 # 和音: 13 鍵を同時に 0.3 s 押して 0.5 s 休む
            for k in range(n_keys):
                send(Action.PRESS, k)
            n_press += n_keys
            time.sleep(0.3)
            for k in range(n_keys):
                send(Action.RELEASE, k)
            time.sleep(0.5)
        for _ in range(2):                 # グリッサンド: 30 ms 間隔、各 0.15 s
            t0 = time.perf_counter()
            pending = []
            for k in range(n_keys):
                while time.perf_counter() < t0 + k * 0.03:
                    while pending and pending[0][0] <= time.perf_counter():
                        send(Action.RELEASE, pending.pop(0)[1])
                    time.sleep(0.001)
                send(Action.PRESS, k)
                n_press += 1
                pending.append((time.perf_counter() + 0.15, k))
            for t, k in pending:
                while time.perf_counter() < t:
                    time.sleep(0.001)
                send(Action.RELEASE, k)
            time.sleep(0.6)
        # 姿勢が共有メモリに書かれ続けている
        assert shared[0] > 100
        in_send.send(("stop", {}, "test"))
        assert st_recv.poll(30), "止める合図で終わらない"
        kind, lines = st_recv.recv()
        assert kind == "done"
        proc.join(10)
        assert proc.exitcode == 0
    finally:
        if proc.is_alive():
            proc.terminate()
    text = "\n".join(lines)
    plucks = sum(int(l.split("pluck")[1].split()[0]) for l in lines if " presses " in l)
    presses = sum(int(l.split("presses")[1].split()[0]) for l in lines if " presses " in l)
    assert presses == n_press, text
    assert plucks == n_press, text
    ratio = float(text.split("sim/wall ")[1].split(")")[0])
    assert 0.99 <= ratio <= 1.01, text
