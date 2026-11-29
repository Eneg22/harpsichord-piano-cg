"""H6 対策案1(描画と物理の分離)のヘッドレステスト。GUI は使わない。

姿勢の共有: 物理(DIRECT)で鍵を押した途中の姿勢を PoseWriter で書き、別の DIRECT 接続の模型に PoseReader で写すと、
関節の位置が一致する。新しい値がないときは read() が None(古い値を二度使わない)。楽器の切り替え(dual_gui)も同じ仕組み。
C2: ハプシコードだけの 3 プロセスの GUI(src/physics/keyboard_split.py)を消したので、その物理のプロセスのテスト
(test_physics_process_chord_and_gliss、実時間)も消した。切り替えの物理の 1 ステップ(DualSession)は test_k1_switch.py が
確かめる。切り替えの物理のプロセス(Pipe・止める合図)を起動するテストはまだない(docs/backlog.md)。
"""
from __future__ import annotations

import pytest

import time

import pybullet as p

from src.physics.keyboard import build_keyboard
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
