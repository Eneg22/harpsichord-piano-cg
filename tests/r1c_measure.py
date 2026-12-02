"""R1c: オクターブの移動の待ちを測る(画面写真は撮らない。数値だけ)。出力: tests/output/r1c/measure.txt

  render:  GUI に 88 鍵を組み、オクターブを 10 回動かす。前(R1b: 鍵の頭の色の塗り替え changeVisualShape 最大 26 回)と
           後(R1c: 帯の resetBasePositionAndOrientation 1 回)で、呼び出しの時間と、その直後のキーの読み取り
           (getKeyboardEvents)が返るまでの時間を測る。GUI は描き直しを次の呼び出しに持ち越すことがあるので、両方を足す。
  physics: 押す → hammer_strike(シミュレーション時刻)を、眠っている鍵(R1a の計算の側から物理に戻す)と、
           切り替えなし(全部を物理で解く)で比べる。オクターブを変えた直後の鍵は眠っている鍵なので、前者がそれに当たる。
実行: .venv/bin/python tests/r1c_measure.py render|physics
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "tests" / "output" / "r1c"


def head_links(kbd):
    """R1b の Tint と同じ探し方(頭の色のリンク)。"""
    import pybullet as p
    si, out = kbd.si, []
    for k, a in enumerate(kbd.acts):
        want = tuple(si["sharp"]["rgba"] if kbd.kb.is_sharp(k) else si["natural"]["rgba"])
        links = {d[1] for d in p.getVisualShapeData(a.key.body) if all(abs(x - y) < 1e-6 for x, y in zip(d[7], want))}
        out.append((a.key.body, links.pop(), want))
    return out


def measure_render() -> list[str]:
    import numpy as np
    import pybullet as p

    from src.physics.piano.play88 import Band, OctaveKeys
    from src.render import scene
    from src.render.frames import GUI_WINDOW
    cid = p.connect(p.GUI, options=f"--width={GUI_WINDOW[0]} --height={GUI_WINDOW[1]}")
    for flag in (p.COV_ENABLE_GUI, p.COV_ENABLE_KEYBOARD_SHORTCUTS):
        p.configureDebugVisualizer(flag, 0)
    p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 0)
    kbd = scene.build_full_scene(cid, "piano")
    view = scene.load_full_view(instrument="piano")
    p.resetDebugVisualizerCamera(**scene.gui_camera(view, 1))
    heads = head_links(kbd)
    band = Band(kbd, 4)
    p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 1)
    for _ in range(60):          # 描画が落ち着くまで
        p.getKeyboardEvents()
        time.sleep(0.016)
    seq = [5, 6, 7, 6, 5, 4, 3, 2, 3, 4]

    def run(kind):
        o = OctaveKeys()
        on = set(o.playable())
        call, nxt = [], []
        for octave in seq:
            o.octave = octave
            t0 = time.perf_counter()
            if kind == "tint":
                new = set(o.playable())
                for k in on - new:
                    b, l, rgba = heads[k]
                    p.changeVisualShape(b, l, rgbaColor=list(rgba))
                for k in new - on:
                    b, l, _ = heads[k]
                    p.changeVisualShape(b, l, rgbaColor=[0.78, 0.88, 1.0, 1.0])
                on = new
            else:
                band.move(octave)
            t1 = time.perf_counter()
            p.getKeyboardEvents()
            t2 = time.perf_counter()
            call.append((t1 - t0) * 1e3)
            nxt.append((t2 - t1) * 1e3)
            for _ in range(30):
                p.getKeyboardEvents()
                time.sleep(0.016)
        c, n = np.array(call), np.array(nxt)
        return (f"{kind:5s}: call mean {c.mean():6.1f} ms max {c.max():6.1f} | next key read mean {n.mean():5.1f} ms "
                f"max {n.max():5.1f} | sum mean {(c + n).mean():6.1f} ms max {(c + n).max():6.1f} (n={len(c)})")
    lines = ["render (GUI, 88 keys, 10 octave moves):", "  before " + run("tint"), "  after  " + run("band")]
    p.disconnect(cid)
    return lines


def measure_physics() -> list[str]:
    import numpy as np

    from src.events.types import EventKind
    from src.input.commands import GF
    from src.physics.piano.keyboard88 import PianoKeyboard88
    out = ["physics (press -> hammer_strike, sim time, 200 gf; keys C2 C4 C6 each pressed 3 times):"]
    for idle in (True, False):
        kb = PianoKeyboard88(share_pose=False, kinematic_idle_dampers=idle)
        for _ in range(400):
            kb.step()
        ms, us = [], []
        try:
            for k in (15, 39, 63) * 3:
                if idle:
                    assert kb.idle.on[k], "押す前に眠っていない"
                t_press = kb.t
                kb.set_force(k, 200 * GF)
                got = None
                for _ in range(400):
                    t0 = time.perf_counter()
                    evs, _ = kb.step()
                    us.append((time.perf_counter() - t0) * 1e6)
                    for e in evs:
                        if e.kind == EventKind.HAMMER_STRIKE and e.key_id == k and got is None:
                            got = (e.t_sim - t_press) * 1e3
                kb.set_force(k, 0.0)
                for _ in range(700):          # 戻って眠るまで
                    kb.step()
                ms.append(got)
        finally:
            kb.close()
        a = np.array(ms, float)
        out.append(f"  {'idle dampers on (R1b/R1c)' if idle else 'all physics (MIDI path)':26s}: median {np.median(a):.1f} ms, "
                   f"min {a.min():.1f}, max {a.max():.1f} | step while pressing mean {np.mean(us):.0f} us, "
                   f"max {max(us):.0f} us")
    return out


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "physics"
    lines = measure_render() if what == "render" else measure_physics()
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "measure.txt", "a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))
