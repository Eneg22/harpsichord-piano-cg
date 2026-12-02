"""R1a: 切り替え(kinematic_idle_dampers)が無効のときに「今と差 0」を確かめるための共通の関数。

基準(tests/data/r1a_baseline.json)は、R1a の変更の前のコードで `.venv/bin/python tests/r1a_common.py --write` で作った。
  ・88 鍵: MIDI の demo(assets/midi/demo.mid)を run_physics(MIDI の再生・動画と同じ道)で最後まで回した姿勢とイベント
  ・13 鍵: 演奏モードの鍵盤(PianoKeyboard)で、ばらばらの打鍵 + ペダルの踏み替えを 3 秒
どちらも、結果の配列のハッシュ(sha256)で比べる(1 ビットでも違えば変わる)。
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

BASELINE = ROOT / "tests" / "data" / "r1a_baseline.json"
DEMO_MID = ROOT / "assets" / "midi" / "demo.mid"


def _h(*arrays) -> str:
    m = hashlib.sha256()
    for a in arrays:
        m.update(np.ascontiguousarray(a).tobytes())
    return m.hexdigest()


def demo88_hash() -> dict:
    """MIDI の demo を 88 鍵の物理で回し、(姿勢, イベント) のハッシュと数を返す。"""
    from src.midi.convert import convert_file
    from src.render.record import run_physics
    _, conv = convert_file(DEMO_MID)
    rec = run_physics(conv.score, fps=60.0)
    ev = rec.events
    ev_arr = np.array([(e.t_sim, e.key_id, list(type(e.kind)).index(e.kind), float(e.data.get("velocity", np.nan)),
                        float(e.data.get("speed_mm_s", np.nan))) for e in ev], np.float64)
    return dict(poses=_h(rec.poses), events=_h(ev_arr), n_events=len(ev), n_frames=int(len(rec.t_frames)))


def keys13_hash(seconds: float = 3.0) -> dict:
    """演奏モードの 13 鍵: ばらばらの打鍵(rack.make_script の random)+ 0.7 s ごとのペダルの踏み替え。"""
    from src.physics.piano.keyboard import PianoKeyboard
    from src.physics.piano.rack import make_script
    kb = PianoKeyboard(share_pose=False)
    sc = make_script("random", kb.n, seconds, seed=3)
    poses, evs = [], []
    try:
        for s in range(int(round(seconds / kb.dt))):
            t = kb.t
            if s % 700 == 100:
                kb.set_pedal(not kb.pedal)
            for i in range(kb.n):
                kb.set_force(i, sc.force_at(i, t))
            ev, _ = kb.step()
            evs += [(e.t_sim, e.key_id, list(type(e.kind)).index(e.kind)) for e in ev]
            poses.append([x for a in kb.acts for x in a.pose_angles()])
    finally:
        kb.close()
    return dict(poses=_h(np.array(poses, np.float64)), events=_h(np.array(evs, np.float64)), n_events=len(evs))


if __name__ == "__main__":
    if "--write" in sys.argv:
        out = dict(demo88=demo88_hash(), keys13=keys13_hash())
        BASELINE.write_text(json.dumps(out, indent=1), encoding="utf-8")
        print(json.dumps(out, indent=1))
