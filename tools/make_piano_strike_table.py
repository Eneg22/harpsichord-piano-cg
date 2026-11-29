"""PA5: 音色調整ツール(tools/tone_tuner.py --instrument piano)が使う「押す力 → イベント」の表を作る。

なぜ表にするか: ツールで物理(PyBullet)を毎回動かすと 1 回 数秒かかる。ハプシコードのツールと同じく、
  物理で 1 度だけ測った「イベントの順番・時刻・速さ」を値で持ち、合成だけをその場で行う(反応の速さを優先)。
測り方: analysis/piano_play.py の physics_events と同じ(13 鍵の鍵盤のヘッドレス、C4 を押す力 gf で押したまま HOLD 秒
  → 離して REST 秒。ペダルなし)。13 鍵は同じ機構の複製なので、C4 の表をほかの音にも使う。
出力: tools/piano_strike_table.yaml(時刻は hammer_strike = 0 からの秒。phase = press(押している間)/ release(離した後。
  時刻は離した瞬間 = 0 から))。物理を変えたら作り直す。

実行:  .venv/bin/python tools/make_piano_strike_table.py   (約 5 秒)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.events.types import EventKind as K  # noqa: E402

OUT = ROOT / "tools" / "piano_strike_table.yaml"
FORCES_GF = (60, 80, 120, 200, 300, 400, 600, 800, 1000)   # ピアノの押す力の範囲 60〜1000 gf(CLAUDE.md)
HOLD = 0.8      # 押したままの時間 [s](ダンパーが下りる・鍵が戻るまでのイベントを、離した時刻からの差で持つ)
REST = 1.0
SOUND_KINDS = (K.DAMPER_LIFT, K.HAMMER_STRIKE, K.KEY_BOTTOM, K.DAMPER_TOUCH, K.KEY_REST)   # 音源が使う種類だけ残す


def main():
    from src.physics.piano.keyboard import PianoKeyboard
    from src.physics.piano.rack import ramp
    kb = PianoKeyboard(share_pose=False)
    dt = kb.dt
    k = 0          # C4

    def run(sec, gf=None):
        for i in range(int(round(sec / dt))):
            if gf is not None:
                kb.set_force(k, ramp(gf, (i + 1) * dt))
            kb.step()

    rows = []
    t_start = time.perf_counter()
    try:
        run(0.3)
        for gf in FORCES_GF:
            n0 = len(kb.ev.events)
            run(HOLD, gf)
            kb.set_force(k, 0.0)
            run(REST)
            evs = [e for e in kb.ev.events[n0:] if e.key_id == k and e.kind in SOUND_KINDS]
            st = [e for e in evs if e.kind == K.HAMMER_STRIKE]
            if len(st) != 1:
                raise RuntimeError(f"{gf} gf: hammer_strike が {len(st)} 回")
            t0 = st[0].t_sim
            # 押している間と離した後を damper_touch で分ける(押している間に damper_touch は出ない。ペダルなし)
            t_touch = min(e.t_sim for e in evs if e.kind == K.DAMPER_TOUCH)
            press = [e for e in evs if e.t_sim < t_touch]
            release = [e for e in evs if e.t_sim >= t_touch]

            def row(e, ref):
                d = dict(kind=e.kind.value, t_s=round(e.t_sim - ref, 4))
                for key in ("velocity", "speed_mm_s"):
                    if key in e.data:
                        d[key] = round(float(e.data[key]), 4)
                return d
            rows.append(dict(force_gf=gf, velocity_m_s=round(float(st[0].data["velocity"]), 4),
                             press=[row(e, t0) for e in press],
                             release=[row(e, t_touch) for e in release]))
            print(f"{gf:5d} gf: v = {st[0].data['velocity']:.3f} m/s, "
                  f"{len(press)} + {len(release)} events", flush=True)
    finally:
        kb.close()
    head = ("# PA5: 押す力 → イベントの表(tools/make_piano_strike_table.py が作る。音色調整ツールのピアノが読む)。\n"
            "# C4 を物理(13 鍵のヘッドレス、ペダルなし)で押して測った値。press の t_s は hammer_strike = 0 からの秒、\n"
            "# release の t_s は damper_touch = 0 からの秒(ツールは「押したままの長さ」の後に release を置く)。\n"
            f"# 作った日: {time.strftime('%Y-%m-%d')}、{time.perf_counter() - t_start:.0f} 秒。物理を変えたら作り直す\n")
    OUT.write_text(head + yaml.safe_dump(dict(note="C4", forces=rows), allow_unicode=True, sort_keys=False),
                   encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
