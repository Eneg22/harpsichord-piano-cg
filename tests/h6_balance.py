"""H6: 白鍵(C4)と黒鍵(C#4)の釣り合いの比較(報告用)。DIRECT。

実行: .venv/bin/python tests/h6_balance.py
  - 計算値: てこの比、前端で測った鍵の重さ、戻りのモーメント、支点まわりの慣性、上物と鉛の質量
  - シミュレーション: 押し下げ始める力(前端の力を 0.1 gf ずつ増やし、0.3 s で前端が 0.1 mm 沈む最小の力)、
    50 gf で押し続けたときの沈み(静止後)、最大の沈み、弾いた瞬間の沈み、離してから前端が 0.05 mm 以内に戻るまでの時間
"""
from __future__ import annotations

import sys
from pathlib import Path

import pybullet as p

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.events.keyboard_events import KeyboardEventLayer  # noqa: E402
from src.events.types import EventKind  # noqa: E402
from src.input.commands import GF  # noqa: E402
from src.physics.keyboard import build_keyboard  # noqa: E402


def fresh():
    cid = p.connect(p.DIRECT)
    kbd, inp, _ = build_keyboard(cid)
    kbd.settle(0.3)
    return cid, kbd


def press_weight(k: int) -> float:
    """前端が動き出す最小の力 [gf](0.1 gf 刻み)。"""
    lo = None
    for tenth in range(20, 120):
        cid, kbd = fresh()
        kbd.set_force(k, tenth * 0.1 * GF)
        for _ in range(300):
            kbd.set_force(k, tenth * 0.1 * GF)
            kbd.step()
        dip = kbd.motion(k)[0]
        p.disconnect(cid)
        if dip > 1e-4:
            lo = tenth * 0.1
            break
    return lo


def press_release(k: int) -> dict:
    cid, kbd = fresh()
    ev = KeyboardEventLayer(kbd.n)
    dt = kbd.sim.time_step
    maxdip, n, t_rel, t_back = 0.0, 0, None, None
    for i in range(1500):
        f = 50 * GF if i < 800 else 0.0
        kbd.set_force(k, f)
        kbd.step()
        n += 1
        ev.update(n * dt, kbd.event_samples())
        d = kbd.motion(k)[0]
        if i < 800:
            maxdip = max(maxdip, d)
        if i == 799:
            static = d
            t_rel = n * dt
        if t_rel and t_back is None and i > 800 and abs(d) < 5e-5:
            t_back = n * dt - t_rel
    pl = [e for e in ev.detectors[k].events if e.kind == EventKind.PLUCK]
    p.disconnect(cid)
    return dict(static_dip_mm=static * 1e3, max_dip_mm=maxdip * 1e3,
                pluck_dip_mm=pl[0].data["front_dip"] * 1e3 if pl else float("nan"),
                pluck_ms=pl[0].t_sim * 1e3 if pl else float("nan"), return_ms=(t_back or float("nan")) * 1e3)


def main() -> None:
    cid, kbd = fresh()
    b = kbd.balance
    g = abs(kbd.sim.gravity)
    print(f"lever ratio (jack arm / front arm): white {b.lever_ratio_white:.4f}, sharp {b.lever_ratio:.4f}")
    print(f"sharp: length {b.length * 1e3:.1f} mm, pivot from front {b.pivot_from_front * 1e3:.2f} mm "
          f"(white {kbd.kp_white.pivot_from_front * 1e3:.1f}), pivot shifted +{b.pivot_dx * 1e3:.2f} mm, "
          f"jack arm {b.jack_arm * 1e3:.2f} mm (white {(kbd.kp_white.tail_x - kbd.jp.from_key_tail) * 1e3:.1f})")
    print(f"sharp: cap {b.cap_mass * 1e3:.2f} g, lead {b.lead_mass * 1e3:.2f} g at +{kbd.kb.lead_x * 1e3:.0f} mm")
    print(f"weight at front (calc): white {b.front_weight_white / g * 1e3:.2f} gf, sharp {b.front_weight_sharp / g * 1e3:.2f} gf")
    print(f"return moment (calc, incl. jack): white {b.moment_white * 1e3:.3f} N·mm, sharp {b.moment_sharp * 1e3:.3f} N·mm")
    print(f"inertia about pivot (key only): white {b.inertia_white:.3e}, sharp {b.inertia_sharp:.3e} kg·m²; "
          f"equivalent mass at front I/r²: white {b.inertia_white / kbd.kp_white.pivot_from_front ** 2 * 1e3:.1f} g, "
          f"sharp {b.inertia_sharp / b.pivot_from_front ** 2 * 1e3:.1f} g")
    p.disconnect(cid)
    for k, name in ((0, "white C4"), (1, "sharp C#4")):
        w = press_weight(k)
        r = press_release(k)
        print(f"{name:9s}: starts to move at {w:.1f} gf | 50 gf: static dip {r['static_dip_mm']:.3f} mm, max {r['max_dip_mm']:.3f} mm, "
              f"pluck at {r['pluck_ms']:.0f} ms (dip {r['pluck_dip_mm']:.2f} mm) | return {r['return_ms']:.0f} ms")


if __name__ == "__main__":
    main()
