"""A4: ヘッドレスの物理(PyBullet DIRECT)で 1 鍵を押して離し、イベント(機構の接触を含む)を集める。

評価・聞き比べの WAV と、テストで使う。GUI と同じ組み立て(build)と同じ検出(KeyEventDetector)。
押す力は spec/harpsichord/key.yaml の input.press_force の force_scale 倍(×1 = 50 gf、×4 = 200 gf)。
"""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import pybullet as p

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.events.detector import KeyEventDetector  # noqa: E402
from src.events.types import Event  # noqa: E402
from src.physics.jack import build  # noqa: E402


def press_events(force_scale: float = 1.0, t_press: float = 0.1, hold: float | None = None, n_press: int = 1,
                 period: float | None = None, tail: float = 0.6) -> tuple[list[Event], float]:
    """押して離すを n_press 回。戻り値: (イベント, 全体の長さ [s])。t_sim は最初に押し始める時刻を t_press にずらす。"""
    cid = p.connect(p.DIRECT)
    try:
        asm, inp, _ = build(cid, plectrum=True, tongue=True)
        asm.settle(0.3)
        dt = asm.sim.time_step
        hold = inp.hold if hold is None else hold
        period = period or (inp.press_ramp + hold + inp.rest)
        det = KeyEventDetector()
        total = t_press + (n_press - 1) * period + inp.press_ramp + hold + tail
        n = int(round(total / dt))
        for i in range(n):
            t = i * dt - t_press
            tc = t % period if t >= 0 else -1.0
            on = t >= 0 and t < n_press * period and tc < inp.press_ramp + hold
            f = inp.press_force * force_scale * min(1.0, tc / inp.press_ramp) if on else 0.0
            asm.set_front_force(f)
            asm.step()
            det.update((i + 1) * dt, asm.event_sample())
        return [replace(e, t_wall=0.0) for e in det.events], total
    finally:
        p.disconnect(cid)


if __name__ == "__main__":
    for fs in (1.0, 2.0, 4.0):
        ev, _ = press_events(fs)
        print(f"x{fs}: " + ", ".join(f"{e.kind.value}@{e.t_sim * 1e3:.0f}ms"
                                     + (f"({e.data['speed_mm_s']:.0f} mm/s)" if "speed_mm_s" in e.data else "")
                                     for e in ev))
