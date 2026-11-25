"""H4: タング(爪を保持して回る小片)のパラメータと、戻りばね・止めのトルク計算。

物体はジャックの multibody の 1 リンクとして jack.py が作る(ジャック → タング → 爪 の連なり。どれも固定ジョイントにしない)。

角度 ψ: 回転軸 = x(弦と平行)。正 = 逃げる向き(タングの上部が弦から離れる −y 側へ倒れ、爪の先が持ち上がって引っ込む)。
  ψ = 0 が止めに触れ始める角度。上りでは弦が爪を押し下げ、タングを止め(ψ < 0 の側)へ押し付ける。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from .key import PROJECT_ROOT
from .units import load_spec

TONGUE_SPEC = PROJECT_ROOT / "spec" / "harpsichord" / "tongue.yaml"


@dataclass(frozen=True)
class TongueParams:
    enabled: bool
    width: float            # x(弦の向き)
    depth: float            # y
    height: float           # z
    mass: float
    pivot_y: float          # 回転軸の y(ジャックの中心から)
    pivot_below_plectrum: float  # 回転軸が爪の根元(ヒンジ)より何 m 下か(h)
    bottom_below_pivot: float    # タングの下端が回転軸より何 m 下か
    stop_stiffness: float   # 止めのばね [N·m/rad]
    stop_damping_ratio: float
    stop_backup: float      # [rad] ジョイントの下限(予備)= 止め − これ
    escape_max: float       # [rad] 逃げる側の最大角(ジョイントの上限)
    spring_preload: float   # 戻りばねの予圧トルク [N·m](ψ = 0 で止めへ押す力)
    spring_stiffness: float  # [N·m/rad]
    spring_damping_ratio: float
    inertia_ratio: float
    time_step: float

    @property
    def sim_inertia(self) -> float:
        """回転軸まわりの慣性モーメント(数値安定のため、止めのばねに合わせて決める): k_止め·dt²/I = inertia_ratio"""
        return self.stop_stiffness * self.time_step**2 / self.inertia_ratio

    @property
    def real_inertia(self) -> float:
        """実物の箱(一様)の回転軸まわりの慣性モーメント(比較用)。軸は箱の中心から (y, z) にずれている。"""
        # 箱の中心: y は depth の中央(ジャックの中心 = 0)、z は 回転軸から (height/2 − bottom_below_pivot)
        dy = 0.0 - self.pivot_y
        dz = self.height / 2 - self.bottom_below_pivot
        return self.mass * ((self.depth**2 + self.height**2) / 12 + dy**2 + dz**2)

    @property
    def stop_damping(self) -> float:
        return self.stop_damping_ratio * 2 * math.sqrt(self.stop_stiffness * self.sim_inertia)

    @property
    def spring_damping(self) -> float:
        return self.spring_damping_ratio * 2 * math.sqrt(self.spring_stiffness * self.sim_inertia)

    @property
    def rest_angle(self) -> float:
        """休止時の角度: 予圧で止めに少し食い込んで釣り合う ψ = −予圧 / k_止め"""
        return -self.spring_preload / self.stop_stiffness

    def torque(self, psi: float, omega: float) -> tuple[float, float]:
        """(合計トルク, そのうち止めの力) [N·m]。戻りばね(予圧つき、常に止めの向き)+ 片側だけの止め。"""
        tau_spring = -self.spring_preload - self.spring_stiffness * psi - self.spring_damping * omega
        tau_stop = 0.0
        if psi < 0:
            # 止めは押し返すだけ(引っ張らない)。減衰だけで負にならないように 0 以上にする(フェルトと同じ)
            tau_stop = max(0.0, -self.stop_stiffness * psi - self.stop_damping * omega)
        return tau_spring + tau_stop, tau_stop

    def stability_numbers(self) -> dict[str, float]:
        I, dt = self.sim_inertia, self.time_step
        return {
            "k_stop_dt2_over_I_sim": self.stop_stiffness * dt**2 / I,
            "k_stop_dt2_over_I_real": self.stop_stiffness * dt**2 / self.real_inertia,
            "c_stop_dt_over_I": self.stop_damping * dt / I,
            "inertia_factor": I / self.real_inertia,
            "f_spring_hz": math.sqrt(self.spring_stiffness / I) / (2 * math.pi),
        }


def load_tongue_params(time_step: float, path: str | Path = TONGUE_SPEC) -> tuple[TongueParams, list[str]]:
    si, assumed = load_spec(path)
    q = si["tongue"]
    tp = TongueParams(
        enabled=bool(q["enabled"]), width=q["width"], depth=q["depth"], height=q["height"], mass=q["mass"],
        pivot_y=q["pivot_y_from_jack"], pivot_below_plectrum=q["pivot_below_plectrum"],
        bottom_below_pivot=q["bottom_below_pivot"], stop_stiffness=q["stop_stiffness"],
        stop_damping_ratio=q["stop_damping_ratio"], stop_backup=q["stop_backup"], escape_max=q["escape_max"],
        spring_preload=q["spring_preload"], spring_stiffness=q["spring_stiffness"],
        spring_damping_ratio=q["spring_damping_ratio"], inertia_ratio=q["inertia_ratio"], time_step=time_step,
    )
    return tp, ["tongue." + x for x in assumed]


class TongueMonitor:
    """タングが逃げて(止めから escape_thr 以上開いて)から、止めの位置(休止角 + return_tol 以内)に戻った時刻を記録する。"""

    def __init__(self, rest_angle: float, escape_thr: float = math.radians(0.5), return_tol: float = math.radians(0.1)):
        self.rest = rest_angle
        self.escape_thr, self.return_tol = escape_thr, return_tol
        self.open_since: float | None = None  # 逃げ始めた時刻
        self.max_open = 0.0
        self.events: list[dict] = []

    def update(self, t: float, psi: float) -> dict | None:
        d = psi - self.rest
        if self.open_since is None:
            if d > self.escape_thr:
                self.open_since, self.max_open = t, d
            return None
        self.max_open = max(self.max_open, d)
        if d <= self.return_tol:
            ev = dict(event="tongue_return", t=t, t_open=self.open_since, max_open=self.max_open)
            self.events.append(ev)
            self.open_since = None
            return ev
        return None

    def reset(self) -> None:
        self.open_since = None
