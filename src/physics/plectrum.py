"""H3: プレクトラム(爪)のパラメータと、弦を外れる瞬間(pluck)の検出(ログ用)。

爪の物体はジャックの multibody の 1 リンクとして jack.py が作る(ここでは数値と検出だけ)。
検出はログのためのもので、イベント層(src/events/、状態機械・queue)ではない。

曲がり角 φ: 先端が下がる向きが正(上りで弦に押される向き)。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from .key import PROJECT_ROOT
from .units import load_spec

PLECTRUM_SPEC = PROJECT_ROOT / "spec" / "harpsichord" / "plectrum.yaml"


@dataclass(frozen=True)
class PlectrumParams:
    """SI 単位の爪のパラメータ(仕様書から作る)と、そこから計算する値。"""
    enabled: bool
    youngs_modulus: float
    density: float
    projection: float          # 自由長 L(ジャックの面〜先端)
    width: float
    thickness: float           # 実物の等価厚み(硬さの計算用)
    collision_thickness: float  # 衝突形状(カプセル)の直径
    inertia_ratio: float
    damping_ratio: float
    joint_limit: float         # [rad]
    root_x: float
    rest_gap: float
    overlap_check: float       # 仕様書に書いた重なり量(幾何の計算値と照合する)
    friction: float            # 弦との実効の摩擦係数
    restitution: float
    pluck_dip_min: float
    pluck_dip_max: float
    time_step: float           # 慣性の決定に使う(sim の dt)

    # ---- 曲げの硬さ(片持ち梁)
    @property
    def second_moment(self) -> float:
        """断面二次モーメント I = w·t³/12 [m⁴]"""
        return self.width * self.thickness**3 / 12

    @property
    def tip_stiffness(self) -> float:
        """片持ち梁の先端の硬さ k = 3EI/L³ [N/m]"""
        return 3 * self.youngs_modulus * self.second_moment / self.projection**3

    @property
    def torsion_stiffness(self) -> float:
        """ヒンジのねじりばね κ = k·L² = 3EI/L [N·m/rad](先端のたわみ δ = L·φ が同じになるように換算)"""
        return self.tip_stiffness * self.projection**2

    # ---- 衝突形状(カプセル: 半径 rc、円柱部分の長さ L' = L − rc。先端の丸みの端がちょうど L に来る)
    @property
    def rc(self) -> float:
        return self.collision_thickness / 2

    @property
    def capsule_length(self) -> float:
        return self.projection - self.rc

    # ---- 質量と慣性
    @property
    def mass(self) -> float:
        """実物の質量(ジャックと一緒に上下する分)。"""
        return self.density * self.projection * self.width * self.thickness

    @property
    def real_inertia(self) -> float:
        """実物の板のヒンジまわりの慣性モーメント m·L²/3 [kg·m²](比較用。シミュレーションには使わない)"""
        return self.mass * self.projection**2 / 3

    @property
    def sim_inertia(self) -> float:
        """シミュレーションで使う慣性モーメント。κ·dt²/I = inertia_ratio になるよう大きくする(陽的なばねの安定のため)。"""
        return self.torsion_stiffness * self.time_step**2 / self.inertia_ratio

    @property
    def damping(self) -> float:
        """ヒンジの粘性減衰 c = ζ·2√(κ·I) [N·m·s/rad]"""
        return self.damping_ratio * 2 * math.sqrt(self.torsion_stiffness * self.sim_inertia)

    def stability_numbers(self) -> dict[str, float]:
        """陽的なばね・減衰の安定の目安(< 1 と < 2 にする)と、固有振動数。"""
        kap, dt = self.torsion_stiffness, self.time_step
        return {
            "k_dt2_over_I_real": kap * dt**2 / self.real_inertia,
            "k_dt2_over_I_sim": kap * dt**2 / self.sim_inertia,
            "c_dt_over_I_sim": self.damping * dt / self.sim_inertia,
            "f_natural_sim_hz": math.sqrt(kap / self.sim_inertia) / (2 * math.pi),
            "f_natural_real_hz": math.sqrt(kap / self.real_inertia) / (2 * math.pi),
        }


def load_plectrum_params(time_step: float, path: str | Path = PLECTRUM_SPEC) -> tuple[PlectrumParams, list[str]]:
    si, assumed = load_spec(path)
    q = si["plectrum"]
    pp = PlectrumParams(
        enabled=bool(q["enabled"]), youngs_modulus=q["youngs_modulus"], density=q["density"],
        projection=q["projection"], width=q["width"], thickness=q["thickness"],
        collision_thickness=q["collision_thickness"], inertia_ratio=q["inertia_ratio"],
        damping_ratio=q["damping_ratio"], joint_limit=q["joint_limit"], root_x=q["root_x_from_jack"],
        rest_gap=q["rest_gap"], overlap_check=q["overlap"], friction=q["friction"],
        restitution=q["restitution"], pluck_dip_min=q["pluck_dip_min"], pluck_dip_max=q["pluck_dip_max"],
        time_step=time_step,
    )
    return pp, ["plectrum." + x for x in assumed]


# ---------------------------------------------------------------------------- 検出(ログ用)
@dataclass
class Episode:
    """爪と弦が触れ続けている 1 区間。"""
    t_start: float
    side: str                  # "below" = 爪が弦の下から当たった(上り)/ "above" = 上から(下り)
    max_force: float = 0.0     # 法線力の最大 [N]
    max_angle: float = 0.0     # |曲がり角| の最大 [rad]
    max_down_force: float = 0.0  # 爪を下へ押す力(弦から爪への鉛直成分)の最大 [N](上りのときの「重さ」)
    tg_min: float = math.inf   # 区間中のタングの角度の最小・最大 [rad](タングなしなら 0)
    tg_max: float = -math.inf


@dataclass
class PlectrumEvent:
    name: str                  # "pluck"(上りで弦を越えた)/ "pass_down"(下りで弦を越えた)/ "contact_lost"(越えずに離れた)
    t: float                   # 接触が切れた時刻(越えたと分かるのが後のステップでも、この時刻にする)
    front_dip: float           # 以下 3 つも接触が切れたときの値
    jack_rise: float
    jack_vel: float
    max_force: float
    max_angle: float
    max_down_force: float
    t_contact: float           # 触れ始めた時刻
    side: str                  # 触れ始めたときの向き("below" / "above")
    tg_min: float = 0.0
    tg_max: float = 0.0


class PlectrumMonitor:
    """毎ステップ update() を呼び、爪と弦の接触の始まり・終わりから pluck / pass_down を見つける。

    「越えた」の判定: 接触が切れたあと、次に触れる前に、爪の先端(丸みの中心)が弦の中心の高さの反対側へ出たら越えた。
      下から当たっていた → 先端が弦より上に出たら pluck。上から当たっていた → 下に出たら pass_down。
      反対側へ出る前に同じ側でまた触れたら "contact_lost"(はね返り。H3 の下りで起きた)。
    多くの場合、接触が切れたステップですでに反対側にいるので、その場で決まる。
    H4 の下りでは、タングが逃げて先端が弦の横へ抜けるので、切れた時点ではまだ弦より上にいて、数 ms 後に下へ出る。
    (水平距離で判定しない理由: 切れた直後に爪がばねで戻り、先端が弦の下に戻ることがある。H3 で確認)
    """

    def __init__(self):
        self.episode: Episode | None = None
        self.pending: PlectrumEvent | None = None  # 接触は切れたが、まだ反対側に出ていない
        self.events: list[PlectrumEvent] = []

    @staticmethod
    def _crossed(side: str, smp) -> bool:
        # pl_tip_dz = 弦の中心 − 先端の中心(z)。負 = 先端が弦より上
        return smp.pl_tip_dz < 0 if side == "below" else smp.pl_tip_dz > 0

    def _emit(self, ev: PlectrumEvent, name: str) -> PlectrumEvent:
        ev.name = name
        self.events.append(ev)
        return ev

    def update(self, t: float, smp) -> PlectrumEvent | None:
        """smp は jack.Sample(爪の項目付き)。このステップで決まったイベントを返す(なければ None)。"""
        touching = smp.pl_force > 0
        ev = None
        if self.pending is not None:
            pe = self.pending
            if self._crossed(pe.side, smp):
                self.pending = None
                ev = self._emit(pe, "pluck" if pe.side == "below" else "pass_down")
            elif touching:
                self.pending = None
                ev = self._emit(pe, "contact_lost")
        if touching and self.episode is None:
            # 法線(爪 → 弦の向き)が上向きなら、弦は爪の上にある = 下から当たった
            self.episode = Episode(t_start=t, side="below" if smp.pl_normal_z > 0 else "above")
        if touching:
            e = self.episode
            e.max_force = max(e.max_force, smp.pl_force)
            e.max_angle = max(e.max_angle, abs(smp.pl_angle))
            e.max_down_force = max(e.max_down_force, -smp.pl_fz)
            tg = getattr(smp, "tg_angle", 0.0)
            e.tg_min, e.tg_max = min(e.tg_min, tg), max(e.tg_max, tg)
        elif self.episode is not None:
            e, self.episode = self.episode, None
            pe = PlectrumEvent("", t, smp.front_dip, smp.jack_rise, smp.jack_vel, e.max_force, e.max_angle,
                               e.max_down_force, e.t_start, e.side, e.tg_min, e.tg_max)
            if self._crossed(e.side, smp):
                ev = self._emit(pe, "pluck" if e.side == "below" else "pass_down")
            else:
                self.pending = pe
        return ev

    def reset(self) -> None:
        """接触中・判定待ちの区間を捨てる(物体を休止位置に戻したとき)。"""
        self.episode = None
        self.pending = None

    def count(self, name: str) -> int:
        return sum(1 for e in self.events if e.name == name)
