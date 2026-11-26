"""P1: ピアノの鍵(1鍵、C4)。ハンマーはまだない(P2)。

ハプシコードの鍵(src/physics/key.py の HarpsichordKey)をそのまま継承して使う:
  ・支点まわりの回転ジョイント、前端を押す力、粘性減衰
  ・前端の下のフェルト(= フロントレールのパンチング)と、後端の下のフェルト(= バックレールのクロス)の「ばね + 減衰」
  ・鍵に載せる箱(KeyAddon): 仮のおもり(質量あり)と白鍵の頭の板(見た目だけ)
ピアノで足すのは 2 つだけ:
  1. 仮のおもり(キャプスタンの位置)の質量を、目標の DW/UW から逆算する(solve_balance)
  2. 支点の摩擦(速度制御のモーター。PianoKey.__init__ の説明)

戻る力は重力と仮のおもりだけ(戻りばねなし)。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import pybullet as p

from ..key import KEY_LINK, PROJECT_ROOT, HarpsichordKey, KeyAddon, KeyParams, SimParams
from ..units import load_spec

DEFAULT_SPEC = PROJECT_ROOT / "spec" / "piano" / "key.yaml"


@dataclass(frozen=True)
class Balance:
    """目標の DW/UW から逆算した値(SI)。"""
    down_weight: float      # DW [N](前端)
    up_weight: float        # UW [N]
    balance_force: float    # BW = (DW+UW)/2 [N]: 摩擦がないときに前端で釣り合う力
    friction_force: float   # Fr = (DW−UW)/2 [N]: 摩擦を前端の力に換算した値
    friction_torque: float  # 支点の摩擦トルク [N·m] = Fr × 前端の腕
    capstan_mass: float     # 仮のおもりの質量 [kg]
    capstan_x: float        # 仮のおもりの位置(支点から後ろへ)[m]


@dataclass(frozen=True)
class PianoKeyParams:
    key: KeyParams                 # HarpsichordKey に渡す形(仮のおもり・頭の板を addons に含む)
    bal: Balance
    press_force: float             # 「中くらい」の押す力 [N](沈みはこの力で key_dip に合わせる)
    press_ramp: float
    hold: float
    rest: float
    capstan_size: float
    colors: dict


def solve_balance(key_mass: float, key_com_x: float, front_arm: float, capstan_x: float,
                  dw: float, uw: float, g: float) -> Balance:
    """目標の DW/UW から、仮のおもりの質量と摩擦トルクを逆算する。

    静的な釣り合い(休止位置、θ ≈ 0。前端を押す力 F は鉛直、腕は front_arm):
      押し下げ始める:  F·r = M + T   → DW = (M + T)/r
      押し上がり始める: F·r = M − T   → UW = (M − T)/r
      M = 戻りのモーメント(重力。後ろが重いので前端を上げる向き)、T = 摩擦トルク
    よって M = r·(DW+UW)/2 = r·BW、T = r·(DW−UW)/2 = r·Fr。
    M は鍵の木と仮のおもりの重さで決まる: M = g·(m_c·x_c − m_key·(−x_key))(x は支点から後ろ向き)。
      → m_c = (M/g + m_key·x_key)/x_c ・・・ x_key < 0(重心が支点より前)なら、その分だけおもりを重くする。
    """
    bw, fr = (dw + uw) / 2, (dw - uw) / 2
    if fr < 0:
        raise ValueError("DW < UW: 摩擦が負になる")
    m_target = bw * front_arm
    m_c = (m_target / g - key_mass * key_com_x) / capstan_x
    if m_c <= 0:
        raise ValueError("仮のおもりが負: 鍵の木だけで後ろが重すぎる")
    return Balance(dw, uw, bw, fr, fr * front_arm, m_c, capstan_x)


def load_piano_key(path: str | Path = DEFAULT_SPEC) -> tuple[PianoKeyParams, SimParams, list[str]]:
    si, assumed = load_spec(path)
    k, tw, cw, fr, br = si["key"], si["touch_weight"], si["capstan_weight"], si["front_rail"], si["back_rail"]
    sim = SimParams(time_step=si["sim"]["time_step"], gravity=si["sim"]["gravity"],
                    pivot_height=si["sim"]["pivot_height"])
    g = abs(sim.gravity)
    length = k["front_to_balance"] + k["balance_to_capstan"] + k["capstan_to_tail"]
    r_f = k["front_to_balance"]
    key_mass = k["density"] * length * k["width"] * k["thickness"]
    key_com_x = -r_f + length / 2
    bal = solve_balance(key_mass, key_com_x, r_f, k["balance_to_capstan"],
                        tw["down_weight"], tw["up_weight"], g)

    press = si["input"]["press_force"]
    # フロントレールの触れ始める沈み: 中くらいの力で押して止まったとき、沈みがちょうど key_dip になる位置。
    # 最下点での釣り合い(摩擦を除く): F = BW + k·d → d = (F − BW)/k。摩擦があるので実際は ±Fr/k(20 N/mm で ±0.007 mm)ずれる
    comp = (press - bal.balance_force) / fr["stiffness"]
    touch_dip = k["key_dip"] - comp

    s = cw["size"]
    t = k["thickness"]
    addons = (
        # 仮のおもり: キャプスタンの位置で鍵の上面に載せる(赤)。質量あり → 戻りのモーメントと慣性に入る
        KeyAddon(mass=bal.capstan_mass, center=(bal.capstan_x, 0.0, t / 2 + s / 2), half=(s / 2,) * 3,
                 rgba=tuple(cw["rgba"])),
        # 白鍵の頭の板: 見た目だけ(質量 0。HarpsichordKey は色ごとに別のリンクにする)
        KeyAddon(mass=0.0, center=(-r_f + k["head_length"] / 2, 0.0, t / 2 + k["head_thickness"] / 2),
                 half=(k["head_length"] / 2, k["head_width"] / 2, k["head_thickness"] / 2),
                 rgba=tuple(si["rails"]["head_rgba"])),
    )
    kp = KeyParams(
        length=length, width=k["width"], thickness=t, pivot_from_front=r_f, key_dip=k["key_dip"],
        density=k["density"], tail_enabled=False, tail_mass=0.0, tail_from_tail=0.0, tail_size=0.0,
        rest_front_raise=0.0, damping=si["damping"]["joint"],
        felt_touch_dip=touch_dip, felt_stiffness=fr["stiffness"], felt_damping=fr["damping"],
        felt_backup=fr["backup_beyond_felt"],
        back_enabled=True, back_from_tail=br["from_tail"], back_stiffness=br["stiffness"],
        back_damping=br["damping"], back_backup=br["backup_beyond_felt"],
        addons=addons,
    )
    inp = si["input"]
    pk = PianoKeyParams(key=kp, bal=bal, press_force=press, press_ramp=inp["press_ramp"], hold=inp["hold"],
                        rest=inp["rest"], capstan_size=s, colors=si["rails"])
    return pk, sim, assumed


class PianoKey(HarpsichordKey):
    """ピアノの鍵 1 本。使い方は HarpsichordKey と同じ(set_front_force → step)。"""

    def __init__(self, pk: PianoKeyParams, sim: SimParams, client: int, pivot_xy: tuple[float, float] = (0.0, 0.0)):
        self.pk = pk
        super().__init__(pk.key, sim, client, pivot_xy=pivot_xy, wood_rgba=tuple(pk.colors["key_wood_rgba"]))
        # 支点の摩擦: 回転ジョイントのモーターを「目標速度 0、最大トルク = 摩擦トルク」の速度制御にする。
        # なぜこれで摩擦になるか: モーターは関節の速度を 0 にしようとして、必要なだけのトルクを出す。ただし大きさは
        #   最大トルクまで。だから
        #     ・ほかのトルク(押す力・重さ・フェルト)の合計が摩擦トルク以下 → 打ち消して止めておく(静止摩擦)
        #     ・それを超える → 最大トルクで動きに逆らいながら回る(動摩擦。向きは常に動きと逆)
        #   これはクーロン摩擦(大きさ一定、向きは動きと逆)そのもの。静止摩擦と動摩擦は同じ大きさになる。
        #   Bullet はモーターを拘束として解くので、速度 0 の前後で力の向きがぱたぱた変わる(粘性で近似したとき起きる)ことがない。
        # HarpsichordKey は毎ステップ TORQUE_CONTROL で減衰とフェルトのトルクを与える。TORQUE_CONTROL は
        #   そのステップのトルクを足すだけで、このモーターの設定は消さない(P1 で確認: 0.009 N·m では動かず、0.011 では差の 0.001 で加速)。
        p.setJointMotorControl2(self.body, KEY_LINK, p.VELOCITY_CONTROL, targetVelocity=0.0,
                                force=pk.bal.friction_torque, physicsClientId=client)
        self._build_rails()

    # ------------------------------------------------------------------ 見た目
    def _build_rails(self) -> None:
        """バランスレール・フロントレール・バックレール(見た目だけ。フェルトの緑の板は HarpsichordKey が描く)。"""
        kp, cid, c = self.kp, self.cid, self.pk.colors
        px, py, pz = self.pivot_world
        bottom = pz - kp.thickness / 2           # 休止時の鍵の下面
        w = 0.05                                  # レールの横幅(鍵 1 本より広く。見た目のみ)
        h = 0.012                                 # レールの高さ

        def box(x, z_top, half_x, rgba):
            vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[half_x, w / 2, h / 2], rgbaColor=list(rgba),
                                      physicsClientId=cid)
            p.createMultiBody(baseMass=0, baseCollisionShapeIndex=-1, baseVisualShapeIndex=vis,
                              basePosition=[px + x, py, z_top - h / 2], physicsClientId=cid)

        felt_th = 0.003   # HarpsichordKey._build_felt_visual の緑の板の厚み
        # バランスレール: 支点の真下(鍵の下面に接する)
        box(0.0, bottom, 0.012, c["balance_rail_rgba"])
        # フロントレール: パンチング(緑)の下
        box(kp.front_x + 0.006, bottom - kp.felt_touch_dip - felt_th, 0.010, c["front_rail_rgba"])
        # バックレール: クロス(緑)の下
        box(kp.back_r, bottom - felt_th, 0.010, c["back_rail_rgba"])

    # ------------------------------------------------------------------ 操作
    def reset_to_rest(self) -> None:
        """休止位置・速度 0 に戻す(GUI の R)。"""
        p.resetJointState(self.body, KEY_LINK, self.kp.rest_angle, 0.0, physicsClientId=self.cid)

    def settle(self, seconds: float = 0.3) -> None:
        """力 0 で少し進め、休止位置のずれをバックレールの予圧で直す(HarpsichordKey.calibrate_back_felt)。"""
        self.set_front_force(0.0)
        for _ in range(int(seconds / self.sim.time_step)):
            self.step()
        self.calibrate_back_felt(self.joint_state()[0])
        self.reset_to_rest()
        for _ in range(int(seconds / self.sim.time_step)):
            self.step()

    # ------------------------------------------------------------------ イベント用
    def felt_fields(self) -> dict[str, float]:
        """フロントレール・バックレールのフェルトの縮み [m](正 = 当たっている)と、縮む向きの速さ [m/s]。

        名前はハプシコード(KeyJackAssembly.felt_fields)とそろえる: key_felt = 前端の下、back_felt = 後端の下。
        力は自分で計算しているので、縮みも同じ式で求まる(接触の問い合わせは要らない)。
        """
        kp = self.kp
        ang, om = self.joint_state()
        r_f, r_b = kp.pivot_from_front, kp.back_r
        return dict(
            key_felt_comp=r_f * math.sin(ang) - kp.felt_touch_dip,
            key_felt_rate=r_f * math.cos(ang) * om,
            back_felt_comp=self.back_rest_comp + r_b * (math.sin(kp.rest_angle) - math.sin(ang)),
            back_felt_rate=-r_b * math.cos(ang) * om,
        )

    def front_speed(self) -> float:
        """前端の下向きの速さ [m/s](円弧の鉛直成分)。"""
        ang, om = self.joint_state()
        return self.kp.pivot_from_front * math.cos(ang) * om

    def inertia_about_pivot(self) -> float:
        return self.kp.inertia_about_pivot()


def build_piano_key(cid: int, time_step: float | None = None, spec: str | Path = DEFAULT_SPEC):
    """鍵を 1 本組み立てて返す (PianoKey, PianoKeyParams, SimParams)。描画と物理のプロセスで同じものを作る。"""
    pk, sim, _ = load_piano_key(spec)
    if time_step is not None:
        sim = SimParams(time_step=time_step, gravity=sim.gravity, pivot_height=sim.pivot_height)
    key = PianoKey(pk, sim, cid)
    return key, pk, sim
