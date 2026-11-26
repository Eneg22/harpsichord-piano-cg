"""ピアノの鍵(1鍵、C4)。P1(鍵だけ + 仮のおもり)と P2(アクションを載せる)で共通。

P2 で寸法と質量を Hirschkorn (2004) の実測値にした(spec/piano/key.yaml)。それに合わせて、ハプシコードの鍵
(src/physics/key.py の HarpsichordKey)を継承したまま、ピアノで違うところだけを書き換える:
  ・支点が鍵の下面にある(論文の鍵の座標の原点 = バランスレールの上)。ハプシコードの鍵は支点が厚みの中央 → _build を書き換え
  ・休止時に少し前上がりに傾く(後端がバックレールに載る角度 θ0。geometry.py が求める)。沈みは休止から測る → angle_at_dip
  ・質量・重心・慣性は論文の実測値(木の密度から計算しない)。仮のおもり・鉛は KeyAddon として合成する
  ・フロントレールのフェルトは前端(力を加える点 Pk2、X = 227.8 mm)より少し後ろ(Pg4、X = 217.2 mm)にある
  ・P2 ではキャプスタンを鍵のリンクの衝突形状に含める(固定ジョイントの別リンクにすると接触が効かない。pybullet_notes 5 節)
変えないところ(HarpsichordKey のまま): 前端を押す力、粘性減衰、バックレールのフェルト、毎ステップのトルクの与え方。

P1 だけの仕組み(残す): 仮のおもり(キャプスタンの位置)の質量と支点の摩擦を、目標の DW/UW から逆算する(solve_balance)。
P2 は action.py の build_action が、鉛の質量(geometry.py が逆算)と論文の摩擦で鍵を作る。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import pybullet as p

from ..key import KEY_LINK, PROJECT_ROOT, HarpsichordKey, KeyAddon, KeyParams, SimParams
from ..units import load_spec

DEFAULT_SPEC = PROJECT_ROOT / "spec" / "piano" / "key.yaml"
Y_TO_Y_AXIS = p.getQuaternionFromEuler([math.pi / 2, 0, 0])   # z 向きの円柱・カプセルを y 向き(鍵の幅の向き)にする


def h2l(xy) -> tuple[float, float]:
    """論文の座標 (X, Y) → PyBullet のリンク座標 (x, z)。x = −X、z = Y。"""
    return -float(xy[0]), float(xy[1])


@dataclass(frozen=True)
class PianoKeyGeom(KeyParams):
    """ピアノの鍵の幾何と質量(SI、PyBullet のリンク座標 = 支点が原点、+x が奥、z が上)。

    KeyParams の項目のうち、length / pivot_from_front / thickness / width / key_dip / damping / felt_* / back_* / addons は
    同じ意味で使う。density・tail_* は使わない。
    """
    rest_tilt: float = 0.0         # 休止の角度(前端が下がる向きが正。前上がりなので負)
    front_top: float = 0.0         # 力を加える点(前端の上面)の高さ(支点から)
    felt_r: float = 0.0            # フロントレールのフェルトまでの腕
    back_rail_r: float = 0.0       # バックレールまでの腕
    body_mass: float = 0.0         # 鍵の質量(論文の実測。元の鉛・キャプスタン・バックチェックを含む)
    body_com: tuple[float, float] = (0.0, 0.0)   # 鍵の重心 (x, z)
    body_inertia_cm: float = 0.0   # 重心まわりの慣性(y 軸)
    capstan: tuple[float, float, float] = (0.0, 0.0, 0.0)   # キャプスタンの頭の円 (x, z, 半径)(P2 は調整後の高さ)
    capstan_collision: bool = False   # True = 鍵のリンクの衝突形状に含める(P2)。False = 見た目だけ(P1)
    capstan_depth: float = 0.01    # キャプスタンのカプセルの長さ(幅の向き)

    # ---------------------------------------------------------------- 書き換える性質
    @property
    def rest_angle(self) -> float:
        return self.rest_tilt

    @property
    def key_mass(self) -> float:
        return self.body_mass

    @property
    def back_r(self) -> float:
        return self.back_rail_r

    def world_x(self, x: float, z: float, angle: float) -> float:
        """リンクの点 (x, z) の、角度 angle での支点からの水平の距離(+ が奥)。y 軸 −方向の回転: x' = x cosθ − z sinθ。"""
        return x * math.cos(angle) - z * math.sin(angle)

    def world_z(self, x: float, z: float, angle: float) -> float:
        """同じ点の支点からの高さ。z' = x sinθ + z cosθ(θ > 0 で前端(x < 0)が下がる)。"""
        return x * math.sin(angle) + z * math.cos(angle)

    def angle_at_dip(self, dip: float) -> float:
        """前端の上面(力を加える点)が休止から dip だけ下がる角度。

        高さ z'(θ) = −r sinθ + t cosθ(r = 前端の腕、t = 上面の高さ)。z'(θ0) − z'(θ) = dip を解く:
        r sinθ − t cosθ = dip + r sinθ0 − t cosθ0 = c → ρ sin(θ − φ) = c(ρ = √(r²+t²)、φ = atan2(t, r))。
        """
        r, t, t0 = self.pivot_from_front, self.front_top, self.rest_tilt
        c = dip + r * math.sin(t0) - t * math.cos(t0)
        return math.atan2(t, r) + math.asin(c / math.hypot(r, t))

    def _masses(self) -> list[tuple[float, tuple[float, float, float], float]]:
        """(質量, 重心 (x, y, z), 自分の重心まわりの Iyy) の並び。鍵本体 + 質量のある addon。"""
        out = [(self.body_mass, (self.body_com[0], 0.0, self.body_com[1]), self.body_inertia_cm)]
        for a in self.addons:
            if a.mass != 0:
                # 箱の y 軸まわりの慣性 m(a²+c²)/3(a, c は半分の長さ)。鉛(負の質量もありうる)は点として扱う(箱が小さい)
                out.append((a.mass, a.center, a.mass * (a.half[0] ** 2 + a.half[2] ** 2) / 3))
        return out

    def return_moment(self, g: float) -> float:
        """休止位置での重力のモーメント [N·m](前端を上げる向き = 休止へ戻す向きを正)。水平の腕は傾きを入れて計算する。"""
        return g * sum(m * self.world_x(c[0], c[2], self.rest_tilt) for m, c, _ in self._masses())

    def inertia_about_pivot(self) -> float:
        return sum(i + m * (c[0] ** 2 + c[2] ** 2) for m, c, i in self._masses())

    def composite_inertial(self) -> tuple[float, list[float], list[float]]:
        """鍵 + addon を 1 つの剛体にしたときの (質量, 重心, 重心まわりの慣性の対角)。回るのは y 軸まわりだけなので Iyy だけ正確に。
        Ixx・Izz は鍵の箱の形からの目安(関節が y 軸まわりしか回らないので、運動には効かない)。"""
        parts = self._masses()
        m = sum(pm for pm, _, _ in parts)
        c = [sum(pm * pc[i] for pm, pc, _ in parts) / m for i in range(3)]
        iyy = sum(pi + pm * ((pc[0] - c[0]) ** 2 + (pc[2] - c[2]) ** 2) for pm, pc, pi in parts)
        ixx = m * (self.width ** 2 + self.thickness ** 2) / 12
        izz = m * (self.length ** 2 + self.width ** 2) / 12
        return m, c, [ixx, iyy, izz]


@dataclass(frozen=True)
class Balance:
    """P1: 目標の DW/UW から逆算した値(SI)。"""
    down_weight: float      # DW [N](前端)
    up_weight: float        # UW [N]
    balance_force: float    # BW = (DW+UW)/2 [N]: 摩擦がないときに前端で釣り合う力
    friction_force: float   # Fr = (DW−UW)/2 [N]: 摩擦を前端の力に換算した値
    friction_torque: float  # 支点の摩擦トルク [N·m] = Fr × 前端の腕
    capstan_mass: float     # 仮のおもりの質量 [kg](P2 では 0)
    capstan_x: float        # 仮のおもりの位置(支点から後ろへ)[m]


@dataclass(frozen=True)
class PianoKeyParams:
    key: PianoKeyGeom              # HarpsichordKey に渡す形(仮のおもり・鉛・頭の板を addons に含む)
    bal: Balance
    press_force: float             # 「中くらい」の押す力 [N](沈みはこの力で合わせる)
    press_ramp: float
    hold: float
    rest: float
    capstan_size: float
    colors: dict
    capstan_rgba: tuple            # キャプスタンの見た目の色
    # P4a: 鍵に付ける、傾いた見た目の箱(質量 0、衝突なし)。((rgba), (半分の大きさ x, y, z), (中心 x, y, z), (四元数)) の組。
    #   リンク座標(支点が原点)。KeyAddon(ハプシコードと共通)は傾きを持てないので、ピアノ側に別に持つ。バックチェックが使う
    extra_visuals: tuple = ()


def front_arm(kp: PianoKeyGeom) -> float:
    """休止位置での、前端を押す力(鉛直)の腕 [m]。"""
    return -kp.world_x(-kp.pivot_from_front, kp.front_top, kp.rest_tilt)


def felt_arm(kp: PianoKeyGeom) -> float:
    return kp.felt_r * math.cos(kp.rest_tilt)


def solve_balance(kp: PianoKeyGeom, cw_center: tuple[float, float, float], dw: float, uw: float, g: float) -> Balance:
    """P1: 目標の DW/UW から、仮のおもりの質量と摩擦トルクを逆算する。

    静的な釣り合い(休止位置。前端を押す力 F は鉛直、腕は r):
      押し下げ始める:  F·r = M + T   → DW = (M + T)/r
      押し上がり始める: F·r = M − T   → UW = (M − T)/r
      M = 戻りのモーメント(重力)、T = 摩擦トルク → M = r·(DW+UW)/2 = r·BW、T = r·(DW−UW)/2 = r·Fr。
    M = 鍵(論文の質量と重心。前が重いので負)+ 仮のおもり: m_c = (M − M_鍵) / (g · おもりの水平の腕)。
    """
    bw, fr = (dw + uw) / 2, (dw - uw) / 2
    if fr < 0:
        raise ValueError("DW < UW: 摩擦が負になる")
    r = front_arm(kp)
    m_key = kp.return_moment(g)            # addons なしの鍵(この関数は addons なしの kp で呼ぶ)
    x_c = kp.world_x(cw_center[0], cw_center[2], kp.rest_tilt)
    m_c = (bw * r - m_key) / (g * x_c)
    if m_c <= 0:
        raise ValueError("仮のおもりが負: 鍵だけで後ろが重すぎる")
    return Balance(dw, uw, bw, fr, fr * r, m_c, cw_center[0])


def _back_rail_angle(si: dict) -> float:
    import numpy as np
    from scipy.optimize import brentq

    from .geometry import line_circle_gap
    br = si["back_rail"]
    pnt, n = np.array(br["key_line_point"]), np.array(br["key_line_normal"])
    return brentq(lambda t: line_circle_gap(pnt, n, np.zeros(2), t, np.array(br["center"]), br["radius"]), -0.2, 0.2)


def make_geom(si: dict, felt_touch_dip: float, addons: tuple[KeyAddon, ...],
              capstan_collision: bool, capstan_dy: float = 0.0) -> PianoKeyGeom:
    """仕様書(SI)から PianoKeyGeom を作る。felt_touch_dip は休止から測った「フェルトに触れ始める前端の沈み」。"""
    k, fr, br, cap = si["key"], si["front_rail"], si["back_rail"], si["capstan"]
    fx, fz = h2l(k["front_point"])
    tail_x = -k["tail_x"]
    cx, cz = h2l(cap["center"])
    return PianoKeyGeom(
        length=tail_x - fx, width=k["width"], thickness=k["thickness"], pivot_from_front=-fx, key_dip=k["key_dip"],
        density=0.0, tail_enabled=False, tail_mass=0.0, tail_from_tail=0.0, tail_size=0.0, rest_front_raise=0.0,
        damping=si["damping"]["joint"],
        felt_touch_dip=felt_touch_dip, felt_stiffness=fr["stiffness"], felt_damping=fr["damping"],
        felt_backup=fr["backup_beyond_felt"],
        back_enabled=True, back_from_tail=tail_x + br["center"][0], back_stiffness=br["stiffness"],
        back_damping=br["damping"], back_backup=br["backup_beyond_felt"],
        addons=addons,
        rest_tilt=-_back_rail_angle(si), front_top=fz, felt_r=fr["center"][0], back_rail_r=-br["center"][0],
        body_mass=k["mass"], body_com=h2l(k["com"]), body_inertia_cm=k["inertia_cm"],
        capstan=(cx, cz + capstan_dy, cap["radius"]), capstan_collision=capstan_collision,
    )


def head_addon(si: dict) -> KeyAddon:
    """白鍵の頭の板: 見た目だけ(質量 0。HarpsichordKey と同じく色ごとに別のリンクにする)。"""
    k = si["key"]
    fx, fz = h2l(k["front_point"])
    return KeyAddon(mass=0.0, center=(fx + k["head_length"] / 2, 0.0, fz + k["head_thickness"] / 2),
                    half=(k["head_length"] / 2, k["head_width"] / 2, k["head_thickness"] / 2),
                    rgba=tuple(si["rails"]["head_rgba"]))


def front_comp(kp: PianoKeyGeom, force: float, bw: float) -> float:
    """前端を force で押して止まったときの、フェルトの縮みの分の前端の沈み [m](摩擦を除く)。

    フェルトの力 × 腕 = (force − BW) × 前端の腕 → フェルトの縮み x = (force − BW)·r/(k·r_f)、前端ではその r/r_f 倍。
    """
    r, rf = front_arm(kp), felt_arm(kp)
    return (force - bw) * (r / rf) ** 2 / kp.felt_stiffness


def load_piano_key(path: str | Path = DEFAULT_SPEC) -> tuple[PianoKeyParams, SimParams, list[str]]:
    """P1: 鍵だけ + 仮のおもり。"""
    si, assumed = load_spec(path)
    k, tw, cw = si["key"], si["touch_weight"], si["capstan_weight"]
    sim = SimParams(time_step=si["sim"]["time_step"], gravity=si["sim"]["gravity"],
                    pivot_height=si["sim"]["pivot_height"])
    g = abs(sim.gravity)
    bare = make_geom(si, 0.0, (), capstan_collision=False)
    s = cw["size"]
    cap_x, _ = h2l(si["capstan"]["center"])
    cw_center = (cap_x, 0.0, k["thickness"] + s / 2)     # 鍵の上面に載せる
    bal = solve_balance(bare, cw_center, tw["down_weight"], tw["up_weight"], g)

    press = si["input"]["press_force"]
    addons = (
        # 仮のおもり: キャプスタンの位置で鍵の上面に載せる(赤)。質量あり → 戻りのモーメントと慣性に入る
        KeyAddon(mass=bal.capstan_mass, center=cw_center, half=(s / 2,) * 3, rgba=tuple(cw["rgba"])),
        head_addon(si),
    )
    with_w = make_geom(si, 0.0, addons, capstan_collision=False)
    # フロントレールの触れ始める沈み: 中くらいの力で押して止まったとき、沈みがちょうど key_dip になる位置
    touch_dip = k["key_dip"] - front_comp(with_w, press, bal.balance_force)
    kp = make_geom(si, touch_dip, addons, capstan_collision=False)
    inp = si["input"]
    pk = PianoKeyParams(key=kp, bal=bal, press_force=press, press_ramp=inp["press_ramp"], hold=inp["hold"],
                        rest=inp["rest"], capstan_size=s, colors=si["rails"], capstan_rgba=tuple(si["capstan"]["rgba"]))
    return pk, sim, assumed


class PianoKey(HarpsichordKey):
    """ピアノの鍵 1 本。使い方は HarpsichordKey と同じ(set_front_force → step)。"""

    def __init__(self, pk: PianoKeyParams, sim: SimParams, client: int, pivot_xy: tuple[float, float] = (0.0, 0.0),
                 extra_return_moment: float = 0.0, visuals: bool = True):
        """extra_return_moment: アクションの重さが鍵を戻す向きのモーメント(P2。バックレールの最初の縮みの見積もりだけに使う)。
        visuals: False = 見た目だけの部品(頭の板・キャプスタン・バックチェックの見た目のリンク、レール・フェルトの板)を作らない
          (P0。物理のプロセス(DIRECT)は描かないので要らない。質量 0 の固定のリンクでも stepSimulation の計算に入る)。"""
        self.pk = pk
        self.visuals = visuals
        super().__init__(pk.key, sim, client, extra_return_moment=extra_return_moment, pivot_xy=pivot_xy,
                         wood_rgba=tuple(pk.colors["key_wood_rgba"]))
        # 支点の摩擦: 回転ジョイントのモーターを「目標速度 0、最大トルク = 摩擦トルク」の速度制御にする。
        # なぜこれで摩擦になるか: モーターは関節の速度を 0 にしようとして、必要なだけのトルクを出す。ただし大きさは
        #   最大トルクまで。だから
        #     ・ほかのトルク(押す力・重さ・フェルト)の合計が摩擦トルク以下 → 打ち消して止めておく(静止摩擦)
        #     ・それを超える → 最大トルクで動きに逆らいながら回る(動摩擦。向きは常に動きと逆)
        #   これはクーロン摩擦(大きさ一定、向きは動きと逆)そのもの。静止摩擦と動摩擦は同じ大きさになる。
        # HarpsichordKey は毎ステップ TORQUE_CONTROL で減衰とフェルトのトルクを与える。TORQUE_CONTROL は
        #   そのステップのトルクを足すだけで、このモーターの設定は消さない(P1 で確認)。
        p.setJointMotorControl2(self.body, KEY_LINK, p.VELOCITY_CONTROL, targetVelocity=0.0,
                                force=pk.bal.friction_torque, physicsClientId=client)
        self._build_rails()

    # ------------------------------------------------------------------ 生成(HarpsichordKey._build の書き換え)
    def _build(self) -> int:
        kp, cid = self.kp, self.cid
        cx = (kp.front_x + kp.tail_x) / 2
        half = [kp.length / 2, kp.width / 2, kp.thickness / 2]
        box_pos = [cx, 0.0, kp.thickness / 2]          # 支点は鍵の下面(論文の鍵の座標の原点)
        if kp.capstan_collision:
            # P2: キャプスタンを鍵のリンクの衝突形状に含める(箱 + y 向きのカプセル。カプセルの断面 = 論文の円 Pk3)
            x, z, r = kp.capstan
            col = p.createCollisionShapeArray(
                shapeTypes=[p.GEOM_BOX, p.GEOM_CAPSULE], halfExtents=[half, [0, 0, 0]], radii=[0, r],
                lengths=[0, kp.capstan_depth], collisionFramePositions=[box_pos, [x, 0.0, z]],
                collisionFrameOrientations=[[0, 0, 0, 1], list(Y_TO_Y_AXIS)], physicsClientId=cid)
        else:
            col = p.createCollisionShape(p.GEOM_BOX, halfExtents=half, collisionFramePosition=box_pos,
                                         physicsClientId=cid)
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=half, rgbaColor=self.wood_rgba, visualFramePosition=box_pos,
                                  physicsClientId=cid)
        pin_vis = p.createVisualShape(p.GEOM_CYLINDER, radius=0.002, length=kp.width * 2, rgbaColor=[0.3, 0.3, 0.3, 1],
                                      visualFrameOrientation=Y_TO_Y_AXIS, physicsClientId=cid)
        # 見た目のリンク(色ごと。質量 0、衝突なし): 頭の板、仮のおもり、キャプスタン
        shown = [a for a in kp.addons if a.rgba is not None]
        groups: dict[tuple, list] = {}
        for a in shown:
            groups.setdefault(tuple(a.rgba), []).append(
                (p.GEOM_BOX, dict(halfExtents=list(a.half)), list(a.center), [0, 0, 0, 1]))
        cap_x, cap_z, cap_r = kp.capstan
        groups.setdefault(tuple(self.pk.capstan_rgba), []).append(
            (p.GEOM_CYLINDER, dict(radius=cap_r, length=0.008), [cap_x, 0.0, cap_z], list(Y_TO_Y_AXIS)))
        groups[tuple(self.pk.capstan_rgba)].append(   # キャプスタンのねじ(鍵の上面から頭まで)
            (p.GEOM_BOX, dict(halfExtents=[0.003, 0.003, (cap_z - kp.thickness) / 2]),
             [cap_x, 0.0, (cap_z + kp.thickness) / 2], [0, 0, 0, 1]))
        for rgba, half, center, orn in self.pk.extra_visuals:
            groups.setdefault(tuple(rgba), []).append((p.GEOM_BOX, dict(halfExtents=list(half)), list(center), list(orn)))
        extra_vis = []
        if not self.visuals:
            groups = {}          # P0: 見た目のリンクを作らない(物理のプロセス用)
        for rgba, items in groups.items():
            extra_vis.append(p.createVisualShapeArray(
                shapeTypes=[t for t, _, _, _ in items],
                halfExtents=[kw.get("halfExtents", [0, 0, 0]) for _, kw, _, _ in items],
                radii=[kw.get("radius", 0) for _, kw, _, _ in items],
                lengths=[kw.get("length", 0) for _, kw, _, _ in items],
                rgbaColors=[list(rgba)] * len(items),
                visualFramePositions=[pos for _, _, pos, _ in items],
                visualFrameOrientations=[o for _, _, _, o in items], physicsClientId=cid))

        m_all, com, diag = kp.composite_inertial()
        n = 1 + len(extra_vis)
        body = p.createMultiBody(
            baseMass=0, baseCollisionShapeIndex=-1, baseVisualShapeIndex=pin_vis, basePosition=self.pivot_world,
            linkMasses=[m_all] + [0.0] * len(extra_vis),
            linkCollisionShapeIndices=[col] + [-1] * len(extra_vis),
            linkVisualShapeIndices=[vis] + extra_vis,
            linkPositions=[[0, 0, 0]] * n, linkOrientations=[[0, 0, 0, 1]] * n,
            linkInertialFramePositions=[com] + [[0, 0, 0]] * len(extra_vis),
            linkInertialFrameOrientations=[[0, 0, 0, 1]] * n,
            linkParentIndices=[0] + [KEY_LINK + 1] * len(extra_vis),
            linkJointTypes=[p.JOINT_REVOLUTE] + [p.JOINT_FIXED] * len(extra_vis),
            # 軸を −y にすると、右手系で「前端(−x)が下がる」回転が正の角度になる(ハプシコードと同じ)
            linkJointAxis=[[0, -1, 0]] + [[0, 0, 1]] * len(extra_vis),
            physicsClientId=cid,
        )
        for link in range(n):
            p.changeDynamics(body, link, linearDamping=0, angularDamping=0, physicsClientId=cid)
        # 慣性は PyBullet が衝突形状から計算してしまうので、論文の値(+ 仮のおもり・鉛)を合成した値に置き換える
        p.changeDynamics(body, KEY_LINK, localInertiaDiagonal=diag, physicsClientId=cid)
        p.changeDynamics(body, KEY_LINK, jointLowerLimit=kp.rest_limit_angle, jointUpperLimit=kp.bottom_angle,
                         physicsClientId=cid)
        p.setJointMotorControl2(body, KEY_LINK, p.VELOCITY_CONTROL, force=0, physicsClientId=cid)
        return body

    def _build_felt_visual(self) -> None:
        """フロントレールのパンチングとバックレールのクロスの見た目(緑の板。衝突なし。力は自分で計算)。"""
        kp, cid = self.kp, self.cid
        px, py, pz = self.pivot_world
        th = 0.003
        half = [0.006, kp.width / 2, th / 2]
        # 上面 = フェルトに触れ始める角度での、フェルトの位置の鍵の下面の高さ(下面は z = 0 の線)
        top_f = pz + kp.world_z(-kp.felt_r, 0.0, kp.felt_touch_angle)
        top_b = pz + kp.world_z(kp.back_r, 0.0, kp.rest_angle)
        self._felt_tops = (top_f, top_b)
        if not self.visuals:
            return
        for x, top in ((-kp.felt_r, top_f), (kp.back_r, top_b)):
            vis = p.createVisualShape(p.GEOM_BOX, halfExtents=half, rgbaColor=[0.2, 0.5, 0.2, 1], physicsClientId=cid)
            p.createMultiBody(baseMass=0, baseCollisionShapeIndex=-1, baseVisualShapeIndex=vis,
                              basePosition=[px + x, py, top - th / 2], physicsClientId=cid)

    def _build_rails(self) -> None:
        """バランスレール・フロントレール・バックレール(見た目だけ)。"""
        if not self.visuals:
            return
        kp, cid, c = self.kp, self.cid, self.pk.colors
        px, py, pz = self.pivot_world
        w, h, felt_th = 0.05, 0.012, 0.003
        top_f, top_b = self._felt_tops

        def box(x, z_top, half_x, rgba):
            vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[half_x, w / 2, h / 2], rgbaColor=list(rgba),
                                      physicsClientId=cid)
            p.createMultiBody(baseMass=0, baseCollisionShapeIndex=-1, baseVisualShapeIndex=vis,
                              basePosition=[px + x, py, z_top - h / 2], physicsClientId=cid)

        box(0.0, pz, 0.012, c["balance_rail_rgba"])                     # バランスレール: 支点(鍵の下面)の真下
        box(-kp.felt_r, top_f - felt_th, 0.010, c["front_rail_rgba"])  # フロントレール: パンチングの下
        box(kp.back_r, top_b - felt_th, 0.010, c["back_rail_rgba"])     # バックレール: クロスの下

    # ------------------------------------------------------------------ フェルト(HarpsichordKey の書き換え)
    def _front_felt_torque(self, angle: float, omega: float) -> float:
        """フロントレールのフェルトのばね + 減衰 [N·m](前端を押し上げる向き = 負のトルク)。

        縮み d = r_f·(sin θ − sin θ_触れ始め)(フェルトの位置の鍵の下面の下がり)。F = k·d + c·ḋ、F ≥ 0。
        """
        kp = self.kp
        rf = kp.felt_r
        d = rf * (math.sin(angle) - math.sin(kp.felt_touch_angle))
        if d <= 0:
            self.felt_force = 0.0
            return 0.0
        f = max(0.0, kp.felt_stiffness * d + kp.felt_damping * rf * math.cos(angle) * omega)
        self.felt_force = f
        return -f * rf * math.cos(angle)

    def front_point_world(self) -> tuple[float, float, float]:
        """前端の上面(力を加える点 Pk2)のワールド座標。"""
        return self.link_point_world([self.kp.front_x, 0.0, self.kp.front_top])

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
        名前はハプシコード(KeyJackAssembly.felt_fields)とそろえる: key_felt = 前端の下、back_felt = 後端の下。"""
        return self.felt_fields_at(*self.joint_state())

    def felt_fields_at(self, ang: float, om: float) -> dict[str, float]:
        """felt_fields と同じ値を、読み出し済みの関節の角度・角速度から(P0: 呼び出しを減らす)。"""
        kp = self.kp
        rf, rb = kp.felt_r, kp.back_r
        return dict(
            key_felt_comp=rf * (math.sin(ang) - math.sin(kp.felt_touch_angle)),
            key_felt_rate=rf * math.cos(ang) * om,
            back_felt_comp=self.back_rest_comp + rb * (math.sin(kp.rest_angle) - math.sin(ang)),
            back_felt_rate=-rb * math.cos(ang) * om,
        )

    def apply_torque(self, angle: float, omega: float, extra_tau: float = 0.0) -> None:
        """P0: PianoAction 用の apply_inputs。読み出し済みの角度・角速度を使い、鍵に働く力をすべて 1 つの関節のトルクにまとめて、
        1 回の呼び出しで与える(HarpsichordKey.apply_inputs は、状態の読み出し 1 回 + トルク 1 回 + 指の力(applyExternalForce、
        姿勢の読み出しと座標変換つき)だった)。
        なぜ外力を関節のトルクにしてよいか: 鍵は固定の base に回転ジョイント 1 つでつながった 1 自由度の剛体なので、点 q に働く力 F の
          効果は、支点まわりのモーメント(q × F の、関節の軸の成分)だけで決まる(支点の反力は固定の base が受ける)。
        指の力: 前端の上面(front_x, front_top)の真下向き F。関節の軸は −y なので τ = −x'·F(x' = その点の支点からの水平の距離。前は負)。
        extra_tau: バックチェック・ダンパーから鍵への力を、同じく関節のトルクにしたもの(PianoAction が計算する)。
        P1(鍵だけ)のテストは今までどおり HarpsichordKey.apply_inputs を使う。"""
        kp = self.kp
        tau = -kp.damping * omega + self._front_felt_torque(angle, omega) + extra_tau
        if kp.back_enabled:
            tau += self._back_felt_torque(angle, omega)
        if self._front_force > 0:
            # world_x と同じ式(x cosθ − z sinθ)
            xw = kp.front_x * math.cos(angle) - kp.front_top * math.sin(angle)
            tau -= xw * self._front_force
        p.setJointMotorControl2(self.body, KEY_LINK, p.TORQUE_CONTROL, force=tau, physicsClientId=self.cid)

    def front_speed(self) -> float:
        """前端の下向きの速さ [m/s](円弧の鉛直成分)。"""
        ang, om = self.joint_state()
        kp = self.kp
        return (kp.pivot_from_front * math.cos(ang) + kp.front_top * math.sin(ang)) * om

    def inertia_about_pivot(self) -> float:
        return self.kp.inertia_about_pivot()


def build_piano_key(cid: int, time_step: float | None = None, spec: str | Path = DEFAULT_SPEC):
    """P1: 鍵を 1 本組み立てて返す (PianoKey, PianoKeyParams, SimParams)。"""
    pk, sim, _ = load_piano_key(spec)
    if time_step is not None:
        sim = SimParams(time_step=time_step, gravity=sim.gravity, pivot_height=sim.pivot_height)
    key = PianoKey(pk, sim, cid)
    return key, pk, sim
