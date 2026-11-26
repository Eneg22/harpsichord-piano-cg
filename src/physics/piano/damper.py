"""P5: ピアノのダンパーとサステインペダル(1鍵、C4)。仕様は spec/piano/damper.yaml。

簡略化: アンダーレバー・ワイヤー・ダンパーの頭を 1 つのリンクにし、アンダーレバーの支点(地面)まわりに回す(実物はワイヤーが
案内レールの中をまっすぐ上下する)。頭は円弧を描くので、上がりながら弦に沿って奥へずれ、少し傾く(ずれは head_offset で測る)。

なぜ PyBullet の衝突を使わず、接触をすべて自前の「ばね + 減衰」にするか:
  ・鍵の後端 ↔ アンダーレバー: 別の multibody なので PyBullet の接触も使える。しかし
      - キャプスタン ↔ ヒールでは、接触の記憶(persistent manifold)が残って休止の姿勢が変わった(action.py の apply_inputs)。
        同じ平らな面どうしのすべる接触になるので、同じことが起きうる
      - 摩擦は 2 物体の積で効く(鍵のリンクはキャプスタンの摩擦 0.167 を持っている)。ここは摩擦を入れない(仮置き)ので、
        自前なら摩擦 0 にできる
      - 硬さ・縮みを自分で決められ、持ち上がり始める沈み(調整)に再現性がある。力が毎ステップ分かる(ログ・テスト)
  ・ダンパーの頭 ↔ 弦、リフトレール ↔ アンダーレバー: 弦とレールは見た目だけの物体(ハンマー ↔ 弦と同じ)。
    レールは位置で動かすので、自前の方が簡単(レールの速さを減衰に入れられる)
  力: ダンパーには関節のトルク。鍵には接点に外力(applyExternalForce。バックチェックと同じ。押す指の力と足し合わされる)。

慣性: 回転の慣性は「部品が支点からの水平の腕で鉛直に動く」とした値 I = Σ m·(水平の腕)²(damper.yaml の説明)。
  PyBullet の重心は、同じ水平の腕で支点と同じ高さに置く(重力のトルク = m·g·(水平の腕)·cos φ。まっすぐ動く実物と同じ形)。
  見た目の頭・ワイヤーは実際の高さに描く。

座標: 論文の 2 次元(action.py と同じ)。ダンパーのリンクの座標 = 支点 O を原点にした地面の座標(角度 0 のとき)。
  角度 φ = 論文の反時計回り = PyBullet の y 軸まわりの正 = 支点より手前(+X)にある頭が上がる向き。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import pybullet as p
from scipy.optimize import brentq

from ..key import PROJECT_ROOT
from ..units import load_spec
from .geometry import Kinematics, rot
from .key import Y_TO_Y_AXIS, h2l

DAMPER_SPEC = PROJECT_ROOT / "spec" / "piano" / "damper.yaml"
DAMPER_LINK = 0
WIRE_LINK = 1
RAIL_LINK = 0


@dataclass(frozen=True)
class DamperParams:
    """組み立てと毎ステップの計算に使う値(SI、論文の座標。点はダンパーの座標 = 支点 O から、角度 0 のとき)。"""
    spec: dict
    pivot: tuple[float, float]           # O(地面)
    underside_y: float                   # アンダーレバーの下面の高さ(地面、角度 0)
    key_felt_c: tuple[float, float]      # 鍵の後端のフェルトの円の中心(鍵の座標)
    key_felt_r: float
    key_line_p: tuple[float, float]      # アンダーレバーの下面の線の点(法線 (0, −1))
    head_c: tuple[float, float]          # 頭の下面の中心
    head_corners: tuple                  # 頭の下面の両端
    rail_p: tuple[float, float]          # リフトレールが押す点(アンダーレバーの下面)
    stop_p: tuple[float, float]          # ストップレールが当たる点(アンダーレバーの上面)
    stop_y: float                        # ストップレールの下面の高さ(地面)
    string_top: float                    # 弦の上面の高さ(地面)
    rail_rest_y: float                   # ペダルを離しているときのレールの上面の高さ(地面)
    rail_up_y: float                     # 踏みきったときの高さ
    rail_speed: float                    # レールの速さ [m/s]
    mass: float
    com_dx: float                        # 重心の水平の腕(支点から)
    inertia_pivot: float                 # 支点まわりの慣性(簡略化の値)
    friction: float
    hs_k: float
    hs_c: float
    ku_k: float
    ku_c: float
    ru_k: float
    ru_c: float
    su_k: float
    su_c: float
    lift_start_dip: float
    pedal_phi: float                     # 踏みきったときの角度(剛体)
    bottom_phi: float                    # 鍵が最下点(key_dip)のときの角度(剛体、ペダルなし)
    arm_key: float                       # 支点から鍵の接点までの水平の腕
    arm_head: float
    arm_rail: float


def load_damper(kin: Kinematics, key_spec: dict, action_spec: dict, path: str | Path = DAMPER_SPEC) -> DamperParams:
    """仕様書と、鍵・アクションの幾何から、ダンパーの組み立ての値を決める(剛体の幾何)。

    調整(実物の「ダンパーのタイミング」): 鍵の前端の沈みが lift_start_dip のとき、鍵の後端のフェルトがちょうどアンダーレバーの
    下面に触れるよう、下面の高さを決める(角度 0 = 頭がちょうど弦の上面に載っている姿勢)。"""
    d, _ = load_spec(path)
    ul, hd, rg, lr, kf, c = d["underlever"], d["head"], d["regulation"], d["lift_rail"], d["key_felt"], d["contacts"]
    geo = kin.g
    kfc = (ul["key_contact_x"], key_spec["key"]["thickness"])   # フェルトの円の中心 = 鍵の上面(半径の分だけ上に出る)
    r_felt = kf["radius"]
    thk_s = kin.thk_at_dip(rg["lift_start_dip"])
    cs = rot(thk_s) @ kfc
    y_u = float(cs[1]) + r_felt
    o = (ul["pivot_x"], y_u + ul["thickness"] / 2)
    string_top = geo.string_y + action_spec["string"]["diameter"]
    rel = lambda x, y: (x - o[0], y - o[1])
    head_c = rel(hd["wire_x"], string_top)
    half = hd["length"] / 2
    corners = (rel(hd["wire_x"] - half, string_top), rel(hd["wire_x"] + half, string_top))
    key_line_p = rel(ul["key_contact_x"], y_u)
    rail_p = rel(lr["x"], y_u)
    sr = d["stop_rail"]
    stop_p = rel(sr["x"], y_u + ul["thickness"])
    # 質量と慣性(簡略化: 水平の腕で鉛直に動く)
    m1, m2 = ul["mass"], hd["mass"]
    dx1, dx2 = ul["com_x"] - o[0], hd["wire_x"] - o[0]
    inertia = m1 * (ul["length_for_inertia"] ** 2 / 12 + dx1 ** 2) + m2 * dx2 ** 2
    m = m1 + m2
    com_dx = (m1 * dx1 + m2 * dx2) / m

    def lift(phi: float, pt=head_c) -> float:
        return float((rot(phi) @ pt)[1] - pt[1])

    pedal_phi = brentq(lambda f: lift(f) - rg["pedal_lift"], 0.0, 0.5)
    rail_rest = y_u - rg["rail_clearance"]
    rail_up = o[1] + float((rot(pedal_phi) @ rail_p)[1])
    stop_phi = brentq(lambda f: lift(f) - sr["head_lift"], 0.0, 0.5)
    stop_y = o[1] + float((rot(stop_phi) @ stop_p)[1])

    # 鍵が最下点(前端の沈み key_dip)のときの角度: 鍵のフェルトと下面の線が接する φ
    thk_b = kin.thk_at_dip(key_spec["key"]["key_dip"])
    cb = rot(thk_b) @ kfc

    def key_gap(phi: float) -> float:
        pw = (o[0] + (rot(phi) @ key_line_p)[0], o[1] + (rot(phi) @ key_line_p)[1])
        n = (math.sin(phi), -math.cos(phi))
        return (cb[0] - pw[0]) * n[0] + (cb[1] - pw[1]) * n[1] - r_felt

    bottom_phi = brentq(key_gap, -0.1, 0.5)
    return DamperParams(
        spec=d, pivot=o, underside_y=y_u, key_felt_c=kfc, key_felt_r=r_felt, key_line_p=key_line_p, head_c=head_c,
        head_corners=corners, rail_p=rail_p, stop_p=stop_p, stop_y=stop_y, string_top=string_top, rail_rest_y=rail_rest, rail_up_y=rail_up,
        rail_speed=(rail_up - rail_rest) / lr["travel_time"], mass=m, com_dx=com_dx, inertia_pivot=inertia,
        friction=ul["friction_torque"],
        hs_k=c["head_string"]["stiffness"], hs_c=c["head_string"]["damping"],
        ku_k=c["key_underlever"]["stiffness"], ku_c=c["key_underlever"]["damping"],
        ru_k=c["rail_underlever"]["stiffness"], ru_c=c["rail_underlever"]["damping"],
        su_k=c["stop_underlever"]["stiffness"], su_c=c["stop_underlever"]["damping"],
        lift_start_dip=rg["lift_start_dip"], pedal_phi=pedal_phi, bottom_phi=bottom_phi,
        arm_key=key_line_p[0], arm_head=head_c[0], arm_rail=rail_p[0])


@dataclass
class DamperEvent:
    """P5 はログだけ(P6 で damper_lift / damper_touch / pedal_down / pedal_up にする)。"""
    t: float
    kind: str                 # "lift" / "touch" / "pedal_down" / "pedal_up"
    key_dip: float = 0.0      # そのときの鍵の前端の沈み [m]
    hammer_gap: float = 0.0   # ハンマーと弦の距離 [m]
    head_speed: float = 0.0   # 頭の中心の鉛直の速さ [m/s](上向きが正)。lift = 離れたあと、touch = 当たる直前(ステップの前)


@dataclass
class DamperLog:
    events: list[DamperEvent] = field(default_factory=list)

    def count(self, kind: str, t0: float = -math.inf, t1: float = math.inf) -> int:
        return sum(1 for e in self.events if e.kind == kind and t0 <= e.t < t1)

    def of(self, kind: str, t0: float = -math.inf, t1: float = math.inf) -> list[DamperEvent]:
        return [e for e in self.events if e.kind == kind and t0 <= e.t < t1]


class Damper:
    """ダンパー 1 本 + リフトレール。PianoAction が毎ステップ apply() → (stepSimulation) → after_step() を呼ぶ。"""

    def __init__(self, dp: DamperParams, client: int, origin: tuple[float, float, float], visuals: bool = True):
        """visuals: False = 見た目だけの部品(ワイヤーのリンク、リフトレール、ストップレール)を作らない(P0。物理のプロセス用。
        レールの高さ rail_y は今までどおり計算する。描画のプロセスは rail_offset を受け取ってレールを動かす)。"""
        self.dp, self.cid, self.origin = dp, client, origin
        self.visuals = visuals
        self.body = self._build_damper()
        self.rail = self._build_rail() if visuals else None
        if visuals:
            self._build_stop_rail()
        self.pedal = False
        self.rail_y = dp.rail_rest_y
        self.rail_v = 0.0                 # このステップのレールの速さ(上向きが正)
        self.rest_phi = 0.0               # 休止の角度(settle で PyBullet の値に置き換える)
        self.head_force = self.key_force = self.rail_force = self.stop_force = 0.0
        self.head_pen = 0.0               # 頭の弦への食い込みの最大(両端のうち)[m]
        self.on_string = True
        self.speed_prev = 0.0
        self.dt = 1e-3
        self.log = DamperLog()
        self._c = (dp.pivot, dp.key_felt_c, dp.key_felt_r, dp.key_line_p, dp.head_corners, dp.rail_p, dp.string_top,
                   dp.stop_p, dp.stop_y)

    # ------------------------------------------------------------------ 生成
    def _world(self, xy) -> list[float]:
        x, z = h2l(xy)
        return [self.origin[0] + x, self.origin[1], self.origin[2] + z]

    def _build_damper(self) -> int:
        """link 0 = アンダーレバー + 頭(赤、回転ジョイント、軸 y)、link 1 = ワイヤー(灰、固定ジョイント、見た目だけ)。衝突形状なし。"""
        dp, cid, s = self.dp, self.cid, self.dp.spec
        ul, hd = s["underlever"], s["head"]
        o = dp.pivot
        l3 = lambda x, y: [-(x - o[0]), 0.0, y - o[1]]          # 地面の点(角度 0)→ リンク座標
        t = ul["thickness"]
        x0, x1 = o[0] - 0.005, ul["front_x"]
        yc = dp.underside_y + t / 2
        hx, hh, hdp = hd["wire_x"], hd["height"], hd["depth"]
        half = hd["length"] / 2
        red = p.createVisualShapeArray(
            shapeTypes=[p.GEOM_BOX, p.GEOM_BOX],
            halfExtents=[[(x1 - x0) / 2, 0.005, t / 2], [half, hdp / 2, hh / 2]],
            rgbaColors=[list(ul["rgba"]), list(hd["felt_rgba"])],
            visualFramePositions=[l3((x0 + x1) / 2, yc), l3(hx, dp.string_top + hh / 2)], physicsClientId=cid)
        # ワイヤー: アンダーレバーの上面から頭の上まで、弦の横(幅の向き)にずらして描く。上で頭の横に曲がって入る
        wy = hd["wire_offset_y"]
        top = dp.string_top + hh * 0.75
        bot = dp.underside_y + t
        wire = p.createVisualShapeArray(
            shapeTypes=[p.GEOM_BOX, p.GEOM_BOX],
            halfExtents=[[0.0008, 0.0008, (top - bot) / 2], [0.0008, (wy - hdp / 2) / 2 + 0.0008, 0.0008]],
            rgbaColors=[list(hd["wire_rgba"])] * 2,
            visualFramePositions=[[-(hx - o[0]), wy, (top + bot) / 2 - o[1]],
                                  [-(hx - o[0]), (wy + hdp / 2) / 2, top - o[1]]], physicsClientId=cid)
        pin = p.createVisualShape(p.GEOM_CYLINDER, radius=0.002, length=0.012, rgbaColor=[0.3, 0.3, 0.3, 1],
                                  visualFrameOrientation=Y_TO_Y_AXIS, physicsClientId=cid)
        nl = 2 if self.visuals else 1    # P0: 見た目なしのときは、ワイヤーのリンク(固定、質量 0)を作らない
        body = p.createMultiBody(
            baseMass=0, baseCollisionShapeIndex=-1, baseVisualShapeIndex=pin, basePosition=self._world(o),
            linkMasses=[dp.mass, 0.0][:nl], linkCollisionShapeIndices=[-1, -1][:nl], linkVisualShapeIndices=[red, wire][:nl],
            linkPositions=[[0, 0, 0]] * nl, linkOrientations=[[0, 0, 0, 1]] * nl,
            # 重心: 水平の腕 com_dx、高さは支点と同じ(説明は先頭)
            linkInertialFramePositions=[[-dp.com_dx, 0, 0], [0, 0, 0]][:nl], linkInertialFrameOrientations=[[0, 0, 0, 1]] * nl,
            linkParentIndices=[0, DAMPER_LINK + 1][:nl], linkJointTypes=[p.JOINT_REVOLUTE, p.JOINT_FIXED][:nl],
            linkJointAxis=[[0, 1, 0], [0, 0, 1]][:nl], physicsClientId=cid)
        i_cm = dp.inertia_pivot - dp.mass * dp.com_dx ** 2
        for link in range(nl):
            p.changeDynamics(body, link, linearDamping=0, angularDamping=0, physicsClientId=cid)
        # 可動範囲(予備): 弦の側は −0.05 rad(頭が 約 6 mm 食い込む)、上は 0.3 rad
        p.changeDynamics(body, DAMPER_LINK, localInertiaDiagonal=[i_cm, i_cm, i_cm], jointLowerLimit=-0.05,
                         jointUpperLimit=0.3, physicsClientId=cid)
        # 支点の摩擦: 速度制御のモーター(ほかの関節と同じ)
        p.setJointMotorControl2(body, DAMPER_LINK, p.VELOCITY_CONTROL, targetVelocity=0.0, force=dp.friction,
                                physicsClientId=cid)
        p.setCollisionFilterGroupMask(body, DAMPER_LINK, 0, 0, physicsClientId=cid)
        return body

    def _build_rail(self) -> int:
        """リフトレール(見た目だけ)。直動ジョイント(z)の子リンクに描き、動いている間だけ resetJointState で位置を写す。
        リンクの質量は小さい値(0 にすると Bullet が固定物として扱う)。重さで落ちないよう、速度制御のモーターで止めておく。"""
        dp, cid, lr = self.dp, self.cid, self.dp.spec["lift_rail"]
        sx, sy = lr["size"]
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[sx / 2, lr["depth"] / 2, sy / 2], rgbaColor=list(lr["rgba"]),
                                  visualFramePosition=[0, 0, -sy / 2], physicsClientId=cid)
        x = dp.pivot[0] + dp.rail_p[0]
        body = p.createMultiBody(
            baseMass=0, baseCollisionShapeIndex=-1, baseVisualShapeIndex=-1, basePosition=self._world((x, dp.rail_rest_y)),
            linkMasses=[1e-3], linkCollisionShapeIndices=[-1], linkVisualShapeIndices=[vis],
            linkPositions=[[0, 0, 0]], linkOrientations=[[0, 0, 0, 1]], linkInertialFramePositions=[[0, 0, 0]],
            linkInertialFrameOrientations=[[0, 0, 0, 1]], linkParentIndices=[0], linkJointTypes=[p.JOINT_PRISMATIC],
            linkJointAxis=[[0, 0, 1]], physicsClientId=cid)
        p.setJointMotorControl2(body, RAIL_LINK, p.VELOCITY_CONTROL, targetVelocity=0.0, force=1.0, physicsClientId=cid)
        p.setCollisionFilterGroupMask(body, RAIL_LINK, 0, 0, physicsClientId=cid)
        return body

    def _build_stop_rail(self) -> None:
        """ストップレール(見た目だけ。下面 = 当たる高さ)。"""
        dp, cid, sr = self.dp, self.cid, self.dp.spec["stop_rail"]
        sx, sy = sr["size"]
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[sx / 2, 0.015, sy / 2], rgbaColor=list(sr["rgba"]),
                                  physicsClientId=cid)
        p.createMultiBody(baseMass=0, baseCollisionShapeIndex=-1, baseVisualShapeIndex=vis,
                          basePosition=self._world((dp.pivot[0] + dp.stop_p[0], dp.stop_y + sy / 2)), physicsClientId=cid)

    # ------------------------------------------------------------------ ペダル
    def set_pedal(self, on: bool, t: float) -> bool:
        """ペダルを踏む / 離す(状態が変わったら True)。レールは一定の速さで動く(位置で動かす)。"""
        if on == self.pedal:
            return False
        self.pedal = on
        self.log.events.append(DamperEvent(t, "pedal_down" if on else "pedal_up"))
        return True

    def _move_rail(self) -> None:
        dp = self.dp
        target = dp.rail_up_y if self.pedal else dp.rail_rest_y
        step = dp.rail_speed * self.dt
        prev = self.rail_y
        if abs(target - prev) <= step:
            self.rail_y = target
        else:
            self.rail_y = prev + math.copysign(step, target - prev)
        self.rail_v = (self.rail_y - prev) / self.dt
        if self.rail_y != prev:
            self.show_rail()

    def show_rail(self) -> None:
        if self.rail is None:
            return
        p.resetJointState(self.rail, RAIL_LINK, self.rail_y - self.dp.rail_rest_y, 0.0, physicsClientId=self.cid)

    # ------------------------------------------------------------------ 1 ステップ
    def state(self) -> tuple[float, float]:
        pos, vel, _, _ = p.getJointState(self.body, DAMPER_LINK, physicsClientId=self.cid)
        return pos, vel

    def apply(self, thk: float, wk: float, dt: float) -> tuple[tuple[float, float], tuple[float, float]] | None:
        """このステップの力を与える。thk, wk = 鍵の論文の角度・角速度(前端が上がる向きが正)。
        戻り値: 鍵に加える力(論文の座標)[N] と、その点(地面の座標)。触れていなければ None。"""
        tau, out = self.forces(thk, wk, dt, *self.state())
        p.setJointMotorControl2(self.body, DAMPER_LINK, p.TORQUE_CONTROL, force=tau, physicsClientId=self.cid)
        return out

    def forces(self, thk: float, wk: float, dt: float, phi: float, w: float):
        """apply の計算だけ(P0: 状態は呼ぶ側が読み出し済みのものを渡し、トルクの書き込みも呼ぶ側が行う)。
        戻り値: (ダンパーの関節のトルク, apply と同じ鍵への力と点 or None)。
        毎ステップなのでスカラーで計算する(pybullet_notes: numpy の小さな配列は遅い)。"""
        self.dt = dt
        dp = self.dp
        self._move_rail()
        (ox, oy), (fcx, fcy), fr, (lpx, lpy), corners, (rpx, rpy), s_top, (spx, spy), stop_y = self._c
        c, s = math.cos(phi), math.sin(phi)
        tau = 0.0
        # --- 頭 ↔ 弦(下面の両端。平らに載っているとき合わせて hs_k になるよう、1 点あたり半分)
        hf = 0.0
        pen_max = -math.inf
        for (hx, hy) in corners:
            x, y = c * hx - s * hy, s * hx + c * hy
            pen = s_top - (oy + y)
            pen_max = max(pen_max, pen)
            if pen > 0:
                f = max(0.0, 0.5 * (dp.hs_k * pen - dp.hs_c * x * w))   # d(pen)/dt = −x·ω
                hf += f
                tau += x * f
        self.head_force, self.head_pen = hf, pen_max
        hcx, hcy = dp.head_c
        self.speed_prev = (c * hcx - s * hcy) * w                     # このステップの前の頭の速さ(touch の当たる速さに使う)
        # --- リフトレール ↔ アンダーレバー(地面の水平の面。レールは位置で動く)
        x, y = c * rpx - s * rpy, s * rpx + c * rpy
        pen = self.rail_y - (oy + y)
        self.rail_force = 0.0
        if pen > 0:
            f = max(0.0, dp.ru_k * pen + dp.ru_c * (self.rail_v - x * w))
            self.rail_force = f
            tau += x * f
        # --- ストップレール ↔ アンダーレバーの上面(地面の下向きの面)
        x, y = c * spx - s * spy, s * spx + c * spy
        pen = (oy + y) - stop_y
        self.stop_force = 0.0
        if pen > 0:
            f = max(0.0, dp.su_k * pen + dp.su_c * x * w)
            self.stop_force = f
            tau -= x * f
        # --- 鍵の後端のフェルト ↔ アンダーレバーの下面
        ck, sk = math.cos(thk), math.sin(thk)
        cx, cy = ck * fcx - sk * fcy, sk * fcx + ck * fcy             # フェルトの円の中心(地面、原点 = 鍵の支点)
        lx, ly = c * lpx - s * lpy, s * lpx + c * lpy                 # 支点 → 線の点
        nx, ny = s, -c                                                # 下面の法線(下向き)
        ex, ey = cx - (ox + lx), cy - (oy + ly)
        gap = ex * nx + ey * ny - fr
        self.key_force = 0.0
        out = None
        if gap < 0:
            # すき間の速さ = (v_C − v_P)·n + (C − P)·ṅ。v = ω·(−r_y, r_x)、ṅ = ω·(−n_y, n_x)
            vcx, vcy = -wk * cy, wk * cx
            vpx, vpy = -w * ly, w * lx
            rate = (vcx - vpx) * nx + (vcy - vpy) * ny + w * (ex * (-ny) + ey * nx)
            f = max(0.0, dp.ku_k * (-gap) - dp.ku_c * rate)
            if f > 0:
                self.key_force = f
                qx, qy = cx - fr * nx, cy - fr * ny                   # 接点(フェルトの円の上の、線に一番近い点)
                tau += (qx - ox) * (-f * ny) - (qy - oy) * (-f * nx)  # レバーに −f·n(上向き)
                out = ((f * nx, f * ny), (qx, qy))                    # 鍵に +f·n(下向き)
        return tau, out

    def after_step(self, t: float) -> str | None:
        """頭が弦から離れた / 触れたを判定する(食い込みが正 = 触れている。しきい値なし = 生の判定。P6 でしきい値を決める)。
        判定は、このステップの力を計算したときの姿勢(stepSimulation の前)の食い込みで行う。"""
        on = self.head_pen > 0
        kind = None
        if on != self.on_string:
            kind = "touch" if on else "lift"
            self.on_string = on
        return kind

    # ------------------------------------------------------------------ 休止・測定
    def reset(self) -> None:
        """休止の姿勢へ(ペダルの状態に合わせる。ペダル中はレールを上げきり、頭を踏みきった角度に置く)。"""
        dp = self.dp
        self.rail_y = dp.rail_up_y if self.pedal else dp.rail_rest_y
        self.rail_v = 0.0
        self.show_rail()
        phi = dp.pedal_phi if self.pedal else self.rest_phi
        p.resetJointState(self.body, DAMPER_LINK, phi, 0.0, physicsClientId=self.cid)
        self.on_string = not self.pedal
        self.head_force = self.key_force = self.rail_force = 0.0

    def head_offset(self) -> tuple[float, float]:
        """休止からの頭の下面の中心の動き (弦に沿う向き X, 上向き Y) [m]。"""
        hx, hy = self.dp.head_c
        phi = self.state()[0]
        x1, y1 = (rot(phi) @ (hx, hy))
        x0, y0 = (rot(self.rest_phi) @ (hx, hy))
        return float(x1 - x0), float(y1 - y0)

    def head_speed(self) -> float:
        """頭の中心の鉛直の速さ [m/s](上向きが正)。"""
        hx, hy = self.dp.head_c
        phi, w = self.state()
        return (math.cos(phi) * hx - math.sin(phi) * hy) * w

    def rail_offset(self) -> float:
        return self.rail_y - self.dp.rail_rest_y


def rigid_summary(dp: DamperParams, g: float) -> dict[str, float]:
    """剛体の幾何からの見積もり(要約に出す)。"""
    lift = lambda phi: float((rot(phi) @ dp.head_c)[1] - dp.head_c[1])
    side = lambda phi: float((rot(phi) @ dp.head_c)[0] - dp.head_c[0])
    tau_g = dp.mass * g * dp.com_dx                       # 休止での重力のトルク
    arm_key = dp.key_line_p[0]
    return dict(
        head_lift_bottom=lift(dp.bottom_phi), head_side_bottom=side(dp.bottom_phi), tilt_bottom=dp.bottom_phi,
        head_lift_pedal=lift(dp.pedal_phi), head_side_pedal=side(dp.pedal_phi), tilt_pedal=dp.pedal_phi,
        force_on_string=tau_g / dp.head_c[0], force_at_key_tail=tau_g / arm_key,
        m_eff_head=dp.inertia_pivot / dp.head_c[0] ** 2, m_eff_key=dp.inertia_pivot / arm_key ** 2,
        m_eff_rail=dp.inertia_pivot / dp.rail_p[0] ** 2, rail_travel=dp.rail_up_y - dp.rail_rest_y)
