"""P2: ピアノのアクション(1鍵、C4、ハンマー直結)。鍵 → キャプスタン → ウィペン → ジャック → ハンマー → 弦。

物体の構成(すべて別の multibody。どれも base = 質量 0 の固定点、link 0 = 回転ジョイント(軸 y)):
  鍵       … key.py の PianoKey。キャプスタン(y 向きのカプセル)を鍵のリンクの衝突形状に含める
  ウィペン … link 0 = ウィペン + ジャック(P2 はジャックをウィペンに固定。質量・慣性は 2 つを合成)。
             衝突形状 = ヒール(y 向きのカプセル = 論文の円 Pw5)とジャックの上の部分(箱)を 1 つのリンクにまとめる
             (固定ジョイントの子リンクは接触が効かないため。docs/pybullet_notes.md 5 節)。
             link 1 = ジャックの見た目(固定ジョイント、質量 0、衝突なし。色を分けるため)
  ハンマー … link 0 = シャンク + 頭 + ナックル(質量・慣性は論文の値)。衝突形状 = ナックル(y 向きのカプセル)だけ。
             link 1 = 頭の見た目、link 2 = ナックルの見た目(色ごとに別リンク)
  弦・ハンマーの休み … 見た目だけ(質量 0、衝突なし)。力は自分で計算する

部品どうしの力の伝え方:
  ・キャプスタン → ヒール、ジャック → ナックル: PyBullet の剛体の接触(ハプシコードの鍵 → ジャックと同じ方法)。
    接触は押すだけで引かないので、ハンマーはジャックから上へ離れて自由に飛べる(片側だけ)。
  ・ハンマー → 弦、シャンク → ハンマーの休み: 自前の「ばね + 減衰」。ハンマーの角度から食い込みを幾何で計算し、
    関節のトルクで与える。PyBullet の衝突に任せない理由: 頭は 1 ms に数 mm 進むので、衝突検出だと通り抜けや暴れが起きる。
  ・関節の摩擦(論文の表 A.9): 速度制御のモーター(目標速度 0、最大トルク = 摩擦トルク)。P1 の鍵と同じ方法。

座標: 論文の 2 次元(X 手前、Y 上)→ PyBullet x = −X、z = Y + 支点の高さ。ウィペン・ハンマーの関節の角度 = 論文の角度
(y 軸まわりの正の回転 = 論文の反時計回り)。リンク座標 = 論文の部品の座標を写したもの(だから点の値をそのまま置ける)。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pybullet as p

from ..key import KEY_LINK, KeyAddon, SimParams
from ..units import load_spec
from .geometry import ACTION_SPEC, KEY_SPEC, ActionGeometry, ActionSetup, Kinematics, load_geometry, rot, rot_d, setup_action
from .key import Y_TO_Y_AXIS, Balance, PianoKey, PianoKeyParams, front_arm, front_comp, h2l, head_addon, make_geom

LINK = 0                  # ウィペン・ハンマーの回転するリンクの番号(= ジョイント番号)
# 衝突の組み合わせ(setCollisionFilterGroupMask): 鍵 ↔ ウィペン(キャプスタン ↔ ヒール)、ウィペン ↔ ハンマー(ジャック ↔ ナックル)だけ
GROUP_KEY, GROUP_WHIPPEN, GROUP_HAMMER = 1, 2, 4


def q_y(angle: float) -> list[float]:
    """論文の角度 angle(反時計回り)の向き = PyBullet の y 軸まわりの回転。"""
    return list(p.getQuaternionFromEuler([0, angle, 0]))


def l3(xy) -> list[float]:
    """論文の部品の座標 (X, Y) → PyBullet のリンク座標 [x, 0, z]。"""
    x, z = h2l(xy)
    return [x, 0.0, z]


@dataclass(frozen=True)
class ActionParams:
    geo: ActionGeometry
    kin: Kinematics
    setup: ActionSetup
    pk: PianoKeyParams
    sim: SimParams
    spec: dict                 # action.yaml(SI)
    hs_k: float                # ハンマー ↔ 弦 [N/m]
    hs_c: float                # [N·s/m]
    hr_k: float                # シャンク ↔ ハンマーの休み
    hr_c: float
    touch_dip: float           # フロントレールに触れ始める前端の沈み(P2 の仮の沈みからコードで決めた値)[m]


def load_action(key_spec: str | Path = KEY_SPEC, action_spec: str | Path = ACTION_SPEC,
                time_step: float | None = None) -> tuple[ActionParams, list[str]]:
    ks, a1 = load_spec(key_spec)
    acs, a2 = load_spec(action_spec)
    geo, kin, st = setup_action(load_geometry(key_spec, action_spec))
    sim = SimParams(time_step=ks["sim"]["time_step"] if time_step is None else time_step,
                    gravity=ks["sim"]["gravity"], pivot_height=ks["sim"]["pivot_height"])
    g = abs(sim.gravity)
    lx, lz = h2l(geo.lead_c)
    # 鉛: Hirschkorn の鍵に足す(負なら減らす)質量。見た目なし(鍵の中に埋め込む想定)
    addons = (KeyAddon(mass=st.lead_mass, center=(lx, 0.0, lz), half=(0.005, 0.005, 0.005), rgba=None),
              head_addon(ks))
    bw = st.balance["bw"]
    press = ks["input"]["press_force"]
    tmp = make_geom(ks, 0.0, addons, capstan_collision=True, capstan_dy=st.capstan_dy)
    # P2 の仮の沈み: 中くらいの力で押して止まったとき、前端の沈みが p2_dip(ハンマーが弦の letoff 手前)になるよう、
    # フロントレールに触れ始める沈みを決める(P1 の key_dip と同じ決め方)。P3 で key_dip (10 mm) に戻す
    touch = st.p2_dip - front_comp(tmp, press, bw)
    kp = make_geom(ks, touch, addons, capstan_collision=True, capstan_dy=st.capstan_dy)
    fr = geo.key_friction
    bal = Balance(st.balance["dw"], st.balance["uw"], bw, st.balance["friction"], fr, 0.0, 0.0)
    inp = ks["input"]
    pk = PianoKeyParams(key=kp, bal=bal, press_force=press, press_ramp=inp["press_ramp"], hold=inp["hold"],
                        rest=inp["rest"], capstan_size=0.0, colors=ks["rails"], capstan_rgba=tuple(ks["capstan"]["rgba"]))
    c = acs["contacts"]
    ap = ActionParams(geo=geo, kin=kin, setup=st, pk=pk, sim=sim, spec=acs,
                      hs_k=c["hammer_string"]["stiffness"], hs_c=c["hammer_string"]["damping"],
                      hr_k=c["hammer_rest"]["stiffness"], hr_c=c["hammer_rest"]["damping"], touch_dip=touch)
    return ap, ["key." + x for x in a1] + ["action." + x for x in a2]


# ====================================================================== 打弦の記録(P2 はログだけ。P6 で hammer_strike にする)
@dataclass
class Strike:
    t: float                  # 食い込みが 0 → 正になったステップの時刻 [s]
    speed: float              # 直前のステップの角速度 × 支点から打点までの距離 [m/s]
    contact_s: float = 0.0    # 弦に触れていた時間 [s](食い込みが正のステップの数 × dt)
    max_pen: float = 0.0      # 最大の食い込み [m]
    rebound: float | None = None   # 離れた直後の速さ(同じ測り方)[m/s]
    t_leave: float | None = None   # 離れた時刻(食い込みが 0 以下に戻ったステップ)[s]

    @property
    def rebound_ratio(self) -> float | None:
        return None if self.rebound is None else self.rebound / self.speed


@dataclass
class StrikeLog:
    strikes: list[Strike] = field(default_factory=list)
    in_contact: bool = False

    def update(self, t: float, pen: float, speed_prev: float, speed_now: float, dt: float) -> Strike | None:
        """毎ステップ(stepSimulation の後)に呼ぶ。pen = 今の食い込み、speed_prev = このステップの前の打点の速さ。"""
        new = None
        if not self.in_contact and pen > 0:
            new = Strike(t, speed_prev)
            self.strikes.append(new)
            self.in_contact = True
        if self.in_contact:
            s = self.strikes[-1]
            if pen > 0:
                s.contact_s += dt
                s.max_pen = max(s.max_pen, pen)
            else:
                self.in_contact = False
                s.t_leave, s.rebound = t, speed_now
        return new


# ====================================================================== 組み立て
class PianoAction:
    """鍵 1 本 + アクション + 弦。毎ステップ set_front_force() → step()。"""

    def __init__(self, ap: ActionParams, client: int, pivot_xy: tuple[float, float] = (0.0, 0.0)):
        self.ap, self.cid, self.sim = ap, client, ap.sim
        geo, st = ap.geo, ap.setup
        self.dt = ap.sim.time_step
        g = abs(ap.sim.gravity)
        # 鍵(アクションの重さで戻る分を、バックレールの最初の縮みの見積もりに渡す)
        kp = ap.pk.key
        extra = st.balance["bw"] * front_arm(kp) - kp.return_moment(g)
        self.key = PianoKey(ap.pk, ap.sim, client, pivot_xy=pivot_xy, extra_return_moment=extra)
        px, py, pz = self.key.pivot_world
        self.origin = (px, py, pz)
        self.whippen_pos = self._world(geo.whippen_pivot)
        self.hammer_pos = self._world(geo.hammer_pivot)
        self.whippen = self._build_whippen()
        self.hammer = self._build_hammer()
        self._build_string_and_rest()
        self._set_contacts()
        # 打弦の記録
        self.log = StrikeLog()
        self.rest_pose = (kp.rest_angle, st.rest.thw, st.rest.thh)   # 幾何の休止(settle で PyBullet の値に置き換える)
        self.reset_to_rest()
        self.t = 0.0
        self.string_force = 0.0
        self.rest_force = 0.0
        self._hammer_prev = (st.rest.thh, 0.0)
        self.strike_r = 0.0

    # ------------------------------------------------------------------ 座標
    def _world(self, xy) -> list[float]:
        """地面の点(論文の座標)→ ワールド座標。"""
        x, z = h2l(xy)
        return [self.origin[0] + x, self.origin[1], self.origin[2] + z]

    # ------------------------------------------------------------------ 生成
    def _build_whippen(self) -> int:
        geo, st, cid, s = self.ap.geo, self.ap.setup, self.cid, self.ap.spec
        w, j = s["whippen"], s["jack"]
        tj = st.rest.thj
        # --- 質量: ウィペン + ジャック(休止の角度で固定)を合成(論文の座標で計算してから写す)
        jc = geo.jack_pivot + rot(tj) @ geo.jack.com
        m = geo.whippen.mass + geo.jack.mass
        com = (geo.whippen.mass * geo.whippen.com + geo.jack.mass * jc) / m
        iyy = geo.whippen.inertia_about(com) + geo.jack.inertia_cm + geo.jack.mass * float((jc - com) @ (jc - com))
        # --- 衝突形状: ヒール(カプセル)+ ジャックの上の部分(箱)を 1 つのリンクに
        depth = w["depth"]
        top = geo.jack_corner_c[1] + geo.jack_corner_r                 # 上面(ジャックの座標の Y)
        left = geo.jack_corner_c[0] - geo.jack_corner_r                # 左の側面
        right = geo.jack_right_x
        hj = j["collision_height"]
        box_c = np.array([(left + right) / 2, top - hj / 2])           # ジャックの座標
        box_cw = geo.jack_pivot + rot(tj) @ box_c                      # ウィペンの座標
        col = p.createCollisionShapeArray(
            shapeTypes=[p.GEOM_CAPSULE, p.GEOM_BOX], radii=[geo.heel_r, 0], lengths=[depth, 0],
            halfExtents=[[0, 0, 0], [(right - left) / 2, j["depth"] / 2, hj / 2]],
            collisionFramePositions=[l3(geo.heel_c), l3(box_cw)],
            collisionFrameOrientations=[list(Y_TO_Y_AXIS), q_y(tj)], physicsClientId=cid)
        # --- 見た目(図 A.1 から目分量。論文に寸法なし)
        t = w["arm_thickness"]
        heel_bottom = geo.heel_c[1] - geo.heel_r
        wv = [  # (中心 X, Y, 半分の X, Y)  ウィペンの座標
            (0.050, 0.0, 0.055, t / 2),                                          # 腕(ピン → ジャックのピン)
            (geo.heel_c[0], (heel_bottom - t / 2) / 2, 0.010, (-t / 2 - heel_bottom) / 2),   # ヒール
            (0.048, 0.015, 0.004, 0.015),                                        # レペティションの台(P4 で使う。見た目だけ)
        ]
        w_vis = p.createVisualShapeArray(
            shapeTypes=[p.GEOM_BOX] * len(wv), halfExtents=[[hx, depth / 2, hy] for _, _, hx, hy in wv],
            rgbaColors=[list(w["rgba"])] * len(wv), visualFramePositions=[l3((x, y)) for x, y, _, _ in wv],
            physicsClientId=cid)
        toe = geo.jack_toe_c
        jv = [  # ジャックの座標
            ((left + right) / 2, top / 2, (right - left) / 2, top / 2),          # 立っている部分(ピン → 上面)
            (toe[0] / 2 + 0.001, toe[1], toe[0] / 2 + 0.001, geo.jack_toe_r),    # つま先(P3 でボタンに当たる)
        ]
        j_vis = p.createVisualShapeArray(
            shapeTypes=[p.GEOM_BOX] * len(jv), halfExtents=[[hx, j["depth"] / 2, hy] for _, _, hx, hy in jv],
            rgbaColors=[list(j["rgba"])] * len(jv),
            visualFramePositions=[l3(geo.jack_pivot + rot(tj) @ np.array([x, y])) for x, y, _, _ in jv],
            visualFrameOrientations=[q_y(tj)] * len(jv), physicsClientId=cid)
        body = p.createMultiBody(
            baseMass=0, baseCollisionShapeIndex=-1, baseVisualShapeIndex=-1, basePosition=self.whippen_pos,
            linkMasses=[m, 0.0], linkCollisionShapeIndices=[col, -1], linkVisualShapeIndices=[w_vis, j_vis],
            linkPositions=[[0, 0, 0]] * 2, linkOrientations=[[0, 0, 0, 1]] * 2,
            linkInertialFramePositions=[l3(com), [0, 0, 0]], linkInertialFrameOrientations=[[0, 0, 0, 1]] * 2,
            linkParentIndices=[0, LINK + 1], linkJointTypes=[p.JOINT_REVOLUTE, p.JOINT_FIXED],
            linkJointAxis=[[0, 1, 0], [0, 0, 1]], physicsClientId=cid)
        self._finish_link(body, iyy, m, geo.whippen_friction,
                          lower=st.rest.thw - 0.05, upper=st.rest.thw + 0.25)
        self.whippen_mass, self.whippen_iyy = m, iyy
        return body

    def _build_hammer(self) -> int:
        geo, st, cid, s = self.ap.geo, self.ap.setup, self.cid, self.ap.spec
        h = s["hammer"]
        depth = h["depth"]
        col = p.createCollisionShape(p.GEOM_CAPSULE, radius=geo.knuckle_r, height=depth,
                                     collisionFramePosition=l3(geo.knuckle_c),
                                     collisionFrameOrientation=Y_TO_Y_AXIS, physicsClientId=cid)
        th = h["shank_thickness"]
        sx = geo.strike_c[0]
        shank = p.createVisualShape(p.GEOM_BOX, halfExtents=[(0.005 - sx) / 2, 0.003, th / 2], rgbaColor=h["shank_rgba"],
                                    visualFramePosition=l3(((sx + 0.005) / 2, 0.0)), physicsClientId=cid)
        r = geo.strike_r
        hb = h["head_bottom_y"]
        head = p.createVisualShapeArray(   # 頭: 先の丸み(Ph4 の円)+ その下の胴(箱)
            shapeTypes=[p.GEOM_CYLINDER, p.GEOM_BOX], radii=[r, 0], lengths=[depth, 0],
            halfExtents=[[0, 0, 0], [r, depth / 2, (geo.strike_c[1] - hb) / 2]],
            rgbaColors=[list(h["head_rgba"])] * 2,
            visualFramePositions=[l3(geo.strike_c), l3((sx, (geo.strike_c[1] + hb) / 2))],
            visualFrameOrientations=[list(Y_TO_Y_AXIS), [0, 0, 0, 1]], physicsClientId=cid)
        knuckle = p.createVisualShape(p.GEOM_CYLINDER, radius=geo.knuckle_r, length=depth, rgbaColor=h["knuckle_rgba"],
                                      visualFramePosition=l3(geo.knuckle_c), visualFrameOrientation=Y_TO_Y_AXIS,
                                      physicsClientId=cid)
        body = p.createMultiBody(
            baseMass=0, baseCollisionShapeIndex=-1, baseVisualShapeIndex=-1, basePosition=self.hammer_pos,
            linkMasses=[geo.hammer.mass, 0.0, 0.0], linkCollisionShapeIndices=[col, -1, -1],
            linkVisualShapeIndices=[shank, head, knuckle],
            linkPositions=[[0, 0, 0]] * 3, linkOrientations=[[0, 0, 0, 1]] * 3,
            linkInertialFramePositions=[l3(geo.hammer.com), [0, 0, 0], [0, 0, 0]],
            linkInertialFrameOrientations=[[0, 0, 0, 1]] * 3,
            linkParentIndices=[0, LINK + 1, LINK + 1], linkJointTypes=[p.JOINT_REVOLUTE, p.JOINT_FIXED, p.JOINT_FIXED],
            linkJointAxis=[[0, 1, 0], [0, 0, 1], [0, 0, 1]], physicsClientId=cid)
        # 可動範囲(予備のストッパー): 弦の側は 8 mm 食い込む角度、休みの側は休止から 0.15 rad 下
        kin = self.ap.kin
        lo = st.rest.thh
        while kin.head_gap(lo) > -0.008:
            lo -= 0.002
        self.hammer_iyy = geo.hammer.inertia_cm
        self._finish_link(body, geo.hammer.inertia_cm, geo.hammer.mass, geo.hammer_friction,
                          lower=lo, upper=st.rest.thh + 0.15)
        return body

    def _finish_link(self, body: int, iyy: float, m: float, friction: float, lower: float, upper: float) -> None:
        cid = self.cid
        for link in range(p.getNumJoints(body, physicsClientId=cid)):
            p.changeDynamics(body, link, linearDamping=0, angularDamping=0, physicsClientId=cid)
        # 慣性: PyBullet は衝突形状から計算してしまうので、論文の値に置き換える(回るのは y 軸まわりだけ。ほかは目安)
        p.changeDynamics(body, LINK, localInertiaDiagonal=[iyy, iyy, iyy], jointLowerLimit=lower, jointUpperLimit=upper,
                         physicsClientId=cid)
        # 関節の摩擦(論文の表 A.9 の動摩擦トルク): 速度制御のモーター(P1 の鍵と同じ。key.py の説明)
        p.setJointMotorControl2(body, LINK, p.VELOCITY_CONTROL, targetVelocity=0.0, force=friction, physicsClientId=cid)

    def _build_string_and_rest(self) -> None:
        geo, cid, s = self.ap.geo, self.cid, self.ap.spec
        st = s["string"]
        d, L = st["diameter"], st["length"]
        # 弦: 打つ点(Pg9)の前後に見た目の長さだけ。グランドの弦は鍵と同じ前後の向き(x)に張られる。
        # 論文の Pg9 は弦の下面(線の接触)なので、中心はその半径分だけ上
        x0 = geo.string_x
        vis = p.createVisualShape(p.GEOM_CYLINDER, radius=d / 2, length=L, rgbaColor=st["rgba"],
                                  visualFrameOrientation=p.getQuaternionFromEuler([0, math.pi / 2, 0]),
                                  physicsClientId=cid)
        self.string_body = p.createMultiBody(
            baseMass=0, baseCollisionShapeIndex=-1, baseVisualShapeIndex=vis,
            basePosition=self._world((x0 - L / 2 + 0.03, geo.string_y + d / 2)), physicsClientId=cid)
        # ハンマーの休み(Pg8 の円。鍵の幅の向きのレール)
        vis = p.createVisualShape(p.GEOM_CYLINDER, radius=geo.rest_r, length=0.03, rgbaColor=st["rest_rail_rgba"],
                                  visualFrameOrientation=Y_TO_Y_AXIS, physicsClientId=cid)
        p.createMultiBody(baseMass=0, baseCollisionShapeIndex=-1, baseVisualShapeIndex=vis,
                          basePosition=self._world(geo.rest_c), physicsClientId=cid)

    def _set_contacts(self) -> None:
        cid, c = self.cid, self.ap.spec["contacts"]
        k, w, h = self.key.body, self.whippen, self.hammer
        # Bullet の摩擦係数・反発係数は 2 物体の積で効く。ウィペンを 1.0 にして、相手側に目標の値を入れる
        p.changeDynamics(w, LINK, lateralFriction=1.0, restitution=1.0, physicsClientId=cid)
        p.changeDynamics(k, KEY_LINK, lateralFriction=c["capstan_heel"]["lateral_friction"],
                         restitution=c["capstan_heel"]["restitution"], physicsClientId=cid)
        p.changeDynamics(h, LINK, lateralFriction=c["knuckle_jack"]["lateral_friction"],
                         restitution=c["knuckle_jack"]["restitution"], physicsClientId=cid)
        # 衝突の組み合わせを絞る(Bullet は (group_A & mask_B) かつ (group_B & mask_A) のときだけ調べる)
        p.setCollisionFilterGroupMask(k, KEY_LINK, GROUP_KEY, GROUP_WHIPPEN, physicsClientId=cid)
        p.setCollisionFilterGroupMask(w, LINK, GROUP_WHIPPEN, GROUP_KEY | GROUP_HAMMER, physicsClientId=cid)
        p.setCollisionFilterGroupMask(h, LINK, GROUP_HAMMER, GROUP_WHIPPEN, physicsClientId=cid)

    # ------------------------------------------------------------------ 自前の接触(ハンマー ↔ 弦、シャンク ↔ 休み)
    def head_pen(self, th: float, om: float) -> tuple[float, float, float]:
        """ハンマーの頭の弦への食い込み d [m](正 = 食い込み)、その速さ ḋ、打点の X(論文の座標、支点から)。"""
        geo = self.ap.geo
        c = rot(th) @ geo.strike_c                 # 支点からの頭の丸みの中心
        d = (geo.hammer_pivot[1] + c[1] + geo.strike_r) - geo.string_y
        dd = float((rot_d(th) @ geo.strike_c)[1]) * om
        return float(d), dd, float(c[0])

    def _hammer_torque(self, th: float, om: float) -> float:
        """ハンマーの関節に与えるトルク(論文の反時計回り = PyBullet の y 軸まわりの正)。弦と休みのばね + 減衰。"""
        ap, geo = self.ap, self.ap.geo
        tau = 0.0
        # 弦: 頭の円の上端が弦の下面(水平の線)を越えた分。力は鉛直下向き、打点 = 弦の下面の上の、頭の中心の真上
        d, dd, cx = self.head_pen(th, om)
        self.string_force = 0.0
        if d > 0:
            f = max(0.0, ap.hs_k * d + ap.hs_c * dd)
            self.string_force = f
            tau += -cx * f                         # (X, Y) × (0, −f) = −X·f → X < 0(頭は支点より奥)で反時計回り = 頭が下がる
        # ハンマーの休み: シャンクの下面の線(Ph5)と円(Pg8)。食い込み = −すき間
        n = rot(th) @ geo.shank_n
        pw = rot(th) @ geo.shank_p                 # 支点からの線の点
        cc = geo.rest_c - geo.hammer_pivot         # 支点からの円の中心
        gap = float(np.dot(cc - pw, n)) - geo.rest_r
        self.rest_force = 0.0
        if gap < 0:
            dn = rot_d(th) @ geo.shank_n
            dgap = float(np.dot(-(rot_d(th) @ geo.shank_p), n) + np.dot(cc - pw, dn)) * om
            f = max(0.0, ap.hr_k * (-gap) + ap.hr_c * (-dgap))
            self.rest_force = f
            q = cc - geo.rest_r * n                # 円の上の、線に一番近い点
            fv = -f * n                            # シャンクを押し上げる向き
            tau += float(q[0] * fv[1] - q[1] * fv[0])
        return tau

    # ------------------------------------------------------------------ 入力と 1 ステップ
    def set_front_force(self, force_n: float) -> None:
        self.key.set_front_force(force_n)

    def hammer_state(self) -> tuple[float, float]:
        pos, vel, _, _ = p.getJointState(self.hammer, LINK, physicsClientId=self.cid)
        return pos, vel

    def whippen_state(self) -> tuple[float, float]:
        pos, vel, _, _ = p.getJointState(self.whippen, LINK, physicsClientId=self.cid)
        return pos, vel

    def apply_inputs(self) -> None:
        """この 1 ステップに効く力(鍵の押す力・フェルト・減衰、ハンマーの弦と休み)を与える。stepSimulation は呼ばない。"""
        self.key.apply_inputs()
        th, om = self.hammer_state()
        self._hammer_prev = (th, om)
        p.setJointMotorControl2(self.hammer, LINK, p.TORQUE_CONTROL, force=self._hammer_torque(th, om),
                                physicsClientId=self.cid)

    def after_step(self) -> Strike | None:
        """stepSimulation の後に呼ぶ: 時刻を進め、打弦を記録する。"""
        self.t += self.dt
        th, om = self.hammer_state()
        d, _, cx = self.head_pen(th, om)
        geo = self.ap.geo
        r = math.hypot(cx, geo.string_y - geo.hammer_pivot[1])   # 支点から打点(弦の下面の上)までの距離
        self.strike_r = r
        return self.log.update(self.t, d, abs(self._hammer_prev[1]) * r, abs(om) * r, self.dt)

    def step(self) -> Strike | None:
        self.apply_inputs()
        p.stepSimulation(physicsClientId=self.cid)
        return self.after_step()

    # ------------------------------------------------------------------ 休止
    def reset_to_rest(self) -> None:
        tk, tw, th = self.rest_pose
        cid = self.cid
        p.resetJointState(self.key.body, KEY_LINK, tk, 0.0, physicsClientId=cid)
        p.resetJointState(self.whippen, LINK, tw, 0.0, physicsClientId=cid)
        p.resetJointState(self.hammer, LINK, th, 0.0, physicsClientId=cid)
        self.log.in_contact = False

    def settle(self, seconds: float = 0.3) -> None:
        """力 0 で少し進め、バックレールの予圧を直し(鍵が休止の角度で釣り合うように)、落ち着いた姿勢を休止として覚える。"""
        n = int(seconds / self.dt)
        self.set_front_force(0.0)
        for _ in range(n):
            self.step()
        self.key.calibrate_back_felt(self.key.joint_state()[0])
        self.reset_to_rest()
        for _ in range(n):
            self.step()
        self.rest_pose = (self.key.joint_state()[0], self.whippen_state()[0], self.hammer_state()[0])
        self.reset_to_rest()
        self.log = StrikeLog()
        self.t = 0.0

    # ------------------------------------------------------------------ 測定用
    def head_gap(self) -> float:
        """ハンマーの頭と弦のすき間 [m](負 = 食い込み)。"""
        th, om = self.hammer_state()
        return -self.head_pen(th, om)[0]

    def contact_force(self, a: int, b: int) -> float:
        cps = p.getContactPoints(a, b, LINK if a != self.key.body else KEY_LINK, LINK, physicsClientId=self.cid)
        return sum(c[9] for c in cps)

    def knuckle_force(self) -> float:
        """ジャック → ナックルの法線力 [N](0 = ハンマーがジャックから離れている)。"""
        return self.contact_force(self.whippen, self.hammer)

    def capstan_force(self) -> float:
        return self.contact_force(self.key.body, self.whippen)

    def hammer_rise_deg(self) -> float:
        """休止からのハンマーの回転 [deg](弦に向かう向き = 正)。"""
        return math.degrees(self.rest_pose[2] - self.hammer_state()[0])


def build_action(cid: int, time_step: float | None = None) -> tuple[PianoAction, ActionParams]:
    """鍵 + アクション + 弦を組み立てる。描画と物理のプロセスで同じものを作る。"""
    ap, _ = load_action(time_step=time_step)
    return PianoAction(ap, cid), ap
