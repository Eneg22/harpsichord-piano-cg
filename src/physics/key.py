"""H1: ハプシコードの鍵(1鍵)。支点まわりのシーソーとして動く box。

構成(1つの multibody):
  base   … 質量 0 の支点(ワールドに固定。質量 0 のベースは PyBullet で「動かない物体」になる)
  link 0 … 鍵(box)。base と回転ジョイント(y 軸)でつなぐ
  link 1 … 後端荷重(H2 のジャックの代わり)。鍵に固定ジョイントで載せる

戻る力はばねではなく、後端側の重さ(重力)で作る。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import pybullet as p

from .units import load_spec

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SPEC = PROJECT_ROOT / "spec" / "harpsichord" / "key.yaml"

KEY_LINK = 0   # 鍵のリンク番号(= 回転ジョイント番号)
TAIL_LINK = 1  # 後端荷重のリンク番号


@dataclass(frozen=True)
class KeyAddon:
    """鍵に載せる箱(H6)。白鍵の頭の板(見た目だけ、質量 0)や、黒鍵の黒い上物・鉛(質量あり)。

    center は鍵のリンク座標(支点が原点、+x が後端側)での箱の中心。衝突形状は持たない(指で押す力は前端に直接与えるため)。
    mass > 0 のものは鍵と一体の剛体として、戻りのモーメントと慣性に入る。
    """
    mass: float
    center: tuple[float, float, float]
    half: tuple[float, float, float]
    rgba: tuple[float, float, float, float] | None = None   # None = 見た目なし(鉛は鍵の中に埋め込む想定)


@dataclass(frozen=True)
class KeyParams:
    """SI 単位の鍵パラメータ(仕様書から作る)。"""
    length: float
    width: float
    thickness: float
    pivot_from_front: float
    key_dip: float
    density: float
    tail_enabled: bool
    tail_mass: float
    tail_from_tail: float
    tail_size: float
    rest_front_raise: float
    damping: float
    felt_touch_dip: float
    felt_stiffness: float
    felt_damping: float
    felt_backup: float
    back_enabled: bool = False
    back_from_tail: float = 0.0
    back_stiffness: float = 0.0
    back_damping: float = 0.0
    back_backup: float = 0.0
    addons: tuple[KeyAddon, ...] = field(default=())   # H6: 載せる箱(既定なし = H1〜H5 と同じ)

    # --- 仕様から導かれる値(支点を原点にした x 座標、+x が後端側) ---
    @property
    def front_x(self) -> float:
        return -self.pivot_from_front

    @property
    def tail_x(self) -> float:
        return self.length - self.pivot_from_front

    @property
    def key_com_x(self) -> float:
        return self.front_x + self.length / 2  # 一様な箱なので重心は中央

    @property
    def key_mass(self) -> float:
        return self.density * self.length * self.width * self.thickness

    @property
    def tail_load_x(self) -> float:
        return self.tail_x - self.tail_from_tail

    @property
    def rest_angle(self) -> float:
        # 前端を上げる向きは θ < 0。休止の前端高さから角度にする。
        return -math.asin(self.rest_front_raise / self.pivot_from_front)

    def angle_at_dip(self, dip: float) -> float:
        # 前端の上面が dip だけ下がる角度。上面の高さ t/2 による補正 (t/2)(1-cosθ) は
        # 約 0.007 mm で無視できるので、円弧の縦成分だけで決める。
        return math.asin(dip / self.pivot_from_front)

    @property
    def nominal_bottom_angle(self) -> float:
        """普通に押したときの最下点(key_dip)の角度。ジャックの上昇の期待値などに使う。"""
        return self.angle_at_dip(self.key_dip)

    @property
    def felt_touch_angle(self) -> float:
        return self.angle_at_dip(self.felt_touch_dip)

    @property
    def bottom_angle(self) -> float:
        """硬いストッパー(ジョイントの可動範囲の上限)の角度 = フェルトの接触位置 + 予備の距離。"""
        return self.angle_at_dip(self.felt_touch_dip + self.felt_backup)

    @property
    def back_r(self) -> float:
        """支点からバックタッチのフェルトの中心までの距離 [m](後端側)。"""
        return self.tail_x - self.back_from_tail

    @property
    def rest_limit_angle(self) -> float:
        """ジョイントの可動範囲の下限(休止側)。フェルトありなら休止位置から後端で back_backup 先、なしなら休止位置。"""
        if not self.back_enabled:
            return self.rest_angle
        return math.asin(math.sin(self.rest_angle) - self.back_backup / self.back_r)

    @property
    def addon_mass(self) -> float:
        return sum(a.mass for a in self.addons)

    def return_moment(self, g: float) -> float:
        """支点まわりの重力モーメント [N·m](休止へ戻す向きを正)。正でないと鍵は戻らない。"""
        m = self.key_mass * self.key_com_x
        if self.tail_enabled:
            m += self.tail_mass * self.tail_load_x
        m += sum(a.mass * a.center[0] for a in self.addons)
        return g * m

    def inertia_about_pivot(self) -> float:
        """支点軸(y)まわりの慣性モーメント [kg·m^2](平行軸の定理)。戻り時間の見積もり用。"""
        mk = self.key_mass
        i = mk * (self.length**2 + self.thickness**2) / 12 + mk * self.key_com_x**2
        if self.tail_enabled:
            z = self.thickness / 2 + self.tail_size / 2
            i += self.tail_mass * (self.tail_size**2 / 6 + self.tail_load_x**2 + z**2)
        for a in self.addons:
            # 箱の y 軸まわりの慣性 m(a²+c²)/3(半分の長さ a, c)+ 平行軸の定理
            i += a.mass * ((a.half[0] ** 2 + a.half[2] ** 2) / 3 + a.center[0] ** 2 + a.center[2] ** 2)
        return i

    def composite_inertial(self) -> tuple[float, list[float], list[float]]:
        """鍵 + 質量のある addon を 1 つの剛体にしたときの (質量, 重心(リンク座標), 重心まわりの慣性の対角)。

        addon の質量があるときだけ使う(質量 0 なら PyBullet が衝突形状から計算する H1〜H5 のままにする)。
        慣性は各箱の重心まわりの値 + 平行軸の定理。回るのは y 軸まわりだけなので、Iyy が正しければよい。
        """
        parts = [(self.key_mass, (self.key_com_x, 0.0, 0.0), (self.length / 2, self.width / 2, self.thickness / 2))]
        parts += [(a.mass, a.center, a.half) for a in self.addons if a.mass > 0]
        m = sum(pm for pm, _, _ in parts)
        c = [sum(pm * pc[i] for pm, pc, _ in parts) / m for i in range(3)]
        diag = [0.0, 0.0, 0.0]
        for pm, pc, ph in parts:
            d = [pc[i] - c[i] for i in range(3)]
            hx, hy, hz = ph
            diag[0] += pm * ((hy**2 + hz**2) / 3 + d[1] ** 2 + d[2] ** 2)
            diag[1] += pm * ((hx**2 + hz**2) / 3 + d[0] ** 2 + d[2] ** 2)
            diag[2] += pm * ((hx**2 + hy**2) / 3 + d[0] ** 2 + d[1] ** 2)
        return m, c, diag


@dataclass(frozen=True)
class SimParams:
    time_step: float
    gravity: float
    pivot_height: float


@dataclass(frozen=True)
class InputParams:
    press_force: float
    press_ramp: float
    hold: float
    rest: float


def load_params(path: str | Path = DEFAULT_SPEC) -> tuple[KeyParams, SimParams, InputParams, list[str]]:
    si, assumed = load_spec(path)
    k, t, s, d, ff = si["key"], si["tail_load"], si["stops"], si["damping"], si["front_felt"]
    bf = si.get("back_felt", {"enabled": False})
    key = KeyParams(
        length=k["length"], width=k["width"], thickness=k["thickness"],
        pivot_from_front=k["pivot_from_front"], key_dip=k["key_dip"], density=k["density"],
        tail_enabled=bool(t["enabled"]), tail_mass=t["mass"], tail_from_tail=t["from_tail"],
        tail_size=t["size"], rest_front_raise=s["rest_front_raise"], damping=d["joint"],
        felt_touch_dip=ff["touch_dip"], felt_stiffness=ff["stiffness"], felt_damping=ff["damping"],
        felt_backup=ff["backup_beyond_felt"],
        back_enabled=bool(bf["enabled"]),
        **({} if not bf["enabled"] else dict(back_from_tail=bf["from_tail"], back_stiffness=bf["stiffness"],
                                              back_damping=bf["damping"], back_backup=bf["backup_beyond_felt"])),
    )
    sim = SimParams(time_step=si["sim"]["time_step"], gravity=si["sim"]["gravity"],
                    pivot_height=si["sim"]["pivot_height"])
    inp = si["input"]
    inputs = InputParams(press_force=inp["press_force"], press_ramp=inp["press_ramp"],
                         hold=inp["hold"], rest=inp["rest"])
    return key, sim, inputs, assumed


class HarpsichordKey:
    """鍵1本。毎ステップ step() を呼ぶ前に set_front_force() で前端の力を決める。"""

    def __init__(self, params: KeyParams, sim: SimParams, client: int, extra_return_moment: float = 0.0,
                 pivot_xy: tuple[float, float] = (0.0, 0.0), wood_rgba: tuple | None = None):
        """extra_return_moment: 鍵の外から加わる戻りのモーメント [N·m](H2 ではジャックの重さ)。
        鍵が戻るかどうかの事前チェックにだけ使う(力そのものは接触で伝わる)。
        pivot_xy: 支点のワールドの (x, y) [m](H6 で鍵を横に並べる・黒鍵の支点をずらすため。既定は H1〜H5 と同じ原点)。
        wood_rgba: 鍵の木の部分の色(None = H1〜H5 と同じ)。"""
        self.kp = params
        self.sim = sim
        self.cid = client
        if params.return_moment(abs(sim.gravity)) + extra_return_moment <= 0:
            raise ValueError("鍵が前に重く、休止位置へ戻らない。支点位置か後端の重さを見直す。")

        p.setGravity(0, 0, sim.gravity, physicsClientId=client)
        # タイムステップは設定項目。外力・トルクはこの1ステップの間だけ効く。
        p.setTimeStep(sim.time_step, physicsClientId=client)

        self.pivot_world = (pivot_xy[0], pivot_xy[1], sim.pivot_height)
        self.wood_rgba = list(wood_rgba) if wood_rgba is not None else [0.85, 0.75, 0.55, 1]
        self.body = self._build()
        self._front_force = 0.0
        self.felt_force = 0.0  # 直前のステップで前端のフェルトが押し返した力 [N](ログ用)
        self.back_felt_force = 0.0  # 直前のステップでバックタッチが後端を押し上げた力 [N](ログ用)
        # バックタッチの休止時の縮み d0: 休止位置で戻りのモーメントをちょうど支える(前端 0 mm で釣り合う)ように決める。
        #   d0 = (M / r) / k。M は鍵自身の重さ + 外から加わる分(ジャックの重さの見積もり)。組み立て後に calibrate_back_felt で微調整
        self.back_rest_comp = 0.0
        if params.back_enabled:
            m_rest = params.return_moment(abs(sim.gravity)) + extra_return_moment
            self.back_rest_comp = m_rest / params.back_r / math.cos(params.rest_angle) / params.back_stiffness
        self._build_felt_visual()

        # 休止位置から始める(重力で休止ストッパーに押し付けられている状態)
        p.resetJointState(self.body, KEY_LINK, params.rest_angle, 0.0, physicsClientId=client)
        self.front_rest_z = self.front_point_world()[2]

    # ------------------------------------------------------------------ 生成
    def _build(self) -> int:
        kp, cid = self.kp, self.cid
        half = [kp.length / 2, kp.width / 2, kp.thickness / 2]
        # 形状は「鍵のリンク座標 = 支点」基準で作るので、箱の中心を key_com_x だけずらす。
        # (ジョイントはリンク座標の原点にできるため、原点を支点に置きたい)
        key_col = p.createCollisionShape(p.GEOM_BOX, halfExtents=half,
                                         collisionFramePosition=[kp.key_com_x, 0, 0], physicsClientId=cid)
        key_vis = p.createVisualShape(p.GEOM_BOX, halfExtents=half, rgbaColor=self.wood_rgba,
                                      visualFramePosition=[kp.key_com_x, 0, 0], physicsClientId=cid)
        # H6: 見た目の板(白鍵・黒鍵の頭)は、色ごとに別のリンク(固定ジョイント、質量 0、衝突なし)にする。
        # なぜ: 1 つのリンクに createVisualShapeArray で色の違う箱をまとめると、GUI(OpenGL)では全部が最初の箱の色
        # (鍵の木の色)で描かれる。DIRECT の getCameraImage(TinyRenderer)では箱ごとの色が出るので気づきにくい。
        # changeVisualShape(shapeIndex=...) でも箱ごとには変えられなかった(リンク全体が同じ色になる)。
        shown = [a for a in kp.addons if a.rgba is not None]
        groups: dict[tuple, list[KeyAddon]] = {}
        for a in shown:
            groups.setdefault(tuple(a.rgba), []).append(a)
        head_viss = [p.createVisualShapeArray(
            shapeTypes=[p.GEOM_BOX] * len(g), halfExtents=[list(a.half) for a in g],
            rgbaColors=[list(rgba)] * len(g), visualFramePositions=[list(a.center) for a in g],
            physicsClientId=cid) for rgba, g in groups.items()]
        # 支点の見た目(バランスピンの代わりの細い円柱。y 方向に向けるため x 軸まわりに 90° 回す)
        pin_vis = p.createVisualShape(p.GEOM_CYLINDER, radius=0.002, length=kp.width * 2,
                                      rgbaColor=[0.3, 0.3, 0.3, 1],
                                      visualFrameOrientation=p.getQuaternionFromEuler([math.pi / 2, 0, 0]),
                                      physicsClientId=cid)

        masses = [kp.key_mass]
        cols, viss = [key_col], [key_vis]
        positions = [[0, 0, 0]]                      # 鍵のリンク座標 = 支点(base の原点)
        inertial_pos = [[kp.key_com_x, 0, 0]]        # 重心は支点からずれている
        if kp.addon_mass > 0:
            m_all, com, _ = kp.composite_inertial()  # 黒鍵: 上物と鉛を含めた質量・重心
            masses, inertial_pos = [m_all], [com]
        parents = [0]                                # 0 = base
        joint_types = [p.JOINT_REVOLUTE]
        # 軸を -y にすると、右手系で「前端(-x)が下がる」回転が正の角度になる
        axes = [[0, -1, 0]]

        if kp.tail_enabled:
            th = kp.tail_size / 2
            cols.append(p.createCollisionShape(p.GEOM_BOX, halfExtents=[th] * 3, physicsClientId=cid))
            viss.append(p.createVisualShape(p.GEOM_BOX, halfExtents=[th] * 3,
                                            rgbaColor=[0.4, 0.4, 0.8, 1], physicsClientId=cid))
            masses.append(kp.tail_mass)
            # 鍵の上面に載せる(位置は親=鍵のリンク座標=支点基準)
            positions.append([kp.tail_load_x, 0, kp.thickness / 2 + th])
            inertial_pos.append([0, 0, 0])
            parents.append(KEY_LINK + 1)  # linkParentIndices は「base=0、link i = i+1」の番号付け
            joint_types.append(p.JOINT_FIXED)
            axes.append([0, 0, 1])
        for vis in head_viss:
            # 見た目だけのリンク: 質量 0・衝突形状なしなので、鍵の力学(質量・重心・慣性・接触)は変わらない。
            # リンク座標 = 鍵のリンク座標(支点)。板の位置は KeyAddon.center(支点基準)のまま
            cols.append(-1)
            viss.append(vis)
            masses.append(0.0)
            positions.append([0, 0, 0])
            inertial_pos.append([0, 0, 0])
            parents.append(KEY_LINK + 1)
            joint_types.append(p.JOINT_FIXED)
            axes.append([0, 0, 1])

        n = len(masses)
        body = p.createMultiBody(
            baseMass=0,  # 質量 0 → 固定された支点
            baseCollisionShapeIndex=-1, baseVisualShapeIndex=pin_vis, basePosition=self.pivot_world,
            linkMasses=masses, linkCollisionShapeIndices=cols, linkVisualShapeIndices=viss,
            linkPositions=positions, linkOrientations=[[0, 0, 0, 1]] * n,
            linkInertialFramePositions=inertial_pos, linkInertialFrameOrientations=[[0, 0, 0, 1]] * n,
            linkParentIndices=parents, linkJointTypes=joint_types, linkJointAxis=axes,
            physicsClientId=cid,
        )

        for link in range(n):
            # 既定の線形/角減衰(0.04)を切り、減衰は仕様の値だけにする(何が効いているか分かるように)
            p.changeDynamics(body, link, linearDamping=0, angularDamping=0, physicsClientId=cid)
        if kp.addon_mass > 0:
            # H6(黒鍵): 上物と鉛を含めた慣性にする。質量と重心は createMultiBody に渡した(上の masses / inertial_pos)。
            # 慣性は PyBullet が衝突形状(鍵の箱だけ)から計算してしまうので、ここで合成した値に置き換える
            p.changeDynamics(body, KEY_LINK, localInertiaDiagonal=kp.composite_inertial()[2], physicsClientId=cid)
        # 可動範囲 = 休止側と最下点側の硬いストッパー。どちらもフェルトがあればその少し外側の予備
        # (バックタッチなしのときは休止位置 = 下限で止める。H5 までの状態)
        p.changeDynamics(body, KEY_LINK, jointLowerLimit=kp.rest_limit_angle, jointUpperLimit=kp.bottom_angle,
                         physicsClientId=cid)
        # 回転ジョイントには既定で速度0を保つモーターが付いていて、鍵が動かなくなる。force=0 で無効化する。
        p.setJointMotorControl2(body, KEY_LINK, p.VELOCITY_CONTROL, force=0, physicsClientId=cid)
        return body

    def _build_felt_visual(self) -> None:
        """前端のフェルトの見た目(衝突形状なし。力は _front_felt_torque で計算する)。"""
        kp, cid = self.kp, self.cid
        px, py, pz = self.pivot_world
        th = 0.003  # 見た目の厚み
        # 上面 = フェルトに触れ始める角度での、鍵の前端の下面の高さ
        top = pz - kp.thickness / 2 - kp.felt_touch_dip
        half = [0.006, kp.width / 2, th / 2]
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=half, rgbaColor=[0.2, 0.5, 0.2, 1], physicsClientId=cid)
        p.createMultiBody(baseMass=0, baseCollisionShapeIndex=-1, baseVisualShapeIndex=vis,
                          basePosition=[px + kp.front_x + half[0], py, top - th / 2], physicsClientId=cid)
        if kp.back_enabled:
            # バックタッチ: 上面 = 休止時の鍵の後端の下面(縮み 0.015 mm 程度は見た目では無視する)
            vis_b = p.createVisualShape(p.GEOM_BOX, halfExtents=half, rgbaColor=[0.2, 0.5, 0.2, 1], physicsClientId=cid)
            p.createMultiBody(baseMass=0, baseCollisionShapeIndex=-1, baseVisualShapeIndex=vis_b,
                              basePosition=[px + kp.back_r, py, pz - kp.thickness / 2 - th / 2], physicsClientId=cid)

    def _back_felt_torque(self, angle: float, omega: float) -> float:
        """バックタッチ(後端の下のフェルト)のばね + 減衰 [N·m](後端を押し上げる = 前端を下げる向き = 正のトルク)。

        縮み d = d0 + r·(sin θ_休止 − sin θ)(θ が休止より負 = 後端が下がるほど縮む)。F = k·d + c·ḋ、F ≥ 0。
        """
        kp = self.kp
        r = kp.back_r
        d = self.back_rest_comp + r * (math.sin(kp.rest_angle) - math.sin(angle))
        if d <= 0:
            self.back_felt_force = 0.0
            return 0.0
        d_rate = -r * math.cos(angle) * omega
        f = max(0.0, kp.back_stiffness * d + kp.back_damping * d_rate)
        self.back_felt_force = f
        return f * r * math.cos(angle)

    def calibrate_back_felt(self, settled_angle: float) -> None:
        """settle() 後の角度が休止位置からずれていたら、d0 をずらして休止位置で釣り合うようにする(静的な線形ばねなので 1 回で合う)。"""
        if self.kp.back_enabled:
            self.back_rest_comp -= self.kp.back_r * (math.sin(settled_angle) - math.sin(self.kp.rest_angle))

    def _front_felt_torque(self, angle: float, omega: float) -> float:
        """前端のフェルトのばね + 減衰 [N·m](前端を押し上げる向き = 負のトルク)。

        縮み d = 前端の沈み − 触れ始める沈み。F = k·d + c·ḋ。フェルトは引っ張らないので F ≥ 0 にする
        (減衰項だけで負になる = 離れていく途中で吸い付く、を防ぐ)。
        """
        kp = self.kp
        r = kp.pivot_from_front
        d = r * math.sin(angle) - kp.felt_touch_dip
        if d <= 0:
            self.felt_force = 0.0
            return 0.0
        d_rate = r * math.cos(angle) * omega
        f = max(0.0, kp.felt_stiffness * d + kp.felt_damping * d_rate)
        self.felt_force = f
        return -f * r * math.cos(angle)  # 鉛直の力 × 水平の腕

    # ------------------------------------------------------------------ 入力と1ステップ
    def set_front_force(self, force_n: float) -> None:
        """前端を下向きに押す力 [N](0 で離す)。次の step() で1回だけ効く。"""
        self._front_force = max(0.0, force_n)

    def step(self) -> None:
        """H1 用: 力を与えて 1 ステップ進める。他の物体と一緒に進めるときは apply_inputs() だけ呼ぶ。"""
        self.apply_inputs()
        p.stepSimulation(physicsClientId=self.cid)

    def apply_inputs(self) -> None:
        """この 1 ステップに効く力・トルク(減衰と前端の力)を与える。stepSimulation は呼ばない。"""
        cid = self.cid
        angle, omega = self.joint_state()
        # 粘性減衰 τ = -c·ω と前端のフェルトの力を、ジョイントトルクとしてまとめて与える(反作用は固定の base が受ける)。
        # TORQUE_CONTROL は「足す」のではなく「その値にする」ので、1 回の呼び出しで合計を渡す。
        # PyBullet の外力・トルクは stepSimulation ごとに消えるので、毎ステップ与え直す。
        tau = -self.kp.damping * omega + self._front_felt_torque(angle, omega)
        if self.kp.back_enabled:
            tau += self._back_felt_torque(angle, omega)
        p.setJointMotorControl2(self.body, KEY_LINK, p.TORQUE_CONTROL, force=tau, physicsClientId=cid)
        if self._front_force > 0:
            # 指で押す位置(前端の上面)にワールド座標で真下の力を加える
            p.applyExternalForce(self.body, KEY_LINK, [0, 0, -self._front_force], self.front_point_world(),
                                 p.WORLD_FRAME, physicsClientId=cid)

    # ------------------------------------------------------------------ 状態の読み取り
    def joint_state(self) -> tuple[float, float]:
        """(角度 [rad], 角速度 [rad/s])。正 = 前端が下がる向き。"""
        pos, vel, _, _ = p.getJointState(self.body, KEY_LINK, physicsClientId=self.cid)
        return pos, vel

    def front_point_world(self) -> tuple[float, float, float]:
        """前端の上面中央のワールド座標。リンクの姿勢から順運動学で求める。"""
        # computeForwardKinematics=1 で、最新の関節角から姿勢を計算させる
        st = p.getLinkState(self.body, KEY_LINK, computeForwardKinematics=1, physicsClientId=self.cid)
        link_pos, link_orn = st[4], st[5]  # [4],[5] = リンク座標(=支点)の位置・姿勢(重心ではない)
        local = [self.kp.front_x, 0, self.kp.thickness / 2]
        pos, _ = p.multiplyTransforms(link_pos, link_orn, local, [0, 0, 0, 1])
        return pos

    def link_point_world(self, local: list[float]) -> tuple[float, float, float]:
        """鍵のリンク座標(支点が原点)の点をワールド座標にする。"""
        st = p.getLinkState(self.body, KEY_LINK, computeForwardKinematics=1, physicsClientId=self.cid)
        pos, _ = p.multiplyTransforms(st[4], st[5], local, [0, 0, 0, 1])
        return pos

    def front_dip(self) -> float:
        """前端の沈み量 [m](休止位置からの下向き変位)。"""
        return self.front_rest_z - self.front_point_world()[2]
