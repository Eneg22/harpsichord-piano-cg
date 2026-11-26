"""P2・P3: ピアノのアクション(1鍵、C4)。鍵 → キャプスタン → ウィペン → ジャック → ハンマー → 弦。

stage(組み立て方):
  "p3"(既定) エスケープメント。ジャックはウィペンに回転ジョイントでつながり、つま先がレットオフボタンに当たると
              回ってナックルの下から外れる。鍵の沈みは 10.0 mm(key.yaml の key_dip)
  "p2"        ハンマー直結(P2 のまま)。ジャックはウィペンに固定、鍵は「仮の沈み」で止まる。P2 のテストが使う

物体の構成(すべて別の multibody。どれも base = 質量 0 の固定点、link 0 = 回転ジョイント(軸 y)):
  鍵       … key.py の PianoKey。キャプスタン(y 向きのカプセル)を鍵のリンクの衝突形状に含める
  ウィペン … P3: link 0 = ウィペン(回転、衝突形状 = ヒールのカプセル)、
                 link 1 = ジャック(link 0 の子の回転ジョイント、支点 Pw2。衝突形状 = ジャックの頭の角)。
             回転ジョイントの子リンクなので接触が効く(固定ジョイントの子は効かない。docs/pybullet_notes.md 5 節)。
             P2: link 0 = ウィペン + ジャック(固定。質量・慣性は合成)、link 1 = ジャックの見た目(固定ジョイント)
  ハンマー … link 0 = シャンク + 頭 + ナックル(質量・慣性は論文の値)。衝突形状 = ナックル(y 向きのカプセル)だけ。
             link 1 = 頭の見た目、link 2 = ナックルの見た目(色ごとに別リンク)
  弦・ハンマーの休み・レットオフボタン … 見た目だけ(質量 0、衝突なし)。力は自分で計算する

部品どうしの力の伝え方:
  ・キャプスタン → ヒール、ジャック → ナックル: PyBullet の剛体の接触(ハプシコードの鍵 → ジャックと同じ方法)。
    接触は押すだけで引かないので、ハンマーはジャックから上へ離れて自由に飛べる(片側だけ)。
  ・ハンマー → 弦、シャンク → ハンマーの休み: 自前の「ばね + 減衰」。ハンマーの角度から食い込みを幾何で計算し、
    関節のトルクで与える。PyBullet の衝突に任せない理由: 頭は 1 ms に数 mm 進むので、衝突検出だと通り抜けや暴れが起きる。
  ・P3 のジャックのばね・止め・レットオフボタン: 自前(関節のトルク)。
      ばね: 一定トルク(論文 A.4 節)。ジャックの関節に与えると、反作用は自動でウィペンにかかる(関節のトルクは親と子の間の力)
      止め(Pw4–Pj4): ウィペンとジャックの間の接触。同じ multibody の親子なので PyBullet の接触は使えない
                      (自己衝突は親子の組を調べない)→ 自前のばね + 減衰をジャックの関節のトルクで与える
      ボタン(Pg6–Pj3): 地面とジャックの接触。PyBullet の接触でも作れるが、自前にした。理由:
                      ・ボタンの高さ 1 mm でレットオフが約 5 mm 変わるほど敏感。硬さと縮みを自分で決めて、
                        レットオフをシミュレーションで合わせる(調整 5)とき再現性があるようにしたい
                      ・PyBullet の接触の柔らかさ(ERP)は指定どおりにならない(pybullet_notes 7 節)
                      ・力が毎ステップ分かる(ログ・テストに使う)
                      地面からの力なので、ジャックの関節のトルク(つま先の力 × ジャックの支点からの腕)と、ウィペンの関節の
                      トルク(同じ力 × ウィペンの支点からの腕)の両方で与える(2 つの関節の一般化力。tau_W に反作用を足さない)
  ・関節の摩擦(論文の表 A.9): 速度制御のモーター(目標速度 0、最大トルク = 摩擦トルク)。P1 の鍵と同じ方法。

座標: 論文の 2 次元(X 手前、Y 上)→ PyBullet x = −X、z = Y + 支点の高さ。ウィペン・ジャック・ハンマーの関節の角度 = 論文の角度
(y 軸まわりの正の回転 = 論文の反時計回り。ジャックはウィペンから測る)。リンク座標 = 論文の部品の座標を写したもの。
"""
from __future__ import annotations

import functools
import math
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pybullet as p

from ..key import KEY_LINK, KeyAddon, SimParams
from ..units import load_spec
from .geometry import ACTION_SPEC, KEY_SPEC, ActionGeometry, ActionSetup, Kinematics, load_geometry, rot, rot_d, setup_action
from .key import Y_TO_Y_AXIS, Balance, PianoKey, PianoKeyParams, front_arm, front_comp, h2l, head_addon, make_geom

LINK = 0                  # ウィペン・ハンマーの回転するリンクの番号(= ジョイント番号)
JACK_LINK = 1             # P3: ジャックのリンク(ウィペンの multibody の中)
# 衝突の組み合わせ(setCollisionFilterGroupMask): 鍵 ↔ ウィペン(キャプスタン ↔ ヒール)、ジャック ↔ ハンマー(ナックル)だけ
GROUP_KEY, GROUP_WHIPPEN, GROUP_HAMMER, GROUP_JACK = 1, 2, 4, 8
STAGES = ("p2", "p3")


def q_y(angle: float) -> list[float]:
    """論文の角度 angle(反時計回り)の向き = PyBullet の y 軸まわりの回転。"""
    return list(p.getQuaternionFromEuler([0, angle, 0]))


def l3(xy) -> list[float]:
    """論文の部品の座標 (X, Y) → PyBullet のリンク座標 [x, 0, z]。"""
    x, z = h2l(xy)
    return [x, 0.0, z]


def cross2(a, b) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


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
    touch_dip: float           # フロントレールに触れ始める前端の沈み(コードで決めた値)[m]
    stage: str = "p3"
    # P3
    js_k: float = 0.0          # ジャックの止め(Pw4–Pj4)[N/m]
    js_c: float = 0.0
    lb_k: float = 0.0          # レットオフボタン(Pg6–Pj3)[N/m]
    lb_c: float = 0.0
    jack_inertia_factor: float = 1.0
    button_y: float = 0.0      # ボタンの下面の高さ Y(論文の座標)[m]。シミュレーションで合わせた値
    button_y_geo: float = 0.0  # 剛体の幾何で求めた値(合わせる前)
    letoff_sim: float = 0.0    # 合わせたあとの、シミュレーションの静的なレットオフ [m]
    letoff_iters: tuple = ()   # 合わせの記録 ((ボタンの高さ, 静的なレットオフ), ...) [m]


def _load_action_geom(key_spec: str, action_spec: str, time_step: float | None, stage: str) -> ActionParams:
    if stage not in STAGES:
        raise ValueError(f"stage は {STAGES} のどれか: {stage!r}")
    ks, _ = load_spec(key_spec)
    acs, _ = load_spec(action_spec)
    geo, kin, st = setup_action(load_geometry(key_spec, action_spec), key_dip=ks["key"]["key_dip"])
    sim = SimParams(time_step=ks["sim"]["time_step"] if time_step is None else time_step,
                    gravity=ks["sim"]["gravity"], pivot_height=ks["sim"]["pivot_height"])
    lx, lz = h2l(geo.lead_c)
    # 鉛: Hirschkorn の鍵に足す(負なら減らす)質量。見た目なし(鍵の中に埋め込む想定)
    addons = (KeyAddon(mass=st.lead_mass, center=(lx, 0.0, lz), half=(0.005, 0.005, 0.005), rgba=None),
              head_addon(ks))
    bw = st.balance["bw"]
    press = ks["input"]["press_force"]
    tmp = make_geom(ks, 0.0, addons, capstan_collision=True, capstan_dy=st.capstan_dy)
    # フロントレールに触れ始める沈み: 中くらいの力で押して止まったとき、前端の沈みが目標になるように(P1 の key_dip と同じ決め方)
    #   P3: key_dip(10.0 mm、論文 2.3 節の調整 1)。P2: 仮の沈み p2_dip(ハンマーがジャックに載ったまま弦の letoff 手前)
    target_dip = ks["key"]["key_dip"] if stage == "p3" else st.p2_dip
    touch = target_dip - front_comp(tmp, press, bw)
    kp = make_geom(ks, touch, addons, capstan_collision=True, capstan_dy=st.capstan_dy)
    fr = geo.key_friction
    bal = Balance(st.balance["dw"], st.balance["uw"], bw, st.balance["friction"], fr, 0.0, 0.0)
    inp = ks["input"]
    pk = PianoKeyParams(key=kp, bal=bal, press_force=press, press_ramp=inp["press_ramp"], hold=inp["hold"],
                        rest=inp["rest"], capstan_size=0.0, colors=ks["rails"], capstan_rgba=tuple(ks["capstan"]["rgba"]))
    c = acs["contacts"]
    return ActionParams(geo=geo, kin=kin, setup=st, pk=pk, sim=sim, spec=acs,
                        hs_k=c["hammer_string"]["stiffness"], hs_c=c["hammer_string"]["damping"],
                        hr_k=c["hammer_rest"]["stiffness"], hr_c=c["hammer_rest"]["damping"], touch_dip=touch,
                        stage=stage, js_k=c["jack_stop"]["stiffness"], js_c=c["jack_stop"]["damping"],
                        lb_k=c["letoff_button"]["stiffness"], lb_c=c["letoff_button"]["damping"],
                        jack_inertia_factor=acs["jack"]["inertia_factor"],
                        button_y=st.button_y, button_y_geo=st.button_y)


@functools.lru_cache(maxsize=8)
def _load_action_cached(key_spec: str, action_spec: str, time_step: float | None, stage: str) -> ActionParams:
    ap = _load_action_geom(key_spec, action_spec, time_step, stage)
    if stage == "p3":
        ap = regulate_letoff_sim(ap)
    return ap


def load_action(key_spec: str | Path = KEY_SPEC, action_spec: str | Path = ACTION_SPEC,
                time_step: float | None = None, stage: str = "p3") -> tuple[ActionParams, list[str]]:
    """仕様書から組み立ての値を作る。P3 はレットオフボタンの高さをシミュレーションで合わせる(1 秒弱。同じ引数なら 2 回目から使い回す)。"""
    _, a1 = load_spec(key_spec)
    _, a2 = load_spec(action_spec)
    ap = _load_action_cached(str(key_spec), str(action_spec), time_step, stage)
    return ap, ["key." + x for x in a1] + ["action." + x for x in a2]


# ====================================================================== 打弦の記録(P2・P3 はログだけ。P6 で hammer_strike にする)
@dataclass
class Strike:
    t: float                  # 食い込みが 0 → 正になったステップの時刻 [s]
    speed: float              # 直前のステップの角速度 × 支点から打点までの距離 [m/s]
    contact_s: float = 0.0    # 弦に触れていた時間 [s](食い込みが正のステップの数 × dt)
    max_pen: float = 0.0      # 最大の食い込み [m]
    rebound: float | None = None   # 離れた直後の速さ(同じ測り方)[m/s]
    t_leave: float | None = None   # 離れた時刻(食い込みが 0 以下に戻ったステップ)[s]
    # P3: この打弦の前に、ジャックが最後にナックルに触れていたステップの値(= 「ジャックが外れた瞬間」。1 ms の刻みの精度)
    free_gap: float | None = None  # そのときのハンマーと弦の距離 [m](負 = ジャックに押されたまま弦に食い込んでいた)
    free_t: float | None = None    # その時刻 [s]
    jack_at_strike: bool = False   # 打弦のステップでまだジャックがナックルに触れていた(外れる前に弦に届いた)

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
        self.p3 = ap.stage == "p3"
        geo, st = ap.geo, ap.setup
        self.dt = ap.sim.time_step
        # 鍵(アクションの重さで戻る分を、バックレールの最初の縮みの見積もりに渡す)
        kp = ap.pk.key
        g = abs(ap.sim.gravity)
        extra = st.balance["bw"] * front_arm(kp) - kp.return_moment(g)
        self.key = PianoKey(ap.pk, ap.sim, client, pivot_xy=pivot_xy, extra_return_moment=extra)
        px, py, pz = self.key.pivot_world
        self.origin = (px, py, pz)
        self.whippen_pos = self._world(geo.whippen_pivot)
        self.hammer_pos = self._world(geo.hammer_pivot)
        self.whippen = self._build_whippen_jack() if self.p3 else self._build_whippen()
        self.jack_link = JACK_LINK if self.p3 else LINK   # ナックルと接触するリンク
        self.hammer = self._build_hammer()
        self._build_string_and_rest()
        if self.p3:
            self._build_button()
        self._set_contacts()
        self._prep_p3_constants()
        # 打弦の記録
        self.log = StrikeLog()
        self.rest_pose = (kp.rest_angle, st.rest.thw, st.rest.thj, st.rest.thh)   # 幾何の休止(settle で PyBullet の値に置き換える)
        self.reset_to_rest()
        self.t = 0.0
        self.string_force = 0.0
        self.rest_force = 0.0
        self.button_force = 0.0
        self.stop_force = 0.0
        self._hammer_prev = (st.rest.thh, 0.0)
        self.strike_r = 0.0
        self.on_jack = True             # ジャック → ナックルの接触があるか(前のステップ)
        self._last_on = (None, None)    # ジャックがナックルに触れていた最後のステップの (時刻, 弦との距離)
        self.free = (None, None)        # 最後にハンマーがジャックから離れたときの _last_on

    # ------------------------------------------------------------------ 座標
    def _world(self, xy) -> list[float]:
        """地面の点(論文の座標)→ ワールド座標。"""
        x, z = h2l(xy)
        return [self.origin[0] + x, self.origin[1], self.origin[2] + z]

    # ------------------------------------------------------------------ 生成
    def _whippen_visual(self) -> int:
        geo, s, cid = self.ap.geo, self.ap.spec, self.cid
        w = s["whippen"]
        depth, t = w["depth"], w["arm_thickness"]
        heel_bottom = geo.heel_c[1] - geo.heel_r
        wv = [  # (中心 X, Y, 半分の X, Y)  ウィペンの座標(図 A.1 から目分量。論文に寸法なし)
            (0.050, 0.0, 0.055, t / 2),                                          # 腕(ピン → ジャックのピン)
            (geo.heel_c[0], (heel_bottom - t / 2) / 2, 0.010, (-t / 2 - heel_bottom) / 2),   # ヒール
            (0.048, 0.015, 0.004, 0.015),                                        # レペティションの台(P4 で使う。見た目だけ)
        ]
        return p.createVisualShapeArray(
            shapeTypes=[p.GEOM_BOX] * len(wv), halfExtents=[[hx, depth / 2, hy] for _, _, hx, hy in wv],
            rgbaColors=[list(w["rgba"])] * len(wv), visualFramePositions=[l3((x, y)) for x, y, _, _ in wv],
            physicsClientId=cid)

    def _jack_visual(self, to_parent, depth: float) -> int:
        """ジャックの見た目。to_parent(点) = ジャックの座標の点 → 置くリンクの座標(P2 はウィペン、P3 はジャック自身)。"""
        geo, s, cid = self.ap.geo, self.ap.spec, self.cid
        j = s["jack"]
        top = geo.jack_corner_c[1] + geo.jack_corner_r
        left, right = geo.jack_corner_c[0] - geo.jack_corner_r, geo.jack_right_x
        toe = geo.jack_toe_c
        jv = [  # ジャックの座標
            ((left + right) / 2, top / 2, (right - left) / 2, top / 2),          # 立っている部分(ピン → 上面)
            (toe[0] / 2 + 0.001, toe[1], toe[0] / 2 + 0.001, geo.jack_toe_r),    # つま先(ボタンに当たる)
        ]
        pos, orn = zip(*(to_parent(np.array([x, y])) for x, y, _, _ in jv))
        return p.createVisualShapeArray(
            shapeTypes=[p.GEOM_BOX] * len(jv), halfExtents=[[hx, depth / 2, hy] for _, _, hx, hy in jv],
            rgbaColors=[list(j["rgba"])] * len(jv), visualFramePositions=list(pos),
            visualFrameOrientations=list(orn), physicsClientId=cid)

    def _jack_top_box(self) -> tuple[np.ndarray, list[float], float]:
        """P2 の衝突形状: ジャックの上の部分の箱(ジャックの座標の中心、半分の大きさ、上面の Y)。"""
        geo, j = self.ap.geo, self.ap.spec["jack"]
        top = geo.jack_corner_c[1] + geo.jack_corner_r
        left, right = geo.jack_corner_c[0] - geo.jack_corner_r, geo.jack_right_x
        hj = j["collision_height"]
        return np.array([(left + right) / 2, top - hj / 2]), [(right - left) / 2, j["depth"] / 2, hj / 2], top

    def _build_whippen(self) -> int:
        """P2: ウィペン + ジャック(固定)を 1 つのリンクに。"""
        geo, st, cid, s = self.ap.geo, self.ap.setup, self.cid, self.ap.spec
        w, j = s["whippen"], s["jack"]
        tj = st.rest.thj
        # --- 質量: ウィペン + ジャック(休止の角度で固定)を合成(論文の座標で計算してから写す)
        jc = geo.jack_pivot + rot(tj) @ geo.jack.com
        m = geo.whippen.mass + geo.jack.mass
        com = (geo.whippen.mass * geo.whippen.com + geo.jack.mass * jc) / m
        iyy = geo.whippen.inertia_about(com) + geo.jack.inertia_cm + geo.jack.mass * float((jc - com) @ (jc - com))
        # --- 衝突形状: ヒール(カプセル)+ ジャックの上の部分(箱)を 1 つのリンクに
        box_c, half, _ = self._jack_top_box()
        box_cw = geo.jack_pivot + rot(tj) @ box_c                      # ウィペンの座標
        col = p.createCollisionShapeArray(
            shapeTypes=[p.GEOM_CAPSULE, p.GEOM_BOX], radii=[geo.heel_r, 0], lengths=[w["depth"], 0],
            halfExtents=[[0, 0, 0], half],
            collisionFramePositions=[l3(geo.heel_c), l3(box_cw)],
            collisionFrameOrientations=[list(Y_TO_Y_AXIS), q_y(tj)], physicsClientId=cid)
        w_vis = self._whippen_visual()
        j_vis = self._jack_visual(lambda q: (l3(geo.jack_pivot + rot(tj) @ q), q_y(tj)), j["depth"])
        body = p.createMultiBody(
            baseMass=0, baseCollisionShapeIndex=-1, baseVisualShapeIndex=-1, basePosition=self.whippen_pos,
            linkMasses=[m, 0.0], linkCollisionShapeIndices=[col, -1], linkVisualShapeIndices=[w_vis, j_vis],
            linkPositions=[[0, 0, 0]] * 2, linkOrientations=[[0, 0, 0, 1]] * 2,
            linkInertialFramePositions=[l3(com), [0, 0, 0]], linkInertialFrameOrientations=[[0, 0, 0, 1]] * 2,
            linkParentIndices=[0, LINK + 1], linkJointTypes=[p.JOINT_REVOLUTE, p.JOINT_FIXED],
            linkJointAxis=[[0, 1, 0], [0, 0, 1]], physicsClientId=cid)
        self._finish_link(body, LINK, iyy, geo.whippen_friction, lower=st.rest.thw - 0.05, upper=st.rest.thw + 0.25)
        self.whippen_mass, self.whippen_iyy = m, iyy
        return body

    def _build_whippen_jack(self) -> int:
        """P3: link 0 = ウィペン、link 1 = ジャック(ウィペンの子の回転ジョイント。支点 Pw2)。"""
        geo, st, cid, s, ap = self.ap.geo, self.ap.setup, self.cid, self.ap.spec, self.ap
        w, j = s["whippen"], s["jack"]
        # --- ウィペン: 論文の質量・重心・慣性そのまま。衝突形状 = ヒール(キャプスタンが当たる円 Pw5)
        w_col = p.createCollisionShape(p.GEOM_CAPSULE, radius=geo.heel_r, height=w["depth"],
                                       collisionFramePosition=l3(geo.heel_c), collisionFrameOrientation=Y_TO_Y_AXIS,
                                       physicsClientId=cid)
        # --- ジャック: 衝突形状 = 頭の角(論文の Pj2: 上面 + 半径 1 mm の角の丸み + 左の側面)を 3 つの形の和で表す
        #   箱 A: 左の側面から右の側面まで、角の丸みの中心の高さより下 / 箱 B: 角の丸みの中心より右、上面まで / 角の丸み: カプセル
        #   P2 は角の丸みのない箱だった。P3 ではナックルが角を回り込んで外れるので、丸みを入れる
        cx, cy = geo.jack_corner_c
        r = geo.jack_corner_r
        left, right, top = cx - r, geo.jack_right_x, cy + r
        hj = j["collision_height"]
        dj = j["depth"]
        j_col = p.createCollisionShapeArray(
            shapeTypes=[p.GEOM_BOX, p.GEOM_BOX, p.GEOM_CAPSULE], radii=[0, 0, r], lengths=[0, 0, dj],
            halfExtents=[[(right - left) / 2, dj / 2, (hj - r) / 2], [(right - cx) / 2, dj / 2, r / 2], [0, 0, 0]],
            collisionFramePositions=[l3(((left + right) / 2, cy - (hj - r) / 2)), l3(((cx + right) / 2, cy + r / 2)),
                                     l3((cx, cy))],
            collisionFrameOrientations=[[0, 0, 0, 1], [0, 0, 0, 1], list(Y_TO_Y_AXIS)], physicsClientId=cid)
        j_vis = self._jack_visual(lambda q: (l3(q), [0, 0, 0, 1]), j["visual_depth"])
        # ジャックの慣性: 支点まわりで倍率をかける(1.0 = そのまま)。重心まわりの値に直して渡す
        com_d2 = float(geo.jack.com @ geo.jack.com)
        i_pivot = geo.jack.inertia_cm + geo.jack.mass * com_d2
        j_iyy = ap.jack_inertia_factor * i_pivot - geo.jack.mass * com_d2
        body = p.createMultiBody(
            baseMass=0, baseCollisionShapeIndex=-1, baseVisualShapeIndex=-1, basePosition=self.whippen_pos,
            linkMasses=[geo.whippen.mass, geo.jack.mass], linkCollisionShapeIndices=[w_col, j_col],
            linkVisualShapeIndices=[self._whippen_visual(), j_vis],
            linkPositions=[[0, 0, 0], l3(geo.jack_pivot)], linkOrientations=[[0, 0, 0, 1]] * 2,
            linkInertialFramePositions=[l3(geo.whippen.com), l3(geo.jack.com)],
            linkInertialFrameOrientations=[[0, 0, 0, 1]] * 2,
            linkParentIndices=[0, LINK + 1], linkJointTypes=[p.JOINT_REVOLUTE, p.JOINT_REVOLUTE],
            linkJointAxis=[[0, 1, 0], [0, 1, 0]], physicsClientId=cid)
        self._finish_link(body, LINK, geo.whippen.inertia_cm, geo.whippen_friction,
                          lower=st.rest.thw - 0.05, upper=st.rest.thw + 0.25)
        # ジャックの可動範囲(予備): 止めの側は休止から 0.05 rad 先、外れる側は 0.35 rad(論文の幾何で外れきるのは 約 0.1 rad)
        self._finish_link(body, JACK_LINK, j_iyy, geo.jack_friction, lower=st.rest.thj - 0.35, upper=st.rest.thj + 0.05)
        self.whippen_mass, self.whippen_iyy = geo.whippen.mass, geo.whippen.inertia_cm
        self.jack_iyy_pivot = ap.jack_inertia_factor * i_pivot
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
        self._finish_link(body, LINK, geo.hammer.inertia_cm, geo.hammer_friction, lower=lo, upper=st.rest.thh + 0.15)
        return body

    def _finish_link(self, body: int, link: int, iyy: float, friction: float, lower: float, upper: float) -> None:
        cid = self.cid
        p.changeDynamics(body, link, linearDamping=0, angularDamping=0, physicsClientId=cid)
        for other in range(p.getNumJoints(body, physicsClientId=cid)):
            p.changeDynamics(body, other, linearDamping=0, angularDamping=0, physicsClientId=cid)
        # 慣性: PyBullet は衝突形状から計算してしまうので、論文の値に置き換える(回るのは y 軸まわりだけ。ほかは目安)
        p.changeDynamics(body, link, localInertiaDiagonal=[iyy, iyy, iyy], jointLowerLimit=lower, jointUpperLimit=upper,
                         physicsClientId=cid)
        # 関節の摩擦(論文の表 A.9 の動摩擦トルク): 速度制御のモーター(P1 の鍵と同じ。key.py の説明)
        p.setJointMotorControl2(body, link, p.VELOCITY_CONTROL, targetVelocity=0.0, force=friction, physicsClientId=cid)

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

    def _build_button(self) -> None:
        """P3: レットオフボタン(下面 = 調整した高さ)と、それを吊るすレール。見た目だけ(力は _jack_torques)。"""
        geo, cid, b = self.ap.geo, self.cid, self.ap.spec["letoff_button"]
        (sx, sy), depth = b["size"], b["depth"]
        x, y = geo.button_p[0], self.ap.button_y
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[sx / 2, depth / 2, sy / 2], rgbaColor=list(b["rgba"]),
                                  physicsClientId=cid)
        p.createMultiBody(baseMass=0, baseCollisionShapeIndex=-1, baseVisualShapeIndex=vis,
                          basePosition=self._world((x, y + sy / 2)), physicsClientId=cid)
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.012, 0.015, 0.003], rgbaColor=list(b["rail_rgba"]),
                                  physicsClientId=cid)
        p.createMultiBody(baseMass=0, baseCollisionShapeIndex=-1, baseVisualShapeIndex=vis,
                          basePosition=self._world((x, y + sy + 0.006)), physicsClientId=cid)

    def _set_contacts(self) -> None:
        cid, c = self.cid, self.ap.spec["contacts"]
        k, w, h = self.key.body, self.whippen, self.hammer
        # Bullet の摩擦係数・反発係数は 2 物体の積で効く。ウィペン(とジャック)を 1.0 にして、相手側に目標の値を入れる
        p.changeDynamics(w, LINK, lateralFriction=1.0, restitution=1.0, physicsClientId=cid)
        p.changeDynamics(k, KEY_LINK, lateralFriction=c["capstan_heel"]["lateral_friction"],
                         restitution=c["capstan_heel"]["restitution"], physicsClientId=cid)
        p.changeDynamics(h, LINK, lateralFriction=c["knuckle_jack"]["lateral_friction"],
                         restitution=c["knuckle_jack"]["restitution"], physicsClientId=cid)
        # 衝突の組み合わせを絞る(Bullet は (group_A & mask_B) かつ (group_B & mask_A) のときだけ調べる)
        p.setCollisionFilterGroupMask(k, KEY_LINK, GROUP_KEY, GROUP_WHIPPEN, physicsClientId=cid)
        if self.p3:
            p.changeDynamics(w, JACK_LINK, lateralFriction=1.0, restitution=1.0, physicsClientId=cid)
            p.setCollisionFilterGroupMask(w, LINK, GROUP_WHIPPEN, GROUP_KEY, physicsClientId=cid)
            p.setCollisionFilterGroupMask(w, JACK_LINK, GROUP_JACK, GROUP_HAMMER, physicsClientId=cid)
            p.setCollisionFilterGroupMask(h, LINK, GROUP_HAMMER, GROUP_JACK, physicsClientId=cid)
        else:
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

    # ------------------------------------------------------------------ P3: ジャックのばね・止め・ボタン
    def _prep_p3_constants(self) -> None:
        geo = self.ap.geo
        self._stop_n = geo.jack_stop_n / np.linalg.norm(geo.jack_stop_n)

    def _jack_torques(self, thw: float, ww: float, thj: float, wj: float) -> tuple[float, float]:
        """(ウィペンの関節のトルク, ジャックの関節のトルク)。論文の反時計回りが正。

        ばね: ジャックに +T(パッドを止めへ押し付ける向き)。止め: ウィペンの座標で、パッドの円(Pj4)が止めの線(Pw4)に
        食い込んだ分のばね + 減衰。どちらもウィペンとジャックの間の力なので、ジャックの関節のトルクだけで与える。
        ボタン: 地面の線(Pg6、下向きの面)につま先の円(Pj3)が食い込んだ分。力は鉛直下向き。地面からの力なので、
        ジャックの関節(腕 = ジャックの支点から)とウィペンの関節(腕 = ウィペンの支点から)の両方に与える。"""
        ap, geo = self.ap, self.ap.geo
        tau_j = geo.jack_spring
        # --- 止め(ウィペンの座標)
        n = self._stop_n
        pad = geo.jack_pivot + rot(thj) @ geo.jack_pad_c
        gap = float((pad - geo.jack_stop_p) @ n) - geo.jack_pad_r
        self.stop_force = 0.0
        if gap < 0:
            gap_rate = float((rot_d(thj) @ geo.jack_pad_c) @ n) * wj
            f = max(0.0, ap.js_k * (-gap) + ap.js_c * (-gap_rate))
            self.stop_force = f
            q = pad - geo.jack_pad_r * n               # 止めの線の上の接点
            tau_j += cross2(q - geo.jack_pivot, f * n)
        # --- ボタン(地面の座標)
        o_rel = rot(thw) @ geo.jack_pivot              # ウィペンの支点 → ジャックの支点
        toe_rel = rot(thw + thj) @ geo.jack_toe_c      # ジャックの支点 → つま先の円の中心
        toe_y = geo.whippen_pivot[1] + o_rel[1] + toe_rel[1]
        pen = toe_y + geo.jack_toe_r - ap.button_y
        self.button_force = 0.0
        tau_w = 0.0
        if pen > 0:
            # d/dt (rot(θ)·p)_y = (rot(θ)·p)_x · θ̇
            rate = float(o_rel[0]) * ww + float(toe_rel[0]) * (ww + wj)
            f = max(0.0, ap.lb_k * pen + ap.lb_c * rate)
            self.button_force = f
            qx_j = float(toe_rel[0])                   # 接点(円の上端)のジャックの支点からの X(上端なので円の中心と同じ X)
            tau_j += -f * qx_j                         # (x, y) × (0, −f) = −x·f
            tau_w += -f * (qx_j + float(o_rel[0]))
        return tau_w, tau_j

    # ------------------------------------------------------------------ 入力と 1 ステップ
    def set_front_force(self, force_n: float) -> None:
        self.key.set_front_force(force_n)

    def hammer_state(self) -> tuple[float, float]:
        pos, vel, _, _ = p.getJointState(self.hammer, LINK, physicsClientId=self.cid)
        return pos, vel

    def whippen_state(self) -> tuple[float, float]:
        pos, vel, _, _ = p.getJointState(self.whippen, LINK, physicsClientId=self.cid)
        return pos, vel

    def jack_state(self) -> tuple[float, float]:
        """ジャックの角度(ウィペンから)と角速度。P2 は休止の角度で固定。"""
        if not self.p3:
            return self.ap.setup.rest.thj, 0.0
        pos, vel, _, _ = p.getJointState(self.whippen, JACK_LINK, physicsClientId=self.cid)
        return pos, vel

    def apply_inputs(self) -> None:
        """この 1 ステップに効く力(鍵の押す力・フェルト・減衰、ハンマーの弦と休み、P3 のジャック)を与える。
        stepSimulation は呼ばない。"""
        self.key.apply_inputs()
        th, om = self.hammer_state()
        self._hammer_prev = (th, om)
        p.setJointMotorControl2(self.hammer, LINK, p.TORQUE_CONTROL, force=self._hammer_torque(th, om),
                                physicsClientId=self.cid)
        if self.p3:
            (thw, ww, _, _), (thj, wj, _, _) = p.getJointStates(self.whippen, [LINK, JACK_LINK], physicsClientId=self.cid)
            tw, tj = self._jack_torques(thw, ww, thj, wj)
            # TORQUE_CONTROL は「その値にする」(足さない)。関節ごとに 1 回、合計を渡す。速度制御の摩擦のモーターは消えない
            p.setJointMotorControlArray(self.whippen, [LINK, JACK_LINK], p.TORQUE_CONTROL, forces=[tw, tj],
                                        physicsClientId=self.cid)

    def after_step(self) -> Strike | None:
        """stepSimulation の後に呼ぶ: 時刻を進め、打弦を記録する。"""
        self.t += self.dt
        th, om = self.hammer_state()
        d, _, cx = self.head_pen(th, om)
        if self.p3:
            # ハンマーがジャックから離れた瞬間(ジャック → ナックルの接触が切れた)を覚える。打弦のときに、その直前のものを付ける
            on = self.knuckle_force() > 0
            if on:
                self._last_on = (self.t, -d)
            elif self.on_jack:
                self.free = self._last_on
            self.on_jack = on
        geo = self.ap.geo
        r = math.hypot(cx, geo.string_y - geo.hammer_pivot[1])   # 支点から打点(弦の下面の上)までの距離
        self.strike_r = r
        s = self.log.update(self.t, d, abs(self._hammer_prev[1]) * r, abs(om) * r, self.dt)
        if s is not None and self.p3:
            s.jack_at_strike = self.on_jack
            s.free_t, s.free_gap = self._last_on if self.on_jack else self.free
        return s

    def step(self) -> Strike | None:
        self.apply_inputs()
        p.stepSimulation(physicsClientId=self.cid)
        return self.after_step()

    # ------------------------------------------------------------------ 休止
    def reset_to_rest(self) -> None:
        tk, tw, tj, th = self.rest_pose
        cid = self.cid
        p.resetJointState(self.key.body, KEY_LINK, tk, 0.0, physicsClientId=cid)
        p.resetJointState(self.whippen, LINK, tw, 0.0, physicsClientId=cid)
        if self.p3:
            p.resetJointState(self.whippen, JACK_LINK, tj, 0.0, physicsClientId=cid)
        p.resetJointState(self.hammer, LINK, th, 0.0, physicsClientId=cid)
        self.log.in_contact = False
        self.on_jack = True
        self._last_on = (None, None)
        self.free = (None, None)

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
        self.rest_pose = (self.key.joint_state()[0], self.whippen_state()[0], self.jack_state()[0],
                          self.hammer_state()[0])
        self.reset_to_rest()
        self.log = StrikeLog()
        self.t = 0.0

    # ------------------------------------------------------------------ 測定用
    def head_gap(self) -> float:
        """ハンマーの頭と弦のすき間 [m](負 = 食い込み)。"""
        th, om = self.hammer_state()
        return -self.head_pen(th, om)[0]

    def contact_force(self, a: int, b: int, link_a: int, link_b: int) -> float:
        cps = p.getContactPoints(a, b, link_a, link_b, physicsClientId=self.cid)
        return sum(c[9] for c in cps)

    def knuckle_force(self) -> float:
        """ジャック → ナックルの法線力 [N](0 = ハンマーがジャックから離れている)。"""
        return self.contact_force(self.whippen, self.hammer, self.jack_link, LINK)

    def capstan_force(self) -> float:
        return self.contact_force(self.key.body, self.whippen, KEY_LINK, LINK)

    def hammer_rise_deg(self) -> float:
        """休止からのハンマーの回転 [deg](弦に向かう向き = 正)。"""
        return math.degrees(self.rest_pose[3] - self.hammer_state()[0])

    def jack_rot_deg(self) -> float:
        """休止からのジャックの回転 [deg](外れる向き = 論文の時計回り = 正)。"""
        return math.degrees(self.rest_pose[2] - self.jack_state()[0])

    def knuckle_in_jack(self) -> np.ndarray:
        """ナックルの中心の、ジャックの座標での位置 [m](どこに載っているかの判定用)。"""
        return self.ap.kin.knuckle_in_jack(self.hammer_state()[0], self.whippen_state()[0], self.jack_state()[0])

    def hammer_support(self) -> str:
        """ハンマーが何に載っているか: "jack top"(ジャックの上面・角)/ "jack side"(左の側面)/ "rest"(ハンマーの休み)/
        "string"(弦に押し付けられている)/ "free"(何にも触れていない)。複数なら "+" でつなぐ。"""
        out = []
        if self.knuckle_force() > 1e-4:
            q = self.knuckle_in_jack()
            out.append("jack side" if q[1] <= self.ap.geo.jack_corner_c[1] else "jack top")
        if self.rest_force > 1e-4:
            out.append("rest")
        if self.string_force > 1e-4:
            out.append("string")
        return "+".join(out) or "free"


def build_action(cid: int, time_step: float | None = None, stage: str = "p3") -> tuple[PianoAction, ActionParams]:
    """鍵 + アクション + 弦を組み立てる。描画と物理のプロセスで同じものを作る。"""
    ap, _ = load_action(time_step=time_step, stage=stage)
    return PianoAction(ap, cid), ap


# ====================================================================== ゆっくり押す(静的なレットオフ・押す力と沈み)
FINGER_K = 5000.0     # 指のばね [N/m](位置で押すときの、目標の沈みとの差 → 力)。前端の等価質量 約 60 g → k·dt²/m ≈ 0.08
FINGER_C = 25.0       # [N·s/m](減衰比 約 0.7、c·dt/m ≈ 0.4)


@dataclass
class SlowPress:
    """鍵の前端を一定の速さで沈めたとき(位置で押す)の記録。"""
    rows: list = field(default_factory=list)   # (t, 目標の沈み, 沈み, 指の力 [N], ハンマーと弦の距離, ジャックの回転 [deg],
                                               #  ボタンの力 [N], ナックルの力 [N]) [SI]
    min_gap: float = math.inf                  # 押し下げの間の、ハンマーと弦の距離の最小 = 静的なレットオフ [m]
    min_gap_dip: float = 0.0                   # そのときの前端の沈み [m]
    strikes: int = 0


def slow_press(act: PianoAction, speed: float = 2e-3, max_dip: float | None = None, up: bool = False,
               record_every: int = 10) -> SlowPress:
    """休止から前端を speed [m/s] で max_dip まで沈め(up=True なら同じ速さで戻す)、指の力などを記録する。

    なぜ位置で押すか: 力を少しずつ増やすと、動き出したとたんに最下点まで走ってしまい、途中の重さの変化が見えない。
    指 = 目標の沈みにつながったばね(押すだけで引かない)。指の力 = そのときの鍵の重さ(ごくゆっくりなので慣性は無視できる)。"""
    max_dip = act.key.kp.felt_touch_dip + 0.4e-3 if max_dip is None else max_dip
    dt = act.dt
    out = SlowPress()
    n_down = int(max_dip / speed / dt)
    plan = [(i + 1) * speed * dt for i in range(n_down)]
    if up:
        plan += [max_dip - (i + 1) * speed * dt for i in range(n_down)] + [0.0] * int(0.3 / dt)
    n0 = len(act.log.strikes)
    for i, target in enumerate(plan):
        dip = act.key.front_dip()
        f = max(0.0, FINGER_K * (target - dip) + FINGER_C * ((speed if i < n_down else -speed) - act.key.front_speed()))
        act.set_front_force(f)
        act.step()
        gap = act.head_gap()
        if i < n_down and gap < out.min_gap:
            out.min_gap, out.min_gap_dip = gap, act.key.front_dip()
        if i % record_every == 0:
            out.rows.append((act.t, target, act.key.front_dip(), f, gap, act.jack_rot_deg(), act.button_force,
                             act.knuckle_force()))
    out.strikes = len(act.log.strikes) - n0
    return out


def regulate_letoff_sim(ap: ActionParams, tol: float = 0.02e-3, max_iter: int = 6) -> ActionParams:
    """静的なレットオフ(ごくゆっくり押したときの、ハンマーと弦の距離の最小)が regulation.letoff になるよう、
    ボタンの高さをシミュレーションで合わせる(論文 2.3 節の調整 5 と同じく、測って直す)。

    幾何の値(剛体)から始める。ボタンのフェルトの縮み(自前のばね)やナックルの摩擦のぶん、実際には少し遅く外れるので、
    測ったレットオフとの差から割線法で直す。1 回の測定 = 休止から 2 mm/s で沈める(約 5 秒ぶん、計算は 0.2 秒程度)。"""
    target = ap.geo.letoff
    hist: list[tuple[float, float]] = []

    def measure(y: float) -> float:
        a = replace(ap, button_y=y)
        cid = p.connect(p.DIRECT)
        try:
            act = PianoAction(a, cid)
            act.settle()
            return slow_press(act, record_every=10 ** 9).min_gap
        finally:
            p.disconnect(cid)

    y = ap.button_y_geo
    for _ in range(max_iter):
        g = measure(y)
        hist.append((y, g))
        if abs(g - target) < tol:
            break
        if len(hist) == 1:
            slope = -5.4   # 幾何から: ボタン 1 mm でレットオフ 約 5.4 mm(高くするほど近づく)
        else:
            (y0, g0), (y1, g1) = hist[-2], hist[-1]
            slope = (g1 - g0) / (y1 - y0) if y1 != y0 else -5.4
        y = y + (target - g) / slope
    best = min(hist, key=lambda h: abs(h[1] - target))
    return replace(ap, button_y=best[0], letoff_sim=best[1], letoff_iters=tuple(hist))
