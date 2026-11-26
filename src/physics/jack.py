"""H2: ジャック + ダンパー + ジャックレール + 弦(静止)を、H1 の鍵と組み合わせる。

物体の構成(すべて別の multibody):
  鍵       … key.py の HarpsichordKey(後端荷重は無効。後端はジャックの重さで下がる)
  ジャック … base = 質量 0 の固定点(ワールド)、link 0 = ジャック(直動ジョイントで z だけ動く)、
             link 1 = ダンパー(ジャックに対して z に少しだけ動く直動ジョイント + フェルトのばね)
             ※ 固定ジョイントの子リンクは、この PyBullet では接触が解かれない(すり抜ける)ため使わない
             link 2 = 爪(H3。設定で有無を切り替え)。ジャックに回転ジョイント(軸 = 弦と平行な x)でつなぎ、
             ねじりばねのトルクを毎ステップ自分で与える(plectrum.py / spec/harpsichord/plectrum.yaml)
             H4 でタングありのとき: link 2 = タング(ジャックに回転ジョイント、軸 x)、link 3 = 爪(タングに回転ジョイント)。
             ジャック → タング → 爪 の連なり。タングの戻りばねと止めも毎ステップ自分で与える(tongue.py)
  弦       … 質量 0 の細いカプセル(動かない)
  レール   … 下面のフェルト(ばね + 減衰を自分で計算)+ その上の質量 0 の箱(硬い予備のストッパー)

ジャックは鍵に固定しない。鍵の上面との「接触」で持ち上げられ、自重で下がる。
直動ジョイントは本物のレジスター(ジャックの案内板)の簡略化(すき間・摩擦なし)。
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pybullet as p

from .key import PROJECT_ROOT, HarpsichordKey, InputParams, KeyParams, SimParams, load_params
from .plectrum import PlectrumParams, load_plectrum_params
from .tongue import TongueParams, load_tongue_params
from .units import load_spec

JACK_SPEC = PROJECT_ROOT / "spec" / "harpsichord" / "jack.yaml"
STRING_SPEC = PROJECT_ROOT / "spec" / "harpsichord" / "string.yaml"

JACK_LINK = 0    # ジャック本体のリンク番号(= 直動ジョイント番号)
DAMPER_LINK = 1  # ダンパーのリンク番号
PLECTRUM_LINK = 2  # 爪のリンク番号(タングなしのとき。タングありでは TONGUE_LINK の次)
TONGUE_LINK = 2    # タングのリンク番号(タングありのときだけ存在する)
TONGUE_RGBA = [1.0, 0.75, 0.0, 1]   # タングの色(黄。docs/parts_colors.md)
PLECTRUM_RGBA = [0.1, 0.45, 1.0, 1]  # 爪の色(青。ほかの部品は木・赤・緑・銀で、青は使っていない。docs/parts_colors.md)
FORCE_EPS = 1e-7  # [N] これより大きい法線力があれば「触れている」とみなす(接触点が残っていても力 0 なら離れている)


@dataclass(frozen=True)
class JackParams:
    """SI 単位のジャック・ダンパー・レール・接触・弦のパラメータ。"""
    height: float
    width: float
    thickness: float
    mass: float
    from_key_tail: float
    guide_damping: float
    joint_lower: float
    joint_upper: float
    damper_height: float
    damper_width: float
    damper_reach: float
    damper_mass: float
    damper_overlap: float
    felt_stiffness: float
    felt_damping: float
    felt_travel: float
    rail_clearance: float
    rail_felt_thickness: float
    rail_felt_stiffness: float
    rail_felt_damping: float
    rail_thickness: float
    rail_depth: float
    rail_length: float
    kj_restitution: float
    kj_friction: float
    ds_restitution: float
    ds_friction: float
    jr_restitution: float
    jr_friction: float
    string_length: float
    string_diameter: float
    string_radius: float
    string_y: float
    string_height: float
    string_center_x: float


def load_jack_params(jack_path: str | Path = JACK_SPEC,
                     string_path: str | Path = STRING_SPEC) -> tuple[JackParams, list[str]]:
    j, a1 = load_spec(jack_path)
    s, a2 = load_spec(string_path)
    jk, dm, rl, c, st = j["jack"], j["damper"], j["rail"], j["contact"], s["string"]
    jp = JackParams(
        height=jk["height"], width=jk["width"], thickness=jk["thickness"], mass=jk["mass"],
        from_key_tail=jk["from_key_tail"], guide_damping=jk["guide_damping"],
        joint_lower=jk["joint_lower"], joint_upper=jk["joint_upper"],
        damper_height=dm["height"], damper_width=dm["width"], damper_reach=dm["reach"],
        damper_mass=dm["mass"], damper_overlap=dm["rest_overlap"],
        felt_stiffness=dm["felt_stiffness"], felt_damping=dm["felt_damping"], felt_travel=dm["felt_travel"],
        rail_clearance=rl["clearance"], rail_felt_thickness=rl["felt_thickness"],
        rail_felt_stiffness=rl["felt_stiffness"], rail_felt_damping=rl["felt_damping"],
        rail_thickness=rl["thickness"], rail_depth=rl["depth"],
        rail_length=rl["length"],
        kj_restitution=c["key_jack"]["restitution"], kj_friction=c["key_jack"]["lateral_friction"],
        ds_restitution=c["damper_string"]["restitution"], ds_friction=c["damper_string"]["lateral_friction"],
        jr_restitution=c["jack_rail"]["restitution"], jr_friction=c["jack_rail"]["lateral_friction"],
        string_length=st["sounding_length"], string_diameter=st["diameter"], string_radius=st["collision_radius"],
        string_y=st["y_from_jack"], string_height=st["height_above_key"], string_center_x=st["center_x_from_jack"],
    )
    return jp, ["jack." + x for x in a1] + ["string." + x for x in a2]


@dataclass
class Sample:
    """1 ステップ分の測定値(SI)。"""
    angle: float
    omega: float
    front_dip: float
    jack_rise: float       # 休止位置からのジャックの上昇 [m]
    jack_vel: float        # [m/s]
    kj_force: float        # 鍵 → ジャックの法線力の合計 [N]
    ds_force: float        # 弦 → ダンパー [N]
    jr_force: float        # 硬いレール(予備)→ ジャック [N]
    rail_felt_force: float  # レールのフェルト → ジャック [N](下向きを正)
    rail_felt_comp: float   # レールのフェルトの縮み [m](ジャックの頭がフェルトの面を超えた量。負 = すき間)
    key_felt_force: float   # 前端のフェルト → 鍵 [N]
    jack_key_gap: float     # ジャックの下面と鍵の上面(ジャックの後ろの角)のすき間 [m](幾何から。休止時 0)
    felt_comp: float       # 布の縮み [m](ダンパーがジャックに対して押し上げられた量)
    # --- 爪(H3)。爪なしのときは 0 のまま
    pl_angle: float = 0.0     # 曲がり角 [rad](先端が下がる向きが正)
    pl_omega: float = 0.0     # 曲がりの角速度 [rad/s]
    pl_force: float = 0.0     # 弦 → 爪 の法線力の合計 [N]
    pl_fz: float = 0.0        # 弦 → 爪 の力(法線 + 摩擦)の鉛直成分 [N](負 = 爪を下へ押す = 上りの抵抗)
    pl_normal_z: float = 0.0  # 接触の法線(爪 → 弦の向き)の鉛直成分(法線力で重み付けした平均)。正 = 弦が上
    pl_tip_dy: float = 0.0    # 弦の中心 − 爪の先端の丸みの中心(y)[m]。r_弦 + r_爪 以上なら先端は弦の横を抜けている
    pl_tip_dz: float = 0.0    # 弦の中心 − 爪の先端の丸みの中心(z)[m]
    # --- タング(H4)。タングなしのときは 0 のまま
    tg_angle: float = 0.0     # タングの角度 [rad](正 = 逃げる向き。0 = 止めに触れ始める角度)
    tg_omega: float = 0.0
    tg_stop_torque: float = 0.0  # 止めが押し返しているトルク [N·m](直前のステップで与えた値)

    @property
    def kj_contact(self) -> bool:
        return self.kj_force > FORCE_EPS

    @property
    def ds_contact(self) -> bool:
        return self.ds_force > FORCE_EPS

    @property
    def jr_contact(self) -> bool:
        return self.jr_force > FORCE_EPS

    @property
    def rail_felt_contact(self) -> bool:
        return self.rail_felt_comp > 0

    @property
    def pl_contact(self) -> bool:
        return self.pl_force > FORCE_EPS


class KeyJackAssembly:
    """鍵 1 本 + ジャック + 弦 + レール。毎ステップ set_front_force() → step() → sample()。"""

    def __init__(self, kp: KeyParams, sim: SimParams, jp: JackParams, client: int,
                 pp: PlectrumParams | None = None, tp: TongueParams | None = None,
                 pivot_xy: tuple[float, float] = (0.0, 0.0), wood_rgba: tuple | None = None):
        """pp: 爪のパラメータ。None なら爪なし(H2 と同じ構成)。
        tp: タングのパラメータ。None ならタングなし(爪はジャックに直接つく。H3 と同じ構成)。爪なしならタングも付けない。
        pivot_xy, wood_rgba: H6 で鍵を並べるときの支点の位置と鍵の色(HarpsichordKey に渡す)。
          ジャック・弦・レールは支点からの相対位置で置くので、支点を動かせば 1 鍵分がまとめて動く。"""
        self.kp, self.sim, self.jp, self.cid = kp, sim, jp, client
        self.pp = pp
        self.tp = tp if pp is not None else None
        self.pl_link = TONGUE_LINK + 1 if self.tp is not None else PLECTRUM_LINK
        self.tg_stop_torque = 0.0
        g = abs(sim.gravity)
        self.jack_x = kp.tail_x - jp.from_key_tail  # 支点からジャック中心までの距離(てこの後ろ側の腕)
        # ジャックの重さが鍵を戻す向きに効く(接触で伝わる)。事前チェックにだけ渡す。
        self.key = HarpsichordKey(kp, sim, client, extra_return_moment=jp.mass * g * self.jack_x,
                                  pivot_xy=pivot_xy, wood_rgba=wood_rgba)
        if kp.tail_enabled:
            raise ValueError("H2 では鍵の後端荷重を無効にする(key.yaml の tail_load.enabled: false)")

        # 休止時の高さ関係(ワールド z)。鍵は水平(rest_angle = 0 を前提に、上面の高さで決める)
        px, py, pz = self.key.pivot_world
        self.key_top_z = pz + kp.thickness / 2
        self.jack_bottom_rest_z = self.key_top_z           # ジャックの下面 = 鍵の上面(接触して載る)
        self.string_z = self.key_top_z + jp.string_height  # 弦の中心
        self.string_top_z = self.string_z + jp.string_radius  # 衝突面の上端
        # ダンパーの下面 = 衝突面の上端 − overlap(休止時に布が少しつぶれて載る)
        self.damper_bottom_rest_z = self.string_top_z - jp.damper_overlap
        if self.damper_bottom_rest_z + jp.damper_height > self.jack_bottom_rest_z + jp.height:
            raise ValueError("ダンパーがジャックの頭より上に出る。弦の高さかジャックの長さを見直す。")
        # 普通に押したとき(key_dip)のジャックの上昇(計算値)。
        #   expected_rise  … てこの比(支点〜ジャック中心 / 支点〜前端)だけで見積もった値(判定に使う)
        #   geometric_rise … 鍵が傾くとジャックの下面は後ろ側の角で鍵に当たる。その角の上がり分(幾何の厳密値)
        self.expected_rise = self.expected_rise_from_dip(kp.key_dip)
        self.geometric_rise = self.geometric_rise_at(kp.nominal_bottom_angle)
        # レールのフェルトの面 = 鍵の前端がフェルトに触れ始めたときのジャックの頭 + クリアランス
        self.rail_felt_z = (self.jack_bottom_rest_z + jp.height + self.geometric_rise_at(kp.felt_touch_angle)
                            + jp.rail_clearance)
        # 硬いレールの下面 = フェルトの面 + フェルトの厚み(フェルトを縮め切ったら当たる)
        self.rail_bottom_z = self.rail_felt_z + jp.rail_felt_thickness

        if pp is not None:
            self._plectrum_geometry()
        self.jack = self._build_jack()
        self.string = self._build_string()
        self.rail = self._build_rail()
        self._set_contacts()
        self.jack_rest_z = self.jack_bottom_z()  # 生成直後の値。settle() 後に測り直す
        self.rest_angle_settled = self.key.kp.rest_angle
        self.rest_state: dict[str, float] = {}  # settle() 後の各関節の位置(reset_to_rest で戻す)
        self.rail_felt_force = 0.0

    # ------------------------------------------------------------------ 期待値
    def expected_rise_from_dip(self, dip: float) -> float:
        """ジャックの上昇の期待値 = 前端の沈み × (支点〜ジャック中心 / 支点〜前端)。"""
        return dip * self.jack_x / self.kp.pivot_from_front

    def geometric_rise_at(self, angle: float) -> float:
        """鍵の角度 angle でのジャックの上昇(幾何): 鍵の上面のうち、ジャックの下面の後ろの角(x = 中心 + 幅/2)の高さの変化。"""
        x = self.jack_x + self.jp.width / 2
        t2 = self.kp.thickness / 2
        return x * math.sin(angle) + t2 * (math.cos(angle) - 1)

    # ------------------------------------------------------------------ 爪の配置
    def _plectrum_geometry(self) -> None:
        """爪の根元(ヒンジ)の高さを rest_gap から決め、水平の重なり量を仕様書の値と照合する。"""
        pp, jp = self.pp, self.jp
        self.string_y_world = self.key.pivot_world[1] + jp.string_y
        # 接触したときの中心どうしの距離 = 弦の衝突半径 + 爪のカプセルの半径
        self.pl_r_sum = jp.string_radius + pp.rc
        # 水平の重なり = 先端(ジャックの面 + 突き出し)− 弦の衝突面の手前の端(弦の中心 − 衝突半径)
        self.pl_overlap = (jp.thickness / 2 + pp.projection) - (jp.string_y - jp.string_radius)
        if abs(self.pl_overlap - pp.overlap_check) > 1e-5:
            raise ValueError(f"爪と弦の水平の重なりが仕様書と違う: 幾何 {self.pl_overlap*1e3:.3f} mm, "
                             f"仕様書 {pp.overlap_check*1e3:.3f} mm(projection か string.y_from_jack を確認)")
        if self.pl_overlap <= 0:
            raise ValueError("爪が弦の下に届かない(重なり ≤ 0)")
        lp = pp.capsule_length
        # 休止時の、先端の丸みの中心と弦の中心の水平距離。正なら弦の中心は円柱部分より外 → 最初は先端の丸みに当たる
        dy0 = jp.string_y - (jp.thickness / 2 + lp)
        # 触れ始めるときの、先端の中心と弦の中心の高さの差(円どうしが接する高さ。平らな上面に当たるなら r_sum)
        self.pl_touch_dz = self.pl_r_sum if dy0 <= 0 else math.sqrt(self.pl_r_sum**2 - dy0**2)
        # 休止時の爪の軸(カプセルの中心線)の高さ: 鉛直に rest_gap 上がると触れ始める
        self.pl_axis_rest_z = self.string_z - self.pl_touch_dz - pp.rest_gap
        self.pl_root_rel = [pp.root_x, jp.thickness / 2, self.pl_axis_rest_z - self.jack_bottom_rest_z]
        if not 0 < self.pl_root_rel[2] < jp.height:
            raise ValueError("爪の根元がジャックの高さの外にある")
        # 弾く瞬間の見積もり(静止した弦・準静的): 先端が水平に overlap だけ引っ込むと外れる L'(1 − cos φp) = overlap
        self.pl_pluck_angle_est = math.acos(1 - self.pl_overlap / lp)
        # 外れる瞬間、先端の中心は弦の中心と同じ高さ。ジャックの上昇 = すき間 + 触れ始めの高さの差 + L'·sin φp
        self.pl_pluck_rise_est = pp.rest_gap + self.pl_touch_dz + lp * math.sin(self.pl_pluck_angle_est)

    # ------------------------------------------------------------------ 生成
    def _build_jack(self) -> int:
        jp, cid = self.jp, self.cid
        px, py, pz = self.key.pivot_world
        # base(固定点)をジャックの休止時の下面中央に置く。ジャックのリンク座標 = 下面中央 なので、
        # 直動ジョイントの位置 q がそのまま「休止からの上昇量」になる。
        base_pos = [px + self.jack_x, py, self.jack_bottom_rest_z]
        jh = [jp.width / 2, jp.thickness / 2, jp.height / 2]
        jack_col = p.createCollisionShape(p.GEOM_BOX, halfExtents=jh, collisionFramePosition=[0, 0, jp.height / 2],
                                          physicsClientId=cid)
        jack_vis = p.createVisualShape(p.GEOM_BOX, halfExtents=jh, visualFramePosition=[0, 0, jp.height / 2],
                                       rgbaColor=[0.75, 0.55, 0.35, 1], physicsClientId=cid)
        # ダンパー: ジャックの +y 面から reach だけ突き出し、下面が damper_bottom_rest_z
        dh = [jp.damper_width / 2, jp.damper_reach / 2, jp.damper_height / 2]
        d_pos = [0, jp.thickness / 2 + jp.damper_reach / 2,
                 self.damper_bottom_rest_z - self.jack_bottom_rest_z + jp.damper_height / 2]
        d_col = p.createCollisionShape(p.GEOM_BOX, halfExtents=dh, physicsClientId=cid)
        d_vis = p.createVisualShape(p.GEOM_BOX, halfExtents=dh, rgbaColor=[0.6, 0.1, 0.1, 1], physicsClientId=cid)
        # 合計が仕様の mass になるよう、ダンパー(と爪)の質量を本体から引く
        m_damper = jp.damper_mass
        masses = [jp.mass - m_damper, m_damper]
        cols, viss = [jack_col, d_col], [jack_vis, d_vis]
        positions, inertial = [[0, 0, 0], d_pos], [[0, 0, jp.height / 2], [0, 0, 0]]
        parents = [0, JACK_LINK + 1]                  # ダンパーの親 = ジャック(link 0 は番号 1)
        jtypes = [p.JOINT_PRISMATIC, p.JOINT_PRISMATIC]
        axes = [[0, 0, 1], [0, 0, 1]]                 # どちらも鉛直方向だけ動く(ダンパーは布の縮みの分だけ)
        pp = self.pp
        if pp is not None:
            # 爪: カプセル(円柱部分 L'、両端が半径 rc の半球)。既定の軸は z なので x まわりに 90° 回して y 向きにする。
            # 円柱部分を根元(ヒンジ, y = 0)〜 L' に置くので、先端の丸みの端がちょうど突き出し L に来る。
            # 根元側の半球はジャックの中に入るが、親子のリンクどうしは衝突しない(Bullet multibody の既定)。
            lp = pp.capsule_length
            orn = p.getQuaternionFromEuler([math.pi / 2, 0, 0])
            pl_col = p.createCollisionShape(p.GEOM_CAPSULE, radius=pp.rc, height=lp,
                                            collisionFramePosition=[0, lp / 2, 0],
                                            collisionFrameOrientation=orn, physicsClientId=cid)
            pl_vis = p.createVisualShape(p.GEOM_CAPSULE, radius=pp.rc, length=lp,
                                         visualFramePosition=[0, lp / 2, 0], visualFrameOrientation=orn,
                                         rgbaColor=PLECTRUM_RGBA, physicsClientId=cid)
            tp = self.tp
            if tp is not None:
                # タング: 回転軸(ピン)は爪の根元より h 下、y = pivot_y(ジャックの中で、弦から離れた側)。
                # 見た目の箱: y はジャックの厚み全体、z は下端(軸の下 bottom_below_pivot)から height。
                cy = 0.0 - tp.pivot_y                 # 箱の中心(y = ジャックの中心)の、回転軸からのずれ
                cz = tp.height / 2 - tp.bottom_below_pivot
                th = [tp.width / 2, tp.depth / 2, tp.height / 2]
                tvis = p.createVisualShape(p.GEOM_BOX, halfExtents=th, visualFramePosition=[0, cy, cz],
                                           rgbaColor=TONGUE_RGBA, physicsClientId=cid)
                # 衝突形状は持たない(ジャックの溝の中にあり、何にも当たらない想定。当たるのは爪だけ)。
                self.tg_pivot_rel = [pp.root_x, tp.pivot_y, self.pl_root_rel[2] - tp.pivot_below_plectrum]
                masses[0] -= tp.mass
                masses.append(tp.mass)
                cols.append(-1)
                viss.append(tvis)
                positions.append(self.tg_pivot_rel)   # リンク座標の原点 = 回転軸
                inertial.append([0, cy, cz])
                parents.append(JACK_LINK + 1)         # 親 = ジャック本体
                jtypes.append(p.JOINT_REVOLUTE)
                # 軸 +x: 右手系で「上(+z)が −y へ倒れる」回転が正 = 逃げる向き(爪の先が持ち上がって引っ込む)
                axes.append([1, 0, 0])
                # 爪の取り付け位置 = 回転軸から見た爪の根元(y: ジャックの面まで、z: h 上)
                self.pl_mount_rel = [0.0, jp.thickness / 2 - tp.pivot_y, tp.pivot_below_plectrum]
            # 各リストは「リンクの順」にそろえる(タングあり: …, タング, 爪)。形状だけ先に足すと順番がずれる
            cols.append(pl_col)
            viss.append(pl_vis)
            masses[0] -= pp.mass
            masses.append(pp.mass)
            if tp is not None:
                positions.append(self.pl_mount_rel)   # 親 = タング(リンク座標 = 回転軸)から見た根元
                inertial.append([0, lp / 2, 0])
                parents.append(TONGUE_LINK + 1)       # 親 = タング
            else:
                positions.append(self.pl_root_rel)    # リンク座標の原点 = ヒンジ(根元)
                inertial.append([0, lp / 2, 0])
                parents.append(JACK_LINK + 1)         # 親 = ジャック本体
            jtypes.append(p.JOINT_REVOLUTE)
            # 軸を −x にすると、右手系で「先端(+y)が下がる」回転が正の角度になる
            axes.append([-1, 0, 0])
        n = len(masses)
        body = p.createMultiBody(
            baseMass=0, baseCollisionShapeIndex=-1, baseVisualShapeIndex=-1, basePosition=base_pos,
            linkMasses=masses, linkCollisionShapeIndices=cols, linkVisualShapeIndices=viss,
            linkPositions=positions, linkOrientations=[[0, 0, 0, 1]] * n,
            linkInertialFramePositions=inertial, linkInertialFrameOrientations=[[0, 0, 0, 1]] * n,
            linkParentIndices=parents, linkJointTypes=jtypes, linkJointAxis=axes,
            physicsClientId=cid,
        )
        for link in range(n):
            p.changeDynamics(body, link, linearDamping=0, angularDamping=0, physicsClientId=cid)
        if pp is not None:
            # 慣性モーメントを数値安定のための値にする(plectrum.yaml の inertia_ratio のコメント)。
            # 回るのは x 軸まわりだけなので 3 成分とも同じ値でよい。質量は実物のまま。
            pl = self.pl_link
            p.changeDynamics(body, pl, localInertiaDiagonal=[pp.sim_inertia] * 3,
                             jointLowerLimit=-pp.joint_limit, jointUpperLimit=pp.joint_limit, physicsClientId=cid)
            p.setJointMotorControl2(body, pl, p.VELOCITY_CONTROL, force=0, physicsClientId=cid)
            # 爪とダンパー(同じ multibody の兄弟リンク)は当てない。下りで爪が上に曲がるとダンパーの下面に届くことがあるが、
            # 実物では爪とダンパーは弦の向き(x)にずれて付いていて当たらない(と仮定。モデルでは同じ x に置いている)。
            p.setCollisionFilterPair(body, body, DAMPER_LINK, pl, 0, physicsClientId=cid)
            if self.tp is not None:
                tp = self.tp
                # 慣性はタングの止めのばねの安定から決める(tongue.yaml の inertia_ratio)。質量は仕様の値のまま
                p.changeDynamics(body, TONGUE_LINK, localInertiaDiagonal=[tp.sim_inertia] * 3,
                                 jointLowerLimit=-tp.stop_backup, jointUpperLimit=tp.escape_max, physicsClientId=cid)
                p.setJointMotorControl2(body, TONGUE_LINK, p.VELOCITY_CONTROL, force=0, physicsClientId=cid)
                # 爪はタングの子なので、ジャック本体とは親子でなくなり衝突するようになる(根元の半球がジャックの中にある)。
                # 実物では爪はタングの穴を通ってジャックの面から出るので、ジャックとは当たらない。外す。
                p.setCollisionFilterPair(body, body, JACK_LINK, pl, 0, physicsClientId=cid)
        p.changeDynamics(body, JACK_LINK, jointLowerLimit=jp.joint_lower, jointUpperLimit=jp.joint_upper,
                         physicsClientId=cid)
        # 布の縮みの可動範囲: 0(縮んでいない)〜 felt_travel(押し上げられる向きが正)。
        # 下限 0 は安全網。通常はばね(下の _felt_force)が 0 付近に保つ。
        p.changeDynamics(body, DAMPER_LINK, jointLowerLimit=0.0, jointUpperLimit=jp.felt_travel, physicsClientId=cid)
        # 直動ジョイントにも既定の「速度 0 を保つモーター」があり、ジャックが落ちなくなる。force=0 で無効化。
        for j in (JACK_LINK, DAMPER_LINK):
            p.setJointMotorControl2(body, j, p.VELOCITY_CONTROL, force=0, physicsClientId=cid)
        return body

    def _build_string(self) -> int:
        jp, cid = self.jp, self.cid
        px, py, pz = self.key.pivot_world
        # カプセル(線分 + 半径)は細い物体でも距離計算が正確で、接触が安定しやすい。既定の軸は z なので y まわりに 90° 回して x 向きにする
        orn = p.getQuaternionFromEuler([0, math.pi / 2, 0])
        col = p.createCollisionShape(p.GEOM_CAPSULE, radius=jp.string_radius, height=jp.string_length,
                                     physicsClientId=cid)
        vis = p.createVisualShape(p.GEOM_CAPSULE, radius=jp.string_radius, length=jp.string_length,
                                  rgbaColor=[0.8, 0.8, 0.85, 1], physicsClientId=cid)
        pos = [px + self.jack_x + jp.string_center_x, py + jp.string_y, self.string_z]
        return p.createMultiBody(baseMass=0, baseCollisionShapeIndex=col, baseVisualShapeIndex=vis,
                                 basePosition=pos, baseOrientation=orn, physicsClientId=cid)

    def _build_rail(self) -> int:
        jp, cid = self.jp, self.cid
        px, py, pz = self.key.pivot_world
        h = [jp.rail_depth / 2, jp.rail_length / 2, jp.rail_thickness / 2]
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=h, physicsClientId=cid)
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=h, rgbaColor=[0.35, 0.25, 0.2, 1], physicsClientId=cid)
        pos = [px + self.jack_x, py, self.rail_bottom_z + jp.rail_thickness / 2]
        rail = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=col, baseVisualShapeIndex=vis,
                                 basePosition=pos, physicsClientId=cid)
        # フェルトの見た目(衝突形状なし。力は _rail_felt_force で計算する)
        fh = [jp.rail_depth / 2, jp.rail_length / 2, jp.rail_felt_thickness / 2]
        fvis = p.createVisualShape(p.GEOM_BOX, halfExtents=fh, rgbaColor=[0.2, 0.5, 0.2, 1], physicsClientId=cid)
        p.createMultiBody(baseMass=0, baseCollisionShapeIndex=-1, baseVisualShapeIndex=fvis,
                          basePosition=[px + self.jack_x, py, self.rail_felt_z + jp.rail_felt_thickness / 2],
                          physicsClientId=cid)
        return rail

    def _set_contacts(self) -> None:
        jp, cid = self.jp, self.cid
        key_body, key_link = self.key.body, 0
        # Bullet は 2 物体の係数の積を使う(jack.yaml の contact のコメント参照)。両側に同じ値を入れる。
        p.changeDynamics(key_body, key_link, restitution=jp.kj_restitution, lateralFriction=jp.kj_friction,
                         physicsClientId=cid)
        p.changeDynamics(self.jack, JACK_LINK, restitution=jp.kj_restitution, lateralFriction=jp.kj_friction,
                         physicsClientId=cid)
        p.changeDynamics(self.rail, -1, restitution=jp.jr_restitution, lateralFriction=jp.jr_friction,
                         physicsClientId=cid)
        p.changeDynamics(self.string, -1, restitution=jp.ds_restitution, lateralFriction=jp.ds_friction,
                         physicsClientId=cid)
        # 弦との接触は剛体(既定)。柔らかさはダンパーの布のばね(_felt_force)で持たせる。
        p.changeDynamics(self.jack, DAMPER_LINK, restitution=jp.ds_restitution, lateralFriction=jp.ds_friction,
                         physicsClientId=cid)
        if self.pp is not None:
            # 実効の摩擦 = 爪の係数 × 弦の係数(積の規則)なので、爪の係数 = 実効値 / 弦の係数。反発は積なので 0 のまま 0。
            p.changeDynamics(self.jack, self.pl_link, restitution=self.pp.restitution,
                             lateralFriction=self.pp.friction / jp.ds_friction, physicsClientId=cid)
        # 鍵とダンパー、ジャック本体と弦、などの不要な組み合わせは位置関係で当たらない(当たったら異常として見える)。

    # ------------------------------------------------------------------ 進める
    def set_front_force(self, force_n: float) -> None:
        self.key.set_front_force(force_n)

    def _felt_force(self) -> float:
        """布のばね + 減衰の力 [N](ダンパーをジャックに対して下へ戻す向きが負)。

        F = −k·q − c·q̇ + m_d·g。最後の項はダンパー自身の重さを打ち消す分(布は接着されていて自重では垂れない、
        という意味の予圧)。これが無いと、何にも触れていないときに自重で m_d·g/k ≈ 0.05 mm 垂れて、
        休止時の縮みの設計(rest_overlap)が狂う。
        """
        jp = self.jp
        q, v, _, _ = p.getJointState(self.jack, DAMPER_LINK, physicsClientId=self.cid)
        return -jp.felt_stiffness * q - jp.felt_damping * v + jp.damper_mass * abs(self.sim.gravity)

    def _rail_felt_force(self, q: float, v: float) -> float:
        """レールのフェルトのばね + 減衰 [N](ジャックを下へ押す向き = 正の値を返す)。

        縮み d = ジャックの頭 − フェルトの面。F = k·d + c·ḋ、F ≥ 0(フェルトは引っ張らない)。
        """
        jp = self.jp
        d = self.jack_bottom_rest_z + q + jp.height - self.rail_felt_z
        if d <= 0:
            return 0.0
        return max(0.0, jp.rail_felt_stiffness * d + jp.rail_felt_damping * v)

    def step(self) -> None:
        """1 鍵だけのとき: 力を与えて 1 ステップ進める。"""
        self.apply_inputs()
        p.stepSimulation(physicsClientId=self.cid)

    def apply_inputs(self) -> None:
        """この 1 ステップに効く力・トルク(鍵・布・レールのフェルト・爪・タング)を与える。stepSimulation は呼ばない。

        H6: 13 鍵では、全部の鍵の apply_inputs() を呼んでから stepSimulation を 1 回だけ呼ぶ(src/physics/keyboard.py)。
        """
        cid = self.cid
        self.key.apply_inputs()
        # PyBullet のモーターはばねにならないので、ばねの力は毎ステップ自分で計算して与える(CLAUDE.md の方針)。
        # 直動ジョイントの TORQUE_CONTROL は「関節方向の力 [N]」を与える。反作用は親(ジャック本体/固定 base)が受ける。
        p.setJointMotorControl2(self.jack, DAMPER_LINK, p.TORQUE_CONTROL, force=self._felt_force(),
                                physicsClientId=cid)
        q, v = self.jack_state()
        self.rail_felt_force = self._rail_felt_force(q, v)
        # ジャックの関節力 = レールのフェルト(下向き)+ 案内の減衰。TORQUE_CONTROL は合計を 1 回で渡す
        p.setJointMotorControl2(self.jack, JACK_LINK, p.TORQUE_CONTROL,
                                force=-self.rail_felt_force - self.jp.guide_damping * v, physicsClientId=cid)
        if self.pp is not None:
            # 爪のねじりばね + 減衰 τ = −κ·φ − c·ω(上下どちらに曲がっても戻す向き)。反作用はジャックが受ける。
            phi, om, _, _ = p.getJointState(self.jack, self.pl_link, physicsClientId=cid)
            p.setJointMotorControl2(self.jack, self.pl_link, p.TORQUE_CONTROL,
                                    force=-self.pp.torsion_stiffness * phi - self.pp.damping * om, physicsClientId=cid)
        if self.tp is not None:
            # タングの戻りばね(予圧つき)+ 片側だけの止め(ばね + 減衰)。反作用はジャックが受ける。
            psi, om_t, _, _ = p.getJointState(self.jack, TONGUE_LINK, physicsClientId=cid)
            tau, self.tg_stop_torque = self.tp.torque(psi, om_t)
            p.setJointMotorControl2(self.jack, TONGUE_LINK, p.TORQUE_CONTROL, force=tau, physicsClientId=cid)

    def settle(self, seconds: float = 0.3) -> None:
        """力を加えずに置いて、休止位置に落ち着かせる。その後のジャックの高さを休止の基準にする。"""
        settle_together([self], seconds)

    def record_rest(self) -> None:
        """settle の最後: 今の状態を休止の基準として覚える(settle_together から呼ぶ)。"""
        self.jack_rest_z = self.jack_bottom_z()
        self.rest_angle_settled = self.key.joint_state()[0]
        self.key.front_rest_z = self.key.front_point_world()[2]
        self.rest_state = {"key": self.rest_angle_settled, "jack": self.jack_state()[0],
                           "damper": p.getJointState(self.jack, DAMPER_LINK, physicsClientId=self.cid)[0]}
        if self.pp is not None:
            self.rest_state["plectrum"] = p.getJointState(self.jack, self.pl_link, physicsClientId=self.cid)[0]
        if self.tp is not None:
            self.rest_state["tongue"] = p.getJointState(self.jack, TONGUE_LINK, physicsClientId=self.cid)[0]

    def reset_to_rest(self) -> None:
        """各関節を settle() 後の休止位置・速度 0 に戻す(テスト用: ジャックが弦に引っかかったサイクルの後、次の打鍵を休止から始めるため)。"""
        cid = self.cid
        p.resetJointState(self.key.body, 0, self.rest_state["key"], 0.0, physicsClientId=cid)
        p.resetJointState(self.jack, JACK_LINK, self.rest_state["jack"], 0.0, physicsClientId=cid)
        p.resetJointState(self.jack, DAMPER_LINK, self.rest_state["damper"], 0.0, physicsClientId=cid)
        if self.pp is not None:
            p.resetJointState(self.jack, self.pl_link, self.rest_state.get("plectrum", 0.0), 0.0, physicsClientId=cid)
        if self.tp is not None:
            p.resetJointState(self.jack, TONGUE_LINK, self.rest_state.get("tongue", self.tp.rest_angle), 0.0,
                              physicsClientId=cid)

    # ------------------------------------------------------------------ 測る
    def jack_state(self) -> tuple[float, float]:
        """直動ジョイントの (位置 [m], 速度 [m/s])。位置 0 = 生成時の休止位置。"""
        q, v, _, _ = p.getJointState(self.jack, JACK_LINK, physicsClientId=self.cid)
        return q, v

    def jack_bottom_z(self) -> float:
        return self.jack_bottom_rest_z + self.jack_state()[0]

    def _normal_force(self, a: int, b: int, link_a: int, link_b: int) -> float:
        pts = p.getContactPoints(a, b, link_a, link_b, physicsClientId=self.cid)
        return sum(pt[9] for pt in pts)  # [9] = 法線力(直前の stepSimulation で解いた値)

    def plectrum_fields(self) -> dict[str, float]:
        """爪の曲がり角・接触力・先端の位置(Sample の pl_* 項目)。"""
        cid = self.cid
        phi, om, _, _ = p.getJointState(self.jack, self.pl_link, physicsClientId=cid)
        fn_sum = fz = nz_w = 0.0
        # A = 弦、B = 爪。contactNormalOnB [7] は B → A(爪 → 弦)の向き。法線力 [9] は B を −n の向きに押す。
        # 摩擦 [10],[12] と向き [11],[13] は逆で、B に +dir·f がかかる(H3 で、準静的に押したときのジャックの力の釣り合い
        # 「鍵 → ジャック − ジャックの重さ」と比べて確認。−dir·f だと釣り合わない)。
        for pt in p.getContactPoints(self.string, self.jack, -1, self.pl_link, physicsClientId=cid):
            fn, n = pt[9], pt[7]
            fn_sum += fn
            nz_w += fn * n[2]
            fz += -fn * n[2] + pt[10] * pt[11][2] + pt[12] * pt[13][2]
        st = p.getLinkState(self.jack, self.pl_link, computeForwardKinematics=1, physicsClientId=cid)
        tip, _ = p.multiplyTransforms(st[4], st[5], [0, self.pp.capsule_length, 0], [0, 0, 0, 1])
        out = dict(pl_angle=phi, pl_omega=om, pl_force=fn_sum, pl_fz=fz,
                   pl_normal_z=nz_w / fn_sum if fn_sum > 0 else 0.0,
                   pl_tip_dy=self.string_y_world - tip[1], pl_tip_dz=self.string_z - tip[2])
        if self.tp is not None:
            psi, om_t, _, _ = p.getJointState(self.jack, TONGUE_LINK, physicsClientId=cid)
            out.update(tg_angle=psi, tg_omega=om_t, tg_stop_torque=self.tg_stop_torque)
        return out

    def event_sample(self) -> SimpleNamespace:
        """イベント検出(src/events/detector.py)に要る値だけ(毎ステップ呼ぶ用)。

        sample() は接触の問い合わせを 4 種類するが、ここはダンパー・弦と爪・弦の 2 種類だけにする。
        GUI では API 呼び出しのたびに描画待ちに当たる可能性があるので、毎ステップの呼び出しは少なくしたい。
        """
        q, v = self.jack_state()
        out = SimpleNamespace(front_dip=self.key.front_dip(), jack_rise=self.jack_bottom_rest_z + q - self.jack_rest_z,
                              jack_vel=v,
                              ds_contact=self._normal_force(self.string, self.jack, -1, DAMPER_LINK) > FORCE_EPS)
        out.__dict__.update(self.felt_fields(q, v))
        if self.pp is not None:
            out.__dict__.update(self.plectrum_fields())
        return out

    def felt_fields(self, q: float | None = None, v: float | None = None) -> dict[str, float]:
        """A4: 3 つのフェルトの縮み [m](正 = 当たっている)と、縮む向きの速さ [m/s](機構音のイベント用)。

        フェルトの力は自分で計算しているので(PyBullet の接触ではない)、縮みも同じ式で求まる。接触の問い合わせは要らない。
          key_felt:  前端の沈み − 触れ始める沈み(key.yaml の front_felt)
          rail_felt: ジャックの頭 − レールのフェルトの面
          back_felt: 後端の下がり(バックタッチ。休止時は予圧の分だけ正)
        """
        if q is None:
            q, v = self.jack_state()
        kp = self.key.kp
        ang, om = self.key.joint_state()
        r_f, r_b = kp.pivot_from_front, kp.back_r
        out = dict(key_felt_comp=r_f * math.sin(ang) - kp.felt_touch_dip, key_felt_rate=r_f * math.cos(ang) * om,
                   rail_felt_comp=self.jack_bottom_rest_z + q + self.jp.height - self.rail_felt_z, rail_felt_rate=v)
        if kp.back_enabled:
            out.update(back_felt_comp=self.key.back_rest_comp + r_b * (math.sin(kp.rest_angle) - math.sin(ang)),
                       back_felt_rate=-r_b * math.cos(ang) * om)
        return out

    def sample(self) -> Sample:
        ang, om = self.key.joint_state()
        q, v = self.jack_state()
        extra = self.plectrum_fields() if self.pp is not None else {}
        return Sample(
            angle=ang, omega=om, front_dip=self.key.front_dip(),
            jack_rise=self.jack_bottom_rest_z + q - self.jack_rest_z, jack_vel=v,
            kj_force=self._normal_force(self.key.body, self.jack, 0, JACK_LINK),
            ds_force=self._normal_force(self.string, self.jack, -1, DAMPER_LINK),
            jr_force=self._normal_force(self.rail, self.jack, -1, JACK_LINK),
            felt_comp=p.getJointState(self.jack, DAMPER_LINK, physicsClientId=self.cid)[0],
            rail_felt_force=self.rail_felt_force,
            rail_felt_comp=self.jack_bottom_rest_z + q + self.jp.height - self.rail_felt_z,
            key_felt_force=self.key.felt_force,
            # すき間 = ジャックの上昇 − 鍵の上面(後ろの角)の上昇。どちらも settle 後の休止を 0 とする
            jack_key_gap=(self.jack_bottom_rest_z + q - self.jack_rest_z)
                         - (self.geometric_rise_at(ang) - self.geometric_rise_at(self.rest_angle_settled)),
            **extra,
        )



def settle_together(asms: list[KeyJackAssembly], seconds: float = 0.3) -> None:
    """鍵(1 本〜13 本)を力を加えずに置いて休止位置に落ち着かせる。1 ステップごとに全部の鍵の力を与えてから 1 回進める。"""
    if not asms:
        return
    cid, dt = asms[0].cid, asms[0].sim.time_step
    n = int(round(seconds / dt))

    def run() -> None:
        for _ in range(n):
            for a in asms:
                a.apply_inputs()
            p.stepSimulation(physicsClientId=cid)

    for a in asms:
        a.set_front_force(0.0)
    run()
    if any(a.kp.back_enabled for a in asms):
        # バックタッチの面を微調整して、前端 0 mm(鍵が水平)で釣り合わせる。
        # 生成時の見積もり(ジャックの重さ全部が鍵に載る)は、ダンパーの一部が弦に載る分だけ大きい。ずれを 1 回で直す
        for a in asms:
            if a.kp.back_enabled:
                a.key.calibrate_back_felt(a.key.joint_state()[0])
        run()
    for a in asms:
        a.record_rest()


def load_mechanism(time_step: float | None = None, plectrum: bool | None = None, tongue: bool | None = None,
                   backtouch: bool | None = None):
    """仕様書を読んで、1 鍵分の機構のパラメータをそろえる(build と H6 の鍵盤で共通)。

    戻り値: (kp, sim, inp, jp, pp または None, tp または None, assumed の一覧)
    """
    kp, sim, inp, a_key = load_params()
    if backtouch is not None and backtouch != kp.back_enabled:
        if backtouch:
            raise ValueError("key.yaml の back_felt に値がない(enabled: true にして値を書く)")
        kp = dataclasses.replace(kp, back_enabled=False)
    if not kp.back_enabled:
        a_key = [x for x in a_key if not x.startswith("back_felt.")]
    if time_step:
        sim = dataclasses.replace(sim, time_step=time_step)
    jp, a_jack = load_jack_params()
    pp, a_pl = load_plectrum_params(sim.time_step)
    use = pp.enabled if plectrum is None else plectrum
    tp, a_tg = load_tongue_params(sim.time_step)
    use_t = use and (tp.enabled if tongue is None else tongue)
    assumed = ["key." + x for x in a_key] + a_jack + (a_pl if use else []) + (a_tg if use_t else [])
    return kp, sim, inp, jp, pp if use else None, tp if use_t else None, assumed


def build(client: int, time_step: float | None = None, plectrum: bool | None = None,
          tongue: bool | None = None, backtouch: bool | None = None) -> tuple[KeyJackAssembly, InputParams, list[str]]:
    """仕様書を読んで組み立てる(テストと GUI の共通入口)。time_step で仕様のタイムステップを上書きできる。

    plectrum: 爪を付けるか。None なら plectrum.yaml の enabled に従う。H1・H2 のテストは False を渡す。
    tongue:   タングを付けるか。None なら tongue.yaml の enabled に従う。H3 のテストは False を渡す(爪はジャックに直接)。
    backtouch: 休止側のフェルトを付けるか。None なら key.yaml の back_felt.enabled。False で H5 までの状態(可動範囲で止める)。
    """
    kp, sim, inp, jp, pp, tp, assumed = load_mechanism(time_step, plectrum, tongue, backtouch)
    asm = KeyJackAssembly(kp, sim, jp, client, pp, tp)
    return asm, inp, assumed
