"""P2〜P5: ピアノのアクション(1鍵、C4)。鍵 → キャプスタン → ウィペン → ジャック(+ レペティションレバー)→ ハンマー → 弦。
P5 で、鍵の後端 → ダンパー(アンダーレバー + 頭)→ 弦、とサステインペダルのリフトレールを足す(src/physics/piano/damper.py)。

stage(組み立て方):
  "p5"        P4b + ダンパーとサステインペダル。GUI と P5 のテストが使う。既定(load_action・build_action)は今までどおり "p4b"
              (P1〜P4b のテストの前提を変えないため)
  "p4b"(既定) P4a + レペティションレバー。ジャックが外れたあと、落ちてくるハンマーをレバーが受け(ドロップ)、
              離すとバックチェックから外れたハンマーを持ち上げて、ジャックがナックルの下に戻れるようにする
  "p4a"       P3 + バックチェック。P4a のテストが使う。弦で跳ね返って落ちてくるハンマーの尾(円 Ph3)を、鍵の後ろの面(線 Pk6)で受け止める
  "p3"        エスケープメント。ジャックはウィペンに回転ジョイントでつながり、つま先がレットオフボタンに当たると
              回ってナックルの下から外れる。鍵の沈みは 10.0 mm(key.yaml の key_dip)。P3 のテストが使う
  "p2"        ハンマー直結(P2 のまま)。ジャックはウィペンに固定、鍵は「仮の沈み」で止まる。P2 のテストが使う

P4b のレペティションレバー(ウィペンの子の回転ジョイント、支点 Pw3。ジャックと兄弟):
  ・ナックル ↔ レバーの上面(接触 10): PyBullet の剛体の接触(別の multibody どうしなので効く)。摩擦は Bullet の積で 0.332
  ・パッド(接触 6、ウィペン ↔ レバー = 親子)、ジャックの右の側面 ↔ Pr4(接触 9、兄弟)、ドロップスクリュー(接触 11、地面): 自前のばね + 減衰。
    兄弟のリンクどうしは、createMultiBody の flags が 0(既定)だと接触しない。URDF_USE_SELF_COLLISION を付けると効くが、
    摩擦係数がリンクごとの値の積になる(論文の接触 9 は摩擦 0、ジャックのリンクは 1.0、レバーは 1.876)ので自前にした
  ・ばね(式 A.3)と関節の摩擦(表 A.9)。ばね・パッド・ジャックとの接触はウィペンの子どうしの力なので、子の関節のトルクだけで与える
    (ウィペンの関節には足さない。相対角の一般化力)。スクリューは地面からの力なので、レバーとウィペンの両方の関節に与える
  ・レバーの関節の粘性減衰(論文にない。action.yaml の repetition.damping)。押したままのハンマーがレバーのばねの上で揺れ続けないように
  ・キャプスタン ↔ ヒールの接触の記憶を毎ステップ消す(apply_inputs の説明。休止の姿勢が押下の履歴で変わらないように)

P4a のバックチェック ↔ ハンマーの尾: 自前の「ばね + 減衰 + 摩擦」(PyBullet の接触にしない)。理由:
  ・尾は法線の向きの腕が短く(約 33 mm)、動きの大部分が面に沿う滑り(接線)になる。止めるのは主に摩擦(論文 4 章:
    摩擦をなくすと止まらない)。論文の摩擦は静止(山 1.30)と動摩擦(0.434)が違う式 (2.10)。Bullet の摩擦係数は 1 つで、
    2 物体の積で効く(ハンマーのリンクはナックルとジャックの摩擦 0.177 を持っているので、同じリンクで別の値にできない)
  ・硬さを表 A.8 の 1 次の係数のまま使える(Bullet の接触の柔らかさ ERP は指定どおりにならない。pybullet_notes 7 節)
  ・力と「捕まった」判定を毎ステップ自分で持てる(ログ・テストに使う)。弦・休み・ジャックの止めと同じやり方
  摩擦は「付着のばね + 減衰、上限 μs·N」(静止摩擦。わずかな力の差では滑らない)、超えたら式 (2.10) の μ(s)·N で滑る。
  陽的に計算するので、ばねと減衰は 1 ms で解ける大きさにする(contacts.backcheck_tail の説明)。
  力: ハンマーには関節のトルク(弦・休みと合計)、鍵には接点に外力(applyExternalForce。押す指の力と同じく足し合わされる)。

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
from .damper import DAMPER_LINK, Damper, DamperEvent, DamperLog, DamperParams, load_damper
from .key import Y_TO_Y_AXIS, Balance, PianoKey, PianoKeyParams, front_arm, front_comp, h2l, head_addon, make_geom

LINK = 0                  # ウィペン・ハンマーの回転するリンクの番号(= ジョイント番号)
JACK_LINK = 1             # P3: ジャックのリンク(ウィペンの multibody の中)
REP_LINK = 2              # P4b: レペティションレバーのリンク(ウィペンの multibody の中。ジャックと兄弟)
# 衝突の組み合わせ(setCollisionFilterGroupMask): 鍵 ↔ ウィペン(キャプスタン ↔ ヒール)、ジャック・レバー ↔ ハンマー(ナックル)だけ。
#   P0: 鍵ごとに 2 つのビットを使う(鍵 i: A = ビット 2i = 鍵 ↔ ヒール、B = ビット 2i+1 = ジャック・レバー ↔ ナックル)。
#   隣の鍵の部品とは (group & mask) が 0 になるので、broadphase の段階で外れる(鍵どうしは当たらない。計算も軽い)。
#   32 ビットなので 16 鍵まで。1 鍵のときの当たる組は P6 までと同じ(番号が変わるだけ)
MAX_KEYS = 16
# P0: キャプスタン ↔ ヒールの接触の記憶を消すのは、鍵かウィペンが動いているステップだけ(apply_inputs の説明)
MANIFOLD_OMEGA = 1e-3      # [rad/s]
MANIFOLD_EVERY = 4         # 動いている間、何ステップごとに消すか(1 回 約 20 µs)。2 = 1 ステップおきでは毎ステップと角度が完全に同じ、
                           #   4 では打弦の速さ・DW/UW の差 0.01% 以内。8 では 400 gf −1.5% で、P4b の 100 回のテスト(400 gf)が不合格(P0 の報告)
# P0: 休止している鍵を眠らせる(Bullet の sleep。眠っている鍵は stepSimulation でも自前の力の計算でも飛ばされる)。
#   押す力 0・ペダルのレールが止まっている・すべての関節の角速度が SLEEP_OMEGA 未満、が SLEEP_STEPS 続いたら眠らせる。
#   押す力がかかる・ペダルが動く・休止へ戻す、で起こす(apply_inputs の最初。そのステップから普通に計算する)
SLEEP_OMEGA = 1e-2         # [rad/s](ハンマーの頭で 約 1.3 mm/s)。離したあと、ハンマーが落ちきるのは 約 140 ms、そのあと角速度は
                           #   指数的に減る(1e-2 rad/s に 約 160 ms、1e-3 rad/s に 約 200 ms)。1e-3 では離してから眠るまで 約 0.4 s かかり、
                           #   ばらばらの打鍵では 13 本中 11 本が起きたままだった
SLEEP_NEAR = 1e-3          # [rad] 眠らせるのは、鍵とハンマーが休止の角度から これ以内のときだけ(鍵の前端で 約 0.3 mm、
                           #   ハンマーの頭で 約 0.13 mm)。角速度だけで決めると、ゆっくり戻る途中の鍵(前端で数 mm/s)まで止めてしまい、
                           #   P6 の「途中まで戻して押し直す」(400 gf・8 mm)で二度打ちが出た
SLEEP_STEPS = 80           # [ステップ](80 ms)。離してから 約 0.24 s で眠る。眠るときに捨てる動きは 約 1e-4 rad 以下。
                           #   注意: P6・P4b のいくつかのテスト(400 gf・周期 300 ms の連打、8 mm の途中戻し)は、対策の前のコードでも
                           #   力・周期を少し変えると二度打ちが出る境目にあり、眠らせた瞬間の姿勢の小さな違いで結果が入れ替わる。
                           #   50・100・120 ではどれかが不合格、80・150・200 では全部合格だった(P0 の報告)
STAGES = ("p2", "p3", "p4a", "p4b", "p5")
ESCAPEMENT_STAGES = ("p3", "p4a", "p4b", "p5")   # ジャックが回転ジョイント(エスケープメントあり)
BACKCHECK_STAGES = ("p4a", "p4b", "p5")
REPETITION_STAGES = ("p4b", "p5")
# 「捕まった」の判定: 打弦で弦から離れたあと、バックチェックに触れたまま、ハンマーの角速度がこれ未満のステップが CHECK_STEPS 続いた。
#   位置 = その最初のステップの、ハンマーと弦の距離。ゆるい判定(0.5 rad/s・5 ms)にすると、当たった衝撃で鍵が 約 0.5 mm 押し戻されて
#   沈み直す間の「折り返し点」を拾い、落ち着く位置と 2 mm ほど違った(鍵が沈み直すと、バックチェックがハンマーを押し上げる)
CHECK_OMEGA = 0.1          # [rad/s](頭の速さで 約 15 mm/s)
CHECK_STEPS = 10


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
    # P4a: バックチェック ↔ ハンマーの尾
    bc_k: float = 0.0          # [N/m]
    bc_c: float = 0.0          # [N·s/m]
    bc_mu: tuple = (0.0, 0.0, 0.0)   # 式 (2.10) の (A, B1, B2)
    bc_vt: float = 1e-4        # 式 (2.10) の vt [m/s]
    bc_alpha: float = 0.5      # 摩擦の減衰: 1 ステップで打ち消す滑りの速さの割合
    bc_kt: float = 0.0         # 摩擦の付着のばね [N/m]
    bc_mus: float = 0.0        # 静止摩擦係数(式 2.10 の山の高さ。コードが求める)
    bc_shift: float = 0.0      # 面を法線の向きに動かす量 [m](シミュレーションで合わせた値)
    bc_shift_geo: float = 0.0  # 剛体の幾何で求めた値(合わせる前)
    check_sim: float = 0.0     # 合わせたあとの、120 gf で捕まった位置(ハンマーと弦の距離)[m]
    check_iters: tuple = ()    # 合わせの記録 ((shift, 捕まった位置), ...) [m]
    # P4b: レペティションレバー
    rep_inertia_factor: float = 1.0
    rep_c: float = 0.0          # P4b: レバーの関節の粘性減衰 [N·m·s/rad](action.yaml の repetition.damping)
    rp_k: float = 0.0          # パッド(Pw6–Pr3)[N/m]
    rp_c: float = 0.0
    rj_k: float = 0.0          # ジャック ↔ Pr4
    rj_c: float = 0.0
    ds_k: float = 0.0          # ドロップスクリュー(Pg7–Pr5)
    ds_c: float = 0.0
    rep_pad_y: float = 0.0     # パッドの線の Y(ウィペンの座標。調整 4)[m]
    drop_screw_y: float = 0.0  # スクリューの円の中心の Y(地面)[m]。シミュレーションで合わせた値
    drop_screw_y_geo: float = 0.0
    drop_sim: float = 0.0      # 合わせたあとの、ゆっくり押して最下点で止めたときのハンマーと弦の距離 [m]
    drop_iters: tuple = ()
    # P5: ダンパー(damper.py の DamperParams。None = ダンパーなし)
    dmp: DamperParams | None = None

    @property
    def escapement(self) -> bool:
        return self.stage in ESCAPEMENT_STAGES

    @property
    def backcheck(self) -> bool:
        return self.stage in BACKCHECK_STAGES

    @property
    def repetition(self) -> bool:
        return self.stage in REPETITION_STAGES

    @property
    def damper(self) -> bool:
        return self.dmp is not None


def friction_peak(a: float, b1: float, b2: float) -> float:
    """式 (2.10) μ(x) = A·tanh(x) + B1·x / (1 + B2·x⁴) の山の高さ(静止摩擦係数に当たる。論文: B1, B2 は山が静止摩擦係数に
    合うように決めた)。x = s/vt なので vt によらない。"""
    x = np.linspace(0.0, 5.0, 50001)
    return float(np.max(a * np.tanh(x) + b1 * x / (1.0 + b2 * x ** 4)))


def _load_action_geom(key_spec: str, action_spec: str, time_step: float | None, stage: str) -> ActionParams:
    if stage not in STAGES:
        raise ValueError(f"stage は {STAGES} のどれか: {stage!r}")
    ks, _ = load_spec(key_spec)
    acs, _ = load_spec(action_spec)
    # P4b だけレバーを入れて幾何を解く(鉛の逆算にレバーの質量が入る)。P2〜P4a は今までと同じ値
    geo, kin, st = setup_action(load_geometry(key_spec, action_spec), key_dip=ks["key"]["key_dip"],
                              repetition=stage in REPETITION_STAGES)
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
    #   P3・P4a: key_dip(10.0 mm、論文 2.3 節の調整 1)。P2: 仮の沈み p2_dip(ハンマーがジャックに載ったまま弦の letoff 手前)
    target_dip = st.p2_dip if stage == "p2" else ks["key"]["key_dip"]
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
                        button_y=st.button_y, button_y_geo=st.button_y,
                        bc_k=c["backcheck_tail"]["stiffness"], bc_c=c["backcheck_tail"]["damping"],
                        bc_mu=(c["backcheck_tail"]["friction_kinetic"], c["backcheck_tail"]["friction_B1"],
                               c["backcheck_tail"]["friction_B2"]),
                        bc_vt=c["backcheck_tail"]["friction_threshold_speed"],
                        bc_alpha=c["backcheck_tail"]["friction_stop_fraction"],
                        bc_kt=c["backcheck_tail"]["friction_stick_stiffness"],
                        bc_mus=friction_peak(c["backcheck_tail"]["friction_kinetic"], c["backcheck_tail"]["friction_B1"],
                                             c["backcheck_tail"]["friction_B2"]),
                        bc_shift=st.backcheck_shift, bc_shift_geo=st.backcheck_shift,
                        dmp=load_damper(kin, ks, acs) if stage == "p5" else None,
                        **({} if stage not in REPETITION_STAGES else dict(
                            rep_inertia_factor=acs["repetition"]["inertia_factor"], rep_c=acs["repetition"]["damping"],
                            rp_k=c["rep_pad"]["stiffness"], rp_c=c["rep_pad"]["damping"],
                            rj_k=c["rep_jack"]["stiffness"], rj_c=c["rep_jack"]["damping"],
                            ds_k=c["drop_screw"]["stiffness"], ds_c=c["drop_screw"]["damping"],
                            rep_pad_y=st.rep_pad_y, drop_screw_y=st.drop_screw_y, drop_screw_y_geo=st.drop_screw_y)))


@functools.lru_cache(maxsize=8)
def _load_action_cached(key_spec: str, action_spec: str, time_step: float | None, stage: str) -> ActionParams:
    ap = _load_action_geom(key_spec, action_spec, time_step, stage)
    if ap.escapement:
        ap = regulate_letoff_sim(ap)
    if ap.repetition:
        ap = regulate_drop_sim(ap)        # レットオフのあとで(ドロップは外れたあとの高さ)。バックチェックの前に(捕まる位置に効く)
    if ap.backcheck:
        ap = regulate_backcheck_sim(ap)   # ボタンの高さを合わせたあとで(捕まる位置は打弦の強さに関わるので)
    return ap


def load_action(key_spec: str | Path = KEY_SPEC, action_spec: str | Path = ACTION_SPEC,
                time_step: float | None = None, stage: str = "p4b") -> tuple[ActionParams, list[str]]:
    """仕様書から組み立ての値を作る。P3 以降はレットオフボタンの高さを、P4b はドロップスクリューの高さを、
    P4a 以降はバックチェックの位置を、シミュレーションで合わせる(数秒。同じ引数なら 2 回目から使い回す)。"""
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
    # P4a: この打弦のあと(弦から離れたあと)のバックチェック
    check_touch_gap: float | None = None   # 最初にバックチェックに触れたときのハンマーと弦の距離 [m]
    check_touch_t: float | None = None
    check_gap: float | None = None   # 捕まった位置(触れたまま止まった最初のステップの、ハンマーと弦の距離)[m]
    check_t: float | None = None     # その時刻 [s]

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


@dataclass(slots=True)
class PianoSample:
    """P6: イベント層に渡す 1 ステップ分の値(PianoAction.event_sample)。"""
    strike: Strike | None          # このステップで食い込みが 0 → 正になった打弦(生の判定。P2 からの StrikeLog)
    on_jack: bool                  # ジャック → ナックルの接触がある
    jack_rot_deg: float | None     # ジャックの回転(休止から、外れる向きが正)[deg]。ナックルに触れていないときは None(読まない)
    felt: dict                     # 鍵のフェルトの縮みと速さ(PianoKey.felt_fields)
    damper_pen: float | None       # ダンパーの頭の弦への食い込み [m](正 = 触れている)。ダンパーなし(P5 より前)は None
    damper_stop: bool              # アンダーレバーがストップレールに当たっている
    check: Strike | None           # このステップでバックチェックに捕まった打弦(P4a)


# ====================================================================== 組み立て
class PianoAction:
    """鍵 1 本 + アクション + 弦。毎ステップ set_front_force() → step()。"""

    def __init__(self, ap: ActionParams, client: int, pivot_xy: tuple[float, float] = (0.0, 0.0),
                 visuals: bool = True, key_index: int = 0):
        """visuals: False = 見た目だけの部品(弦・休み・ボタン・スクリュー・レールの物体、見た目の固定のリンク)を作らない(P0。
          物理のプロセス(DIRECT)と計測用。動く部品と、その関節の番号は同じ)。
        key_index: 衝突の組み合わせのビットを決める鍵の番号(P0。並べたとき鍵どうしが当たらないように。0〜15)。"""
        if not 0 <= key_index < MAX_KEYS:
            raise ValueError(f"key_index は 0〜{MAX_KEYS - 1}: {key_index}")
        self.ap, self.cid, self.sim = ap, client, ap.sim
        self.visuals, self.key_index = visuals, key_index
        # P0: 接触の組(overlapping pairs)を毎ステップ並べ替えて、解く順番を一定にする(PyBullet の既定は 0 = 並べ替えない)。
        #   理由: キャプスタン ↔ ヒールの接触の記憶を消す切り替え(apply_inputs)は、その鍵のウィペンの接触の組を全部捨てて作り直す。
        #   並べ替えないと、作り直した組が配列の別の場所に入り、ほかの鍵の組の順番も入れ替わる。拘束は順番に解く(反復 50 回でも
        #   解ききらない)ので、13 本並べると休止の鍵が止まらなかった(ハンマーの角速度 0.01〜0.3 rad/s で揺れ続けた。1 本では起きない)。
        #   並べ替えると 13 本とも 1 本のときと同じく止まる。1 本の値は、ほぼ変わらない(P0 の報告。60 gf の打弦だけは元々ぶれが大きい)。
        #   接続(物理の世界)ごとの設定。ハプシコードは別の接続なので変わらない
        #   P0: 拘束の反復の回数も、ここで仕様書(action.yaml の solver)の値にする
        p.setPhysicsEngineParameter(deterministicOverlappingPairs=1, numSolverIterations=int(ap.spec["solver"]["iterations"]),
                                    physicsClientId=client)
        self._s = None                   # P0: 今の関節の状態(_read_state。stepSimulation と休止への戻しで読み直す)
        self._k = 0                      # P0: apply_inputs を呼んだ回数
        self.asleep = False              # P0: 眠っている(_sleep)
        self._sleep_pending = False      # P0: Bullet は眠らせた。次の 1 ステップは力を与えて進める
        self._f_req = 0.0                # P0: 受け取った押す力 [N]
        self._f_delay = False            # P0: 起こした直後から、押す力を 1 ステップ遅らせている(_wake_step)
        self._f_prev = 0.0
        self.n_wake_delay = 0            # P0: 起こして 1 ステップ遅らせた回数
        self.sleep_enabled = True        # P0: False = 眠らせない(比較用)
        self._still = 0                  # P0: 止まっているステップの数
        self.n_sleep = 0                 # P0: 眠らせた回数(ログ・テスト用)
        self._sample_asleep = None       # P0: 眠っている間の event_sample(変わらないので使い回す)
        self.p3 = ap.escapement          # エスケープメントあり(P3 以降)
        self.p4a = ap.backcheck          # バックチェックあり(P4a 以降)
        self.p4b = ap.repetition         # レペティションレバーあり(P4b)
        geo, st = ap.geo, ap.setup
        self.dt = ap.sim.time_step
        # 鍵(アクションの重さで戻る分を、バックレールの最初の縮みの見積もりに渡す)
        kp = ap.pk.key
        g = abs(ap.sim.gravity)
        extra = st.balance["bw"] * front_arm(kp) - kp.return_moment(g)
        self.p5 = ap.damper              # ダンパーとペダルあり(P5)
        extra_vis = (self._backcheck_visuals() if self.p4a else ()) + (self._damper_felt_visual() if self.p5 else ())
        pk = replace(ap.pk, extra_visuals=extra_vis) if extra_vis else ap.pk
        self.key = PianoKey(pk, ap.sim, client, pivot_xy=pivot_xy, extra_return_moment=extra, visuals=visuals)
        px, py, pz = self.key.pivot_world
        self.origin = (px, py, pz)
        self.whippen_pos = self._world(geo.whippen_pivot)
        self.hammer_pos = self._world(geo.hammer_pivot)
        self.whippen = self._build_whippen_jack() if self.p3 else self._build_whippen()
        self.jack_link = JACK_LINK if self.p3 else LINK   # ナックルと接触するリンク
        self.hammer = self._build_hammer()
        if visuals:
            self._build_string_and_rest()
            if self.p3:
                self._build_button()
            if self.p4b:
                self._build_drop_screw()
        self._set_contacts()
        self._prep_p3_constants()
        self._w_joints = [LINK, JACK_LINK, REP_LINK] if self.p4b else [LINK, JACK_LINK]
        self.damper = Damper(ap.dmp, client, self.origin, visuals=visuals) if self.p5 else None
        self.new_strike: Strike | None = None        # P6: このステップの打弦(after_step が設定)
        self.new_damper: DamperEvent | None = None   # P5: このステップで頭が弦から離れた / 触れた(after_step が設定)
        # P4a の摩擦の上限に使う、支点まわりの慣性(ハンマーは論文の値、鍵は鉛・頭の板を含む合成)
        self.hammer_iyy_pivot = geo.hammer.inertia_about(np.zeros(2))
        self.key_iyy_pivot = self.key.inertia_about_pivot()
        # バックチェックの計算に使う定数(論文の座標、SI): 面の法線・面の点(調整の移動を含む)、ハンマーの支点、尾の円
        n0 = geo.backcheck_n
        p0 = geo.backcheck_p + ap.bc_shift * n0
        self._bc_const = ((float(n0[0]), float(n0[1])), (float(p0[0]), float(p0[1])),
                          (float(geo.hammer_pivot[0]), float(geo.hammer_pivot[1])),
                          (float(geo.tail_c[0]), float(geo.tail_c[1])), float(geo.tail_r))
        # 打弦の記録
        self.log = StrikeLog()
        self.rest_pose = (kp.rest_angle, st.rest.thw, st.rest.thj, st.rest.thh)   # 幾何の休止(settle で PyBullet の値に置き換える)
        self.rep_rest = st.rep_rest      # P4b: レバーの休止の角度(ウィペンから)
        self._rep_const = self._rep_constants() if self.p4b else None
        self.pad_force = self.rep_jack_force = self.screw_force = 0.0   # P4b: 自前の接触の法線力 [N](前のステップ)
        self.reset_to_rest()
        self.t = 0.0
        self.string_force = 0.0
        self.rest_force = 0.0
        self.button_force = 0.0
        self.stop_force = 0.0
        self.check_force = 0.0           # P4a: バックチェックの法線力 [N](前のステップの apply_inputs で計算した値)
        self.check_friction = 0.0        # 同じく摩擦力(ハンマーに働く向き、面に沿う向き)[N]
        self.check_sliding = False       # 摩擦が滑りの側(μ(s)·N)だったか
        self._bc_u = 0.0                 # 付着してからの接点の滑りの量 [m](摩擦の付着のばね)
        self._check_still = 0            # 触れたまま止まっているステップの数
        self.new_check = None            # このステップで「捕まった」打弦(after_step が設定。GUI の表示用)
        self._hammer_prev = (st.rest.thh, 0.0)
        self._strike_dy = float(geo.string_y - geo.hammer_pivot[1])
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
        masses, cols, viss = [geo.whippen.mass, geo.jack.mass], [w_col, j_col], [self._whippen_visual(), j_vis]
        poss, coms = [[0, 0, 0], l3(geo.jack_pivot)], [l3(geo.whippen.com), l3(geo.jack.com)]
        if self.p4b:
            # P4b: link 2 = レペティションレバー(ウィペンの子 = ジャックの兄弟。支点 Pw3)。関節の角度 0 = レバーの座標がウィペンと同じ向き
            r_col, r_vis = self._rep_shapes()
            masses.append(geo.rep.mass)
            cols.append(r_col)
            viss.append(r_vis)
            poss.append(l3(geo.rep_pivot))
            coms.append(l3(geo.rep.com))
        n = len(masses)
        body = p.createMultiBody(
            baseMass=0, baseCollisionShapeIndex=-1, baseVisualShapeIndex=-1, basePosition=self.whippen_pos,
            linkMasses=masses, linkCollisionShapeIndices=cols, linkVisualShapeIndices=viss,
            linkPositions=poss, linkOrientations=[[0, 0, 0, 1]] * n,
            linkInertialFramePositions=coms, linkInertialFrameOrientations=[[0, 0, 0, 1]] * n,
            linkParentIndices=[0, LINK + 1, LINK + 1][:n], linkJointTypes=[p.JOINT_REVOLUTE] * n,
            linkJointAxis=[[0, 1, 0]] * n, physicsClientId=cid)
        self._finish_link(body, LINK, geo.whippen.inertia_cm, geo.whippen_friction,
                          lower=st.rest.thw - 0.05, upper=st.rest.thw + 0.25)
        # ジャックの可動範囲(予備): 止めの側は休止から 0.05 rad 先、外れる側は 0.35 rad(論文の幾何で外れきるのは 約 0.1 rad)
        self._finish_link(body, JACK_LINK, j_iyy, geo.jack_friction, lower=st.rest.thj - 0.35, upper=st.rest.thj + 0.05)
        self.whippen_mass, self.whippen_iyy = geo.whippen.mass, geo.whippen.inertia_cm
        self.jack_iyy_pivot = ap.jack_inertia_factor * i_pivot
        if self.p4b:
            # レバーの慣性: 支点まわりで倍率をかける(ジャックと同じやり方)。可動範囲(予備): 前が下がる側は休止から 0.35 rad、
            # 上がる側は 0.05 rad(パッドで止まる)
            rc2 = float(geo.rep.com @ geo.rep.com)
            ri_pivot = geo.rep.inertia_cm + geo.rep.mass * rc2
            self.rep_iyy_pivot = ap.rep_inertia_factor * ri_pivot
            self._finish_link(body, REP_LINK, self.rep_iyy_pivot - geo.rep.mass * rc2, geo.rep_friction,
                              lower=st.rep_rest - 0.35, upper=st.rep_rest + 0.05)
        return body

    def _rep_shapes(self) -> tuple[int, int]:
        """P4b: レバーの衝突形状(上面 Pr2 = ナックルが載る)と見た目。レバーの座標(原点 Pw3)。
        衝突: 円弧(半径 55.2 mm の円柱。軸 y)+ 円弧の上端から奥(−X)へ延びる接線(上面が平らな箱)。円柱は大きいが、
        衝突の組み合わせをハンマー(ナックル)だけに絞るので、ほかの部品とは調べない。ナックルが載るのは上端の近く(円弧の 1.55 rad 付近)。
        カプセルにしない理由: 両端の半球(半径 55 mm)が幅の向きに大きくはみ出す。"""
        geo, cid, r = self.ap.geo, self.cid, self.ap.spec["repetition"]
        c, R = geo.rep_top_c, geo.rep_top_r
        top = c[1] + R
        dep = r["depth"]
        flat = 0.012                                           # 接線の箱の長さ(奥へ。ナックルの半径の 3 倍ほど)
        col = p.createCollisionShapeArray(
            shapeTypes=[p.GEOM_CYLINDER, p.GEOM_BOX], radii=[R, 0], lengths=[dep, 0],
            halfExtents=[[0, 0, 0], [flat / 2, dep / 2, 0.002]],
            collisionFramePositions=[l3(c), l3((c[0] - flat / 2, top - 0.002))],
            collisionFrameOrientations=[list(Y_TO_Y_AXIS), [0, 0, 0, 1]], physicsClientId=cid)
        # 見た目(図 A.1 から目分量): 腕(パッドの上からスクリューの線の先まで、上面 = Pr2 の上端)+ 後ろのパッドの台
        t, vd = r["thickness"], r["visual_depth"]
        x0, x1 = geo.rep_pad_c[0] - 0.002, geo.rep_screw_p[0] + 0.002
        pad_top = geo.rep_pad_c[1] + geo.rep_pad_r
        rv = [((x0 + x1) / 2, top - t / 2, (x1 - x0) / 2, t / 2),                              # 腕
              (geo.rep_pad_c[0], (pad_top + top - t) / 2, 0.005, (top - t - pad_top) / 2 + 0.0005)]   # パッドの台
        vis = p.createVisualShapeArray(
            shapeTypes=[p.GEOM_BOX] * len(rv), halfExtents=[[hx, vd / 2, hy] for _, _, hx, hy in rv],
            rgbaColors=[list(r["rgba"])] * len(rv), visualFramePositions=[l3((x, y)) for x, y, _, _ in rv],
            physicsClientId=cid)
        return col, vis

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
        # 頭: 先の丸み(Ph4 の円)+ シャンクまでの胴(箱)+ シャンクより下の尾。尾は円 Ph3(バックチェックに当たる面)の内側だけ:
        #   高さ 4 mm ごとの薄い箱で、奥の端を円に合わせる(箱の下の角が円の上に来る)。P3 までは頭の幅のままの箱で、
        #   尾の奥の面が円 Ph3 より外に出ていた(見た目だけ。接触は円で計算していた)
        top_y, right = geo.strike_c[1], sx + r
        boxes = [((sx, top_y / 2), (r, top_y / 2))]          # (中心 X, Y), (半分の X, Y)
        tc, tr = geo.tail_c, geo.tail_r
        y = 0.0
        while y > hb + 1e-9:
            y_lo = max(hb, y - 0.004)
            dy = abs(y_lo - tc[1])
            if dy >= tr:
                break
            left = max(sx - r, tc[0] - math.sqrt(tr * tr - dy * dy))
            if left >= right - 1e-4:
                break
            boxes.append((((left + right) / 2, (y + y_lo) / 2), ((right - left) / 2, (y - y_lo) / 2)))
            y = y_lo
        head = p.createVisualShapeArray(
            shapeTypes=[p.GEOM_CYLINDER] + [p.GEOM_BOX] * len(boxes), radii=[r] + [0] * len(boxes),
            lengths=[depth] + [0] * len(boxes),
            halfExtents=[[0, 0, 0]] + [[hx, depth / 2, hy] for _, (hx, hy) in boxes],
            rgbaColors=[list(h["head_rgba"])] * (1 + len(boxes)),
            visualFramePositions=[l3(geo.strike_c)] + [l3(c) for c, _ in boxes],
            visualFrameOrientations=[list(Y_TO_Y_AXIS)] + [[0, 0, 0, 1]] * len(boxes), physicsClientId=cid)
        knuckle = p.createVisualShape(p.GEOM_CYLINDER, radius=geo.knuckle_r, length=depth, rgbaColor=h["knuckle_rgba"],
                                      visualFramePosition=l3(geo.knuckle_c), visualFrameOrientation=Y_TO_Y_AXIS,
                                      physicsClientId=cid)
        nl = 3 if self.visuals else 1    # P0: 見た目なしのときは、頭とナックルの見た目のリンク(固定、質量 0)を作らない
        body = p.createMultiBody(
            baseMass=0, baseCollisionShapeIndex=-1, baseVisualShapeIndex=-1, basePosition=self.hammer_pos,
            linkMasses=[geo.hammer.mass, 0.0, 0.0][:nl], linkCollisionShapeIndices=[col, -1, -1][:nl],
            linkVisualShapeIndices=[shank, head, knuckle][:nl],
            linkPositions=[[0, 0, 0]] * nl, linkOrientations=[[0, 0, 0, 1]] * nl,
            linkInertialFramePositions=[l3(geo.hammer.com), [0, 0, 0], [0, 0, 0]][:nl],
            linkInertialFrameOrientations=[[0, 0, 0, 1]] * nl,
            linkParentIndices=[0, LINK + 1, LINK + 1][:nl],
            linkJointTypes=[p.JOINT_REVOLUTE, p.JOINT_FIXED, p.JOINT_FIXED][:nl],
            linkJointAxis=[[0, 1, 0], [0, 0, 1], [0, 0, 1]][:nl], physicsClientId=cid)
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

    def _build_drop_screw(self) -> None:
        """P4b: ドロップスクリュー(先の円 Pg7 = 調整した高さ)。見た目だけ(力は _rep_torques)。"""
        geo, cid, b = self.ap.geo, self.cid, self.ap.spec["drop_screw"]
        x, y, r = geo.drop_screw_c[0], self.ap.drop_screw_y, geo.drop_screw_r
        L, dep = b["length"], b["depth"]
        vis = p.createVisualShapeArray(
            shapeTypes=[p.GEOM_CYLINDER, p.GEOM_BOX], radii=[r, 0], lengths=[dep, 0],
            halfExtents=[[0, 0, 0], [0.0012, dep / 2, L / 2]], rgbaColors=[list(b["rgba"])] * 2,
            visualFramePositions=[[0, 0, 0], [0, 0, L / 2]], visualFrameOrientations=[list(Y_TO_Y_AXIS), [0, 0, 0, 1]],
            physicsClientId=cid)
        p.createMultiBody(baseMass=0, baseCollisionShapeIndex=-1, baseVisualShapeIndex=vis,
                          basePosition=self._world((x, y)), physicsClientId=cid)

    def _set_contacts(self) -> None:
        cid, c = self.cid, self.ap.spec["contacts"]
        k, w, h = self.key.body, self.whippen, self.hammer
        # Bullet の摩擦係数・反発係数は 2 物体の積で効く。ウィペン(とジャック)を 1.0 にして、相手側に目標の値を入れる
        p.changeDynamics(w, LINK, lateralFriction=1.0, restitution=1.0, physicsClientId=cid)
        p.changeDynamics(k, KEY_LINK, lateralFriction=c["capstan_heel"]["lateral_friction"],
                         restitution=c["capstan_heel"]["restitution"], physicsClientId=cid)
        p.changeDynamics(h, LINK, lateralFriction=c["knuckle_jack"]["lateral_friction"],
                         restitution=c["knuckle_jack"]["restitution"], physicsClientId=cid)
        # 衝突の組み合わせを絞る(Bullet は (group_A & mask_B) かつ (group_B & mask_A) のときだけ調べる)。
        #   ビット A = 鍵 ↔ ヒール、B = ジャック・レバー ↔ ナックル(鍵ごとに別のビット。先頭の GROUP の説明)。
        #   ジャックとレバーは同じ multibody なので、同じ B でも互いには当たらない(自己衝突なし)
        A, B = 1 << (2 * self.key_index), 1 << (2 * self.key_index + 1)
        p.setCollisionFilterGroupMask(k, KEY_LINK, A, A, physicsClientId=cid)
        if self.p3:
            p.changeDynamics(w, JACK_LINK, lateralFriction=1.0, restitution=1.0, physicsClientId=cid)
            p.setCollisionFilterGroupMask(w, LINK, A, A, physicsClientId=cid)
            p.setCollisionFilterGroupMask(w, JACK_LINK, B, B, physicsClientId=cid)
            p.setCollisionFilterGroupMask(h, LINK, B, B, physicsClientId=cid)
        if self.p4b:
            # ナックル ↔ レバー(接触 10)。摩擦はハンマーのリンクの値(接触 7 の 0.177)との積で 0.332 になるように
            rk = c["rep_knuckle"]
            p.changeDynamics(w, REP_LINK, lateralFriction=rk["lateral_friction"] / c["knuckle_jack"]["lateral_friction"],
                             restitution=1.0 if c["knuckle_jack"]["restitution"] == 0 else rk["restitution"] / c["knuckle_jack"]["restitution"],
                             physicsClientId=cid)
            p.setCollisionFilterGroupMask(w, REP_LINK, B, B, physicsClientId=cid)
        else:
            # P2〜P4a: P6 までと同じく、ウィペンのリンク(ヒール。P2 はジャックも)が鍵ともハンマーとも当たる組み合わせ
            p.setCollisionFilterGroupMask(w, LINK, A | B, A | B, physicsClientId=cid)
            p.setCollisionFilterGroupMask(h, LINK, B, B, physicsClientId=cid)

    # ------------------------------------------------------------------ 自前の接触(ハンマー ↔ 弦、シャンク ↔ 休み)
    def head_pen(self, th: float, om: float) -> tuple[float, float, float]:
        """ハンマーの頭の弦への食い込み d [m](正 = 食い込み)、その速さ ḋ、打点の X(論文の座標、支点から)。
        P0: 毎ステップ呼ぶので numpy の小さな配列を使わず、スカラーで計算する(式は P2 と同じ。rot(th) @ c の各成分を書き下した)。"""
        (sx, sy), y0 = self._hp_const
        c, s = math.cos(th), math.sin(th)
        cx = c * sx - s * sy                       # 支点からの頭の丸みの中心(rot(th) @ strike_c)
        cy = s * sx + c * sy
        # d(rot(θ)·p)_y/dt = (rot(θ)·p)_x·θ̇
        return y0 + cy, cx * om, cx

    def _hammer_torque(self, th: float, om: float) -> float:
        """ハンマーの関節に与えるトルク(論文の反時計回り = PyBullet の y 軸まわりの正)。弦と休みのばね + 減衰。
        P0: スカラーで計算する(式は P2 と同じ)。"""
        ap = self.ap
        tau = 0.0
        # 弦: 頭の円の上端が弦の下面(水平の線)を越えた分。力は鉛直下向き、打点 = 弦の下面の上の、頭の中心の真上
        d, dd, cx = self.head_pen(th, om)
        self.string_force = 0.0
        if d > 0:
            f = max(0.0, ap.hs_k * d + ap.hs_c * dd)
            self.string_force = f
            tau += -cx * f                         # (X, Y) × (0, −f) = −X·f → X < 0(頭は支点より奥)で反時計回り = 頭が下がる
        # ハンマーの休み: シャンクの下面の線(Ph5)と円(Pg8)。食い込み = −すき間
        (snx, sny), (spx, spy), (ccx, ccy), rr = self._rest_const
        c, s = math.cos(th), math.sin(th)
        nx, ny = c * snx - s * sny, s * snx + c * sny           # rot(th) @ shank_n
        pwx, pwy = c * spx - s * spy, s * spx + c * spy         # 支点からの線の点(rot(th) @ shank_p)
        ex, ey = ccx - pwx, ccy - pwy                            # 線の点 → 円の中心(cc = 支点からの円の中心)
        gap = ex * nx + ey * ny - rr
        self.rest_force = 0.0
        if gap < 0:
            # rot_d(th) @ v = (−(rot(th) @ v)_y, (rot(th) @ v)_x)
            dgap = ((pwy * nx - pwx * ny) + (ex * (-ny) + ey * nx)) * om
            f = max(0.0, ap.hr_k * (-gap) + ap.hr_c * (-dgap))
            self.rest_force = f
            qx, qy = ccx - rr * nx, ccy - rr * ny                # 円の上の、線に一番近い点
            tau += qx * (-f * ny) - qy * (-f * nx)              # シャンクを押し上げる向きの力 −f·n
        return tau

    # ------------------------------------------------------------------ P3: ジャックのばね・止め・ボタン
    def _prep_p3_constants(self) -> None:
        """毎ステップの計算に使う定数(P0: スカラーの組にしておく。論文の座標、SI)。"""
        geo, ap = self.ap.geo, self.ap
        f = lambda v: (float(v[0]), float(v[1]))
        self._stop_n = geo.jack_stop_n / np.linalg.norm(geo.jack_stop_n)
        self._hp_const = (f(geo.strike_c), float(geo.hammer_pivot[1] + geo.strike_r - geo.string_y))
        self._rest_const = (f(geo.shank_n), f(geo.shank_p), f(geo.rest_c - geo.hammer_pivot), float(geo.rest_r))
        self._jack_const = (f(self._stop_n), f(geo.jack_pivot), f(geo.jack_pad_c), float(geo.jack_pad_r), f(geo.jack_stop_p),
                            f(geo.jack_toe_c), float(geo.jack_toe_r), float(geo.whippen_pivot[1]))

    def _jack_torques(self, thw: float, ww: float, thj: float, wj: float) -> tuple[float, float]:
        """(ウィペンの関節のトルク, ジャックの関節のトルク)。論文の反時計回りが正。

        ばね: ジャックに +T(パッドを止めへ押し付ける向き)。止め: ウィペンの座標で、パッドの円(Pj4)が止めの線(Pw4)に
        食い込んだ分のばね + 減衰。どちらもウィペンとジャックの間の力なので、ジャックの関節のトルクだけで与える。
        ボタン: 地面の線(Pg6、下向きの面)につま先の円(Pj3)が食い込んだ分。力は鉛直下向き。地面からの力なので、
        ジャックの関節(腕 = ジャックの支点から)とウィペンの関節(腕 = ウィペンの支点から)の両方に与える。"""
        # P0: スカラーで計算する(式は P3 と同じ。rot(θ) @ v の各成分を書き下した)
        ap, geo = self.ap, self.ap.geo
        (nx, ny), (jpx, jpy), (pcx, pcy), pr, (stx, sty), (tcx, tcy), tr, wpy = self._jack_const
        tau_j = geo.jack_spring
        # --- 止め(ウィペンの座標)
        cj, sj = math.cos(thj), math.sin(thj)
        rx, ry = cj * pcx - sj * pcy, sj * pcx + cj * pcy         # rot(thj) @ jack_pad_c
        padx, pady = jpx + rx, jpy + ry
        gap = (padx - stx) * nx + (pady - sty) * ny - pr
        self.stop_force = 0.0
        if gap < 0:
            gap_rate = (-ry * nx + rx * ny) * wj                  # (rot_d(thj) @ jack_pad_c)·n·ω
            f = max(0.0, ap.js_k * (-gap) + ap.js_c * (-gap_rate))
            self.stop_force = f
            qx, qy = padx - pr * nx, pady - pr * ny               # 止めの線の上の接点
            tau_j += (qx - jpx) * (f * ny) - (qy - jpy) * (f * nx)   # cross2(q − jack_pivot, f·n)
        # --- ボタン(地面の座標)
        cw, sw = math.cos(thw), math.sin(thw)
        ox, oy = cw * jpx - sw * jpy, sw * jpx + cw * jpy         # ウィペンの支点 → ジャックの支点(rot(thw) @ jack_pivot)
        ca, sa = math.cos(thw + thj), math.sin(thw + thj)
        tx, ty = ca * tcx - sa * tcy, sa * tcx + ca * tcy         # ジャックの支点 → つま先の円の中心
        pen = wpy + oy + ty + tr - ap.button_y
        self.button_force = 0.0
        tau_w = 0.0
        if pen > 0:
            # d/dt (rot(θ)·p)_y = (rot(θ)·p)_x · θ̇
            rate = ox * ww + tx * (ww + wj)
            f = max(0.0, ap.lb_k * pen + ap.lb_c * rate)
            self.button_force = f
            tau_j += -f * tx                           # 接点(円の上端)の腕 = 円の中心と同じ X。(x, y) × (0, −f) = −x·f
            tau_w += -f * (tx + ox)
        return tau_w, tau_j

    # ------------------------------------------------------------------ P4b: レペティションレバー
    def _rep_constants(self) -> tuple:
        """毎ステップの計算に使う定数(スカラー。論文の座標、SI)。"""
        g, ap = self.ap.geo, self.ap
        f = lambda v: (float(v[0]), float(v[1]))
        return (f(g.whippen_pivot), f(g.rep_pivot), f(g.jack_pivot), f(g.rep_pad_c), g.rep_pad_r, ap.rep_pad_y,
                f(g.rep_jack_c), g.rep_jack_r, g.jack_right_x, f(g.rep_screw_p), f(g.rep_screw_n),
                (float(g.drop_screw_c[0]), ap.drop_screw_y), g.drop_screw_r)

    def _rep_torques(self, thw: float, ww: float, thj: float, wj: float, thr: float, wr: float) -> tuple[float, float, float]:
        """(ウィペン, ジャック, レバー)の関節のトルク。論文の反時計回りが正。毎ステップなのでスカラーで計算する。

        ばね(式 A.3): レバーに −k·(θr − θ0)。
        パッド(接触 6): ウィペンの線 Pw6(上向き)にレバーの円 Pr3 が食い込んだ分。ウィペンとレバーの間の力 → レバーの関節だけ。
        ジャック ↔ Pr4(接触 9): ジャックの右の側面(Pj5 の線、法線 +X)にレバーの円 Pr4 が食い込んだ分。どちらもウィペンの子
          → ジャックとレバーの関節に、それぞれの支点まわりのモーメントで(ウィペンの関節には足さない)。
        ドロップスクリュー(接触 11): 地面の円 Pg7 がレバーの線 Pr5 に食い込んだ分。地面からの力 → レバーとウィペンの関節の両方。"""
        ap = self.ap
        (owx, owy), (rpx, rpy), (jpx, jpy), (pcx, pcy), pr, pad_y, (jcx, jcy), jr, jx, (s5x, s5y), (n5x, n5y), (scx, scy), sr = \
            self._rep_const
        tau_w = tau_j = 0.0
        tau_r = -ap.geo.rep_spring_k * (thr - ap.geo.rep_spring_free)
        # 関節の粘性減衰(論文にない。action.yaml の repetition.damping の説明)。関節の摩擦(表 A.9)は、ほかの関節と同じ
        #   速度制御のモーター(_finish_link)
        tau_r -= ap.rep_c * wr
        cr, sn = math.cos(thr), math.sin(thr)
        # --- パッド(ウィペンの座標)
        ux, uy = cr * pcx - sn * pcy, sn * pcx + cr * pcy            # レバーの支点 → パッドの円の中心
        gap = rpy + uy - pad_y - pr
        self.pad_force = 0.0
        if gap < 0:
            f = max(0.0, ap.rp_k * (-gap) - ap.rp_c * ux * wr)       # d(uy)/dt = ux·ωr
            self.pad_force = f
            tau_r += ux * f                                         # 接点(円の下端)の腕 (ux, uy − pr) × (0, f) = ux·f
        # --- ジャックの右の側面 ↔ Pr4(ウィペンの座標)
        vx, vy = cr * jcx - sn * jcy, sn * jcx + cr * jcy            # レバーの支点 → 円 Pr4 の中心
        cx, cy = rpx + vx, rpy + vy
        cj, sj = math.cos(thj), math.sin(thj)
        nx, ny = cj, sj                                             # ジャックの右の側面の法線(+X をジャックの角度だけ回す)
        dx, dy = cx - jpx, cy - jpy
        gap = dx * nx + dy * ny - jx - jr
        self.rep_jack_force = 0.0
        if gap < 0:
            # すき間の速さ: 円の中心の速さ(レバーの回転)·n + (中心 − ジャックの支点)·(法線の回転)
            rate = (-wr * vy) * nx + (wr * vx) * ny + (dx * (-ny) + dy * nx) * wj
            f = max(0.0, ap.rj_k * (-gap) - ap.rj_c * rate)
            self.rep_jack_force = f
            qx, qy = cx - jr * nx, cy - jr * ny                     # 接点(円の上の、線に一番近い点)
            tau_r += (qx - rpx) * (f * ny) - (qy - rpy) * (f * nx)   # レバーに +f·n
            tau_j -= (qx - jpx) * (f * ny) - (qy - jpy) * (f * nx)   # ジャックに −f·n
        # --- ドロップスクリュー(地面の座標)
        cw, sw = math.cos(thw), math.sin(thw)
        ox, oy = owx + cw * rpx - sw * rpy, owy + sw * rpx + cw * rpy   # レバーの支点(地面)
        ca, sa = math.cos(thw + thr), math.sin(thw + thr)
        px, py = ox + ca * s5x - sa * s5y, oy + sa * s5x + ca * s5y      # 線の点
        mx, my = ca * n5x - sa * n5y, sa * n5x + ca * n5y               # 線の法線(上・手前向き。スクリューの側)
        ex, ey = scx - px, scy - py
        gap = ex * mx + ey * my - sr
        self.screw_force = 0.0
        if gap < 0:
            # 線の点の速さ = ωw·J(p − Ow) + ωr·J(p − Or)、法線の回転 = (ωw + ωr)·J·m(J = 90° 回す)
            vpx = -ww * (py - owy) - wr * (py - oy)
            vpy = ww * (px - owx) + wr * (px - ox)
            rate = -(vpx * mx + vpy * my) + (ww + wr) * (ex * (-my) + ey * mx)
            f = max(0.0, ap.ds_k * (-gap) - ap.ds_c * rate)
            self.screw_force = f
            qx, qy = scx - sr * mx, scy - sr * my                   # 接点(円の上の、線に一番近い点)
            fx, fy = -f * mx, -f * my                               # レバーを押し下げる向き
            tau_r += (qx - ox) * fy - (qy - oy) * fx
            tau_w += (qx - owx) * fy - (qy - owy) * fx
        return tau_w, tau_j, tau_r

    # ------------------------------------------------------------------ P5: ダンパー
    def _damper_felt_visual(self) -> tuple:
        """鍵の後端の上のフェルト(アンダーレバーを押す)の見た目(鍵のリンクに付ける。接触の円の上半分を箱で)。"""
        dp = self.ap.dmp
        kf = dp.spec["key_felt"]
        (x, y), r = dp.key_felt_c, dp.key_felt_r
        return ((tuple(kf["rgba"]), (0.003, 0.006, r / 2), tuple(l3((x, y + r / 2))), (0.0, 0.0, 0.0, 1.0)),)

    def set_pedal(self, on: bool) -> bool:
        """P5: サステインペダルを踏む(True)/ 離す。状態が変わったら True(ログは damper.log に残る)。"""
        return self.damper.set_pedal(on, self.t) if self.p5 else False

    # ------------------------------------------------------------------ P4a: バックチェック
    def _backcheck_visuals(self) -> tuple:
        """鍵のリンクに付ける見た目(PianoKeyParams.extra_visuals の形)。フェルトの面(傾いた箱)と針金。
        面の前の面 = 接触の線(Pk6 を shift だけ法線の向きに動かした線)。面に沿う向きの中心 = 中くらいの打鍵で尾が当たる点の近く。"""
        ap, geo = self.ap, self.ap.geo
        b = ap.spec["backcheck"]
        kin = ap.kin
        n = geo.backcheck_n
        t = np.array([-n[1], n[0]])                                  # 面に沿う向き(上へ)
        pt = geo.backcheck_p + ap.bc_shift * n                       # 鍵の座標の線の点
        # 当たる点(鍵が最下点、ハンマーと弦の距離 = check_gap)を鍵の座標に写す
        tb = kin.thk_at_dip(ap.pk.key.key_dip)
        th = kin.thh_at_head_gap(geo.check_gap)
        c = geo.hammer_pivot + rot(th) @ geo.tail_c
        q = rot(-tb) @ (c - geo.tail_r * rot(tb) @ n)
        s0 = float((q - pt) @ t)                                     # 線の点から当たる点まで(面に沿って)
        fh, th_, dp = b["face_height"], b["thickness"], b["depth"]
        center = pt + ((s0 + b["face_offset"]) * t) - (th_ / 2) * n   # 箱の中心: 面の後ろへ厚みの半分
        ang = math.atan2(n[1], n[0])                                 # 箱の x 軸(論文の向き)を法線にそろえる角度
        felt = (tuple(b["rgba"]), (th_ / 2, dp / 2, fh / 2), tuple(l3(center)), tuple(q_y(ang)))
        # 針金: 鍵の上面から、面の下端の高さまで(まっすぐ立てた細い箱。見た目だけ)
        bottom = center - (fh / 2) * t
        y0 = ap.pk.key.thickness
        wx = b["wire_x"]
        wire = (tuple(b["wire_rgba"]), (0.0012, 0.0012, (bottom[1] - y0) / 2), tuple(l3((wx, (bottom[1] + y0) / 2))),
                (0.0, 0.0, 0.0, 1.0))
        arm = (tuple(b["wire_rgba"]), (abs(bottom[0] - wx) / 2 + 0.0012, 0.0012, 0.0012),
               tuple(l3(((bottom[0] + wx) / 2, bottom[1]))), (0.0, 0.0, 0.0, 1.0))
        return (felt, wire, arm)

    def _backcheck(self, thk: float, wk: float, thh: float, wh: float) -> tuple[float, tuple, tuple]:
        """バックチェック ↔ ハンマーの尾の力。論文の座標・角度(thk, wk は鍵の論文の角度と角速度 = 前端が上がる向きが正)。

        戻り値: (ハンマーの関節のトルク, 鍵に加える力(論文の座標)[N], その点(地面の座標、原点 = 鍵の支点)[m])。
        法線力 N = k·d + c·ḋ(d = 食い込み、N ≥ 0)。
        摩擦(面に沿う向き): 付着している間 f = −(k_t·u + c_t·s)。u = 付着してからの接点の滑りの量、s = 滑りの速さ、
          c_t = α·m_t/dt(1 ステップで滑りの α 倍を打ち消す減衰。m_t = 滑る向きに見た、ハンマーと鍵の直列の等価質量)。
          |f| が μs·N(式 2.10 の山 = 静止摩擦係数)を超えたら滑る: |f| = μ(s)·N(A 以上 μs 以下)、u は付着点がついていく量に戻す。
        なぜ付着のばねか: 減衰だけ(f ∝ s)だと、わずかな力の差でもゆっくり滑り続ける(離したあと鍵が 約 2 mm/s で戻り続けた)。
          論文の式 (2.10) は vt が 1E-5 m/s の桁で、s = 0 付近の傾きが非常に大きく、実質的に止まる。"""
        # 毎ステップ呼ぶので numpy の小さな配列を使わず、スカラーで計算する(numpy 版より 約 10 µs 速い)。式は同じ
        ap = self.ap
        self.check_force = self.check_friction = 0.0
        (n0x, n0y), (p0x, p0y), (hx, hy), (tcx, tcy), r = self._bc_const
        ck, sk = math.cos(thk), math.sin(thk)
        nx, ny = ck * n0x - sk * n0y, sk * n0x + ck * n0y            # 面の法線(地面の座標)
        ptx, pty = ck * p0x - sk * p0y, sk * p0x + ck * p0y          # 面の上の点
        ch, sh = math.cos(thh), math.sin(thh)
        rcx, rcy = ch * tcx - sh * tcy, sh * tcx + ch * tcy          # ハンマーの支点 → 尾の円の中心
        cx, cy = hx + rcx, hy + rcy
        gap = (cx - ptx) * nx + (cy - pty) * ny - r
        if gap >= 0:
            self._bc_u = 0.0                                          # 離れたら付着の記憶を消す
            return 0.0, (0.0, 0.0), (0.0, 0.0)
        # 食い込みの速さ: 尾の円の中心の、鍵の上の同じ点に対する速度の法線成分(gap を微分した式。鍵の向きの変化を含む)。
        #   回転の速さ ω の点 r の速度 = ω·(−r_y, r_x)
        vx, vy = -wh * rcy + wk * cy, wh * rcx - wk * cx
        gap_rate = vx * nx + vy * ny
        nf = max(0.0, ap.bc_k * (-gap) + ap.bc_c * (-gap_rate))
        qx, qy = cx - r * nx, cy - r * ny                            # 接点(尾の円の上の、面に一番近い点)
        fx, fy = nf * nx, nf * ny                                     # ハンマーに働く力(面から押し出す向き)
        if nf > 0:
            tx, ty = -ny, nx                                          # 面に沿う向き
            qhx, qhy = qx - hx, qy - hy
            sv = (-wh * qhy + wk * qy) * tx + (wh * qhx - wk * qx) * ty   # 接点の滑りの速さ(ハンマー − 鍵)
            jh, jk = qhx * ty - qhy * tx, qx * ty - qy * tx
            m_t = 1.0 / (jh * jh / self.hammer_iyy_pivot + jk * jk / self.key_iyy_pivot)
            # 摩擦(付着のばね + 減衰、上限 μs·N。docstring と action.yaml の contacts.backcheck_tail):
            #   付着している間は、触れた点からの滑りの量 u に比例して引き戻す(静止摩擦。わずかな力の差では滑らない)。
            #   必要な力が μs·N を超えたら滑る: 力 = μ(s)·N(式 2.10)、u はその力に釣り合う量まで戻す(付着点がついていく)
            c_t = ap.bc_alpha * m_t / self.dt
            u = self._bc_u + sv * self.dt
            fr = -(ap.bc_kt * u + c_t * sv)
            if abs(fr) > ap.bc_mus * nf:
                a, b1, b2 = ap.bc_mu
                x = abs(sv) / ap.bc_vt
                mu = a * math.tanh(x) + b1 * x / (1.0 + b2 * x ** 4)
                # 滑る力: μ(s)·N(動摩擦 A 以上、静止摩擦 μs 以下)。向きは付着のばね + 減衰が引く向き
                fr = math.copysign(min(max(mu, a), ap.bc_mus) * nf, fr)
                # 付着点をついていかせる: ばねの分 = 滑る力 − 減衰の分(大きさは μs·N まで)
                lim = ap.bc_mus * nf / ap.bc_kt
                u = max(-lim, min(lim, -(fr + c_t * sv) / ap.bc_kt))
                self.check_sliding = True
            else:
                self.check_sliding = False
            self._bc_u = u
            fx, fy = fx + fr * tx, fy + fr * ty
            self.check_friction = fr
        else:
            self._bc_u = 0.0
        self.check_force = nf
        return (qx - hx) * fy - (qy - hy) * fx, (-fx, -fy), (qx, qy)

    # ------------------------------------------------------------------ 入力と 1 ステップ
    def set_front_force(self, force_n: float) -> None:
        """前端を押す力 [N]。次の apply_inputs で使う(P0: 眠っていた鍵を起こした直後は 1 ステップ遅れて効く。_wake_step の説明)。"""
        self._f_req = max(0.0, force_n)
        if not self._f_delay:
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

    def _read_state(self) -> tuple:
        """P0: 動く関節の状態を、multibody ごとに 1 回の呼び出しで読む(鍵、ウィペン(+ ジャック・レバー)、ハンマー、ダンパー)。
        (鍵の角度, 角速度, ウィペン, ω, ジャック(ウィペンから), ω, レバー(ウィペンから), ω, ハンマー, ω, ダンパー, ω)。
        stepSimulation の直後(after_step)に読み、次のステップの apply_inputs とイベント・姿勢の書き出しで使い回す
        (P6 までは 1 ステップに 10 回ほど読んでいた。値は同じ = 前のステップの後の状態)。休止へ戻したら読み直す。"""
        cid = self.cid
        kq, kw = p.getJointState(self.key.body, KEY_LINK, physicsClientId=cid)[:2]
        if self.p3:
            js = p.getJointStates(self.whippen, self._w_joints, physicsClientId=cid)
            (thw, ww), (thj, wj) = js[0][:2], js[1][:2]
            thr, wr = js[2][:2] if self.p4b else (0.0, 0.0)
        else:
            thw, ww = p.getJointState(self.whippen, LINK, physicsClientId=cid)[:2]
            thj, wj, thr, wr = self.ap.setup.rest.thj, 0.0, 0.0, 0.0
        th, om = p.getJointState(self.hammer, LINK, physicsClientId=cid)[:2]
        dphi, dw = p.getJointState(self.damper.body, DAMPER_LINK, physicsClientId=cid)[:2] if self.p5 else (0.0, 0.0)
        self._s = (kq, kw, thw, ww, thj, wj, thr, wr, th, om, dphi, dw)
        return self._s

    def state(self) -> tuple:
        """今の関節の状態(_read_state の並び)。読み出し済みならそれを返す。"""
        return self._s if self._s is not None else self._read_state()

    def apply_inputs(self) -> None:
        """この 1 ステップに効く力(鍵の押す力・フェルト・減衰、ハンマーの弦と休み、P3 のジャック)を与える。
        stepSimulation は呼ばない。
        P0: 状態は読み出し済みのもの(state)を使い、関節ごとのトルクを multibody ごとに 1 回で書く。鍵に働く力(指・バックチェック・
        ダンパー)は、外力(applyExternalForce)ではなく、まとめて鍵の関節のトルクにする(PianoKey.apply_torque の説明)。"""
        if self.asleep:
            if not self._should_wake():
                return                   # 眠っている: 力の計算も書き込みも飛ばす(Bullet も、この鍵の物体を計算しない)
            self._wake_step()
            return
        if self._f_delay:
            # 起こしたあと: 押す力を 1 ステップ遅らせて与える(押す → 離すの全体を 1 ms ずらすだけ。力の変え方は同じ)
            f_apply, self._f_prev = self._f_prev, self._f_req
            if f_apply <= 0 and self._f_req <= 0:
                self._f_delay = False    # 離して、遅らせた分も 0 になったら、遅らせるのをやめる
            self.key.set_front_force(f_apply)
        kq, kw, thw, ww, thj, wj, thr, wr, th, om, dphi, dw = self.state()
        cid = self.cid
        self._k += 1
        # 鍵ごとに消すステップをずらす(key_index を足す)。全部の鍵が同じステップで消すと、そのステップだけ重くなる(99 パーセンタイル)
        if self.p4b and (abs(kw) > MANIFOLD_OMEGA or abs(ww) > MANIFOLD_OMEGA) and \
                (self._k + self.key_index) % MANIFOLD_EVERY == 0:
            # キャプスタン ↔ ヒールの接触の記憶(persistent manifold)を捨てる: 衝突の組を切って、すぐ戻す
            #   (同じステップの中なので、接触が抜けるステップはない。次の stepSimulation で今の形から接触を作り直す)。
            #   理由: 2 本の平行なカプセルの接触で、強い押下(3000 gf)のあと古い接触点が残り、実際より 0.15 mm めり込んだ
            #   ことにされてウィペンが低いまま止まった(ハンマーが休みに落ち、次の押下でジャックがナックルを叩いて早く外れた)。
            #   既定の contactBreakingThreshold(20 mm)では、すべり動く点がほとんど捨てられない。全体の値を小さくすると
            #   (0.5〜5 mm)、ほかの接触(ジャック ↔ ナックル)が強い押下で働かなくなった。P2〜P4a では行わない(今までの結果を保つ)。
            #   P0: 鍵かウィペンが動いているステップだけにした(1 回 約 18 µs で、鍵の数が増えると大きくなる)。止まっている間は
            #   接点がすべらないので、記憶は古くならない。押し始めの最初のステップ(まだ止まっている)は切らないが、休止のときの
            #   記憶は今の形と同じ。100 回の押下の打弦の速さは、毎ステップ切るときと小数点以下 3 桁まで同じだった(P0 の報告)
            p.setCollisionFilterPair(self.key.body, self.whippen, KEY_LINK, LINK, 0, physicsClientId=cid)
            p.setCollisionFilterPair(self.key.body, self.whippen, KEY_LINK, LINK, 1, physicsClientId=cid)
        self._hammer_prev = (th, om)
        tau_h = self._hammer_torque(th, om)
        tau_k = 0.0                       # バックチェック・ダンパーから鍵への力を、鍵の関節のトルクにしたもの
        if self.p4a:
            tau_bc, fk, q = self._backcheck(-kq, -kw, th, om)   # 鍵の関節の角度は前端が下がる向きが正 → 論文の角度は符号を変える
            if self.check_force > 0:
                tau_h += tau_bc
                # 鍵へ: 点 q(論文の座標、原点 = 鍵の支点)に力 fk。論文の反時計回りのモーメントは q × fk、鍵の関節(軸 −y)では符号が逆
                tau_k += q[1] * fk[0] - q[0] * fk[1]
        p.setJointMotorControl2(self.hammer, LINK, p.TORQUE_CONTROL, force=tau_h, physicsClientId=cid)
        if self.p4b:
            tw, tj = self._jack_torques(thw, ww, thj, wj)
            tw2, tj2, tr = self._rep_torques(thw, ww, thj, wj, thr, wr)
            p.setJointMotorControlArray(self.whippen, self._w_joints, p.TORQUE_CONTROL,
                                        forces=[tw + tw2, tj + tj2, tr], physicsClientId=cid)
            if self.p5:
                # ダンパー: 鍵の後端のフェルトがアンダーレバーを押す反作用を、鍵へ(バックチェックと同じく関節のトルクで)
                tau_d, out = self.damper.forces(-kq, -kw, self.dt, dphi, dw)
                p.setJointMotorControl2(self.damper.body, DAMPER_LINK, p.TORQUE_CONTROL, force=tau_d, physicsClientId=cid)
                if out is not None:
                    (fx, fy), q = out
                    tau_k += q[1] * fx - q[0] * fy
        elif self.p3:
            tw, tj = self._jack_torques(thw, ww, thj, wj)
            # TORQUE_CONTROL は「その値にする」(足さない)。関節ごとに 1 回、合計を渡す。速度制御の摩擦のモーターは消えない
            p.setJointMotorControlArray(self.whippen, self._w_joints, p.TORQUE_CONTROL, forces=[tw, tj],
                                        physicsClientId=cid)
        self.key.apply_torque(kq, kw, tau_k)

    def after_step(self) -> Strike | None:
        """stepSimulation の後に呼ぶ: 時刻を進め、関節の状態を読み直し、打弦を記録する。"""
        self.t += self.dt
        if self.asleep:
            # 眠っている間は姿勢が変わらない(打弦・ダンパー・バックチェックのイベントもない)
            self.new_strike = self.new_check = self.new_damper = None
            return None
        s = self._read_state()
        th, om = s[8], s[9]
        d, _, cx = self.head_pen(th, om)
        if self.p3:
            # ハンマーがジャックから離れた瞬間(ジャック → ナックルの接触が切れた)を覚える。打弦のときに、その直前のものを付ける
            on = self.knuckle_force() > 0
            if on:
                self._last_on = (self.t, -d)
            elif self.on_jack:
                self.free = self._last_on
            self.on_jack = on
        r = math.hypot(cx, self._strike_dy)   # 支点から打点(弦の下面の上)までの距離
        self.strike_r = r
        s = self.log.update(self.t, d, abs(self._hammer_prev[1]) * r, abs(om) * r, self.dt)
        if s is not None and self.p3:
            s.jack_at_strike = self.on_jack
            s.free_t, s.free_gap = self._last_on if self.on_jack else self.free
        self.new_check = None
        if self.p4a:
            self._update_check(om, -d)
        self.new_strike = s              # P6: このステップの打弦(event_sample が渡す)
        self.new_damper = None
        if self.p5:
            kind = self.damper.after_step(self.t)
            if kind is not None:
                v = self.damper.speed_prev if kind == "touch" else self.damper.head_speed()
                e = DamperEvent(self.t, kind, self.key.front_dip(), -d, v)
                self.damper.log.events.append(e)
                self.new_damper = e
        if self._sleep_pending:
            self._sleep_pending = False
            self.asleep = True
        elif self.sleep_enabled:
            self._update_sleep()
        return s

    # ------------------------------------------------------------------ P0: 休止している鍵を眠らせる
    def _rail_moving(self) -> bool:
        if not self.p5:
            return False
        d = self.damper
        return d.rail_y != (d.dp.rail_up_y if d.pedal else d.dp.rail_rest_y)

    def _should_wake(self) -> bool:
        return self._f_req > 0 or self._rail_moving()

    def _wake_step(self) -> None:
        """押す力・ペダルで起こすステップ。Bullet は、起こしたステップではまだ物体を進めない(衝突形状が「眠っている島」のまま。
        試した: 物体・リンクごとに WAKE_UP を送っても同じ。次のステップから進む)。このステップで力を与えると、その分が失われる
        (押し始めの 1 ms ぶんの力が消え、3000 gf で打弦の後に弱い二度打ちが出た)。そこで、このステップは力を与えずに起こすだけにし、
        押す力は次のステップから、このステップで受け取った値から順に与える(1 ms 遅れるだけで、力の変え方は同じ)。
        ペダルのレールも、このステップは動かさない(次の apply_inputs で動き始める)。"""
        self.wake()
        self._f_delay = True
        self._f_prev = self._f_req
        self.key.set_front_force(0.0)
        self.n_wake_delay += 1

    def _update_sleep(self) -> None:
        """after_step の最後: 止まっているかを数え、SLEEP_STEPS 続いたら眠らせる。"""
        s = self._s
        rest = getattr(self, "rest_pose", None)
        still = (rest is not None and abs(s[0] - rest[0]) < SLEEP_NEAR and abs(s[8] - rest[3]) < SLEEP_NEAR
                 and self._f_req <= 0 and not self._f_delay and not self._rail_moving() and self.new_strike is None
                 and abs(s[1]) < SLEEP_OMEGA and abs(s[3]) < SLEEP_OMEGA and abs(s[5]) < SLEEP_OMEGA
                 and abs(s[7]) < SLEEP_OMEGA and abs(s[9]) < SLEEP_OMEGA and abs(s[11]) < SLEEP_OMEGA)
        self._still = self._still + 1 if still else 0
        if self._still >= SLEEP_STEPS:
            self._sleep()

    def _bodies(self) -> list[int]:
        return [self.key.body, self.whippen, self.hammer] + ([self.damper.body] if self.p5 else [])

    def _wake_links(self) -> list[tuple[int, list[int]]]:
        """(物体, 起こすリンクの番号)。-1 = 物体そのもの。衝突形状があるのは 鍵 0、ウィペン 0〜2、ハンマー 0。"""
        out = [(self.key.body, [-1, KEY_LINK]), (self.whippen, [-1] + list(self._w_joints if self.p3 else [LINK])),
               (self.hammer, [-1, LINK])]
        if self.p5:
            out.append((self.damper.body, [-1]))
        return out

    def _sleep(self) -> None:
        """Bullet の sleep にする。物体ごとに「眠ってよい」+「眠る」(1 回の呼び出しで両方。値はビットの組)。
        なぜ自分で決めるか: Bullet の自動の sleep(ENABLE_SLEEPING のまま)は、角速度 約 0.1 rad/s 未満が 2 秒続くと眠らせる。
          ゆっくり押す(2 mm/s)ときも眠ってしまい、押す力を変えても起きない。ふだんは DISABLE_SLEEPING(既定)にしておき、
          眠らせるときだけ許す。"""
        self._sample_asleep = None
        # 角速度を 0 にしてから眠らせる: Bullet の sleep は、眠ったあとも残っていた速度でしばらく位置を進めた(ハンマーが 200 ms で
        #   0.03 mrad ずれた。力は 0 のまま)。止まりかけ(SLEEP_OMEGA 未満)の速度を捨てるだけなので、姿勢はそのまま
        cid = self.cid
        kq, kw, thw, ww, thj, wj, thr, wr, th, om, dphi, dw = self._s
        p.resetJointState(self.key.body, KEY_LINK, kq, 0.0, physicsClientId=cid)
        p.resetJointState(self.whippen, LINK, thw, 0.0, physicsClientId=cid)
        if self.p3:
            p.resetJointState(self.whippen, JACK_LINK, thj, 0.0, physicsClientId=cid)
        if self.p4b:
            p.resetJointState(self.whippen, REP_LINK, thr, 0.0, physicsClientId=cid)
        p.resetJointState(self.hammer, LINK, th, 0.0, physicsClientId=cid)
        if self.p5:
            p.resetJointState(self.damper.body, DAMPER_LINK, dphi, 0.0, physicsClientId=cid)
        self._s = (kq, 0.0, thw, 0.0, thj, 0.0, thr, 0.0, th, 0.0, dphi, 0.0)
        for b in self._bodies():
            p.changeDynamics(b, -1, activationState=p.ACTIVATION_STATE_ENABLE_SLEEPING | p.ACTIVATION_STATE_SLEEP,
                             physicsClientId=cid)
        # Bullet は、眠らせた直後の 1 ステップはまだ進める(力を与えないと、その 1 ステップだけ重力で落ちた: ハンマーが 0.03 mrad)。
        #   そこで、次の 1 ステップは今までどおり力を与えて進め、そのあと(after_step)から眠っている扱いにする
        self._sleep_pending = True
        self._still = 0
        self.n_sleep += 1

    def wake(self) -> None:
        """起こす(押す・ペダル・休止へ戻すとき)。自動の sleep は再び禁止する。"""
        if not (self.asleep or self._sleep_pending):
            return
        self._sleep_pending = False
        # 物体(-1)だけでなく、衝突形状のあるリンクごとにも起こす。物体だけだと、リンクの衝突形状が「眠っている島」のまま残り、
        #   起こした最初のステップが進まなかった(押し始めが 1 ms 遅れた)
        for b, links in self._wake_links():
            for link in links:
                p.changeDynamics(b, link, activationState=p.ACTIVATION_STATE_WAKE_UP | p.ACTIVATION_STATE_DISABLE_SLEEPING,
                                 physicsClientId=self.cid)
        self.asleep = False
        self._still = 0
        self._sample_asleep = None

    def event_sample(self) -> "PianoSample":
        """P6: イベント層(src/events/piano_events.py)に渡す、このステップの値(after_step の後に呼ぶ)。
        イベント層は物理を import しないので、必要な値だけをここでまとめる。ジャックの角度は、ナックルに触れているときだけ使う。
        P0: 関節の状態は after_step で読んだもの(state)を使う。"""
        if self.asleep and self._sample_asleep is not None:
            return self._sample_asleep   # 眠っている間は同じ値(打弦などは None)
        s = self.state()
        jd = math.degrees(self.rest_pose[2] - s[4]) if self.p3 and self.on_jack else None
        dmp = self.damper
        smp = PianoSample(self.new_strike, self.on_jack, jd, self.key.felt_fields_at(s[0], s[1]),
                          None if dmp is None else dmp.head_pen, dmp is not None and dmp.stop_force > 0,
                          self.new_check)
        if self.asleep:
            self._sample_asleep = smp
        return smp

    def pose_angles(self) -> tuple:
        """P0: 描画に渡す関節の角度(P6 の 1 鍵の GUI〔C2 で削除〕の joint_angles と同じ並び: 鍵、ウィペン、ジャック、ハンマー、レバー、ダンパー、
        リフトレールの高さ)。読み出し済みの状態から(呼び出しなし)。"""
        s = self.state()
        return (s[0], s[2], s[4], s[8], s[6], s[10], self.damper.rail_offset() if self.p5 else 0.0)

    def _update_check(self, om: float, gap: float) -> None:
        """P4a: 最後の打弦のあと(弦から離れたあと)、バックチェックに触れた・捕まったを記録する。
        check_force は、このステップの力を計算したときの値(stepSimulation の前の姿勢)。"""
        if not self.log.strikes:
            return
        s = self.log.strikes[-1]
        if s.t_leave is None or s.check_gap is not None:
            return
        if self.check_force > 0:
            if s.check_touch_gap is None:
                s.check_touch_gap, s.check_touch_t = gap, self.t
            if abs(om) < CHECK_OMEGA:
                self._check_still += 1
                if self._check_still == 1:
                    self._check_first = (gap, self.t)
                if self._check_still >= CHECK_STEPS:
                    s.check_gap, s.check_t = self._check_first
                    self.new_check = s
                return
        self._check_still = 0

    def step(self) -> Strike | None:
        self.apply_inputs()
        p.stepSimulation(physicsClientId=self.cid)
        return self.after_step()

    # ------------------------------------------------------------------ 休止
    def reset_to_rest(self) -> None:
        self.wake()                      # P0: 眠っていたら起こしてから戻す
        self._f_delay = False
        tk, tw, tj, th = self.rest_pose
        cid = self.cid
        p.resetJointState(self.key.body, KEY_LINK, tk, 0.0, physicsClientId=cid)
        p.resetJointState(self.whippen, LINK, tw, 0.0, physicsClientId=cid)
        if self.p3:
            p.resetJointState(self.whippen, JACK_LINK, tj, 0.0, physicsClientId=cid)
        if self.p4b:
            p.resetJointState(self.whippen, REP_LINK, self.rep_rest, 0.0, physicsClientId=cid)
        p.resetJointState(self.hammer, LINK, th, 0.0, physicsClientId=cid)
        if self.p5:
            self.damper.reset()
        self._s = None                   # P0: 状態を変えたので、次に使うときに読み直す
        self.log.in_contact = False
        self.on_jack = True
        self._last_on = (None, None)
        self.free = (None, None)
        self._check_still = 0
        self.check_force = self.check_friction = 0.0
        self._bc_u = 0.0

    def settle(self, seconds: float = 0.3) -> None:
        """力 0 で少し進め、バックレールの予圧を直し(鍵が休止の角度で釣り合うように)、落ち着いた姿勢を休止として覚える。
        P0: この間は眠らせない(落ち着ききる前の姿勢を休止として覚えないように)。"""
        n = int(seconds / self.dt)
        self.set_front_force(0.0)
        enabled, self.sleep_enabled = self.sleep_enabled, False
        try:
            self._settle_steps(n)
        finally:
            self.sleep_enabled = enabled

    def _settle_steps(self, n: int) -> None:
        for _ in range(n):
            self.step()
        self.key.calibrate_back_felt(self.key.joint_state()[0])
        self.reset_to_rest()
        for _ in range(n):
            self.step()
        self.rest_pose = (self.key.joint_state()[0], self.whippen_state()[0], self.jack_state()[0],
                          self.hammer_state()[0])
        if self.p4b:
            self.rep_rest = self.rep_state()[0]
        if self.p5:
            self.damper.rest_phi = self.damper.state()[0]   # ペダルを離した状態で(settle はペダルを離して呼ぶ)
        self.reset_to_rest()
        self.log = StrikeLog()
        if self.p5:
            self.damper.log = DamperLog()   # settle の間の離れた・触れた(角度 0 から落ち着くまで)は捨てる
        self.t = 0.0

    # ------------------------------------------------------------------ 測定用
    def head_gap(self) -> float:
        """ハンマーの頭と弦のすき間 [m](負 = 食い込み)。"""
        th, om = self.hammer_state()
        return -self.head_pen(th, om)[0]

    def contact_force(self, a: int, b: int, link_a: int, link_b: int) -> float:
        cps = p.getContactPoints(a, b, link_a, link_b, physicsClientId=self.cid)
        return sum(c[9] for c in cps)

    def rep_state(self) -> tuple[float, float]:
        """P4b: レバーの角度(ウィペンから)と角速度。"""
        pos, vel, _, _ = p.getJointState(self.whippen, REP_LINK, physicsClientId=self.cid)
        return pos, vel

    def rep_rot_deg(self) -> float:
        """P4b: 休止からのレバーの回転 [deg](前が下がる向き = 論文の時計回り = 正)。"""
        return math.degrees(self.rep_rest - self.rep_state()[0]) if self.p4b else 0.0

    def rep_knuckle_force(self) -> float:
        """P4b: レバー → ナックルの法線力 [N]。"""
        return self.contact_force(self.whippen, self.hammer, REP_LINK, LINK) if self.p4b else 0.0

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

    def backcheck_gap(self) -> float:
        """P4a: ハンマーの尾とバックチェックの面のすき間 [m](負 = 食い込み)。"""
        return self.ap.kin.backcheck_gap(-self.key.joint_state()[0], self.hammer_state()[0], self.ap.bc_shift)

    def jack_limit_deg(self) -> float:
        """ジャックの予備の可動範囲(外れる側)の端を、jack_rot_deg と同じ測り方で [deg]。"""
        return math.degrees(self.rest_pose[2] - (self.ap.setup.rest.thj - 0.35))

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
        if self.rep_knuckle_force() > 1e-4:
            out.append("rep")
        if self.check_force > 1e-4:
            out.append("backcheck")
        return "+".join(out) or "free"


def build_action(cid: int, time_step: float | None = None, stage: str = "p4b",
                 visuals: bool = True) -> tuple[PianoAction, ActionParams]:
    """鍵 + アクション + 弦を組み立てる。描画と物理のプロセスで同じものを作る。
    P0: visuals=False は物理のプロセス用(見た目だけの部品を作らない。動きは同じ。描画は visuals=True で組む)。"""
    ap, _ = load_action(time_step=time_step, stage=stage)
    return PianoAction(ap, cid, visuals=visuals), ap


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


# ====================================================================== P4a: バックチェックの位置の合わせ(調整 7)
def press_hold(act: PianoAction, force: float, hold: float, ramp: float) -> list[Strike]:
    """休止から力 force [N] で押して hold [s] 保持する(離さない)。この間の打弦を返す。"""
    n0 = len(act.log.strikes)
    for i in range(int(round(hold / act.dt))):
        act.set_front_force(force * min(1.0, (i + 1) * act.dt / ramp))
        act.step()
    return act.log.strikes[n0:]


def regulate_backcheck_sim(ap: ActionParams, tol: float = 0.1e-3, max_iter: int = 8) -> ActionParams:
    """中くらいの力(key.yaml の input.press_force)で押したときの捕まった位置(ハンマーと弦の距離)が regulation.check_gap に
    なるよう、バックチェックの面を法線の向きに動かす(論文 2.3 節の調整 7「針金を曲げる」)。

    剛体の幾何の値(鍵が最下点で、尾がちょうど面に触れる)から始め、測った位置との差から割線法で直す。
    幾何では面を 1 mm ハンマーの側へ動かすと、捕まる位置は 約 5 mm 弦に近くなる(高い位置で捕まる)→ 最初の傾き −5。
    注: 捕まる位置は、当たったときの付着・滑り(摩擦)の起き方で ±0.5 mm ほど不連続に変わり、shift について滑らかでない。
    割線法は収束しきらないことがあるので、試した中で目標に一番近いものを使う(許容 0.1 mm。届かなければ要約に出る)。"""
    target = ap.geo.check_gap
    pk = ap.pk
    # P4b は action.yaml の regulation.check_press_force_p4b の力で合わせる(説明はそこ)
    force = ap.spec["regulation"]["check_press_force_p4b"] if ap.repetition else pk.press_force
    hist: list[tuple[float, float]] = []

    def measure(shift: float) -> float:
        cid = p.connect(p.DIRECT)
        try:
            act = PianoAction(replace(ap, bc_shift=shift), cid)
            act.settle()
            ss = press_hold(act, force, hold=0.4, ramp=pk.press_ramp)
            if not ss or ss[0].check_gap is None:
                raise RuntimeError(f"バックチェックの合わせ: shift {shift * 1e3:+.3f} mm で捕まらない")
            return ss[0].check_gap
        finally:
            p.disconnect(cid)

    x = ap.bc_shift_geo
    for _ in range(max_iter):
        g = measure(x)
        hist.append((x, g))
        if abs(g - target) < tol:
            break
        if len(hist) == 1:
            slope = -5.0
        else:
            (x0, g0), (x1, g1) = hist[-2], hist[-1]
            slope = (g1 - g0) / (x1 - x0) if x1 != x0 else -5.0
        x = x + (target - g) / slope
    best = min(hist, key=lambda h: abs(h[1] - target))
    return replace(ap, bc_shift=best[0], check_sim=best[1], check_iters=tuple(hist))


# ====================================================================== P4b: ドロップスクリューの高さの合わせ(調整 6)
def regulate_drop_sim(ap: ActionParams, tol: float = 0.05e-3, max_iter: int = 6, settle_s: float = 0.3) -> ActionParams:
    """ごくゆっくり(2 mm/s)押して最下点で止めたとき(ジャックは外れ、ハンマーはレバーに載る)のハンマーと弦の距離が
    regulation.drop になるよう、ドロップスクリューの高さを合わせる(論文 2.3 節の調整 6)。
    剛体の幾何の値から始め、割線法で直す。最初の傾き: スクリューを 1 mm 上げると、レバーの上面(腕 約 37 mm、スクリューは 約 56 mm)が
    約 0.66 mm 上がり、ハンマーの頭(腕の比 約 7)は 約 4.5 mm 弦に近く載る(幾何からの見積もり)→ −4.5。"""
    target = ap.geo.drop
    hist: list[tuple[float, float]] = []

    def measure(y: float) -> float:
        cid = p.connect(p.DIRECT)
        try:
            act = PianoAction(replace(ap, drop_screw_y=y), cid)
            act.settle()
            slow_press(act, record_every=10 ** 9)
            hold_at(act, act.key.front_dip(), settle_s)   # 最下点で止めたまま落ち着かせる
            return act.head_gap()
        finally:
            p.disconnect(cid)

    y = ap.drop_screw_y_geo
    for _ in range(max_iter):
        g = measure(y)
        hist.append((y, g))
        if abs(g - target) < tol:
            break
        if len(hist) == 1:
            slope = -4.5
        else:
            (y0, g0), (y1, g1) = hist[-2], hist[-1]
            slope = (g1 - g0) / (y1 - y0) if y1 != y0 else -4.5
        y = y + (target - g) / slope
    best = min(hist, key=lambda h: abs(h[1] - target))
    return replace(ap, drop_screw_y=best[0], drop_sim=best[1], drop_iters=tuple(hist))


def hold_at(act: PianoAction, dip: float, seconds: float) -> None:
    """前端を沈み dip に指のばねで保つ(slow_press と同じ指)。"""
    for _ in range(int(seconds / act.dt)):
        f = max(0.0, FINGER_K * (dip - act.key.front_dip()) - FINGER_C * act.key.front_speed())
        act.set_front_force(f)
        act.step()
