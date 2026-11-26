"""P2〜P4b: ピアノのアクションの 2 次元の幾何(Hirschkorn 2004 付録 A)。PyBullet は使わない。

ここでは論文の座標のまま計算する: X = 手前が正、Y = 上が正、角度は反時計回りが正。
  鍵の角度 θk(前端が上がる向きが正 = 論文の向き)。PyBullet の鍵の関節の角度は −θk(前端が下がる向きが正。P1 と同じ)。
  ウィペン θw、ハンマー θh は地面から、ジャック θj はウィペンから測る(論文の図 2.3)。PyBullet の関節の角度と同じ値。

なぜ PyBullet と別に幾何を解くか:
  ・論文の表には休止時の角度がない。接触の幾何(どこが何に載っているか)から休止の姿勢を決める必要がある
  ・調整(キャプスタンの高さ、P2 の仮の沈み、P3 のレットオフボタンの高さ)と、鉛の逆算(静的な釣り合い)を、
    シミュレーションを回さずに求めたい(P3 のボタンは、ここで求めた値を action.py がシミュレーションで仕上げる)
  ・PyBullet で組んだ結果をこの計算と比べて、組み立ての間違い(点の取り違えなど)に気づける
接触の硬さ(フェルトの縮み)はここでは無視する(剛体どうしがちょうど接する位置)。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from ..key import PROJECT_ROOT
from ..units import load_spec

KEY_SPEC = PROJECT_ROOT / "spec" / "piano" / "key.yaml"
ACTION_SPEC = PROJECT_ROOT / "spec" / "piano" / "action.yaml"


def rot(t: float) -> np.ndarray:
    c, s = math.cos(t), math.sin(t)
    return np.array([[c, -s], [s, c]])


def rot_d(t: float) -> np.ndarray:
    """d rot(t) / dt"""
    c, s = math.cos(t), math.sin(t)
    return np.array([[-s, -c], [c, -s]])


def v2(x) -> np.ndarray:
    return np.asarray(x, dtype=float)


def line_circle_gap(p: np.ndarray, n: np.ndarray, origin: np.ndarray, th: float, c: np.ndarray, r: float) -> float:
    """部品の上の線(点 p、外向きの単位法線 n。部品の座標)と、地面の円(中心 c、半径 r)のすき間 [m]。負 = 食い込み。"""
    pw = origin + rot(th) @ p
    nw = rot(th) @ (n / np.linalg.norm(n))
    return float(np.dot(c - pw, nw) - r)


@dataclass(frozen=True)
class Body2D:
    """1 つの部品の質量の性質(部品の座標、SI)。"""
    mass: float
    com: np.ndarray
    inertia_cm: float   # 重心まわり [kg·m²]

    def inertia_about(self, point: np.ndarray) -> float:
        d = self.com - point
        return self.inertia_cm + self.mass * float(d @ d)


@dataclass(frozen=True)
class ActionGeometry:
    """論文の値(SI、論文の座標)。仕様書から作る。"""
    # 鍵
    key: Body2D
    key_front: np.ndarray        # Pk2 力を加える点
    capstan: np.ndarray          # Pk3(調整前)
    capstan_r: float
    front_felt_c: np.ndarray     # Pg4(フェルトの円。X がフェルトの腕)
    front_felt_r: float
    back_rail_c: np.ndarray      # Pg5
    back_rail_r: float
    back_line_p: np.ndarray      # Pk5
    back_line_n: np.ndarray
    # 地面
    whippen_pivot: np.ndarray    # Pg2
    hammer_pivot: np.ndarray     # Pg3
    string_y: float              # Pg9 の Y(弦の下面の高さ。水平の線)
    string_x: float
    rest_c: np.ndarray           # Pg8
    rest_r: float
    # ウィペン
    whippen: Body2D
    jack_pivot: np.ndarray       # Pw2
    heel_c: np.ndarray           # Pw5
    heel_r: float
    jack_stop_p: np.ndarray      # Pw4
    jack_stop_n: np.ndarray
    # ジャック
    jack: Body2D
    jack_corner_c: np.ndarray    # Pj2
    jack_corner_r: float
    jack_right_x: float          # Pj5
    jack_pad_c: np.ndarray       # Pj4
    jack_pad_r: float
    jack_toe_c: np.ndarray       # Pj3
    jack_toe_r: float
    jack_spring: float           # ジャックのばね(一定トルク、論文の反時計回りが正)[N·m](A.4 節)
    jack_friction: float         # ジャックの関節の動摩擦トルク [N·m](表 A.9)
    button_p: np.ndarray         # Pg6(レットオフボタンの下面の線。Y は論文の値。P3 はコードが調整する)
    # ハンマー
    hammer: Body2D
    knuckle_c: np.ndarray        # Ph2
    knuckle_r: float
    strike_c: np.ndarray         # Ph4
    strike_r: float
    shank_p: np.ndarray          # Ph5
    shank_n: np.ndarray
    # 摩擦(動摩擦トルク)
    key_friction: float
    whippen_friction: float
    hammer_friction: float
    mu_capstan: float            # 接触の動摩擦係数(表 A.8 接触 1)
    mu_knuckle: float            # (表 A.8 接触 7)
    # 調整
    blow_distance: float
    letoff: float
    lead_c: np.ndarray
    target_dw: float
    gravity: float
    # P4a: バックチェック(鍵の線 Pk6)とハンマーの尾(円 Ph3)。表 A.3・A.7
    backcheck_p: np.ndarray = None     # Pk6(鍵の座標。調整前)
    backcheck_n: np.ndarray = None     # Pk6 の単位法線(鍵の座標。ハンマーの側 = 手前・上を向く)
    tail_c: np.ndarray = None          # Ph3(ハンマーの座標)
    tail_r: float = 0.0
    check_gap: float = 0.0             # 調整 7: 中くらいの打鍵で捕まる、ハンマーと弦の距離 [m]
    # P4b: レペティションレバー(表 A.1・A.4・A.6、A.4 節)と、ドロップスクリュー(表 A.2 Pg7)
    rep: Body2D = None                 # 質量の性質(レバーの座標 = 原点 Pw3)
    rep_pivot: np.ndarray = None       # Pw3(ウィペンの座標)
    rep_pad_line_p: np.ndarray = None  # Pw6(ウィペンの線。法線 (0, 1) = 上向き。レバーの後ろのパッド Pr3 が載る)
    rep_pad_c: np.ndarray = None       # Pr3(レバーの円)
    rep_pad_r: float = 0.0
    rep_top_c: np.ndarray = None       # Pr2(複合形: 円弧 1.300〜1.571 rad + 両端から延びる接線。ナックルが載る)
    rep_top_r: float = 0.0
    rep_top_arc: tuple = (0.0, 0.0)    # 円弧の始まりと終わりの角度 [rad](+X から反時計回り)
    rep_jack_c: np.ndarray = None      # Pr4(レバーの円。ジャックの右の側面 Pj5 が当たる)
    rep_jack_r: float = 0.0
    rep_screw_p: np.ndarray = None     # Pr5(レバーの線。ドロップスクリュー Pg7 が当たる)
    rep_screw_n: np.ndarray = None
    drop_screw_c: np.ndarray = None    # Pg7(地面の円。Y は論文の値。コードが調整 6 で合わせる)
    drop_screw_r: float = 0.0
    rep_spring_k: float = 0.0          # 式 (A.3) T = −k·(θr − θ0) [N·m/rad]
    rep_spring_free: float = 0.0       # θ0 [rad]
    rep_friction: float = 0.0          # 関節の動摩擦トルク [N·m](表 A.9)
    drop: float = 0.0                  # 調整 6: レバーに載ったハンマーと弦の距離 [m]
    rep_below: float = 0.0             # 調整 4: 休止でレバーの上面をナックルより下げる量 [m](action.yaml の説明)


def load_geometry(key_spec: str | Path = KEY_SPEC, action_spec: str | Path = ACTION_SPEC) -> ActionGeometry:
    k, _ = load_spec(key_spec)
    a, _ = load_spec(action_spec)
    kk, cap, fr, br = k["key"], k["capstan"], k["front_rail"], k["back_rail"]
    g, w, j, h, reg = a["ground"], a["whippen"], a["jack"], a["hammer"], a["regulation"]
    down = v2([0.0, -1.0])
    return ActionGeometry(
        key=Body2D(kk["mass"], v2(kk["com"]), kk["inertia_cm"]),
        key_front=v2(kk["front_point"]), capstan=v2(cap["center"]), capstan_r=cap["radius"],
        front_felt_c=v2(fr["center"]), front_felt_r=fr["radius"], back_rail_c=v2(br["center"]), back_rail_r=br["radius"],
        back_line_p=v2(br["key_line_point"]), back_line_n=v2(br["key_line_normal"]),
        whippen_pivot=v2(g["whippen_pivot"]), hammer_pivot=v2(g["hammer_pivot"]),
        string_y=g["string_point"][1], string_x=g["string_point"][0],
        rest_c=v2(g["hammer_rest_center"]), rest_r=g["hammer_rest_radius"],
        whippen=Body2D(w["mass"], v2(w["com"]), w["inertia_cm"]), jack_pivot=v2(w["jack_pivot"]),
        heel_c=v2(w["heel_center"]), heel_r=w["heel_radius"],
        jack_stop_p=v2(w["jack_stop_point"]), jack_stop_n=v2(w["jack_stop_normal"]),
        jack=Body2D(j["mass"], v2(j["com"]), j["inertia_cm"]),
        jack_corner_c=v2(j["top_corner_center"]), jack_corner_r=j["top_corner_radius"],
        jack_right_x=j["right_side_x"], jack_pad_c=v2(j["rest_pad_center"]), jack_pad_r=j["rest_pad_radius"],
        jack_toe_c=v2(j["toe_center"]), jack_toe_r=j["toe_radius"],
        jack_spring=j["spring_torque"], jack_friction=j["friction_torque"], button_p=v2(g["letoff_button"]),
        hammer=Body2D(h["mass"], v2(h["com"]), h["inertia_cm"]),
        knuckle_c=v2(h["knuckle_center"]), knuckle_r=h["knuckle_radius"],
        strike_c=v2(h["strike_center"]), strike_r=h["strike_radius"],
        shank_p=v2(h["shank_bottom_point"]), shank_n=down,
        key_friction=a["key_friction"]["torque"], whippen_friction=w["friction_torque"],
        hammer_friction=h["friction_torque"],
        mu_capstan=a["contacts"]["capstan_heel"]["lateral_friction"],
        mu_knuckle=a["contacts"]["knuckle_jack"]["lateral_friction"],
        blow_distance=reg["blow_distance"], letoff=reg["letoff"],
        lead_c=v2(a["lead"]["center"]), target_dw=a["lead"]["target_down_weight"],
        gravity=abs(k["sim"]["gravity"]),
        backcheck_p=v2(a["backcheck"]["point"]), backcheck_n=v2(a["backcheck"]["normal"]) / np.linalg.norm(a["backcheck"]["normal"]),
        tail_c=v2(h["tail_center"]), tail_r=h["tail_radius"], check_gap=reg["check_gap"],
        **_rep_fields(a),
    )


def _rep_fields(a: dict) -> dict:
    """P4b の値(仕様書に repetition がなければ空。P2〜P4a の仕様書でも読めるように)。"""
    r = a.get("repetition")
    if r is None:
        return {}
    return dict(
        rep=Body2D(r["mass"], v2(r["com"]), r["inertia_cm"]), rep_pivot=v2(a["whippen"]["repetition_pivot"]),
        rep_pad_line_p=v2(a["whippen"]["rep_pad_point"]), rep_pad_c=v2(r["pad_center"]), rep_pad_r=r["pad_radius"],
        rep_top_c=v2(r["top_center"]), rep_top_r=r["top_radius"], rep_top_arc=tuple(r["top_arc"]),
        rep_jack_c=v2(r["jack_stop_center"]), rep_jack_r=r["jack_stop_radius"],
        rep_screw_p=v2(r["screw_point"]), rep_screw_n=v2(r["screw_normal"]) / np.linalg.norm(r["screw_normal"]),
        drop_screw_c=v2(a["ground"]["drop_screw_center"]), drop_screw_r=a["ground"]["drop_screw_radius"],
        rep_spring_k=r["spring_stiffness"], rep_spring_free=r["spring_free_angle"], rep_friction=r["friction_torque"],
        drop=a["regulation"]["drop"],
        rep_below=a["regulation"].get("rep_below_knuckle", 0.0),
    )


# ====================================================================== 姿勢
@dataclass(frozen=True)
class Pose:
    """アクションの姿勢(論文の角度)。"""
    thk: float      # 鍵(前端が上がる向きが正)
    thw: float      # ウィペン
    thj: float      # ジャック(ウィペンから)
    thh: float      # ハンマー
    capstan_dy: float = 0.0   # キャプスタンの高さの調整量(鍵の座標の Y 方向)[m]


class Kinematics:
    """接触をたどって姿勢を求める(ジャックはウィペンに固定 = P2)。"""

    def __init__(self, geo: ActionGeometry):
        self.g = geo
        self.rep_rest: float | None = None   # P4b: 休止のレバーの角度(setup_action が決める。None = レバーなし)
        self.thk_rest = self._key_rest_angle()
        self.thj_rest = self._jack_rest_angle()

    # ---------------------------------------------------------------- 個々の接触
    def _key_rest_angle(self) -> float:
        """鍵の後端の下面の線(Pk5)がバックレールの円(Pg5)に接する角度。前端が上がる(θk > 0)。"""
        g = self.g
        return brentq(lambda t: line_circle_gap(g.back_line_p, g.back_line_n, np.zeros(2), t, g.back_rail_c,
                                                g.back_rail_r), -0.2, 0.2)

    def _jack_rest_angle(self) -> float:
        """ジャックの休みのパッド(Pj4)が、ウィペンの止め(Pw4 の線)に接する角度(ウィペンから測る)。"""
        g = self.g
        n = g.jack_stop_n / np.linalg.norm(g.jack_stop_n)

        def gap(tj):
            c = g.jack_pivot + rot(tj) @ g.jack_pad_c   # ウィペンの座標
            return float(np.dot(c - g.jack_stop_p, n) - g.jack_pad_r)
        return brentq(gap, -0.6, 0.6)

    def capstan_center(self, thk: float, dy: float = 0.0) -> np.ndarray:
        return rot(thk) @ (self.g.capstan + np.array([0.0, dy]))

    def whippen_angle(self, thk: float, dy: float = 0.0) -> float:
        """キャプスタン(円)とヒール(円)が接する θw。"""
        g = self.g
        c = self.capstan_center(thk, dy)
        return brentq(lambda tw: float(np.linalg.norm(g.whippen_pivot + rot(tw) @ g.heel_c - c)) - (g.capstan_r + g.heel_r),
                      -0.4, 0.4)

    def jack_frame(self, thw: float, thj: float | None = None) -> tuple[np.ndarray, float]:
        """ジャックの原点(地面の座標)と、地面から見たジャックの角度。"""
        thj = self.thj_rest if thj is None else thj
        return self.g.whippen_pivot + rot(thw) @ self.g.jack_pivot, thw + thj

    def _jack_top_distance(self, q: np.ndarray) -> float:
        """ジャックの上の複合形(Pj2: 円弧 90°〜180° + 上面の線 + 左の側面の線)から点 q(ジャックの座標)までの距離。"""
        cx, cy = self.g.jack_corner_c
        r = self.g.jack_corner_r
        if q[0] >= cx:
            return float(q[1] - (cy + r))       # 上面
        if q[1] <= cy:
            return float((cx - r) - q[0])       # 左の側面
        return float(math.hypot(q[0] - cx, q[1] - cy) - r)

    def knuckle_in_jack(self, thh: float, thw: float, thj: float | None = None) -> np.ndarray:
        o, a = self.jack_frame(thw, thj)
        k = self.g.hammer_pivot + rot(thh) @ self.g.knuckle_c
        return rot(-a) @ (k - o)

    def knuckle_gap(self, thh: float, thw: float, thj: float | None = None) -> float:
        return self._jack_top_distance(self.knuckle_in_jack(thh, thw, thj)) - self.g.knuckle_r

    def hammer_angle(self, thw: float, thj: float | None = None) -> float:
        """ナックルがジャックの上に載る θh。"""
        # 範囲: 休止(約 0.29 rad)から弦に届く(約 −0.13 rad)まで + 余裕。広げすぎると、ナックルの中心がジャックの中に深く入り
        # 距離の式(外側の点用)が使えない範囲に入る
        return brentq(lambda th: self.knuckle_gap(th, thw, thj), -0.35, 0.6)

    def head_gap(self, thh: float) -> float:
        """ハンマーの頭(Ph4 の円)と弦の下面のすき間 [m]。負 = 食い込み。"""
        g = self.g
        c = g.hammer_pivot + rot(thh) @ g.strike_c
        return g.string_y - (float(c[1]) + g.strike_r)

    def rest_gap(self, thh: float) -> float:
        """シャンクの下面(Ph5 の線)とハンマーの休み(Pg8 の円)のすき間 [m]。"""
        g = self.g
        return line_circle_gap(g.shank_p, g.shank_n, g.hammer_pivot, thh, g.rest_c, g.rest_r)

    def front_y(self, thk: float) -> float:
        """鍵の前端(Pk2)の高さ [m]。"""
        return float((rot(thk) @ self.g.key_front)[1])

    def dip(self, thk: float) -> float:
        """休止からの前端の沈み [m]。"""
        return self.front_y(self.thk_rest) - self.front_y(thk)

    def thk_at_dip(self, dip: float) -> float:
        """前端の沈みが dip になる θk。"""
        return brentq(lambda t: self.dip(t) - dip, self.thk_rest - 0.2, self.thk_rest + 0.05)

    # ---------------------------------------------------------------- P3: ジャックのつま先とレットオフボタン
    def toe_top(self, thw: float, thj: float) -> float:
        """ジャックのつま先(Pj3 の円)の上端の高さ Y [m](地面の座標)。ボタンの下面がこの高さになると触れる。"""
        o, a = self.jack_frame(thw, thj)
        return float((o + rot(a) @ self.g.jack_toe_c)[1]) + self.g.jack_toe_r

    def quasi_static(self, thk: float, dy: float, button_y: float) -> Pose:
        """ごくゆっくり押したときの姿勢(剛体、摩擦なし)。つま先がボタンに届くまでジャックは休止の角度、
        届いたら「つま先の上端 = ボタンの下面」になるようジャックが回る(論文の時計回り = 頭が手前へ)。
        ハンマーはナックルがジャックの上(上面・角の丸み・左の側面)に載る角度。"""
        thw = self.whippen_angle(thk, dy)
        thj = self.thj_rest
        if self.toe_top(thw, thj) > button_y:
            thj = brentq(lambda tj: self.toe_top(thw, tj) - button_y, thj - 0.3, thj)
        return Pose(thk, thw, thj, self.hammer_angle(thw, thj), dy)

    def static_letoff(self, dy: float, button_y: float, bottom_dip: float, n: int = 400) -> tuple[float, float]:
        """ごくゆっくり押して鍵の沈みが bottom_dip に届くまでの、ハンマーと弦の距離の最小値 [m] と、そのときの沈み [m]。

        ナックルはジャックの角の丸み(半径 1 mm)を回り込みながら下がるので、「外れる瞬間」は角度ではなく
        「ハンマーが弦に一番近づいたところ」で決める(その先は、鍵を沈めてもハンマーが下がる)。"""
        tb = self.thk_at_dip(bottom_dip)
        best = (math.inf, 0.0)
        for t in np.linspace(self.thk_rest, tb, n):
            try:
                gap = self.head_gap(self.quasi_static(float(t), dy, button_y).thh)
            except ValueError:   # ナックルがジャックの左の側面より下へ落ちた(もう載っていない)。この先は見ない
                break
            if gap < best[0]:
                best = (gap, self.dip(float(t)))
        return best

    def regulate_button(self, dy: float, letoff: float, bottom_dip: float) -> float:
        """静的なレットオフが letoff になるボタンの下面の高さ Y [m](論文 2.3 節の調整 5)。剛体の計算(フェルトの縮みなし)。"""
        ps = self.pose(self.thk_rest, dy)
        y0 = self.toe_top(ps.thw, ps.thj)   # 休止のつま先の上端(これより下には置けない)
        # ボタンを高くするほど遅く外れる(レットオフが小さくなる)。上限 = 鍵の最下点でもまだ外れない高さの目安
        return brentq(lambda y: self.static_letoff(dy, y, bottom_dip, n=200)[0] - letoff, y0 + 0.004, y0 + 0.010)

    # ---------------------------------------------------------------- P4a: バックチェック
    def backcheck_line(self, thk: float, shift: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        """バックチェックの面(線)の点と単位法線(地面の座標)。shift = 法線の向きに面を動かす量 [m](調整 7 = 針金を曲げる)。"""
        g = self.g
        return rot(thk) @ (g.backcheck_p + shift * g.backcheck_n), rot(thk) @ g.backcheck_n

    def backcheck_gap(self, thk: float, thh: float, shift: float = 0.0) -> float:
        """ハンマーの尾の円(Ph3)とバックチェックの面(Pk6 の線)のすき間 [m]。負 = 食い込み。"""
        g = self.g
        pt, n = self.backcheck_line(thk, shift)
        c = g.hammer_pivot + rot(thh) @ g.tail_c
        return float((c - pt) @ n) - g.tail_r

    def thh_at_head_gap(self, gap: float) -> float:
        """ハンマーと弦の距離が gap になるハンマーの角度。"""
        return brentq(lambda th: self.head_gap(th) - gap, -0.35, 0.6)

    def regulate_backcheck(self, check_gap: float, bottom_dip: float) -> float:
        """鍵が最下点(沈み bottom_dip)のとき、ハンマーと弦の距離 check_gap でハンマーの尾がちょうど面に触れる shift [m]
        (剛体。調整 7 の初期値。action.py がシミュレーションで仕上げる)。すき間は shift について 1 次(傾き −1)。"""
        return self.backcheck_gap(self.thk_at_dip(bottom_dip), self.thh_at_head_gap(check_gap), 0.0)

    # ---------------------------------------------------------------- P4b: レペティションレバー
    #   θr = レバーの角度(ウィペンから測る、反時計回りが正。論文の図 2.3)。反時計回り = レバーの前(+X)が上がる
    def rep_frame(self, thw: float, thr: float) -> tuple[np.ndarray, float]:
        """レバーの原点(地面の座標)と、地面から見たレバーの角度。"""
        return self.g.whippen_pivot + rot(thw) @ self.g.rep_pivot, thw + thr

    def rep_top_distance(self, q: np.ndarray) -> float:
        """レバーの上の複合形(Pr2: 円弧 + 両端の接線)から点 q(レバーの座標)までの符号付きの距離(外 = 正)。"""
        g = self.g
        d = q - g.rep_top_c
        a0, a1 = g.rep_top_arc
        ang = math.atan2(d[1], d[0])
        if a0 <= ang <= a1:
            return float(math.hypot(d[0], d[1]) - g.rep_top_r)
        a = a1 if ang > a1 else a0                      # 近い側の端の接線(端の法線 = その角度の向き)
        return float(d @ np.array([math.cos(a), math.sin(a)]) - g.rep_top_r)

    def rep_knuckle_gap(self, thr: float, thw: float, thh: float) -> float:
        """レバーの上面(Pr2)とナックル(Ph2)のすき間 [m]。負 = 食い込み。"""
        g = self.g
        o, a = self.rep_frame(thw, thr)
        q = rot(-a) @ (g.hammer_pivot + rot(thh) @ g.knuckle_c - o)
        return self.rep_top_distance(q) - g.knuckle_r

    def rep_pad_gap(self, thr: float, pad_y: float | None = None) -> float:
        """レバーの後ろのパッド(Pr3 の円)とウィペンの線(Pw6、上向き)のすき間 [m](ウィペンの座標)。pad_y = 線の Y(調整 4)。"""
        g = self.g
        y = g.rep_pad_line_p[1] if pad_y is None else pad_y
        return float((g.rep_pivot + rot(thr) @ g.rep_pad_c)[1] - y) - g.rep_pad_r

    def rep_jack_gap(self, thj: float, thr: float) -> float:
        """ジャックの右の側面(Pj5 の線、法線 +X)とレバーの円 Pr4 のすき間 [m](ウィペンの座標)。"""
        g = self.g
        c = g.rep_pivot + rot(thr) @ g.rep_jack_c
        q = rot(-thj) @ (c - g.jack_pivot)              # ジャックの座標
        return float(q[0] - g.jack_right_x) - g.rep_jack_r

    def drop_screw_gap(self, thw: float, thr: float, screw_y: float) -> float:
        """ドロップスクリュー(地面の円 Pg7、中心の Y = screw_y)とレバーの線 Pr5 のすき間 [m]。"""
        g = self.g
        o, a = self.rep_frame(thw, thr)
        p5, n5 = o + rot(a) @ g.rep_screw_p, rot(a) @ g.rep_screw_n
        return float((np.array([g.drop_screw_c[0], screw_y]) - p5) @ n5) - g.drop_screw_r

    def rep_angle_on_knuckle(self, thw: float, thh: float, gap: float = 0.0) -> float:
        """レバーの上面とナックルのすき間が gap になる θr(gap = 0 でちょうど触れる)。"""
        return brentq(lambda tr: self.rep_knuckle_gap(tr, thw, thh) - gap, -0.5, 1.2)

    def regulate_drop_screw(self, dy: float, drop: float, bottom_dip: float) -> tuple[float, float]:
        """調整 6(剛体): 鍵が最下点で、レバーに載ったハンマーと弦の距離が drop になるドロップスクリューの Y [m] と、そのときの θr。"""
        tb = self.thk_at_dip(bottom_dip)
        thw = self.whippen_angle(tb, dy)
        tr = self.rep_angle_on_knuckle(thw, self.thh_at_head_gap(drop))
        g = self.g
        return brentq(lambda y: self.drop_screw_gap(thw, tr, y), g.drop_screw_c[1] - 0.01, g.drop_screw_c[1] + 0.01), tr

    def drop_engage_dip(self, dy: float, thr_rest: float, screw_y: float) -> float:
        """ゆっくり押したとき、休止の θr のレバーがドロップスクリューに触れ始める前端の沈み [m]。"""
        f = lambda dip: self.drop_screw_gap(self.whippen_angle(self.thk_at_dip(dip), dy), thr_rest, screw_y)
        return brentq(f, 0.0, 0.012)

    # ---------------------------------------------------------------- 組み合わせ
    def pose(self, thk: float, dy: float = 0.0) -> Pose:
        thw = self.whippen_angle(thk, dy)
        return Pose(thk, thw, self.thj_rest, self.hammer_angle(thw), dy)

    def regulate_capstan(self) -> float:
        """休止時のハンマーと弦の距離が blow_distance になるキャプスタンの高さの調整量 dy [m](論文 2.3 節の調整 2)。"""
        t = self.thk_rest
        return brentq(lambda dy: self.head_gap(self.pose(t, dy).thh) - self.g.blow_distance, -0.0015, 0.0015)

    def thk_at_head_gap(self, gap: float, dy: float) -> float:
        """ジャックに乗ったハンマーと弦の距離が gap になる θk(P2 の仮の沈み)。"""
        t0 = self.thk_rest
        f = lambda t: self.head_gap(self.pose(t, dy).thh) - gap
        # 休止から沈める向き(θk を減らす)に、符号が変わるところまで粗く探す(探す範囲の外では接触の解が見つからない)
        lo = t0
        for _ in range(200):
            nxt = lo - 0.001
            try:
                if f(nxt) < 0:
                    return brentq(f, nxt, lo)
            except ValueError:
                break
            lo = nxt
        raise ValueError("ハンマーが弦に届く鍵の角度が見つからない")

    # ---------------------------------------------------------------- 静的な釣り合い
    def potential(self, thk: float, dy: float, lead_mass: float = 0.0) -> float:
        """重力の位置エネルギー [J](鍵 + 鉛 + ウィペン + ジャック + ハンマー。P4b はレバーも)。
        P4b: 休止の近くではレバーはパッドに載ったまま(θr = rep_rest)ウィペンと一緒に動く(ドロップスクリューに触れるのは沈み 約 7 mm)。"""
        g = self.g
        ps = self.pose(thk, dy)
        o, a = self.jack_frame(ps.thw, ps.thj)
        rep = 0.0
        if self.rep_rest is not None:
            ro, ra = self.rep_frame(ps.thw, self.rep_rest)
            rep = g.rep.mass * float((ro + rot(ra) @ g.rep.com)[1])
        y = (rep + g.key.mass * (rot(thk) @ g.key.com)[1]
             + lead_mass * (rot(thk) @ g.lead_c)[1]
             + g.whippen.mass * (g.whippen_pivot + rot(ps.thw) @ g.whippen.com)[1]
             + g.jack.mass * (o + rot(a) @ g.jack.com)[1]
             + g.hammer.mass * (g.hammer_pivot + rot(ps.thh) @ g.hammer.com)[1])
        return g.gravity * y

    def ratios(self, thk: float, dy: float, h: float = 1e-5) -> dict[str, float]:
        """押す向き(θk を減らす)に鍵を少し動かしたときの、各部の動きの比(数値微分)。"""
        a, b = self.pose(thk - h, dy), self.pose(thk + h, dy)
        return dict(
            dthw=(a.thw - b.thw) / (2 * h),          # ウィペンの回転 / 鍵の回転(正 = ウィペンが反時計回り = 前が上がる)
            dthh=(b.thh - a.thh) / (2 * h),          # ハンマーの回転(弦へ = 時計回り)/ 鍵の回転
            dfront=(self.front_y(thk + h) - self.front_y(thk - h)) / (2 * h),   # 前端が下がる量 / 鍵の回転
            dhead=(self.head_gap(b.thh) - self.head_gap(a.thh)) / (2 * h),       # 頭が弦へ近づく量 / 鍵の回転
        )

    def contact_friction(self, ps: Pose, r: dict[str, float]) -> dict[str, float]:
        """キャプスタン ↔ ヒール、ジャック ↔ ナックルの接触の摩擦が、鍵を押す仕事に加える分(押す向きの単位回転あたり)[N·m]。

        摩擦の仕事 = μ·N·(接触点の滑りの速さ)。N は静的な釣り合い(摩擦なし)から、滑りの速さは各部の回転の比から求める。
        P2 の最初の版はこれを入れずに鉛を逆算し、PyBullet で測った DW が 7 gf 大きく出た(接触の摩擦を 0 にすると一致した)。
        """
        g = self.g
        J = np.array([[0.0, -1.0], [1.0, 0.0]])            # 90° 回す(ω × r の 2 次元版: v = ω·J·r)
        cross = lambda a, b: float(a[0] * b[1] - a[1] * b[0])
        # ハンマー: 重力のトルク + ナックルの法線力のトルク = 0
        o, a = self.jack_frame(ps.thw, ps.thj)
        kc = g.hammer_pivot + rot(ps.thh) @ g.knuckle_c     # ナックルの中心
        q = rot(-a) @ (kc - o)
        cx, cy = g.jack_corner_c
        n_loc = np.array([0.0, 1.0]) if q[0] >= cx else (q - g.jack_corner_c) / np.linalg.norm(q - g.jack_corner_c)
        n_kn = rot(a) @ n_loc                                # ジャック → ナックルの向き
        p_kn = kc - g.knuckle_r * n_kn
        hc = g.hammer_pivot + rot(ps.thh) @ g.hammer.com
        tau_h = cross(hc - g.hammer_pivot, np.array([0.0, -g.hammer.mass * g.gravity]))
        n_k = -tau_h / cross(p_kn - g.hammer_pivot, n_kn)
        # ウィペン + ジャック: 重力 + ナックルからの反作用 + キャプスタンの法線力 = 0
        wc = g.whippen_pivot + rot(ps.thw) @ g.whippen.com
        jc = o + rot(a) @ g.jack.com
        tau_w = (cross(wc - g.whippen_pivot, np.array([0.0, -g.whippen.mass * g.gravity]))
                 + cross(jc - g.whippen_pivot, np.array([0.0, -g.jack.mass * g.gravity]))
                 + cross(p_kn - g.whippen_pivot, -n_k * n_kn))
        cc = self.capstan_center(ps.thk, ps.capstan_dy)
        hl = g.whippen_pivot + rot(ps.thw) @ g.heel_c
        n_cp = (hl - cc) / np.linalg.norm(hl - cc)          # キャプスタン → ヒールの向き
        p_cp = cc + g.capstan_r * n_cp
        n_c = -tau_w / cross(p_cp - g.whippen_pivot, n_cp)
        # 押す向きの単位回転あたりの角速度: 鍵 −1(θk が減る)、ウィペン +dthw、ハンマー −dthh
        wk, ww, wh = -1.0, r["dthw"], -r["dthh"]
        slip_c = abs(float((wk * J @ p_cp - ww * J @ (p_cp - g.whippen_pivot)) @ (J @ n_cp)))
        slip_k = abs(float((ww * J @ (p_kn - g.whippen_pivot) - wh * J @ (p_kn - g.hammer_pivot)) @ (J @ n_kn)))
        return dict(n_capstan=n_c, n_knuckle=n_k, slip_capstan=slip_c, slip_knuckle=slip_k,
                    work=g.mu_capstan * n_c * slip_c + g.mu_knuckle * n_k * slip_k)

    def balance(self, dy: float, lead_mass: float = 0.0) -> dict[str, float]:
        """休止位置での静的な DW / UW [N](前端 Pk2 に鉛直に加える力)。仮想仕事: F·δs = δU + Σ(摩擦の仕事)。

        摩擦 = 関節の動摩擦トルク(表 A.9)+ 接触の摩擦(contact_friction。表 A.8 の動摩擦係数)。
        接触の摩擦は、その摩擦力が法線力を変える分(2 次の効果)を入れていない。PyBullet で測った DW と比べて確かめる。
        """
        g, t, h = self.g, self.thk_rest, 1e-5
        r = self.ratios(t, dy)
        du = (self.potential(t - h, dy, lead_mass) - self.potential(t + h, dy, lead_mass)) / (2 * h)
        bw = du / r["dfront"]
        cf = self.contact_friction(self.pose(t, dy), r)
        fr_joint = (g.key_friction + g.whippen_friction * abs(r["dthw"]) + g.hammer_friction * abs(r["dthh"])) / r["dfront"]
        fr_contact = cf["work"] / r["dfront"]
        fr = fr_joint + fr_contact
        return dict(bw=bw, friction=fr, friction_joint=fr_joint, friction_contact=fr_contact, dw=bw + fr, uw=bw - fr,
                    n_capstan=cf["n_capstan"], n_knuckle=cf["n_knuckle"], **r)

    def solve_lead(self, dy: float) -> float:
        """DW が target_dw になる鉛の質量 [kg](Hirschkorn の鍵に足す分。負 = 減らす)。DW は鉛の質量について 1 次式。"""
        b0 = self.balance(dy, 0.0)["dw"]
        b1 = self.balance(dy, 1e-3)["dw"]
        return 1e-3 * (self.g.target_dw - b0) / (b1 - b0)


@dataclass(frozen=True)
class ActionSetup:
    """組み立てと調整の結果(PyBullet に渡す値)。"""
    rest: Pose                 # 休止の姿勢(調整後)
    capstan_dy: float          # キャプスタンの高さの調整量 [m]
    blow_distance: float       # 調整後の休止時のハンマーと弦の距離 [m]
    blow_distance_raw: float   # 調整前(論文の座標のまま)[m]
    dip_raw: float             # 論文の座標のままのフェルトまでの前端の沈み [m]
    p2_thk: float              # 仮の沈みのときの θk(ハンマーと弦の距離 = letoff)
    p2_dip: float              # 仮の沈み(前端)[m]
    lead_mass: float           # 鉛の調整量 [kg]
    balance: dict              # 鉛を足したあとの静的な DW/UW など
    balance_no_lead: dict
    rest_gap: float            # 休止時のシャンクとハンマーの休みのすき間 [m]
    jack_align: float          # ジャックの右側 − ナックルの右端(X)[m](調整 3 の確かめ)
    # P3(剛体の計算。action.py がシミュレーションで仕上げる前の値)
    button_y: float = 0.0      # 静的なレットオフが letoff になるボタンの下面の高さ Y [m]
    letoff_dip: float = 0.0    # そのときの、外れる(ハンマーが一番近づく)鍵の沈み [m]
    rest_toe_gap: float = 0.0  # 休止時のつま先とボタンのすき間 [m]
    # P4a(剛体の計算)
    backcheck_shift: float = 0.0     # 調整 7 の初期値: 鍵の最下点で check_gap の位置に触れる面の移動量 [m]
    rest_check_gap: float = 0.0      # 休止時(論文の位置のまま)のハンマーの尾とバックチェックのすき間 [m]
    # P4b(剛体の計算)
    rep_rest: float = 0.0            # 休止のレバーの角度 θr(調整 4: レバーの上面がナックルに触れる = ジャックと同じ高さ)
    rep_rest_paper: float = 0.0      # 論文の Pw6 のままのパッドで決まる θr
    rep_knuckle_gap_paper: float = 0.0   # そのときのレバーの上面とナックルのすき間 [m]
    rep_pad_y: float = 0.0           # 調整 4 で合わせたパッドの線(Pw6)の Y(ウィペンの座標)[m]
    drop_screw_y: float = 0.0        # 調整 6 の初期値: 最下点でハンマーと弦の距離 = drop になるスクリューの中心の Y [m]
    rep_bottom: float = 0.0          # そのときの θr
    drop_engage_dip: float = 0.0     # ゆっくり押して、レバーがスクリューに触れ始める沈み [m]
    rep_jack_gap_rest: float = 0.0   # 休止のジャックの右の側面と Pr4 のすき間 [m](ジャックが外れて回れる量)


def s_dip_default() -> float:
    k, _ = load_spec(KEY_SPEC)
    return k["key"]["key_dip"]


def setup_action(geo: ActionGeometry | None = None, key_dip: float | None = None, repetition: bool = False
                 ) -> tuple[ActionGeometry, Kinematics, ActionSetup]:
    """key_dip: P3 の鍵の沈み(フェルトに当たるまで)[m]。None なら key.yaml の値。
    repetition: P4b(レペティションレバーあり)。鉛の逆算にレバーの質量を入れ、レバーの休止の角度とドロップスクリューを決める。
    False なら P2〜P4a と同じ値(レバーなし)。"""
    geo = geo or load_geometry()
    kin = Kinematics(geo)
    t0 = kin.thk_rest
    raw = kin.pose(t0, 0.0)
    dy = kin.regulate_capstan()
    rest = kin.pose(t0, dy)
    p2_thk = kin.thk_at_head_gap(geo.letoff, dy)
    rep = {}
    if repetition:
        # 調整 4: 休止でレバーの上面がナックルにちょうど触れる(= ナックルの下のジャックと同じ高さ)θr。パッドの線(Pw6)の Y をそれに合わせる。
        #   キャプスタン(調整 2)のあとなので、ハンマーの休止の角度はジャックで決まったまま(レバーは触れるだけ)
        #   ただし rep_below だけ下げる(ナックルはジャックに載り、レバーはパッドに載る。action.yaml の説明)
        tr = kin.rep_angle_on_knuckle(rest.thw, rest.thh, geo.rep_below)
        tr_paper = brentq(lambda t: kin.rep_pad_gap(t), -0.5, 1.2)
        pad_y = float((geo.rep_pivot + rot(tr) @ geo.rep_pad_c)[1]) - geo.rep_pad_r
        kin.rep_rest = tr
        bottom_ = key_dip if key_dip is not None else s_dip_default()
        sy, tr_b = kin.regulate_drop_screw(dy, geo.drop, bottom_)
        rep = dict(rep_rest=tr, rep_rest_paper=tr_paper, rep_knuckle_gap_paper=kin.rep_knuckle_gap(tr_paper, rest.thw, rest.thh),
                   rep_pad_y=pad_y, drop_screw_y=sy, rep_bottom=tr_b, drop_engage_dip=kin.drop_engage_dip(dy, tr, sy),
                   rep_jack_gap_rest=kin.rep_jack_gap(rest.thj, tr))
    lead = kin.solve_lead(dy)
    o, a = kin.jack_frame(rest.thw)
    jack_right = float((o + rot(a) @ np.array([geo.jack_right_x, geo.jack_corner_c[1]]))[0])
    knuckle_right = float((geo.hammer_pivot + rot(rest.thh) @ geo.knuckle_c)[0]) + geo.knuckle_r
    bottom = key_dip if key_dip is not None else s_dip_default()
    button_y = kin.regulate_button(dy, geo.letoff, bottom)
    _, letoff_dip = kin.static_letoff(dy, button_y, bottom)
    # 論文の座標のままの、前端がフェルトに当たるまでの沈み(鍵の下面の線 Y = 0 と Pg4 の円)
    front_gap = line_circle_gap(np.array([geo.front_felt_c[0], 0.0]), np.array([0.0, -1.0]), np.zeros(2), t0,
                                geo.front_felt_c, geo.front_felt_r)
    return geo, kin, ActionSetup(
        rest=rest, capstan_dy=dy, blow_distance=kin.head_gap(rest.thh), blow_distance_raw=kin.head_gap(raw.thh),
        dip_raw=front_gap * geo.key_front[0] / geo.front_felt_c[0],
        p2_thk=p2_thk, p2_dip=kin.dip(p2_thk), lead_mass=lead,
        balance=kin.balance(dy, lead), balance_no_lead=kin.balance(dy, 0.0),
        rest_gap=kin.rest_gap(rest.thh), jack_align=jack_right - knuckle_right,
        button_y=button_y, letoff_dip=letoff_dip, rest_toe_gap=button_y - kin.toe_top(rest.thw, rest.thj),
        backcheck_shift=kin.regulate_backcheck(geo.check_gap, bottom), rest_check_gap=kin.backcheck_gap(t0, rest.thh),
        **rep,
    )


if __name__ == "__main__":
    from ..units import GRAVITY_STD
    gf = GRAVITY_STD * 1e-3
    geo, kin, s = setup_action()
    print(f"key rest θk0 {math.degrees(kin.thk_rest):.3f} deg, jack rest θj {math.degrees(kin.thj_rest):.2f} deg")
    print(f"raw blow distance {s.blow_distance_raw * 1e3:.2f} mm, raw dip to felt {s.dip_raw * 1e3:.2f} mm")
    print(f"capstan dy {s.capstan_dy * 1e3:+.3f} mm -> blow {s.blow_distance * 1e3:.2f} mm; rest pose θw {math.degrees(s.rest.thw):.2f} "
          f"θh {math.degrees(s.rest.thh):.2f} deg; shank-rest gap {s.rest_gap * 1e3:.2f} mm; jack align {s.jack_align * 1e3:+.2f} mm")
    print(f"P2 dip (gap {geo.letoff * 1e3:.1f} mm) {s.p2_dip * 1e3:.3f} mm")
    print(f"P3 button Y {s.button_y * 1e3:.3f} mm (paper Pg6 {geo.button_p[1] * 1e3:.1f}), letoff dip {s.letoff_dip * 1e3:.3f} mm, "
          f"rest toe gap {s.rest_toe_gap * 1e3:.2f} mm")
    b0, b = s.balance_no_lead, s.balance
    print(f"no lead: DW {b0['dw'] / gf:.1f} UW {b0['uw'] / gf:.1f} (BW {b0['bw'] / gf:.1f}, Fr joints {b0['friction_joint'] / gf:.1f} "
          f"+ contacts {b0['friction_contact'] / gf:.1f}) gf; N capstan {b0['n_capstan']:.3f} N, knuckle {b0['n_knuckle']:.3f} N")
    print(f"P4a backcheck: rest gap (paper position) {s.rest_check_gap * 1e3:.2f} mm; shift for {geo.check_gap * 1e3:.1f} mm "
          f"at key bottom {s.backcheck_shift * 1e3:+.3f} mm (along the face normal)")
    if geo.rep is not None:
        _, _, r = setup_action(repetition=True)
        print(f"P4b repetition: rest θr {r.rep_rest:.4f} rad (paper pad {r.rep_rest_paper:.4f}: lever top "
              f"{r.rep_knuckle_gap_paper * 1e3:.2f} mm below knuckle) -> pad Y {r.rep_pad_y * 1e3:.2f} mm "
              f"(paper {geo.rep_pad_line_p[1] * 1e3:.2f}); drop screw Y {r.drop_screw_y * 1e3:.2f} mm (paper {geo.drop_screw_c[1] * 1e3:.2f}), "
              f"θr at bottom {r.rep_bottom:.4f}, engages at dip {r.drop_engage_dip * 1e3:.2f} mm; jack-Pr4 gap {r.rep_jack_gap_rest * 1e3:.2f} mm; "
              f"lead {r.lead_mass * 1e3:+.2f} g -> DW {r.balance['dw'] / gf:.1f} UW {r.balance['uw'] / gf:.1f} gf")
    print(f"lead {s.lead_mass * 1e3:+.2f} g -> DW {b['dw'] / gf:.1f} UW {b['uw'] / gf:.1f} gf; ratio head/front {b['dhead'] / b['dfront']:.2f}")
