"""R1a: 88 鍵のリアルタイム用。弾いていない鍵のダンパーを、物理(PyBullet)で解かずに計算する(案 A)。

なぜ: 88 鍵ではペダルを踏むたびに、レールが動くので休止の鍵が全部起き(action.py の _should_wake)、1 ステップ 約 5 ms が
  0.1〜0.2 s 続いた(E1a)。動くのはダンパーだけなのに、鍵・ウィペン・ハンマーまで 88 本ぶん Bullet が解いていた。

どうするか:
  ・「弾いていない鍵」= Bullet で眠っている鍵(action.py の _sleep。押す力 0・休止の角度・止まっている)。
    眠っている鍵は、レールが動いても起こさない(その鍵の Damper にはペダルを伝えない。だから _rail_moving が偽のまま)。
  ・その鍵たちのダンパーの角度は、共有の 1 本の計算(IdleDamperModel)で決める。88 鍵とも C4 の値なので、弾いていない
    ダンパーはどれも同じ動きになる(1 本ぶんの計算 約 5 µs で 88 本を代表する)。
  ・計算は、Damper.forces(PyBullet と同じ自前の力: レール・弦・ストップレール。鍵は休止の角度で離れている)+ 重力 + 支点の
    摩擦を、Bullet と同じ半陰的オイラー(速さを先に、それから角度)で 1 ms ずつ進める。だから上がり方・下がり方の速さは、
    物理で解いたときとほぼ同じになる(合わせ込む値はない。ずれは R1a の測定で確かめる)。
  ・押されたら(押す力を受け取ったステップで)、その鍵のダンパーに今の計算の角度・角速度とレール・ペダルの状態を写して
    物理に戻す(KinematicIdleDampers.release)。鍵は action.py のいつもの手順で起きる。
  ・鍵が休止に戻って眠ったら(レールが止まっているときだけ)、計算の側に戻す(adopt)。
  ・damper_lift / damper_touch は、計算の側の頭の食い込み(head_pen)をイベント層にそのまま渡すので、しきい値は今と同じ。
action.py / damper.py / rack.py は変えない(PianoKeyboard88 の kinematic_idle_dampers=True のときだけ、このファイルを使う)。
"""
from __future__ import annotations

import math

import pybullet as p

from .damper import DAMPER_LINK, Damper, DamperLog, DamperParams

PEDAL_DELAY = 1   # [ステップ] set_pedal の説明


class IdleDamperModel(Damper):
    """弾いていないダンパー 1 本の計算(PyBullet の物体なし)。Damper.forces をそのまま使う(力の式が同じになるように)。"""

    def __init__(self, dp: DamperParams, rest_phi: float, key_thk: float, gravity: float, dt: float):
        # Damper.__init__ は物体を作るので呼ばず、forces と _move_rail が使う値だけを置く
        self.dp, self.cid, self.origin, self.visuals = dp, None, (0.0, 0.0, 0.0), False
        self.body = self.rail = None
        self.pedal = False
        self.rail_y = dp.rail_rest_y
        self.rail_v = 0.0
        self.rest_phi = rest_phi
        self.head_force = self.key_force = self.rail_force = self.stop_force = 0.0
        self.head_pen = 0.0
        self.on_string = True
        self.speed_prev = 0.0
        self.dt = dt
        self.log = DamperLog()
        self._c = (dp.pivot, dp.key_felt_c, dp.key_felt_r, dp.key_line_p, dp.head_corners, dp.rail_p, dp.string_top,
                   dp.stop_p, dp.stop_y)
        self.key_thk = key_thk                          # 休止の鍵の角度(論文の向き)。鍵の後端は届かないが、式は同じに通す
        self.tau_g = dp.mass * abs(gravity) * dp.com_dx  # 重力のトルクの大きさ(重心は支点と同じ高さ、水平の腕 com_dx)
        self.inv_i = 1.0 / dp.inertia_pivot
        self.phi, self.w = rest_phi, 0.0
        self.steps = 0

    def reset_pose(self, phi: float, w: float = 0.0) -> None:
        self.phi, self.w = phi, w

    def advance(self) -> None:
        """1 ステップ(1 ms)進める。力は進める前の姿勢から(PyBullet と同じ: 自前の力を書いてから stepSimulation)。
        摩擦は Bullet の速度制御のモーター(目標 0、最大トルク = 摩擦)と同じく、止められるなら止める(静止摩擦あり)。"""
        dt = self.dt
        tau, _ = self.forces(self.key_thk, 0.0, dt, self.phi, self.w)
        tau -= self.tau_g * math.cos(self.phi)
        w = self.w + tau * self.inv_i * dt
        dw_f = self.dp.friction * self.inv_i * dt
        if abs(w) <= dw_f:
            w = 0.0
        else:
            w -= math.copysign(dw_f, w)
        self.w = w
        self.phi += w * dt
        self.steps += 1


class KinematicIdleDampers:
    """PianoKeyboard88 の中で使う。鍵ごとに「計算の側か」を持ち、出入りを受け持つ。"""

    def __init__(self, kbd):
        self.kbd = kbd
        a0 = kbd.acts[0]
        d0 = a0.damper
        self.model = IdleDamperModel(d0.dp, d0.rest_phi, -a0.rest_pose[0], kbd.ap.sim.gravity, kbd.dt)
        self.on = [False] * kbd.n           # 鍵 k が計算の側
        self.samples: list = [None] * kbd.n  # 計算の側の鍵の event_sample(眠ったときの値。damper_pen・damper_stop だけ毎回書く)
        self.n_on = 0
        self.adopt_phi = [0.0] * kbd.n       # 計算の側にしたときの計算の角度
        self.adopt_gen = [0] * kbd.n         # 計算の側にしたときの pedal_gen
        self.pedal_gen = 0                   # ペダルを踏んだ・離した回数
        # 切り替えの記録(テスト・報告用): (時刻, 鍵, 種類, 角度の差 [rad])
        self.switch_log: list[tuple[float, int, str, float]] = []
        self.pending_check: list[tuple[int, int]] = []   # (鍵, 確かめるステップ): 物理に戻した直後の角度の差を測る
        self._pedal_q: list[list] = []      # [残りのステップ, ペダル]

    # ------------------------------------------------------------------ 出入り
    def can_adopt(self, a) -> bool:
        """眠っていて、ダンパーのレールが止まっていて、ペダルの状態が計算の側と同じなら、計算の側にしてよい。"""
        d, m = a.damper, self.model
        return a.asleep and not a._rail_moving() and not self._pedal_q and d.pedal == m.pedal and \
            m.rail_y == (d.dp.rail_up_y if d.pedal else d.dp.rail_rest_y)

    def adopt(self, k: int) -> None:
        """鍵 k を計算の側にする(眠った直後)。物体の角度はそのまま(眠っている)。表示とイベントは計算の値を使う。"""
        a = self.kbd.acts[k]
        smp = a.event_sample()           # 眠っている間の値(打弦などは None)。damper_pen だけ毎ステップ書き換える
        self.samples[k] = type(smp)(smp.strike, smp.on_jack, smp.jack_rot_deg, smp.felt, smp.damper_pen,
                                    smp.damper_stop, smp.check)
        self.on[k] = True
        self.adopt_phi[k] = self.model.phi
        self.adopt_gen[k] = self.pedal_gen
        self.n_on += 1
        self.switch_log.append((self.kbd.t, k, "adopt", a.state()[10] - self.model.phi))

    def release(self, k: int) -> None:
        """鍵 k を物理に戻す(押される直前)。計算の角度・角速度・レール・ペダルを、その鍵のダンパーに写す。
        鍵は眠ったまま。このあと apply_inputs が押す力で起こす(action.py の _wake_step。起こすステップは Bullet が進めない)。"""
        a = self.kbd.acts[k]
        m, d = self.model, a.damper
        s = a.state()
        self.switch_log.append((self.kbd.t, k, "release", s[10] - m.phi))
        # 計算の側にした後にペダルが動いていなければ、物体の角度をそのまま使う(全部を物理で解くときも、この鍵は眠ったまま
        #   だった)。休止の角度は、計算と物理で 5e-6 rad ほど違う(釣り合いの解き方の差)ので、上書きするとずれる
        same = self.pedal_gen == self.adopt_gen[k] and d.pedal == self.model_pedal_target() and d.rail_y == m.rail_y
        if not same:
            # ペダルが動いたあと: 物体に残っている角度(眠ったときの角度)を、計算の角度・角速度で上書きする
            d.pedal, d.rail_y, d.rail_v = self.model_pedal_target(), m.rail_y, m.rail_v
            d.on_string, d.head_pen, d.speed_prev = m.on_string, m.head_pen, m.speed_prev
            d.head_force, d.rail_force, d.stop_force, d.key_force = m.head_force, m.rail_force, m.stop_force, 0.0
            p.resetJointState(d.body, DAMPER_LINK, m.phi, m.w, physicsClientId=self.kbd.cid)
            a._s = s[:10] + (m.phi, m.w)
        a._sample_asleep = None
        self.on[k] = False
        self.samples[k] = None
        self.n_on -= 1
        self.pending_check.append((k, 2))

    def release_all(self) -> None:
        for k in range(self.kbd.n):
            if self.on[k]:
                self.release(k)

    # ------------------------------------------------------------------ 毎ステップ
    def set_pedal(self, on: bool) -> None:
        """ペダルは PEDAL_DELAY ステップ遅れて計算に効かせる。全部を物理で解くとき、眠っている鍵はペダルで起きるステップ
        (action.py の _wake_step)にレールを動かさないので、1 ms 遅れて動き始める。その動きに合わせる。"""
        self._pedal_q.append([PEDAL_DELAY, on])
        self.pedal_gen += 1

    def model_pedal_target(self) -> bool:
        """ペダルの最後の状態(遅らせている分も含む)。"""
        return self._pedal_q[-1][1] if self._pedal_q else self.model.pedal

    def advance(self) -> None:
        m = self.model
        q = self._pedal_q
        while q and q[0][0] <= 0:
            m.pedal = q.pop(0)[1]
        for e in q:
            e[0] -= 1
        m.advance()
        m.on_string = m.head_pen > 0       # Damper.after_step と同じ判定(ログ用。イベントは head_pen から)
        pen, stop = m.head_pen, m.stop_force > 0
        for k, smp in enumerate(self.samples):
            if smp is not None:
                smp.damper_pen = pen
                smp.damper_stop = stop

    def check_released(self) -> None:
        """物理に戻した鍵の、戻した後のダンパーの角度と、計算の側の角度の差を記録する(飛びの確認)。"""
        if not self.pending_check:
            return
        keep = []
        for k, n in self.pending_check:
            if n <= 1:
                self.switch_log.append((self.kbd.t, k, "after_release", self.kbd.acts[k].state()[10] - self.model.phi))
            else:
                keep.append((k, n - 1))
        self.pending_check = keep
