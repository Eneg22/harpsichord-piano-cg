"""H1: ハープシコード 61 鍵のリアルタイム用の進め方(HarpsichordKeyboard61(realtime=True) のときだけ使う)。

なぜ: 今の 61 鍵(動画と同じ道)は 1 ステップ 約 3.4 ms(持ち時間 1 ms の 3.4 倍)。内訳は stepSimulation 約 1.9 ms(61 鍵の
  接触をすべて解く)、力を与える 約 0.6 ms、イベント用の値を読む 約 0.9 ms(1 鍵あたり 25 回ほどの API の呼び出し)。
ピアノの P0 と同じ対策を、ハープシコードに合わせて入れる(鍵盤の組み立て・物理の値・既定の進め方は変えない):
  1. 休止している鍵を眠らせる(Bullet の sleep)。眠っている鍵は stepSimulation でも、力の計算でも、イベントでも飛ばす。
     押す力がかかったら起こす。Bullet は起こしたステップではまだ物体を進めないので、押す力は 1 ステップ遅れて効く
     (押す → pluck が 1 ms 遅れる。ピアノの P0 と同じ)。
  2. 毎ステップの呼び出しを減らす(起きている鍵 1 本あたり 約 25 回 → 6 回):
     ・関節の状態は stepSimulation の後に 1 回だけ読む(鍵 1 回 + ジャックの 4 関節を 1 回)。次のステップの力の計算にも使う
       (間に何も変わらないので、今までの「力を与える前に読む」と同じ値)
     ・ジャックの 4 関節の力は 1 回の setJointMotorControlArray で書く
     ・指で押す力は外力(applyExternalForce + 前端の位置の getLinkState)ではなく、鍵の関節のトルクにする
       (固定された支点まわりの 1 自由度なので、同じ力。ピアノの P0 と同じ)
     ・前端の沈み・爪の先端の位置は、関節の角度から計算する(getLinkState + multiplyTransforms をやめる)
     ・接触の問い合わせ(ダンパー ↔ 弦、爪 ↔ 弦)だけは今までどおり API で読む
  3. 衝突フィルタの毎ステップの切り替え: ハープシコードはもともとしていない(する必要がない)。
  4. 拘束の反復回数(50): 変えない(H1 の報告)。
  姿勢の共有メモリへの書き込みも、読み出し済みの状態から書く(API の呼び出しなし)。
動きの違い: 眠らせる・起こすところと、押す力のトルクへの置き換えの丸めの差だけ。tests/h1_measure.py で、pluck などのイベントの
  数が同じで、時刻の差が 1 ms 以内であることを確かめる(tests/test_h1_harp61_rt.py)。
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import pybullet as p

from src.events.keyboard_events import KeyboardEventLayer

from .jack import DAMPER_LINK, FORCE_EPS, JACK_LINK, TONGUE_LINK

# 眠らせる条件: 押す力 0、すべての関節がほぼ止まっていて休止の近く、爪が弦に触れていない、が SLEEP_STEPS 続いたとき。
SLEEP_STEPS = 80            # [ステップ](80 ms。ピアノの P0 と同じ)。仮置き(H1 で離してから眠るまでを測った)
SLEEP_OMEGA = 1e-2          # [rad/s] 鍵・タング・爪の角速度
SLEEP_VEL = 1e-4            # [m/s] ジャック・ダンパーの速さ(0.1 mm/s)
SLEEP_NEAR_ANGLE = 1e-3     # [rad] 鍵の角度の休止からのずれ(前端で 約 0.1 mm)
SLEEP_NEAR_Z = 2e-5         # [m] ジャックの高さの休止からのずれ(0.02 mm)


class Realtime61:
    """61 鍵を 1 ステップ進めて、このステップのイベントを返す(step)。イベントは sink にも渡す(13 鍵と同じ層)。"""

    def __init__(self, kbd, sink=None):
        self.kbd = kbd
        self.cid = kbd.cid
        self.n = kbd.n
        self.dt = kbd.sim.time_step
        self.ev = KeyboardEventLayer(kbd.n, sink=sink)
        self.t = 0.0
        self.n_steps = 0
        self.asleep = [False] * self.n
        self.sleep_pending = [False] * self.n
        self.f_delay = [False] * self.n      # 起こした直後: 押す力を 1 ステップ遅らせている
        self.f_prev = [0.0] * self.n
        self.still = [0] * self.n
        self.n_sleep = 0
        self.n_wake = 0
        self.sleep_enabled = True
        g = abs(kbd.sim.gravity)
        self._c = []
        for a in kbd.keys:
            kp, jp, pp, tp = a.key.kp, a.jp, a.pp, a.tp
            if pp is None or tp is None:
                raise ValueError("爪とタングありの 61 鍵だけ")
            self._c.append(SimpleNamespace(
                key=a.key.body, jack=a.jack, string=a.string, pl=a.pl_link,
                joints=[JACK_LINK, DAMPER_LINK, TONGUE_LINK, a.pl_link],
                pz=a.key.pivot_world[2], fx=kp.front_x, t2=kp.thickness / 2,
                damping=kp.damping, back=kp.back_enabled,
                felt_k=jp.felt_stiffness, felt_c=jp.felt_damping, dmg=jp.damper_mass * g, guide=jp.guide_damping,
                kappa=pp.torsion_stiffness, pl_c=pp.damping, lp=pp.capsule_length,
                # 爪の先端の高さ(ワールド z)= ジャックの固定点の z + q + タングの軸の z + R(ψ)·根元 の z + L'·sin(ψ − φ)
                jz0=a.jack_bottom_rest_z, tg_y=a.tg_pivot_rel[1], tg_z=a.tg_pivot_rel[2],
                mt_y=a.pl_mount_rel[1], mt_z=a.pl_mount_rel[2], string_z=a.string_z,
                rest_z_off=a.jack_bottom_rest_z - a.jack_rest_z,
            ))
        self.s = [None] * self.n        # 鍵ごとの状態 (鍵の角度, 角速度, [ジャック, ダンパー, タング, 爪] の (位置, 速度))
        self.smp = [None] * self.n      # 鍵ごとの、直前のステップのイベント用の値
        for k in range(self.n):
            self._read(k)
        self.ev.update(0.0, [self._sample(k) for k in range(self.n)])

    # ------------------------------------------------------------------ 状態
    def _read(self, k: int) -> None:
        c = self._c[k]
        ks = p.getJointState(c.key, 0, physicsClientId=self.cid)
        js = p.getJointStates(c.jack, c.joints, physicsClientId=self.cid)
        self.s[k] = (ks[0], ks[1], js[0][0], js[0][1], js[1][0], js[1][1], js[2][0], js[2][1], js[3][0], js[3][1])

    def refresh(self) -> None:
        """関節を外から変えたあと(休止へ戻す R)に、全鍵の状態を読み直す。"""
        for k in range(self.n):
            self._read(k)
            self.smp[k] = None

    def pose(self, k: int) -> tuple:
        """描画の姿勢(鍵の角度, ジャック, ダンパー, タング, 爪)。pose_share と同じ並び。API の呼び出しなし。"""
        s = self.s[k]
        return s[0], s[2], s[4], s[6], s[8]

    def n_awake(self) -> int:
        return self.n - sum(self.asleep)

    # ------------------------------------------------------------------ 力(KeyJackAssembly.apply_inputs と同じ式)
    def _apply(self, k: int, f_front: float) -> None:
        a, c, cid = self.kbd.keys[k], self._c[k], self.cid
        ang, om, q, v, qd, vd, psi, om_t, phi, om_p = self.s[k]
        key = a.key
        tau = -c.damping * om + key._front_felt_torque(ang, om)
        if c.back:
            tau += key._back_felt_torque(ang, om)
        if f_front > 0:
            # 前端の上面(リンク座標 (front_x, 0, t/2))を真下に押す力 → 関節(軸 −y)のトルク = −F·x(x = 前端の点の支点からの水平距離)
            tau -= f_front * (c.fx * math.cos(ang) - c.t2 * math.sin(ang))
        p.setJointMotorControl2(c.key, 0, p.TORQUE_CONTROL, force=tau, physicsClientId=cid)
        f_felt = -c.felt_k * qd - c.felt_c * vd + c.dmg
        a.rail_felt_force = a._rail_felt_force(q, v)
        f_jack = -a.rail_felt_force - c.guide * v
        tau_t, a.tg_stop_torque = a.tp.torque(psi, om_t)
        tau_p = -c.kappa * phi - c.pl_c * om_p
        p.setJointMotorControlArray(c.jack, c.joints, p.TORQUE_CONTROL, forces=[f_jack, f_felt, tau_t, tau_p],
                                    physicsClientId=cid)

    # ------------------------------------------------------------------ イベント用の値(KeyJackAssembly.event_sample と同じ項目)
    def _sample(self, k: int) -> SimpleNamespace:
        a, c, cid = self.kbd.keys[k], self._c[k], self.cid
        ang, om, q, v, qd, vd, psi, om_t, phi, om_p = self.s[k]
        kp = a.key.kp
        front_z = c.pz + c.fx * math.sin(ang) + c.t2 * math.cos(ang)
        ds = sum(pt[9] for pt in p.getContactPoints(c.string, c.jack, -1, DAMPER_LINK, physicsClientId=cid))
        fn_sum = fz = nz_w = 0.0
        for pt in p.getContactPoints(c.string, c.jack, -1, c.pl, physicsClientId=cid):
            fn, nrm = pt[9], pt[7]
            fn_sum += fn
            nz_w += fn * nrm[2]
            fz += -fn * nrm[2] + pt[10] * pt[11][2] + pt[12] * pt[13][2]
        tip_z = (c.jz0 + q + c.tg_z + c.mt_y * math.sin(psi) + c.mt_z * math.cos(psi) + c.lp * math.sin(psi - phi))
        r_f, r_b = kp.pivot_from_front, kp.back_r
        out = SimpleNamespace(
            front_dip=a.key.front_rest_z - front_z, jack_rise=c.rest_z_off + q, jack_vel=v, ds_contact=ds > FORCE_EPS,
            key_felt_comp=r_f * math.sin(ang) - kp.felt_touch_dip, key_felt_rate=r_f * math.cos(ang) * om,
            rail_felt_comp=c.jz0 + q + a.jp.height - a.rail_felt_z, rail_felt_rate=v,
            pl_angle=phi, pl_omega=om_p, pl_force=fn_sum, pl_fz=fz, pl_normal_z=nz_w / fn_sum if fn_sum > 0 else 0.0,
            pl_tip_dz=c.string_z - tip_z, tg_angle=psi, tg_omega=om_t, tg_stop_torque=a.tg_stop_torque)
        if kp.back_enabled:
            out.back_felt_comp = a.key.back_rest_comp + r_b * (math.sin(kp.rest_angle) - math.sin(ang))
            out.back_felt_rate = -r_b * math.cos(ang) * om
        return out

    # ------------------------------------------------------------------ 眠らせる・起こす
    def _still(self, k: int, smp) -> bool:
        a = self.kbd.keys[k]
        ang, om, q, v, qd, vd, psi, om_t, phi, om_p = self.s[k]
        rs = a.rest_state
        det = self.ev.detectors[k]
        return (a.key._front_force <= 0 and not self.f_delay[k] and smp.pl_force <= 0 and smp.ds_contact
                and det.mon.episode is None and det.mon.pending is None
                and abs(ang - rs["key"]) < SLEEP_NEAR_ANGLE and abs(q - rs["jack"]) < SLEEP_NEAR_Z
                and abs(om) < SLEEP_OMEGA and abs(om_t) < SLEEP_OMEGA and abs(om_p) < SLEEP_OMEGA
                and abs(v) < SLEEP_VEL and abs(vd) < SLEEP_VEL)

    def _sleep(self, k: int) -> None:
        """速度を 0 にしてから眠らせる(ピアノの P0 と同じ。残った速度で眠ったあとも少し進むのを防ぐ)。
        Bullet は眠らせた直後の 1 ステップはまだ進めるので、そのステップは力を与え、次から眠っている扱いにする。"""
        c, cid = self._c[k], self.cid
        ang, om, q, v, qd, vd, psi, om_t, phi, om_p = self.s[k]
        p.resetJointState(c.key, 0, ang, 0.0, physicsClientId=cid)
        p.resetJointStatesMultiDof(c.jack, c.joints, [[q], [qd], [psi], [phi]], targetVelocities=[[0.0]] * 4,
                                   physicsClientId=cid)
        self.s[k] = (ang, 0.0, q, 0.0, qd, 0.0, psi, 0.0, phi, 0.0)
        for b in (c.key, c.jack):
            p.changeDynamics(b, -1, activationState=p.ACTIVATION_STATE_ENABLE_SLEEPING | p.ACTIVATION_STATE_SLEEP,
                             physicsClientId=cid)
        self.sleep_pending[k] = True
        self.still[k] = 0
        self.n_sleep += 1

    def wake(self, k: int) -> None:
        if not (self.asleep[k] or self.sleep_pending[k]):
            return
        c, cid = self._c[k], self.cid
        st = p.ACTIVATION_STATE_WAKE_UP | p.ACTIVATION_STATE_DISABLE_SLEEPING
        # 物体だけでなく、衝突形状のあるリンクも起こす(ピアノの P0: 物体だけだと最初のステップが進まなかった)
        for b, links in ((c.key, (-1, 0)), (c.jack, (-1, JACK_LINK, DAMPER_LINK, TONGUE_LINK, c.pl))):
            for link in links:
                p.changeDynamics(b, link, activationState=st, physicsClientId=cid)
        self.asleep[k] = False
        self.sleep_pending[k] = False
        self.still[k] = 0
        self.n_wake += 1

    # ------------------------------------------------------------------ 1 ステップ
    def step(self) -> list:
        keys = self.kbd.keys
        woke = []
        for k in range(self.n):
            f = keys[k].key._front_force
            if self.asleep[k]:
                if f <= 0:
                    continue          # 眠っている: 力の計算も書き込みも飛ばす
                # 起こすステップ: Bullet はこのステップでは物体を進めないので、力は与えない。押す力は次のステップから順に与える
                self.wake(k)
                self.f_delay[k] = True
                self.f_prev[k] = f
                woke.append(k)
                continue
            if self.f_delay[k]:
                f_apply, self.f_prev[k] = self.f_prev[k], f
                if f_apply <= 0 and f <= 0:
                    self.f_delay[k] = False
                f = f_apply
            self._apply(k, f)
        p.stepSimulation(physicsClientId=self.cid)
        self.n_steps += 1
        self.t = self.n_steps * self.dt
        out: list = []
        dets = self.ev.detectors
        for k in range(self.n):
            if self.asleep[k]:
                continue
            self._read(k)
            smp = self._sample(k)
            self.smp[k] = smp
            out += dets[k].update(self.t, smp)
            if self.sleep_pending[k]:
                self.sleep_pending[k] = False
                self.asleep[k] = True
            elif self.sleep_enabled and k not in woke:
                if self._still(k, smp):
                    self.still[k] += 1
                    if self.still[k] >= SLEEP_STEPS:
                        self._sleep(k)
                else:
                    self.still[k] = 0
        return out

    def reset_to_rest(self) -> None:
        """全鍵を休止へ(R)。起こしてから戻す。"""
        for k in range(self.n):
            self.wake(k)
            self.f_delay[k] = False
            self.kbd.keys[k].reset_to_rest()
        self.ev.reset()
        self.refresh()
