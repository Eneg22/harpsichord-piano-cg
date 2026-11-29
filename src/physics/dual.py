"""K1: ハプシコードとピアノを 1 つの物理のプロセスに持ち、演奏中に切り替える(物理の部分。描画は src/physics/dual_gui.py)。

作り方: 1 つのプロセスの中に PyBullet の DIRECT 接続を 2 つ作り、楽器ごとに 1 つずつ組み立てる。
  stepSimulation は接続ごとなので、選んでいる楽器の接続だけを進めれば、選んでいない楽器は計算しない
  (ハプシコード 13 鍵だけで 1 ms の約 2/3〜8 割を使うので、両方を毎ステップ進める余裕はない)。
  切り替えは「どちらを進めるか」を変えるだけで、作り直さない(数 µs)。2 つの接続は互いに影響しない
  (同じイベントが出ることを、接続の順番を入れ替えて確かめた)。
  楽器ごとのシミュレーション時刻は、選んでいない間は止まる(戻ってきたら続きから進む)。
切り替えたとき:
  ・前の楽器の押したままの鍵とペダルは、すべて離した扱いにする(指示)。
  ・前の楽器は、そのあと WIND_DOWN_S だけ進めてから止める(離した鍵が戻り、ダンパーが下りて damper_touch が出るまで)。
    すぐ止めると、ダンパーが上がったまま・鍵が沈んだままの姿勢で止まり、戻ってきたときに急に動き出す。
    この間だけ 2 つを進める(計算時間は増えるが短い。遅れは溜まらず取り戻す)。
  ・鳴っている音は切らない(音声は 1 つの出力で鳴り続ける。src/audio/dual.py)。離した鍵の音は普段と同じくダンパーで消え、
    ペダルで上がっていたダンパーも下りる。
イベントは Routed(楽器の名前, イベント, 共通の時刻)に包んで音声へ送る。
K2: 1 鍵の表示(Shift + Tab)。物理は 13 鍵のまま(作り直さない)で、入力だけを C4(鍵 0)に絞る(set_single)。
  2 つの楽器で共通(Tab をはさんでも保つ)。1 鍵にしたとき、C4 以外の押したままの鍵は離した扱いにする。
  view は状態の行に出すだけ(カメラの番号、13 鍵 / 1 鍵。描画から送られてくる)。
"""
from __future__ import annotations

import time

import pybullet as p

from src.audio.dual import HARPSICHORD, INSTRUMENTS, PIANO, Routed
from src.events.keyboard_events import KeyboardEventLayer
from src.events.types import EventKind
from src.input.commands import GF, Action, KeyboardInput, KeyCommand, PedalAction, PedalCommand

WIND_DOWN_S = 0.3      # 切り替えたあと、前の楽器を進める時間 [s](鍵の戻り・damper_touch は離してから 0.06〜0.12 s。K1 で測った)
PUBLISH_EVERY = 2      # 姿勢を共有メモリへ書く間隔 [ステップ](2 ms。ハプシコード・ピアノの GUI と同じ)
SINGLE_KEY = 0         # K2: 1 鍵のときに受け付ける鍵(C4 = A)
PIANO_DEFAULT_GF = 200.0   # ピアノの GUI の既定(src/physics/piano/gui.py の DEFAULT_FORCE_GF と同じ値)


class HarpsichordPart:
    """ハプシコード 13 鍵(H6 の鍵盤)。keyboard_split.physics_main の 1 ステップと同じ流れ。"""
    name = HARPSICHORD
    strike_kind = EventKind.PLUCK

    def __init__(self, cid: int, sink=None, pose_shared=None, time_step: float | None = None):
        from .keyboard import build_keyboard
        from .pose_share import PoseWriter
        self.kbd, inp, _ = build_keyboard(cid, time_step=time_step)
        self.kbd.settle(0.3)
        self.n_keys, self.dt = self.kbd.n, self.kbd.sim.time_step
        self.names = [self.kbd.kb.note_name(k) for k in range(self.n_keys)]
        self.default_gf = inp.press_force / GF
        self.force_gf = self.default_gf
        self.ki = KeyboardInput(self.n_keys, default_gf=self.default_gf)
        self.ev = KeyboardEventLayer(self.n_keys, sink=sink)
        self.ev.update(0.0, self.kbd.event_samples())
        self.writer = PoseWriter(pose_shared, self.kbd) if pose_shared is not None else None
        self.n = 0
        self.t = 0.0
        self.n_press = [0] * self.n_keys
        if self.writer is not None:
            self.writer.publish(0.0, time.perf_counter())

    def apply(self, cmd: KeyCommand) -> bool:
        ok = self.ki.apply(cmd)
        if ok and cmd.action.value == "press":
            self.n_press[cmd.key] += 1
        return ok

    def apply_pedal(self, cmd: PedalCommand) -> bool:
        return False      # ハプシコードにペダルはない(Option は何もしない)

    def release_all(self) -> None:
        self.ki.release_all(source="switch")

    def set_force_gf(self, gf: float) -> None:
        self.force_gf = gf
        self.ki.default_gf = gf

    def reset(self) -> None:
        self.kbd.reset_to_rest()
        self.ev.reset()

    def step(self) -> None:
        kbd = self.kbd
        for k in range(self.n_keys):
            kbd.set_force(k, self.ki.force(k))
        kbd.step()
        self.n += 1
        self.t = self.n * self.dt
        self.ev.update(self.t, kbd.event_samples())   # イベントはこの中で音声へ送る(sink)
        if self.writer is not None and self.n % PUBLISH_EVERY == 0:
            self.writer.publish(self.t, time.perf_counter())

    def strikes(self) -> int:
        return self.ev.count(EventKind.PLUCK)

    def status(self) -> str:
        held = " ".join(self.names[k] for k in self.ki.pressed_keys()) or "-"
        return f"[{held}] {self.force_gf:4.0f} gf | pluck {self.strikes()} rej {self.ev.n_rejected}"

    def counts(self) -> dict:
        c = self.ev.count
        return dict(presses=sum(self.n_press), pluck=c(EventKind.PLUCK), damper_lift=c(EventKind.DAMPER_LIFT),
                    damper_touch=c(EventKind.DAMPER_TOUCH), key_bottom=c(EventKind.KEY_BOTTOM),
                    key_rest=c(EventKind.KEY_REST), rejected=self.ev.n_rejected)


class PianoPart:
    """ピアノ 13 鍵(P7 の鍵盤)。piano/keyboard_gui.KeyboardSession の 1 ステップをそのまま使う。"""
    name = PIANO
    strike_kind = EventKind.HAMMER_STRIKE

    def __init__(self, cid: int, sink=None, pose_shared=None, time_step: float | None = None,
                 force_gf: float = PIANO_DEFAULT_GF):
        from .piano.keyboard import PianoKeyboard
        from .piano.keyboard_gui import KeyboardSession
        self.kbd = PianoKeyboard(cid=cid, time_step=time_step, share_pose=False, visuals=False, sink=sink)
        if pose_shared is not None:
            self.kbd.pose = pose_shared       # rack.step が 2 ms ごとに書く
            self.kbd.publish()
        self.s = KeyboardSession(self.kbd, force_gf, audio=None)
        self.n_keys, self.dt = self.kbd.n, self.kbd.dt
        self.default_gf = force_gf
        self.ki = self.s.ki

    @property
    def force_gf(self) -> float:
        return self.s.force_gf

    @property
    def n(self) -> int:
        return self.s.n

    @property
    def t(self) -> float:
        return self.kbd.t

    @property
    def ev(self):
        return self.kbd.ev

    def apply(self, cmd: KeyCommand) -> bool:
        ok = self.ki.apply(cmd)
        if ok and cmd.action.value == "press":
            k = cmd.key
            self.s.n_press[k] += 1
            self.s.t_press[k] = self.kbd.t
            self.s.press_wall[k].append((cmd.t or time.perf_counter(), time.perf_counter()))
        return ok

    def apply_pedal(self, cmd: PedalCommand) -> bool:
        ok = self.s.pedal.apply(cmd)
        if ok:
            self.kbd.set_pedal(self.s.pedal.down)
        return ok

    def release_all(self) -> None:
        self.ki.release_all(source="switch")
        self.apply_pedal(PedalCommand(PedalAction.UP, t=time.perf_counter(), source="switch"))

    def set_force_gf(self, gf: float) -> None:
        self.s.set_force_gf(gf)

    def reset(self) -> None:
        self.kbd.reset_to_rest()

    def step(self) -> None:
        self.s.tick()

    def strikes(self) -> int:
        return self.ev.count(EventKind.HAMMER_STRIKE)

    def status(self) -> str:
        held = " ".join(self.s.names[k] for k in range(self.n_keys) if self.ki.down[k]) or "-"
        awake = sum(1 for a in self.kbd.acts if not a.asleep)
        return (f"[{held}] {self.force_gf:4.0f} gf pedal {'ON ' if self.s.pedal.down else 'off'} | "
                f"strikes {self.strikes()} | awake {awake:2d}")

    def counts(self) -> dict:
        c = self.ev.count
        return dict(presses=sum(self.s.n_press), hammer_strike=c(EventKind.HAMMER_STRIKE),
                    damper_lift=c(EventKind.DAMPER_LIFT), damper_touch=c(EventKind.DAMPER_TOUCH),
                    key_bottom=c(EventKind.KEY_BOTTOM), key_rest=c(EventKind.KEY_REST),
                    pedal_down=c(EventKind.PEDAL_DOWN), pedal_up=c(EventKind.PEDAL_UP), rejected=self.ev.n_rejected)

    def close(self) -> None:
        self.kbd.close()


class DualSession:
    """2 つの楽器(DIRECT 接続 2 つ)と、どちらを選んでいるか。tick() で 1 ステップ(1 ms)進める。

    post: 音声へ送る関数(AudioProcess.post など)。Routed を受け取る。None なら送らない。
    record=True: 送った Routed を self.routed に残す(テスト用)。"""

    def __init__(self, start: str = HARPSICHORD, time_step: float | None = None, post=None, record: bool = False,
                 harp_pose=None, piano_pose=None, piano_force_gf: float = PIANO_DEFAULT_GF):
        if start not in INSTRUMENTS:
            raise ValueError(start)
        self.post = post
        self.record = record
        self.routed: list[Routed] = []
        self.n = 0
        self.t = 0.0
        self.cids = {name: p.connect(p.DIRECT) for name in INSTRUMENTS}
        self.harp = HarpsichordPart(self.cids[HARPSICHORD], sink=self._sink(HARPSICHORD), pose_shared=harp_pose,
                                    time_step=time_step)
        self.piano = PianoPart(self.cids[PIANO], sink=self._sink(PIANO), pose_shared=piano_pose, time_step=time_step,
                               force_gf=piano_force_gf)
        if abs(self.harp.dt - self.piano.dt) > 1e-12:
            raise ValueError("2 つの楽器のタイムステップが違う")
        self.dt = self.harp.dt
        self.parts = {HARPSICHORD: self.harp, PIANO: self.piano}
        self.active = start
        self.wind = {name: 0 for name in INSTRUMENTS}    # 前の楽器を進める残りのステップ数
        self.wind_steps = max(1, round(WIND_DOWN_S / self.dt))
        self.switches: list[dict] = []
        self.last_us = {name: 0.0 for name in INSTRUMENTS}   # 直前のステップで楽器ごとにかかった時間 [µs](進めなければ 0)
        self.single = False            # K2: True = 1 鍵(C4 だけを受け付ける)
        self.view = "cam 1 | 13 keys"  # K2: 状態の行に出す見え方(描画から)
        self.n_ignored = 0             # K2: 1 鍵のときに捨てた、C4 以外の鍵の入力の数

    def _sink(self, name: str):
        def sink(ev) -> None:
            r = Routed(name, ev, self.t)
            if self.record:
                self.routed.append(r)
            if self.post is not None:
                self.post(r)
        return sink

    @property
    def part(self):
        return self.parts[self.active]

    @property
    def other(self) -> str:
        return PIANO if self.active == HARPSICHORD else HARPSICHORD

    # ------------------------------------------------------------------ 入力
    def apply(self, cmd: KeyCommand) -> bool:
        if self.single and cmd.key != SINGLE_KEY:
            self.n_ignored += 1        # 1 鍵のときは A(C4)だけ。ほかの鍵は何もしない
            return False
        return self.part.apply(cmd)

    def set_single(self, on: bool) -> None:
        """K2: 13 鍵 ⇔ 1 鍵。1 鍵にするとき、C4 以外の押したままの鍵を離す(両方の楽器。止まっている楽器は押されていない)。"""
        on = bool(on)
        if on and not self.single:
            for part in self.parts.values():
                for k in range(part.n_keys):
                    if k != SINGLE_KEY and part.ki.down[k]:
                        part.apply(KeyCommand(Action.RELEASE, k, None, time.perf_counter(), "single"))
        self.single = on

    def apply_pedal(self, cmd: PedalCommand) -> bool:
        return self.part.apply_pedal(cmd)    # ハプシコードでは何もしない

    def set_force_gf(self, gf: float) -> None:
        self.part.set_force_gf(gf)

    def reset(self) -> None:
        self.part.reset()                    # R は選んでいる楽器だけ

    def switch(self, to: str | None = None, t_cmd: float | None = None) -> dict:
        """選ぶ楽器を替える(to を省くと、もう一方へ)。押したままの鍵とペダルはすべて離した扱い。"""
        t0 = time.perf_counter()
        old = self.active
        new = self.other if to is None else to
        if new == old:
            return {}
        self.parts[old].release_all()
        self.wind[old] = self.wind_steps
        self.wind[new] = 0
        self.active = new
        rec = dict(t=self.t, frm=old, to=new, t_cmd=t_cmd, t_recv=t0, cost_s=time.perf_counter() - t0)
        self.switches.append(rec)
        return rec

    # ------------------------------------------------------------------ 1 ステップ
    def tick(self) -> None:
        pc = time.perf_counter
        for name in INSTRUMENTS:
            if name == self.active or self.wind[name] > 0:
                t0 = pc()
                self.parts[name].step()
                self.last_us[name] = (pc() - t0) * 1e6
                if name != self.active:
                    self.wind[name] -= 1
            else:
                self.last_us[name] = 0.0     # 選んでいない楽器は進めない(計算しない)
        self.n += 1
        self.t = self.n * self.dt

    def run(self, seconds: float) -> None:
        for _ in range(int(round(seconds / self.dt))):
            self.tick()

    def status(self) -> str:
        return f"{self.active.upper():11s} {self.view} | {self.part.status()}"

    def close(self) -> None:
        for cid in self.cids.values():
            if p.isConnected(cid):
                p.disconnect(cid)
