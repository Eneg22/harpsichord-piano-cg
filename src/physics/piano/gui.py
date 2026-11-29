"""P6 GUI: ピアノの鍵 1 本 + アクション(エスケープメント + バックチェック + レペティションレバー)+ ダンパー + 弦(C4、A キー)
+ サステインペダル(Option キー。B1 でスペースから変えた)。P6: イベント層(src/events/piano_events.py)を通し、音声のプロセスで仮の音を鳴らす
(src/audio/piano_temp.py)。物理は P5 のまま(stage "p5")。

実行:  .venv/bin/python -m src.physics.keyboard_gui --instrument piano [--single-process] [--seconds N] [--speed 1.0]
                                                   [--view side|front] [--auto scale] [--log-keys] [--dt 0.001]
  既定は描画と物理を別のプロセスにする(ハプシコードの src/physics/keyboard_split.py と同じ構成)。
  --single-process  比較用: 1 つのプロセスで GUI 接続の物理を進める
  --auto            キーの代わりに「0.3 s 押す → 0.4 s 離す」を繰り返す(--auto の値は何でもよい。動作確認用)
  --speed 0.1       10 倍のスローモーション(ハンマーの動きを見るとき)
  --mute            音を出さない(音声のプロセスを起動しない。イベントは作って数える)
  --audio thread    比較用: 音声を物理のプロセスのスレッドで鳴らす(ハプシコードと同じ選択肢。既定は別のプロセス)
  --blocksize / --latency   音声の設定(ハプシコードと同じ。既定 128 フレーム・"low")
  --synth pa3 / pa2 / pa1 / piano_temp  比較用: PA3 の音(打弦の雑音なし)/ PA2 の音(響板なし)/
                      PA1 の音(1 音 1 弦、spec/audio/piano_pa1.yaml)/ P6・P7 の仮の音。
                      指定しなければ PA6 の音(PA4 の音 = 1 音 3 本の弦 + 駒 + 響板 + 打弦の雑音 + 機構音 に、人間が決めた
                      音色 piano_human_v1 を当てはめ、全体の音量を −14 LUFS に合わせてリミッターを通す)
  --preset 名前      PA5/PA6: 音色のプリセット(tools/tone_presets/<名前>.yaml)。既定 piano_human_v1。pa4 で PA4 の音色
操作: A = 押す(押している間だけ)、Option(⌥)= サステインペダル(押している間だけ踏む。P5、B1 でスペースから変えた)、
  ↑↓ = 押す力を 1 段ずつ(60〜1000 gf、既定 200 gf。P0 で人間が P6 の試聴から決めた)、R = 休止位置へ(ペダルの状態はそのまま。
  音は damper_touch で止まる)。
  P5: 鍵を押すと、沈みの半分あたりで鍵の後端がダンパーのアンダーレバー(赤)を押し上げ、頭が弦から離れる。
  ペダルを踏むと、リフトレール(明るい灰)がアンダーレバーを持ち上げ、鍵を離してもダンパーは上がったまま。
  P4b: 押したままのとき、跳ね返ったハンマーはバックチェック(赤紫)に捕まる(弱い打鍵ではレペティションレバー(青)に受け止められ、
  弦から 約 3 mm で止まる)。離すと、レバーがハンマーを持ち上げてジャックがナックルの下に戻り、R を押さなくても続けて弾ける。
ターミナル:
  ・打弦ごとに 1 行: 押してからの時間・速さ [m/s]・ジャックが外れた(最後にナックルに触れていた)ときの弦との距離・
    その押下で何回目か(2 回目以降 = 二度打ち)
  ・P4a: ハンマーがバックチェックに捕まったら 1 行: 捕まった位置(弦からの距離)・打弦からの時間・最初に触れた位置
    (GUI に文字を出すと描画を待つので出さない。docs/pybullet_notes.md 2 節)
  ・P5: ダンパーが弦から離れた / 触れたら 1 行(鍵の沈み・ハンマーと弦の距離)。ペダルを踏んだ / 離したら 1 行
  ・10 Hz で 1 行に上書き(端末の幅で切る。端末でないときは 1 秒ごとに改行): 押す力・押している/離している・ペダル・前端の沈み・
    ハンマーの回転・弦とのすき間・ジャックの回転・ダンパーの持ち上がり・打弦の回数・計算時間・遅れ
  ・P6: 打弦の行に、イベント層が捨てた打弦(ジャックが戻る前)の印。状態の行に音声のアンダーランの数
終了時: tests/output/p6/gui_summary.txt(打弦・イベントの数・計算時間・音声の途切れ・遅れの内訳)、gui_strikes.csv(打弦の時刻・速さ・
  外れたときの距離・捕まった位置)、gui_damper.csv(ダンパーとペダルのログ)、gui_events.csv(イベント層のイベント)。

画面: 鍵(木の色 + 白鍵の頭)、キャプスタン(灰)、バックチェック(赤紫、針金は灰)、ウィペン(紫)、ジャック(橙)、
      レペティションレバー(青)、ドロップスクリュー(黄)、レットオフボタン(青緑)、ダンパー(赤、ワイヤーは灰)、
      リフトレール(明るい灰)、ダンパーのストップレール(焦げ茶)、鍵の後端のフェルト(緑)、ハンマー(シャンク =
      濃い木、頭 = 生成り、ナックル = 黒)、弦(銀)、ハンマーの休み(焦げ茶)、レールとフェルト(P1 と同じ)。
      色の対応は docs/parts_colors.md。ジャックが外れる様子・バックチェックが受け止める様子は --view side(既定)と
      --speed 0.1 で見やすい。
"""
from __future__ import annotations

import csv
import multiprocessing as mp
import shutil
import signal
import sys
import time

import numpy as np
import pybullet as p

from src.events.piano_events import PianoEventLayer
from src.events.types import EventKind
from src.input.commands import Action, KeyboardInput, KeyCommand, PedalCommand, PedalInput

from ..key import KEY_LINK, PROJECT_ROOT
from ..key_gui import RESET_KEY, wait_until
from ..pose_share import HEADER
from .action import JACK_LINK, LINK, REP_LINK, build_action
from .damper import DAMPER_LINK, RAIL_LINK

STAGE = "p5"      # 物理の組み立て(P6 は物理を変えない)
OUT = PROJECT_ROOT / "tests" / "output" / "p6"
PC_KEYS = ("a",)   # C4 だけ(CLAUDE.md の割り当て)
# ↑↓ で選ぶ押す力 [gf]。DW(50 gf)の前後は細かく、強い側は粗く(ハプシコードの 10〜200 gf は変えない)。
# P0: 範囲 60〜1000 gf、既定 200 gf(人間が P6 で試聴して決めた。CLAUDE.md)。
#   key.yaml の input.press_force(120 gf)は変えない(レットオフ・バックチェックの合わせとテストがその値を使うため)。
#   GUI の既定だけをここで持つ
FORCE_LEVELS_GF = (60, 70, 80, 100, 120, 150, 200, 250, 300, 400, 500, 600, 800, 1000)
DEFAULT_FORCE_GF = 200.0
N_POSE = 7         # 共有する関節の角度: 鍵、ウィペン、ジャック(ウィペンから)、ハンマー、レペティションレバー(ウィペンから。P4b)、
                   #   ダンパー(P5)、リフトレールの高さ(P5。休止から [m])
PUBLISH_EVERY_S = 0.002
RENDER_HZ = 60.0
KEY_POLL_S = 0.002
AUTO_PRESS_S, AUTO_PERIOD_S = 0.3, 0.7


def step_force(gf: float, sign: int) -> float:
    """↑↓ 1 回で次の段へ(今の値が段の間にあれば、その向きで一番近い段)。"""
    if sign > 0:
        return next((x for x in FORCE_LEVELS_GF if x > gf), FORCE_LEVELS_GF[-1])
    return next((x for x in reversed(FORCE_LEVELS_GF) if x < gf), FORCE_LEVELS_GF[0])


def set_camera(act, view: str) -> None:
    pz = act.sim.pivot_height
    if view == "front":   # 手前の斜め上から(鍵全体とアクションの奥行き)
        p.resetDebugVisualizerCamera(cameraDistance=0.50, cameraYaw=-35, cameraPitch=-20,
                                     cameraTargetPosition=[0.05, 0.0, pz + 0.05])
    else:                 # 真横から(既定。ハンマー・ジャック・ウィペンの動きと弦とのすき間が見える)
        p.resetDebugVisualizerCamera(cameraDistance=0.45, cameraYaw=0, cameraPitch=-3,
                                     cameraTargetPosition=[0.03, 0.0, pz + 0.07])


def joint_angles(act) -> tuple:
    rep = act.rep_state()[0] if act.p4b else 0.0
    dmp, rail = (act.damper.state()[0], act.damper.rail_offset()) if act.p5 else (0.0, 0.0)
    return act.key.joint_state()[0], act.whippen_state()[0], act.jack_state()[0], act.hammer_state()[0], rep, dmp, rail


def set_angles(act, angles) -> None:
    cid = act.cid
    p.resetJointState(act.key.body, KEY_LINK, angles[0], physicsClientId=cid)
    p.resetJointState(act.whippen, LINK, angles[1], physicsClientId=cid)
    if act.p3:
        p.resetJointState(act.whippen, JACK_LINK, angles[2], physicsClientId=cid)
    p.resetJointState(act.hammer, LINK, angles[3], physicsClientId=cid)
    if act.p4b:
        p.resetJointState(act.whippen, REP_LINK, angles[4], physicsClientId=cid)
    if act.p5:
        p.resetJointState(act.damper.body, DAMPER_LINK, angles[5], physicsClientId=cid)
        p.resetJointState(act.damper.rail, RAIL_LINK, angles[6], physicsClientId=cid)


class StatusLine:
    r"""ターミナルの 1 行の状態表示。

    P2 の不具合: 先頭の \r と 150 文字の詰め物で上書きしていた。端末の幅が 150 文字より狭いと行が折り返し、
    \r は折り返した最後の行の先頭にしか戻らないので、表示がつながって流れた。
    直し方: 端末の幅 − 1 で切り、\r で行頭へ戻ってから書き、\x1b[K(行末まで消す)で前の表示の残りを消す。
    端末でない(ファイルへの書き出しなど)ときは、1 秒ごとに改行して出す。"""

    def __init__(self):
        self.tty = sys.stdout.isatty()
        self._last = -1e9
        self.shown = False

    def write(self, text: str) -> None:
        if self.tty:
            cols = shutil.get_terminal_size((100, 20)).columns
            sys.stdout.write("\r" + text[:max(20, cols - 1)] + "\x1b[K")
            sys.stdout.flush()
            self.shown = True
        else:
            now = time.monotonic()
            if now - self._last >= 1.0:
                print(text, flush=True)
                self._last = now

    def line(self, text: str) -> None:
        """状態の行を消してから 1 行を出す(打弦の表示など)。次の write で状態の行を描き直す。"""
        if self.tty and self.shown:
            sys.stdout.write("\r\x1b[K")
        print(text, flush=True)
        self.shown = False


# ====================================================================== 物理側(1 プロセス・3 プロセスで共通)
class PianoSession:
    """物理の 1 ステップ分の処理(入力の反映 → 力 → stepSimulation → 打弦の記録・イベント)と、表示・報告。"""

    def __init__(self, act, force_gf: float, audio=None):
        self.act = act
        self.key = act.key
        self.dt = act.dt
        self.ki = KeyboardInput(1, default_gf=force_gf)
        self.pedal = PedalInput()                       # P5: サステインペダル
        self.force_gf = force_gf
        self.audio = audio
        # P6: イベント層。イベントは音声へ直接送る(audio.post = Pipe に書くだけ。描画を経由しない)
        self.ev = PianoEventLayer(1, sink=audio.post if audio is not None else None)
        self.ev.update(0.0, [act.event_sample()])       # 1 回目は状態を読むだけ
        self.press_wall: list[tuple[float, float]] = []   # 押すごとの (入力元が受け取った時刻, 物理が受け取った時刻)[perf_counter]
        self.stats: dict = {}
        self.n = 0
        self.rows: list[tuple] = []   # (入力, 物理, イベント) [s]
        self.n_press = 0
        self.t_press = 0.0            # 最後に押した時刻(シミュレーション)
        self.n_in_press = 0           # 最後に押してからの打弦の回数
        self.strikes: list[tuple] = []   # (t_sim, 押してからの時間, 速さ, 押下の番号, その押下で何回目, 外れたときの弦との距離, Strike)
        self.out = StatusLine()

    def apply(self, cmd: KeyCommand) -> None:
        if self.ki.apply(cmd) and cmd.action == Action.PRESS:
            self.n_press += 1
            self.t_press = self.n * self.dt
            self.n_in_press = 0
            self.press_wall.append((cmd.t or time.perf_counter(), time.perf_counter()))

    def apply_pedal(self, cmd: PedalCommand) -> None:
        if self.pedal.apply(cmd):
            self.act.set_pedal(self.pedal.down)
            self.ev.pedal(self.n * self.dt, self.pedal.down)
            self.out.line(f"[pedal]  {'DOWN (sustain on)' if self.pedal.down else 'UP   (sustain off)'}  t {self.n * self.dt:.3f} s")

    def reset(self) -> None:
        self.act.reset_to_rest()
        self.ev.reset()

    def tick(self) -> None:
        t0 = time.perf_counter()
        self.act.set_front_force(self.ki.force(0))
        self.act.apply_inputs()
        t1 = time.perf_counter()
        p.stepSimulation(physicsClientId=self.act.cid)
        self.n += 1
        t2 = time.perf_counter()
        s = self.act.after_step()
        evs = self.ev.update(self.n * self.dt, [self.act.event_sample()])   # 音声へ送るのもこの中
        t3 = time.perf_counter()
        self.rows.append((t1 - t0, t2 - t1, t3 - t2))
        if s is not None:
            self.n_in_press += 1
            t = self.n * self.dt
            self.strikes.append((t, t - self.t_press, s.speed, self.n_press, self.n_in_press, s.free_gap, s))
            tag = "" if self.n_in_press == 1 else f"  <- {self.n_in_press}. strike in this press (bounce)"
            if not any(e.kind == EventKind.HAMMER_STRIKE for e in evs):
                tag += "  [no hammer_strike: jack not back under the knuckle]"
            if s.free_gap is None:
                rel = ""
            elif s.jack_at_strike:
                rel = f" | jack still under knuckle at strike ({s.free_gap * 1e3:+.1f} mm)"
            else:
                rel = f" | jack released at {s.free_gap * 1e3:.1f} mm from string"
            # 打弦ごとに 1 行(上書きの状態表示の行を消してから)
            self.out.line(f"[strike] {s.speed:5.2f} m/s  {(t - self.t_press) * 1e3:5.0f} ms after press "
                          f"(force {self.ki.strength_gf[0]:.0f} gf){rel}{tag}")
        e = self.act.new_damper
        if e is not None:
            # P5: ダンパーが弦から離れた / 触れた(P6 で damper_lift / damper_touch にする。今はしきい値なしの生の判定)
            what = "lifted from string" if e.kind == "lift" else "touched string   "
            self.out.line(f"[damper] {what}  key dip {e.key_dip * 1e3:5.2f} mm, hammer {e.hammer_gap * 1e3:5.1f} mm from string, "
                          f"head {e.head_speed * 1e3:+6.0f} mm/s{'  (pedal down)' if self.pedal.down else ''}")
        c = self.act.new_check
        if c is not None:
            # 捕まった位置は打弦の数十 ms 後に決まるので、打弦の行とは別の行に出す
            self.out.line(f"[check]  caught by backcheck at {c.check_gap * 1e3:5.1f} mm from string, "
                          f"{(c.check_t - c.t) * 1e3:4.0f} ms after the strike (first touch at {c.check_touch_gap * 1e3:.1f} mm)")

    def status(self, lag_s: float) -> str:
        recent = np.array(self.rows[-1000:]) if self.rows else np.zeros((1, 3))
        step_us = recent.sum(axis=1).mean() * 1e6
        last = f"{self.strikes[-1][2]:.2f} m/s" if self.strikes else "-"
        jack = f" jack {self.act.jack_rot_deg():4.1f}°" if self.act.p3 else ""
        if self.act.p4b:
            jack += f" rep {self.act.rep_rot_deg():4.1f}°"
        if self.act.p5:
            jack += f" damper {self.act.damper.head_offset()[1] * 1e3:4.1f} mm"
        au = ""
        if self.audio is not None:
            self.stats = self.audio.poll_stats() or self.stats
            if self.stats:
                au = f" | xrun {self.stats['n_underflow']} voices {self.stats['voices']}"
        return (f"{self.force_gf:4.0f} gf {'DOWN' if self.ki.down[0] else 'up  '} pedal {'ON ' if self.pedal.down else 'off'} | dip {self.key.front_dip() * 1e3:5.2f} mm"
                f" | hammer {self.act.hammer_rise_deg():5.1f}° gap {self.act.head_gap() * 1e3:5.1f} mm{jack}"
                f" | strikes {len(self.strikes)} (last {last}){au} | {step_us:.0f} us lag {max(0.0, lag_s) * 1e3:.0f} ms")

    def report(self, mode: str, wall: float, extra: list[str] | None = None, final: dict | None = None) -> list[str]:
        n2 = sum(1 for s in self.strikes if s[4] > 1)
        c = lambda k: self.ev.count(k)
        L = [f"P6 piano GUI mode={mode} stop after {wall:.1f} s wall, sim {self.n * self.dt:.2f} s",
             f"presses {self.n_press}, strikes {len(self.strikes)} (2nd+ in a press: {n2})",
             f"events: hammer_strike {c(EventKind.HAMMER_STRIKE)} (rejected: {dict(self.ev.detectors[0].rejected) or 0}), "
             f"damper_lift {c(EventKind.DAMPER_LIFT)}, damper_touch {c(EventKind.DAMPER_TOUCH)}, "
             f"pedal_down {c(EventKind.PEDAL_DOWN)}, pedal_up {c(EventKind.PEDAL_UP)}, key_bottom {c(EventKind.KEY_BOTTOM)}, "
             f"key_rest {c(EventKind.KEY_REST)} | log only: backcheck {c(EventKind.BACKCHECK)}, damper_stop {c(EventKind.DAMPER_STOP)}"]
        dlog = self.act.damper.log if self.act.p5 else None
        if dlog is not None:
            L.append(f"raw damper (no threshold): lift {dlog.count('lift')}, touch {dlog.count('touch')}; "
                     f"pedal down {dlog.count('pedal_down')}, up {dlog.count('pedal_up')}")
        if self.rows:
            us = np.array(self.rows) * 1e6
            for j, nm in enumerate(("input+forces", "physics step", "strike+events")):
                L.append(f"  {nm:14s}: mean {us[:, j].mean():6.1f} us  p99 {np.percentile(us[:, j], 99):7.1f}  "
                         f"max {us[:, j].max():8.1f}")
            busy = us.sum(axis=1)
            L.append(f"  total: mean {busy.mean():.1f} us = {busy.mean() / (self.dt * 1e6) * 100:.1f}% of 1 ms; "
                     f"sim/wall {self.n * self.dt / wall:.3f}")
        L += audio_report(self, final)
        L += extra or []
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "gui_summary.txt").write_text("\n".join(L) + "\n")
        with open(OUT / "gui_events.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["t_sim_s", "kind", "key_id", "string_id", "data"])
            for e in self.ev.events:
                w.writerow([f"{e.t_sim:.3f}", e.kind.value, e.key_id, e.string_id,
                            " ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in e.data.items())])
        with open(OUT / "gui_strikes.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["t_sim_s", "ms_after_press", "speed_m_s", "press", "strike_in_press", "jack_release_gap_mm",
                        "check_gap_mm", "check_ms_after_strike"])
            for t, dtp, v, k, i, fg, st in self.strikes:
                w.writerow([f"{t:.3f}", f"{dtp * 1e3:.0f}", f"{v:.3f}", k, i, "" if fg is None else f"{fg * 1e3:.2f}",
                            "" if st.check_gap is None else f"{st.check_gap * 1e3:.2f}",
                            "" if st.check_t is None else f"{(st.check_t - st.t) * 1e3:.0f}"])
        if dlog is not None:
            with open(OUT / "gui_damper.csv", "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["t_sim_s", "kind", "key_dip_mm", "hammer_gap_mm", "head_speed_mm_s"])
                for e in dlog.events:
                    w.writerow([f"{e.t:.3f}", e.kind, f"{e.key_dip * 1e3:.2f}", f"{e.hammer_gap * 1e3:.2f}",
                                f"{e.head_speed * 1e3:.0f}"])
        L.append(f"-> {OUT / 'gui_summary.txt'}, {OUT / 'gui_strikes.csv'}, {OUT / 'gui_damper.csv'}, {OUT / 'gui_events.csv'}")
        return L


def audio_report(s: PianoSession, final: dict | None) -> list[str]:
    """音声の途切れと、押す → 音 の遅れの内訳(ハプシコードの keyboard_split.latency_table と同じ考え方)。
    hammer_strike ごとに、直前に押したときの時刻と組にする。音の時刻は音声のプロセスの記録(t_event = イベントを作った時刻で組にする)。"""
    if not final:
        return ["audio: off (--mute)" if s.audio is None else "audio: no final stats"]
    st = final.get("stats") or {}
    L = [f"audio: underflow {st.get('n_underflow')}, DAC time jumps {st.get('n_dac_jump')}, late callbacks {st.get('n_late')}, "
         f"callback max {st.get('cb_max_s', 0) * 1e3:.2f} ms, max gap {st.get('cb_gap_max_s', 0) * 1e3:.1f} ms"]
    recs = {r.t_event: r for r in final.get("records", []) if r.kind == "hammer_strike"}
    cols = {"key->physics": [], "physics->strike": [], "strike->callback": [], "callback->DAC": [], "strike->sound": [],
            "key->sound": []}
    for e in s.ev.events:
        if e.kind != EventKind.HAMMER_STRIKE:
            continue
        prev = [x for x in s.press_wall if x[1] <= e.t_wall]
        r = recs.get(e.t_wall)
        if r is not None:
            cols["strike->callback"].append(r.t_callback - e.t_wall)
            cols["callback->DAC"].append(r.t_dac - r.t_callback)
            cols["strike->sound"].append(r.t_dac - e.t_wall)
        if prev:
            t_key, t_phys = prev[-1]
            cols["key->physics"].append(t_phys - t_key)
            cols["physics->strike"].append(e.t_wall - t_phys)
            if r is not None:
                cols["key->sound"].append(r.t_dac - t_key)
    L.append("latency [ms] (median / p95 / max, n):")
    for nm, v in cols.items():
        if v:
            a = np.array(v) * 1e3
            L.append(f"  {nm:16s}: {np.median(a):7.2f} / {np.percentile(a, 95):7.2f} / {a.max():7.2f}  (n={len(a)})")
    return L


def auto_down(t: float) -> bool:
    return t % AUTO_PERIOD_S < AUTO_PRESS_S


def banner(force_gf: float, mode: str) -> str:
    return (f"piano P6 (P0 physics): A = C4 (hold to press) | OPTION = sustain pedal (hold) | ↑↓ force {FORCE_LEVELS_GF[0]}..{FORCE_LEVELS_GF[-1]} gf "
            f"(now {force_gf:.0f}) | R reset  [{mode}; strikes are printed below]\n"
            f"  note (P4b): while the key is held, the hammer is caught by the backcheck (magenta), or on soft blows held by "
            f"the repetition lever (blue) about 3 mm below the string. After release the lever lifts the hammer, the jack "
            f"returns under the knuckle, and the key can be played again without R.\n"
            f"  note (P5): the damper (red) leaves the string at about half key dip and falls back on release. "
            f"With OPTION held, the lift rail (light grey) keeps the damper up.")


# ====================================================================== 3 プロセス(物理の子プロセス)
def physics_main(cfg: dict, pose_shared, in_conn, st_conn) -> None:
    """物理のプロセス(spawn)。ハプシコードの keyboard_split.physics_main と同じ流れ。
    P6: 音声のプロセス(物理の子)を起動し、イベントを直接送る(描画を経由しない)。"""
    signal.signal(signal.SIGINT, signal.SIG_IGN)   # 止めるのは描画からの合図だけ(keyboard_split と同じ理由)。音声の子にも引き継がれる
    audio = start_audio(cfg)
    cid = p.connect(p.DIRECT)
    # P0: 物理のプロセスでは見た目だけの部品を作らない(動きは同じ。描画のプロセスが見た目付きで組む)
    act, ap = build_action(cid, time_step=cfg["dt"], stage=STAGE, visuals=False)
    act.settle()
    s = PianoSession(act, DEFAULT_FORCE_GF, audio)
    dt = act.dt
    count = 0

    def publish(t_sim: float) -> None:
        nonlocal count
        count += 1
        ang = act.pose_angles()        # P0: 読み出し済みの状態から(PyBullet の呼び出しなし。joint_angles と同じ並び)
        with pose_shared.get_lock():   # 最新の値だけ(pose_share.py と同じ並び: 回数, t_sim, t_wall, 角度 × N_POSE)
            pose_shared[0], pose_shared[1], pose_shared[2] = float(count), t_sim, time.perf_counter()
            pose_shared[HEADER:HEADER + N_POSE] = ang

    publish(0.0)
    st_conn.send(("ready", dict(default_gf=s.force_gf, dt=dt)))
    every_pub = max(1, round(PUBLISH_EVERY_S / dt))
    every_disp = max(1, round(0.1 / dt))
    reason = "?"
    t_start = time.perf_counter()
    while True:
        stop = False
        try:
            while in_conn.poll():
                msg = in_conn.recv()
                if msg[0] == "key":
                    s.apply(msg[1])
                elif msg[0] == "pedal":
                    s.apply_pedal(msg[1])
                elif msg[0] == "force":
                    s.force_gf = msg[1]
                    s.ki.default_gf = msg[1]
                elif msg[0] == "reset":
                    s.reset()
                    s.out.line("[R] reset to rest")
                elif msg[0] == "stop":
                    reason, stop = msg[1], True
        except EOFError:
            stop, reason = True, "render process gone"
        if stop:
            break
        s.tick()
        if s.n % every_pub == 0:
            publish(s.n * dt)
        if s.n % every_disp == 0:
            lag = (time.perf_counter() - t_start) - s.n * dt / cfg["speed"]
            s.out.write(s.status(lag))
        wait_until(t_start + s.n * dt / cfg["speed"])
    wall = time.perf_counter() - t_start
    p.disconnect(cid)
    print()
    final = audio.close() if audio is not None else None
    lines = s.report(f"split ({reason})", wall, final=final)
    try:
        st_conn.send(("done", lines))
    except (BrokenPipeError, OSError):
        pass


def audio_cfg(args) -> dict:
    # ピアノの音の選択。--synth pa3 で PA3 の音(打弦の雑音なし)、pa2 で PA2 の音(響板なし)、pa1 で PA1 の音、
    #   piano_temp で P6/P7 の仮の音(比較用)、それ以外(既定)は PA4 の音(src/audio/piano_unison.py + 響板 + 打弦の雑音)。
    #   --synth の既定値 "waveguide" はハプシコード用の名前なので、ピアノでは「既定 = PA4」として扱う
    # PA5: --preset で、PA4 の音に音色調整ツールのプリセット(src/audio/piano_preset.py)を当てはめる
    return dict(mute=args.mute, blocksize=args.blocksize, latency=args.latency, audio=args.audio,
                synth=getattr(args, "synth", "") or "", preset=getattr(args, "preset", None))


def start_audio(cfg: dict):
    """ピアノの音声(既定は別のプロセス。ハプシコードの keyboard_split と同じ作り方)。--mute なら None。
    PA4: 既定は PA4 の音(spec/audio/piano.yaml、響板 + 打弦の雑音)。--synth pa3 で PA3 の音、--synth pa2 で PA2 の音(響板なし)、
    --synth pa1 で PA1 の音(spec/audio/piano_pa1.yaml)、--synth piano_temp で P6/P7 の仮の音(spec/audio/piano_temp.yaml)。"""
    if cfg["mute"]:
        return None
    from src.audio.process import AudioProcess, AudioThread
    from src.audio.stream import DEFAULT_BLOCKSIZE, DEFAULT_LATENCY
    lat = cfg["latency"] or DEFAULT_LATENCY
    lat = lat if lat in ("low", "high") else float(lat)
    cls = AudioProcess if cfg["audio"] == "process" else AudioThread
    params, label = piano_synth_params(cfg)
    audio = cls(params, blocksize=cfg["blocksize"] or DEFAULT_BLOCKSIZE, latency=lat)
    print(audio.describe() + "  synth: " + label, flush=True)
    return audio


def piano_synth_params(cfg: dict):
    """(ピアノの音源のパラメータ, 表示用の名前)。K1: 楽器の切り替え(src/physics/dual_gui.py)でも使うので start_audio から分けた。"""
    from src.audio.piano import load_piano_params
    from src.audio.piano_temp import load_piano_temp_params
    from src.audio.piano_unison import load_unison_params
    name = cfg.get("synth")
    preset = cfg.get("preset")
    if preset and name in ("piano_temp", "temp", "pa1", "pa2", "pa3"):
        raise SystemExit("--preset は PA4 の音(--synth を指定しない)にだけ使える")
    if name in ("piano_temp", "temp"):
        params, label = load_piano_temp_params()[0], "piano_temp (P6/P7 の仮の音)"
    elif name == "pa1":
        params, label = load_piano_params()[0], "pa1 (PA1 のハンマー、1 音 1 弦)"
    elif name == "pa2":
        params, label = load_unison_params(pa2=True)[0], "pa2 (1 音 3 本の弦 + 駒、響板なし)"
    elif name == "pa3":
        params, label = load_unison_params(pa3=True)[0], "pa3 (1 音 3 本の弦 + 駒 + 響板)"
    else:
        # PA6: 既定は人間が決めた音色(piano_human_v1)+ PA6 の全体の音量 + リミッター。--preset pa4 で PA4 の音色
        from src.audio.piano_preset import DEFAULT_PRESET, load_with_preset
        params = load_with_preset(preset)
        label = f"pa6 (preset {preset or DEFAULT_PRESET}、全体の音量 {params.master_gain_db:+.1f} dB + リミッター)"
    return params, label


def setup_gui(args):
    """GUI に接続して、鍵 + アクションを組み立てる(物理と同じ組み立て関数)。"""
    cid = p.connect(p.GUI)
    p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 0)
    act, ap = build_action(cid, time_step=args.dt, stage=STAGE)
    p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 1)
    p.configureDebugVisualizer(p.COV_ENABLE_KEYBOARD_SHORTCUTS, 0)
    p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
    set_camera(act, args.view)
    return cid, act, ap


def render_main(args) -> None:
    """描画のプロセス(起動したプロセスのメインスレッド。macOS の GUI はメインスレッドでしか動かない)。"""
    from src.input.pc_keyboard import PcKeyboardSource, PcPedalSource

    ctx = mp.get_context("spawn")
    pose = ctx.Array("d", HEADER + N_POSE, lock=True)
    in_recv, in_send = ctx.Pipe(duplex=False)
    st_recv, st_send = ctx.Pipe(duplex=False)
    cfg = dict(dt=args.dt, speed=args.speed, **audio_cfg(args))
    proc = ctx.Process(target=physics_main, args=(cfg, pose, in_recv, st_send), daemon=False, name="piano-physics")
    proc.start()
    in_recv.close()
    st_send.close()

    cid, act, _ = setup_gui(args)   # 物理と同じ組み立て(stepSimulation は呼ばない)
    src = PcKeyboardSource(PC_KEYS, raw_log=args.log_keys)
    pedal_src = PcPedalSource(raw_log=args.log_keys)

    def send(msg) -> bool:
        try:
            in_send.send(msg)
            return True
        except (BrokenPipeError, OSError):
            return False

    info = None
    while info is None and proc.is_alive() and p.isConnected(cid):
        if st_recv.poll(0.02):
            kind, val = st_recv.recv()
            if kind == "ready":
                info = val
        p.getKeyboardEvents()
    if info is None:
        print("physics process did not start")
        return
    force_gf = info["default_gf"]
    print(banner(force_gf, "split: render + physics processes"), flush=True)

    frame_dt = 1.0 / RENDER_HZ
    last_count = 0.0
    auto_prev = False
    reason = "window closed"
    t_start = time.perf_counter()
    next_frame = t_start
    try:
        while p.isConnected(cid):
            keys = p.getKeyboardEvents()
            t1 = time.perf_counter()
            ok = True
            if args.auto:
                want = auto_down(t1 - t_start)
                if want != auto_prev:
                    act_ = Action.PRESS if want else Action.RELEASE
                    ok &= send(("key", KeyCommand(act_, 0, force_gf if want else None, t1, "auto")))
                    auto_prev = want
            else:
                for cmd in src.poll(keys, t1, force_gf):
                    ok &= send(("key", cmd))
            for cmd in pedal_src.poll(keys, t1):
                ok &= send(("pedal", cmd))
            if keys.get(RESET_KEY, 0) & p.KEY_WAS_TRIGGERED:
                ok &= send(("reset",))
            for code, sign in ((p.B3G_UP_ARROW, +1), (p.B3G_DOWN_ARROW, -1)):
                if keys.get(code, 0) & p.KEY_WAS_TRIGGERED:
                    force_gf = step_force(force_gf, sign)
                    ok &= send(("force", force_gf))
            if not ok or not proc.is_alive():
                reason = "physics process gone"
                break
            t2 = time.perf_counter()
            if t2 >= next_frame:
                with pose.get_lock():
                    cnt = pose[0]
                    ang = tuple(pose[HEADER:HEADER + N_POSE])
                if cnt != last_count:
                    last_count = cnt
                    set_angles(act, ang)
                next_frame += frame_dt
                if next_frame < t2:
                    next_frame = t2 + frame_dt
            if args.seconds and t2 - t_start >= args.seconds:
                reason = f"--seconds {args.seconds:g}"
                break
            wait_until(min(next_frame, time.perf_counter() + KEY_POLL_S))
    except KeyboardInterrupt:
        reason = "Ctrl+C"
    send(("stop", reason))
    if p.isConnected(cid):
        p.disconnect(cid)
    lines = None
    try:
        deadline = time.perf_counter() + 20.0   # 物理は音声を閉じてから報告する(最大数秒)
        while time.perf_counter() < deadline and proc.is_alive():
            if st_recv.poll(0.1):
                try:
                    kind, val = st_recv.recv()
                except EOFError:
                    break
                if kind == "done":
                    lines = val
                    break
        proc.join(timeout=5.0)
    except KeyboardInterrupt:
        pass
    if proc.is_alive():
        print("physics process did not stop; terminating")
        proc.terminate()
        proc.join(timeout=2.0)
    for line in lines or []:
        print(line)
    print(f"stopped: {reason}; physics exit code {proc.exitcode}")
    if args.log_keys:
        OUT.mkdir(parents=True, exist_ok=True)
        src.save_raw_log(OUT / "gui_keys.csv")


# ====================================================================== 1 プロセス(比較用)
def run_single(args) -> None:
    from src.input.pc_keyboard import PcKeyboardSource, PcPedalSource

    audio = start_audio(audio_cfg(args))
    cid, act, ap = setup_gui(args)
    p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 0)
    act.settle()
    p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 1)
    s = PianoSession(act, DEFAULT_FORCE_GF, audio)
    src = PcKeyboardSource(PC_KEYS, raw_log=args.log_keys)
    pedal_src = PcPedalSource(raw_log=args.log_keys)
    dt = act.dt
    print(banner(s.force_gf, "single process"), flush=True)
    reason = "window closed"
    auto_prev = False
    t_start = time.perf_counter()
    try:
        while p.isConnected(cid):
            keys = p.getKeyboardEvents()
            t1 = time.perf_counter()
            if args.auto:
                want = auto_down(s.n * dt)
                if want != auto_prev:
                    s.apply(KeyCommand(Action.PRESS if want else Action.RELEASE, 0, s.force_gf if want else None,
                                       t1, "auto"))
                    auto_prev = want
            else:
                for cmd in src.poll(keys, t1, s.force_gf):
                    s.apply(cmd)
            for cmd in pedal_src.poll(keys, t1):
                s.apply_pedal(cmd)
            if keys.get(RESET_KEY, 0) & p.KEY_WAS_TRIGGERED:
                s.reset()
                s.out.line("[R] reset to rest")
            for code, sign in ((p.B3G_UP_ARROW, +1), (p.B3G_DOWN_ARROW, -1)):
                if keys.get(code, 0) & p.KEY_WAS_TRIGGERED:
                    s.force_gf = step_force(s.force_gf, sign)
                    s.ki.default_gf = s.force_gf
            s.tick()
            if s.n % max(1, round(0.1 / dt)) == 0:
                lag = (time.perf_counter() - t_start) - s.n * dt / args.speed
                s.out.write(s.status(lag))
            if args.seconds and time.perf_counter() - t_start >= args.seconds:
                reason = f"--seconds {args.seconds:g}"
                break
            wait_until(t_start + s.n * dt / args.speed)
    except KeyboardInterrupt:
        reason = "Ctrl+C"
    wall = time.perf_counter() - t_start
    if p.isConnected(cid):
        p.disconnect(cid)
    print()
    final = audio.close() if audio is not None else None
    for line in s.report(f"single ({reason})", wall, final=final):
        print(line)
    if args.log_keys:
        OUT.mkdir(parents=True, exist_ok=True)
        src.save_raw_log(OUT / "gui_keys.csv")


def main_piano(args) -> None:
    """src/physics/keyboard_gui.py の --instrument piano から呼ばれる。
    P7: 既定は 13 鍵(src/physics/piano/keyboard_gui.py)。環境変数 PIANO_KEYS=1 のときだけ、この 1 鍵の GUI(P6)にする(比較用)。"""
    import os
    if os.environ.get("PIANO_KEYS", "13") != "1":
        from .keyboard_gui import main_piano13
        main_piano13(args)
        return
    if args.single_process:
        run_single(args)
    else:
        render_main(args)

