"""H1〜H5 GUI: スペースキーを押している間だけ鍵の前端を押す。H2 からジャック・ダンパー・弦・ジャックレール、
H3 から爪(青)、H4 からタング(黄。ジャックの中にあるので、タングありのときはジャックを半透明にする)も表示する。
H5 から、物理のイベント(damper_lift / pluck / damper_touch)で仮の音を鳴らす(src/events/、src/audio/)。

実行:  .venv/bin/python -m src.physics.key_gui [--dt 0.001] [--seconds N] [--input latched|legacy]
                                              [--display fast|legacy] [--wait spin|sleep] [--panel] [--log]
                                              [--no-plectrum] [--no-tongue] [--view plectrum|overview]
                                              [--mute] [--blocksize 128] [--auto] [--auto-period MS]
                                              [--audio process|thread] [--no-backtouch]
                                              [--synth waveguide|8ft|a4|a5|a3|a2|a1|toy]
  --synth      waveguide(既定)= 導波管の弦 8' + 4' + うなり + 弾き始め + 響板 + 機構音(人間の聴感調整 human_v1)/
               8ft = 既定から 4' を外す / a4 = A4 の標準(human_v1 の前)/ a5 = A5 の音(機構音なし)/ a3 = A3 の最終版(響板なし)/ a2 = A2 の音(A3 以降の追加を外す)/ a1 = A1 の音(うなりなし)/ toy = H5 の仮の音。
  --no-backtouch  休止側のフェルト(バックタッチ)なし = H5 までの状態(休止はジョイントの可動範囲で止める。離したあと少し跳ね返る)。
                  既定は spec/harpsichord/key.yaml の back_felt.enabled。
                  見比べ方: --speed 0.05 --view overview で、離したあとの前端・ジャックの戻りをスローモーションで見る。
  --mute       音を出さない(イベントは作って数える)。オーディオデバイスも開かない。
  --blocksize  音声コールバック 1 回のフレーム数(既定は src/audio/stream.py。理由もそこに書いた)
  --latency    出力バッファの長さ [s](または low / high)。既定は src/audio/stream.py
  --auto       スペースの代わりに、仕様書の input(押す 0.21 s → 離す 0.40 s)を繰り返す(遅れ・アンダーランの測定用)。
               終了時に遅れの内訳を表示し、tests/output/h5_gui_latency.csv に書く(手で押したときも同じ)。
  --auto-period  --auto の周期 [ms](保持と休止を等分。H4 の連打のテストと同じ)。連打の切り分け用。
  --audio    process(既定)= 音声を別プロセスで動かす(GUI の描画で GIL が止まっても音が途切れない。src/audio/process.py)
             thread = 同じプロセスのスレッド(H5 の最初の形。比較用)
終了時(音あり・なしとも): 打鍵ごとの結果(鳴った / 途切れた / 安全網で捨てた / 物理で弾けなかった)の表を出し、
  tests/output/h5_gui_presses.csv に書く(src/events/press_log.py)。
  --no-tongue    タングなし(H3 と同じ構成。下りで爪が弦に引っかかる)。既定は spec/harpsichord/tongue.yaml の enabled。
  --no-plectrum  爪なし(H2 と同じ構成)。既定は spec/harpsichord/plectrum.yaml の enabled に従う。
  --view     plectrum = 爪と弦の拡大(弦の向き x から見る。爪の曲がりが見える)/ overview = 鍵全体(H2 までの視点)。
             既定は爪ありなら plectrum、爪なしなら overview。マウスで視点は変えられる。
  --dt       タイムステップの上書き(省略時は仕様書の値)
  --seconds  実時間で N 秒たったら自動終了(動作確認用)。省略時はウィンドウを閉じるまで動く。
  --speed    実時間に対する進み方の倍率(既定 1.0)。0.1 なら 10 倍のスローモーション(観察用)。
             物理の 1 ステップ(dt)は変えず、ステップの間の待ち時間だけを延ばす(結果は等速のときと同じ)。
  --input    latched(既定)= 押した/離したの通知で状態を自分で持つ。legacy = 修正前(KEY_IS_DOWN を毎回見る)
  --display  fast(既定)= GUI への描画命令をループ内で出さない。legacy = 修正前(文字と線を 1/30 s ごとに描き直す)
  --wait     spin(既定)= 2 ms 未満の待ちは時刻を見ながら待つ。sleep = 修正前(毎回 time.sleep)
  --panel    右側のパネル(スライダー・カメラのプレビュー)を出す。既定は出さない(理由は下)。
  --log      毎ループの入力・力・角度・時刻を tests/output/key_gui_input_log.csv に記録(遅れの切り分け用)
画面: 赤線 = 支点の軸(y 方向)、緑の棒 = 押している間だけ前端の上に出る(力の向き)。
ターミナル: 押す力・角度・前端の沈み量・ジャックの上昇・ダンパーの状態(touch = 弦に触れている / LIFT = 離れている)・
            タングの角度(+ = 逃げる向き)・爪の曲がり角(+ = 先端が下)・爪と弦の接触(string CONTACT / ------)・
            pluck の回数(上り)と下りの通過の回数・
            H5: イベントの回数(lift / pluck / touch)・安全網で捨てた pluck の数・鳴っている音の数・アンダーランの回数・
            1 ステップあたりの計算時間・実時間からの遅れを 1 行で更新表示。
            爪の検出(pluck)は毎ステップ行う(1 ms の瞬間を取りこぼさないため)。表示の更新は 10 Hz のまま。
操作: スペース = 押す、↑↓ = 押す力を 10 gf ずつ変える(10〜200 gf)。--panel のときはスライダーでも変えられる。
      R = 全体を休止位置に戻す(テストの reset_to_rest と同じ処理。爪が弦に引っかかった後の観察用)。
      R は鍵盤化で使う予定のキー(A W S E D F T G Y H U J K)と重ならない。
PyBullet 標準のキーボードショートカット(w, g, s など)は無効にしている(後の鍵盤化で A W S E D F … を使うため)。

なぜ GUI に文字を出さないか: addUserDebugText / addUserDebugLine / changeVisualShape は
GUI 側が次の画面を描き終えるまで戻らない(この環境で 1 回 60〜100 ms)。物理ループの中で呼ぶと
その間キーも読まれず、シミュレーションも実時間から遅れる。ボディを動かす
resetBasePositionAndOrientation は描画を待たない(0.1 ms 未満)ので、目印はボディで作る。

GUI 側が 1 画面を描いている間は、物理側の API 呼び出し(stepSimulation を含む)がすべて待たされる。
この環境では右側のパネルがあると 1 画面 約 100 ms(= 約 10 回/秒 ループが止まる)、
パネルを消すと 約 5 ms。そのため既定ではパネルを出さない。終了時に計算時間の統計を表示し、
tests/output/key_gui_step_time.csv に記録する(13 鍵に増やすときの判断材料)。
CPU 使用率の目安(プロセス全体の CPU 時間 ÷ 実時間。GUI の描画スレッドも含む)も表示・記録する。
"""
from __future__ import annotations

import argparse
import math
import time

import numpy as np

import pybullet as p


from src.events.detector import KeyEventDetector
from src.events.press_log import AUDIO_SIDE, PHYSICS_SIDE, Press, classify, dropouts_while_sounding
from src.events.types import EventKind

from .jack import build
from .key import PROJECT_ROOT
from .units import GRAVITY_STD

SPACE = ord(" ")
RESET_KEY = ord("r")
HIDDEN = [0, 0, -10]  # 目印を見えない場所に置くときの位置
FORCE_STEP_GF = 10.0                    # ↑↓ 1 回で変える押す力
FORCE_MIN_GF, FORCE_MAX_GF = 10.0, 200.0  # 下限は鍵の静的な重さ(約 4 gf)より大きく、上限はスライダーと同じ
SLEEP_MIN_S = 0.002   # これ以上先に進みすぎたときだけ time.sleep を使う


def wait_until(t_target: float) -> None:
    """perf_counter が t_target になるまで待つ。

    なぜ短い sleep を使わないか: macOS では 1 ms 未満の time.sleep が 100 ms 前後に引き延ばされる
    ことがある(タイマーをまとめる省電力機能などによると推定)。その間はキーも読まれない。
    そこで 2 ms 以上あるときだけ「残り − 1 ms」を sleep し、残りは時刻を見ながら待つ。
    待つループで time.sleep(0) を呼ぶのは、GIL を手放して他のスレッドに実行を譲るため
    (後の段階の sounddevice の音声コールバックを待たせないため)。代わりに CPU を 1 コア使う。
    """
    remain = t_target - time.perf_counter()
    if remain >= SLEEP_MIN_S:
        time.sleep(remain - 0.001)
    while time.perf_counter() < t_target:
        time.sleep(0)
FLAG_NAMES = ((p.KEY_WAS_TRIGGERED, "TRIG"), (p.KEY_IS_DOWN, "DOWN"), (p.KEY_WAS_RELEASED, "REL"))


def flag_str(state: int | None) -> str:
    if state is None:
        return ""
    return "|".join(name for bit, name in FLAG_NAMES if state & bit)


class KeyLatch:
    """押されているかどうかを自分で保持する。

    getKeyboardEvents の KEY_IS_DOWN は OS のキーリピートの影響を受けることがあるので使わない。
    KEY_WAS_TRIGGERED(押した)と KEY_WAS_RELEASED(離した)の通知だけで状態を切り替え、
    押したままの繰り返し通知(すでに押下中の TRIGGERED)は無視する。
    """

    def __init__(self, code: int):
        self.code = code
        self.down = False

    def update(self, keys: dict[int, int]) -> bool:
        st = keys.get(self.code)
        if st is None:
            return self.down
        if st & p.KEY_WAS_TRIGGERED and st & p.KEY_WAS_RELEASED:
            # 1 回の取得の間に押して離した(ごく短い打鍵)。このループだけ押したことにして取りこぼさない
            self.down = False
            return True
        if st & p.KEY_WAS_TRIGGERED:
            self.down = True
        elif st & p.KEY_WAS_RELEASED:
            self.down = False
        return self.down


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dt", type=float, default=None)
    ap.add_argument("--seconds", type=float, default=None)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--input", choices=["latched", "legacy"], default="latched")
    ap.add_argument("--display", choices=["fast", "legacy"], default="fast")
    ap.add_argument("--wait", choices=["spin", "sleep"], default="spin")
    ap.add_argument("--panel", action="store_true")
    ap.add_argument("--log", action="store_true")
    ap.add_argument("--no-plectrum", action="store_true")
    ap.add_argument("--no-tongue", action="store_true")
    ap.add_argument("--view", choices=["plectrum", "overview"], default=None)
    ap.add_argument("--mute", action="store_true")
    ap.add_argument("--blocksize", type=int, default=None)
    ap.add_argument("--latency", default=None, help="出力の遅れの設定 [s] か low / high(既定は src/audio/stream.py)")
    ap.add_argument("--auto", action="store_true")
    ap.add_argument("--auto-period", type=float, default=None)
    ap.add_argument("--audio", choices=["process", "thread"], default="process")
    ap.add_argument("--no-backtouch", action="store_true")
    ap.add_argument("--synth", choices=["waveguide", "8ft", "a4", "a5", "a3", "a2", "a1", "toy"], default="waveguide")
    args = ap.parse_args()
    if not args.speed > 0:
        ap.error("--speed は正の数")

    audio = None
    if not args.mute:
        # 音は物理より先に準備する(デバイス名を先に表示し、Bluetooth なら気づけるように)
        from src.audio.process import AudioProcess, AudioThread
        from src.audio.stream import DEFAULT_BLOCKSIZE, DEFAULT_LATENCY
        from src.audio.synths import load_synth_params
        lat = args.latency or DEFAULT_LATENCY
        lat = lat if lat in ("low", "high") else float(lat)
        cls = AudioProcess if args.audio == "process" else AudioThread
        # 導波管は音声プロセスの起動時にフィルタ設計と numba のコンパイルをする(初回は数秒。2 回目からはキャッシュ)
        audio = cls(load_synth_params(args.synth), blocksize=args.blocksize or DEFAULT_BLOCKSIZE, latency=lat)
        print(audio.describe() + f"  synth: {args.synth}")
        print("  遅れの評価は Mac 内蔵スピーカーか有線イヤホンで(Bluetooth は遅れが大きい)。")

    cid = p.connect(p.GUI)
    # 描画中の再構築を止めて生成を速くする。
    p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 0)
    # 鍵 + ジャック + ダンパー + 弦 + レール(H2)+ 爪(H3)
    asm, inp, _ = build(cid, time_step=args.dt, plectrum=False if args.no_plectrum else None,
                        tongue=False if args.no_tongue else None, backtouch=False if args.no_backtouch else None)
    if asm.tp is not None:
        # タングはジャックの溝の中にあって見えないので、ジャックを半透明にする(生成時の 1 回だけ。ループ内では色を変えない)
        p.changeVisualShape(asm.jack, 0, rgbaColor=[0.75, 0.55, 0.35, 0.35])
    asm.settle(0.3)  # 画面を出す前に休止位置へ落ち着かせる(ジャックの高さの基準を決める)
    key, sim = asm.key, asm.sim
    p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 1)
    # 標準のキーボードショートカット(w=ワイヤーフレーム、g=グリッド、s=影 など)を無効にする。
    # 後の鍵盤化で A W S E D F T G Y H U J K を鍵に割り当てるので、押したときに表示が切り替わらないようにする。
    p.configureDebugVisualizer(p.COV_ENABLE_KEYBOARD_SHORTCUTS, 0)

    px, py, pz = key.pivot_world
    # 横から見て、鍵の傾きとジャックの上下・ダンパーと弦が両方見える向き(ジャックの高さの半分あたりを中心にする)
    view = args.view or ("plectrum" if asm.pp is not None else "overview")
    if view == "plectrum":
        # 弦の向き(x)から、やや上から見る: 爪(y 向き)の上下の曲がりが見え、弦が爪を隠さない向き
        # (DIRECT の getCameraImage で数通り比べて選んだ)
        p.resetDebugVisualizerCamera(cameraDistance=0.03, cameraYaw=90, cameraPitch=-20,
                                     cameraTargetPosition=[px + asm.jack_x, py + 0.0045, asm.string_z - 0.001])
    else:
        p.resetDebugVisualizerCamera(cameraDistance=0.65, cameraYaw=0, cameraPitch=-10,
                                     cameraTargetPosition=[px + 0.05, py, pz + 0.08])
    # 支点の軸(y 方向の赤線)。ワールドに固定の線なので一度描けばよい。
    p.addUserDebugLine([px, py - 0.03, pz], [px, py + 0.03, pz], [1, 0, 0], lineWidth=3)
    force_gf = inp.press_force / (GRAVITY_STD * 1e-3)
    if args.panel:
        force_slider = p.addUserDebugParameter("press force [gf]", FORCE_MIN_GF, FORCE_MAX_GF, force_gf)
    else:
        # パネルの描画が 1 画面を遅くし、その間ループが止まるので消す(押す力は ↑↓ キーで変える)
        p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
        force_slider = None
    slider_last = force_gf
    # 押している間だけ出す目印(見た目だけのボディ。衝突形状なし・質量 0 なので鍵の物理には触れない)
    marker_len = 0.04
    marker = p.createMultiBody(
        baseMass=0, baseCollisionShapeIndex=-1,
        baseVisualShapeIndex=p.createVisualShape(p.GEOM_CYLINDER, radius=0.002, length=marker_len,
                                                 rgbaColor=[0, 0.7, 0, 1]),
        basePosition=HIDDEN)
    marker_shown = False

    text_id = -1
    perf_id = -1
    step_times: list[float] = []  # 各ステップの計算時間 [s]
    arrow_id = -1
    dt = sim.time_step
    t_start = time.perf_counter()
    cpu_start = time.process_time()  # このプロセスの全スレッドの CPU 時間
    cpu_mark = (t_start, cpu_start)  # 表示用(直近の区間の CPU 使用率)
    cpu_recent = 0.0
    n = 0
    latch = KeyLatch(SPACE)
    # イベント層(鍵ごとの状態機械)。イベントは audio.post(= スレッドセーフなキューへ入れる)に渡す
    det = KeyEventDetector(key_id=0, string_id=0, sink=audio.post if audio else None) if asm.pp is not None else None
    mon = det.mon if det is not None else None  # 表示用(pluck / pass_down の回数)
    presses: list[Press] = []  # 打鍵ごとの記録(遅れの測定と、鳴らない原因の切り分け用)
    was_pressed = False
    if args.auto_period:
        args.auto = True
        auto_period = args.auto_period / 1e3
        auto_hold = inp.press_ramp + (auto_period - inp.press_ramp) / 2
    else:
        auto_period, auto_hold = inp.press_ramp + inp.hold + inp.rest, inp.press_ramp + inp.hold
    stats: dict = {}
    pl_angle = 0.0
    tg_angle = 0.0
    pl_touch = False
    pl_touch_seen = False  # 前の表示から今までに 1 ステップでも触れたか(接触は数 ms なので、10 Hz の表示で取りこぼさないため)
    log_rows: list[tuple] = []
    while p.isConnected(cid):
        t_loop = time.perf_counter()
        keys = p.getKeyboardEvents()  # 毎ループ確認する(通知を取りこぼさない・遅らせないため)
        t_kbd = time.perf_counter()
        if args.input == "legacy":
            # 修正前: KEY_IS_DOWN を毎回見る
            pressed = bool(SPACE in keys and keys[SPACE] & p.KEY_IS_DOWN)
        else:
            pressed = latch.update(keys)
        if args.auto:
            pressed = (n * dt) % auto_period < auto_hold
        if pressed and not was_pressed and det is not None:
            presses.append(Press(n * dt, time.perf_counter(), det.plectrum_above, bool(det.damper_touching)))
        elif was_pressed and not pressed and presses:
            presses[-1].t_release = n * dt
        was_pressed = pressed
        # ↑↓ は押した瞬間(TRIGGERED)だけ数える。押し続けても 1 回分
        if keys.get(RESET_KEY, 0) & p.KEY_WAS_TRIGGERED:
            # 各関節を settle() 後の位置・速度 0 に戻す。接触中の区間も捨てる(pluck の数はそのまま数え続ける)
            asm.reset_to_rest()
            if det is not None:
                det.reset()
            print("\n[R] reset to rest")
        for code, sign in ((p.B3G_UP_ARROW, +1), (p.B3G_DOWN_ARROW, -1)):
            if keys.get(code, 0) & p.KEY_WAS_TRIGGERED:
                force_gf = min(FORCE_MAX_GF, max(FORCE_MIN_GF, force_gf + sign * FORCE_STEP_GF))
        if force_slider is not None and n % 50 == 0:
            # スライダーの読み取りも GUI への問い合わせなので、毎ループではなく 50 ms ごとにする。
            # 動かされたときだけ採用する(↑↓ で変えた値を上書きしないため)
            v = p.readUserDebugParameter(force_slider)
            if abs(v - slider_last) > 1e-6:
                force_gf = slider_last = v
        f = force_gf * GRAVITY_STD * 1e-3 if pressed else 0.0
        key.set_front_force(f)
        t0 = time.perf_counter()
        asm.step()
        step_times.append(time.perf_counter() - t0)
        n += 1
        if det is not None:
            # pluck は 1 ステップの瞬間なので、爪とダンパーの状態は毎ステップ読む(接触 2 回 + 関節 + リンク姿勢。数十 µs)
            # イベントはこの中で audio.post(キューに入れるだけ)まで済む
            pf = asm.event_sample()
            det.update(n * dt, pf)
            pf = pf.__dict__
            pl_angle, pl_touch = pf["pl_angle"], pf["pl_force"] > 0
            pl_touch_seen = pl_touch_seen or pl_touch
            tg_angle = pf.get("tg_angle", 0.0)

        t_disp = time.perf_counter()
        if args.display == "fast":
            # 目印の位置は毎ループ更新してよい(描画を待たない)
            if pressed or marker_shown:
                fx, fy, fz = key.front_point_world()
                p.resetBasePositionAndOrientation(marker, [fx, fy, fz + marker_len / 2] if pressed else HIDDEN,
                                                  [0, 0, 0, 1])
                marker_shown = pressed
            if n % max(1, round(0.1 / dt)) == 0:  # ターミナル表示は 10 Hz で十分
                ang, om = key.joint_state()
                recent = np.array(step_times[-1000:]) * 1e6
                now, cpu_now = time.perf_counter(), time.process_time()
                cpu_recent = (cpu_now - cpu_mark[1]) / (now - cpu_mark[0]) * 100
                cpu_mark = (now, cpu_now)
                behind = (now - t_start) - n * dt / args.speed  # 正なら(倍率を考えた)目標の時刻に遅れている
                smp = asm.sample()  # 接触の問い合わせも 10 Hz のときだけ(GUI の描画待ちに当たる回数を増やさない)
                damper = "touch" if smp.ds_contact else "LIFT "
                if mon is not None:
                    tg = f"tongue {math.degrees(tg_angle):+5.2f} deg  " if asm.tp is not None else ""
                    contact = "string CONTACT" if pl_touch_seen else "string ------"
                    pl_touch_seen = pl_touch  # 次の表示までの区間を、今触れているかから始める
                    pl = (f"{tg}plectrum {math.degrees(pl_angle):+5.1f} deg {contact} "
                          f"pluck {mon.count('pluck')} pass_down {mon.count('pass_down')} | "
                          f"ev lift {det.count(EventKind.DAMPER_LIFT)} pluck {det.count(EventKind.PLUCK)} "
                          f"touch {det.count(EventKind.DAMPER_TOUCH)} rej {det.n_rejected} | ")
                    if audio is not None:
                        stats = audio.poll_stats() or stats
                        if stats:
                            pl += (f"voices {stats['voices']} xrun {stats['n_underflow']} "
                                   f"dropout {stats['n_dac_jump']} | ")
                    elif args.mute:
                        pl += "muted | "
                else:
                    pl = ""
                print(f"\rforce {force_gf:3.0f} gf | angle {math.degrees(ang):+.3f} deg  dip {key.front_dip() * 1e3:+.2f} mm  "
                      f"omega {om:+.3f} rad/s | jack {smp.jack_rise * 1e3:+.2f} mm  damper {damper} | {pl}step {recent.mean():.0f} us (max {recent.max():.0f}) "
                      f"/ {dt * 1e6:.0f} us  lag {max(0.0, behind) * 1e3:.0f} ms  CPU {cpu_recent:.0f}%   ",
                      end="", flush=True)
        # 以下は修正前の表示(比較用)。1/30 s ごとに GUI へ描画命令を出す
        elif n % max(1, round(1 / (30 * dt))) == 0:
            ang, om = key.joint_state()
            msg = f"angle {math.degrees(ang):+.3f} deg   dip {key.front_dip() * 1e3:+.2f} mm   omega {om:+.3f} rad/s"
            # replaceItemUniqueId で同じ文字列を書き換える(消して描き直すとちらつく)
            text_id = p.addUserDebugText(msg, [px - 0.25, 0, pz + 0.08], [0, 0, 0], textSize=1.2,
                                         replaceItemUniqueId=text_id)
            recent = np.array(step_times[-1000:]) * 1e6
            behind = (time.perf_counter() - t_start) - n * dt  # 正なら実時間に遅れている
            perf = (f"step {recent.mean():.0f} us (max {recent.max():.0f})  "
                    f"budget {dt * 1e6:.0f} us  lag {max(0.0, behind) * 1e3:.0f} ms")
            perf_id = p.addUserDebugText(perf, [px - 0.25, 0, pz + 0.06], [0.3, 0.3, 0.3], textSize=1.0,
                                         replaceItemUniqueId=perf_id)
            fx, fy, fz = key.front_point_world()
            top = [fx, fy, fz + (0.04 if f > 0 else 0.0)]  # 押していないときは長さ 0 の線(見えない)
            arrow_id = p.addUserDebugLine(top, [fx, fy, fz], [0, 0.7, 0], lineWidth=4,
                                          replaceItemUniqueId=arrow_id)

        disp_us = (time.perf_counter() - t_disp) * 1e6

        # 実時間に合わせる(シミュレーション時刻が壁時計より進んでいたら待つ)
        t_wait = time.perf_counter()
        if args.wait == "spin":
            wait_until(t_start + n * dt / args.speed)  # スローモーションでは待ち時間を 1/speed 倍にする
        else:
            lag = n * dt / args.speed - (t_wait - t_start)  # 修正前: 短くても time.sleep する
            if lag > 0:
                time.sleep(lag)
        wait_us = (time.perf_counter() - t_wait) * 1e6
        if args.log:
            ang, _ = key.joint_state()
            log_rows.append((t_loop - t_start, n * dt, keys.get(SPACE, -1), int(pressed), f, ang,
                             (t_kbd - t_loop) * 1e6, disp_us, wait_us))
        if args.seconds and time.perf_counter() - t_start >= args.seconds:
            break
    if p.isConnected(cid):
        p.disconnect(cid)
    final: dict = {}
    if audio is not None:
        final = audio.close()
    if det is not None:
        print()
        report_events(det, final, presses, t_start, args.synth)
    wall = time.perf_counter() - t_start
    cpu_pct = (time.process_time() - cpu_start) / wall * 100
    print()
    tag = f"{args.input}_{args.display}_{args.wait}" + ("_panel" if args.panel else "")
    summary = report_step_times(np.array(step_times), dt)
    summary += f"\nwall {wall:.2f} s, sim {n * dt:.2f} s (speed x{args.speed:g}), CPU {cpu_pct:.0f}% of one core (process total, incl. GUI thread)"
    print(summary.splitlines()[-1])
    out = PROJECT_ROOT / "tests" / "output"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"key_gui_summary_{tag}.txt").write_text(summary + "\n")
    if args.log:
        save_input_log(log_rows, tag)


def report_events(det: KeyEventDetector, final: dict, presses: list[Press], t_start: float,
                  synth: str = "waveguide") -> None:
    """イベントの回数と、遅れの内訳(押した → pluck → 音が出る)を表示し、CSV に書く。

    物理の遅れ = pluck の t_sim − 押し始めた t_sim(シミュレーション時刻。鍵が動いて爪が弦を外れるまで)
    検出の遅れ = pluck を作った perf_counter − 押し始めた perf_counter − 物理の遅れ(実時間からの遅れ + 判定待ち)
    音声の遅れ = スピーカーから出る推定時刻 − pluck を作った perf_counter
                 = キューで待つ(次のコールバックまで)+ 出力バッファ(コールバックの time 情報から)
    押したキーが pybullet に届くまでの遅れ(OS → GUI)はここに含まない(H1 で別に測った)。
    """
    plucks = [e for e in det.events if e.kind == EventKind.PLUCK]
    print(f"events: damper_lift {det.count(EventKind.DAMPER_LIFT)}, pluck {len(plucks)}, "
          f"damper_touch {det.count(EventKind.DAMPER_TOUCH)}, pass_down {det.count(EventKind.PASS_DOWN)}, "
          f"presses {len(presses)}, rejected plucks {det.n_rejected} {dict(det.rejected)}")
    # A4: 機構の接触(機構音の元)。回数と当たる速さの範囲
    for kind in (EventKind.KEY_BOTTOM, EventKind.JACK_RAIL, EventKind.KEY_REST):
        sp = [e.data["speed_mm_s"] for e in det.events if e.kind == kind]
        print(f"  {kind.value}: {len(sp)}" + (f", speed {min(sp):.0f}–{max(sp):.0f} mm/s" if sp else ""))
    records, jump_log = final.get("records", []), final.get("jump_log", [])
    st = final.get("stats")
    from src.audio.synths import load_synth_params
    damper_release = load_synth_params(synth).damper_release  # damper_touch から音が消えるまで [s]
    if st:
        inside, outside = dropouts_while_sounding(records, jump_log, damper_release)
        print(f"audio: callbacks {st['n_callbacks']}, underflow {st['n_underflow']}, other status {st['n_other_status']}, "
              f"callback max {st['cb_max_s'] * 1e3:.2f} ms, max gap {st['cb_gap_max_s'] * 1e3:.1f} ms "
              f"(block {st['blocksize'] / st['fs'] * 1e3:.1f} ms), late (gap > 2 blocks) {st['n_late']}, "
              f"DAC time jumps {st['n_dac_jump']} (while sounding {inside}, in silence {outside})")
        if final.get("late_log"):
            print("  late callbacks (s after start: gap ms): " + ", ".join(
                f"{t - t_start:.2f}:{g * 1e3:.0f}" for t, g in final["late_log"][:20]))
    report_presses(det, presses, records, jump_log, damper_release)
    rec = {(r.kind, r.t_sim): r for r in records}
    rows = []
    for e in plucks:
        prev = [x for x in presses if x.t_sim <= e.t_sim]
        if not prev:
            continue
        ps, pw = prev[-1].t_sim, prev[-1].t_wall
        r = rec.get(("pluck", e.t_sim))
        phys = e.t_sim - ps
        rows.append((ps, e.t_sim, phys, e.t_wall - pw - phys,
                     (r.t_callback - e.t_wall) if r else math.nan, (r.t_dac - r.t_callback) if r else math.nan,
                     (r.t_dac - e.t_wall) if r else math.nan, (r.t_dac - pw) if r else math.nan))
    if not rows:
        return
    a = np.array(rows) * 1e3
    names = ["physics press->pluck", "detect (lag behind sim)", "queue wait", "output buffer", "audio total",
             "press->sound total"]
    for j, nm in enumerate(names, start=2):
        col = a[:, j]
        if np.all(np.isnan(col)):
            continue
        print(f"  {nm:24s}: mean {np.nanmean(col):6.1f} ms  min {np.nanmin(col):6.1f}  max {np.nanmax(col):6.1f}")
    out = PROJECT_ROOT / "tests" / "output"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "h5_gui_latency.csv"
    np.savetxt(path, a, fmt="%.3f", delimiter=",", comments="",
               header="press_sim_ms,pluck_sim_ms,physics_ms,detect_ms,queue_ms,buffer_ms,audio_ms,press_to_sound_ms")
    print(f"latency: {path}")


def report_presses(det: KeyEventDetector, presses: list[Press], records: list, jump_log: list[float],
                   damper_release: float) -> None:
    """打鍵ごとの結果を数えて表示し、CSV に書く(鳴らない原因が物理側か音声側か)。"""
    counts = classify(presses, det.events, det.rejected_log, records, jump_log, damper_release)
    phys = sum(counts[k] for k in PHYSICS_SIDE)
    aud = sum(counts[k] for k in AUDIO_SIDE)
    print(f"presses {len(presses)}: " + ", ".join(f"{k} {v}" for k, v in counts.most_common())
          + f"  | physics side {phys}, audio side {aud}")
    out = PROJECT_ROOT / "tests" / "output"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "h5_gui_presses.csv"
    with open(path, "w") as fh:
        fh.write("press_sim_s,hold_ms,plectrum_above_at_press,damper_touching_at_press,result,reason\n")
        for pr in presses:
            fh.write(f"{pr.t_sim:.3f},{pr.hold_ms:.0f},{int(pr.plectrum_above)},{int(pr.damper_touching)},"
                     f"{pr.result},{pr.reason}\n")
    print(f"presses: {path}")


def save_input_log(rows: list[tuple], mode: str) -> None:
    out = PROJECT_ROOT / "tests" / "output"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"key_gui_input_log_{mode}.csv"
    with open(path, "w") as fh:
        fh.write("wall_s,sim_s,space_state,space_flags,pressed,force_N,angle_rad,kbd_call_us,display_us,wait_us\n")
        for w, s_, st, pr, f, a, k, d, wt in rows:
            fh.write(f"{w:.6f},{s_:.6f},{st},{flag_str(st if st >= 0 else None)},{pr},{f:.5f},{a:.8e},"
                     f"{k:.1f},{d:.1f},{wt:.1f}\n")
    print(f"input log: {path}")


def report_step_times(st: np.ndarray, dt: float) -> str:
    if len(st) == 0:
        return ""
    us = st * 1e6
    line = (f"steps {len(us)}, dt {dt * 1e6:.0f} us | step time mean {us.mean():.1f} us, "
          f"p99 {np.percentile(us, 99):.1f} us, max {us.max():.1f} us "
          f"({us.mean() / (dt * 1e6) * 100:.1f}% of real-time budget)")
    print(line)
    out = PROJECT_ROOT / "tests" / "output"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "key_gui_step_time.csv"
    np.savetxt(path, us, fmt="%.2f", header="step_time_us", comments="")
    print(f"step times: {path}")
    return line


if __name__ == "__main__":
    main()
