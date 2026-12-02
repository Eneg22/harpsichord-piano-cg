"""M1: MIDI ファイルの再生専用の窓(ピアノ 88 鍵)。人間は鍵を弾けない。

実行:  .venv/bin/python -m src.render.midi_player --midi <ファイル>.mid [--recompute] [--camera 1|2|3] [--fps 60] [--seconds N]
  --instrument harpsichord は「あとで対応」と出して終わる(今はピアノ 88 鍵だけ)。
  --recompute  保存した結果(renders/midi_cache/)を使わず、計算し直す
  --seconds N  N 秒たったら自動で終わる(動作確認用)
流れ: ① 物理と音を先に計算する(src/render/midi_cache.py。同じ MIDI と同じ値なら保存した結果を使う)
      ② 88 鍵の窓を開く(--mode full の表示と同じ組み立て scene.build_full_scene。GUI では 約 30 秒)
      ③ Space で再生。音(WAV)を sounddevice で鳴らし、音の再生位置を時計にして、その時刻の姿勢を記録から取り出して映す
キー:  Space = 再生 / 一時停止、R = 最初から(止まった状態)、1・2・3 = カメラ(spec/view.yaml の piano.keys88)、
       マウス = PyBullet の標準。ほかのキーは何もしない(鍵は弾けない。標準のショートカットも無効)。
       曲が終わったら、自動で最初に戻って止まる。
時計: 音のコールバックが進めたサンプル数 − 出力の遅れ(stream.latency)= 今スピーカーから出ている時刻。
  その時刻の前後のフレームの姿勢を直線で補間する。前のフレームから動いた鍵(差 > POSE_EPS)だけ模型を書き換える
  (88 鍵の大半は止まっている。GUI の呼び出しは重い)。
M1b: 音は別のプロセス(src/render/midi_audio.py)で鳴らす。M1 では同じプロセスのコールバックが GUI の GIL で待たされ、
  曲の全体にノイズが出た。再生の位置・状態・アンダーランの回数は共有メモリで読み、Space・R は Pipe で送る。
  終わるときに、アンダーランの回数と窓の更新の速さ(Hz)を端末に出す。
窓の更新: 既定 60 Hz。1 秒ごとに 1 回の更新にかかった時間を見て、間に合わなければ 30 Hz に下げて端末に出す。
音: WAV は 48 kHz。出力の装置が 48 kHz で開けなければ、装置の既定に合わせて変換する(scipy.signal.resample_poly、音のプロセスの中)。
窓の隅の表示: PLAYING / PAUSED(PyBullet の文字は英数字だけなので英語)。状態が変わったときと、1・2・3 でカメラを
  替えたとき(表示の位置がカメラで決まるため)だけ書き換える。マウスで視点を動かしたときは追従しない。
"""
from __future__ import annotations

import argparse
import math
import threading
import time
from pathlib import Path

import numpy as np

POSE_EPS = 1e-6          # [rad](レールの高さは [m])。これより小さい差は動いていないとみなす
CAMERA_KEYS = {ord("1"): 1, ord("2"): 2, ord("3"): 3}
SPACE, R_KEYS = ord(" "), (ord("r"), ord("R"))
PLAYING, PAUSED, START = "playing", "paused", "start"


def log(msg: str) -> None:
    print(msg, flush=True)


# ====================================================================== 状態(GUI なしで確かめられる部分)
class PlayerState:
    """再生の位置(サンプル)と、再生中か。音のコールバック(別スレッド)と窓のループの両方から触るので鍵をかける。
      state: PLAYING / PAUSED(途中で止めた)/ START(最初の位置で止まっている)
      toggle(): Space。 reset(): R(最初に戻して止める)。 pull(n): コールバックが n サンプル分を取り出す。
      曲の最後まで出したら、最初に戻って止まる(ended を数える)。"""

    def __init__(self, n_samples: int):
        self.n = int(n_samples)
        self.pos = 0
        self.playing = False
        self.ended = 0
        self.lock = threading.Lock()

    @property
    def state(self) -> str:
        if self.playing:
            return PLAYING
        return START if self.pos == 0 else PAUSED

    def toggle(self) -> str:
        with self.lock:
            self.playing = not self.playing
        return self.state

    def reset(self) -> str:
        with self.lock:
            self.playing = False
            self.pos = 0
        return self.state

    def pull(self, n: int, y: np.ndarray | None = None) -> np.ndarray:
        """n サンプル分の音(止まっているときは無音)。y が None なら位置だけ進める(テスト用)。"""
        out = np.zeros(n, np.float32)
        with self.lock:
            if not self.playing:
                return out
            k = min(n, self.n - self.pos)
            if y is not None and k > 0:
                out[:k] = y[self.pos:self.pos + k]
            self.pos += k
            if self.pos >= self.n:          # 曲の終わり → 最初に戻って止まる
                self.pos = 0
                self.playing = False
                self.ended += 1
        return out


# ====================================================================== 姿勢の補間
class PoseTrack:
    def __init__(self, poses: np.ndarray, fps: float):
        self.poses = poses.astype(np.float64)    # (F, 88, N_POSE)
        self.fps = float(fps)

    def at(self, t: float) -> np.ndarray:
        x = min(max(t * self.fps, 0.0), len(self.poses) - 1.0)
        i = int(x)
        a = x - i
        if a == 0.0 or i + 1 >= len(self.poses):
            return self.poses[i]
        return self.poses[i] * (1.0 - a) + self.poses[i + 1] * a


def changed_keys(cur: np.ndarray, shown: np.ndarray | None) -> np.ndarray:
    if shown is None:
        return np.arange(len(cur))
    return np.nonzero(np.abs(cur - shown).max(axis=1) > POSE_EPS)[0]


class PoseUpdater:
    """模型に姿勢を写す(動いた鍵だけ)。並べ方は scene.set_angles(= keyboard_gui.apply_angles)と同じ。"""

    def __init__(self, kbd):
        self.kbd = kbd
        self.shown: np.ndarray | None = None
        self.last: list | None = None

    def update(self, cur: np.ndarray) -> int:
        from . import scene
        ks = changed_keys(cur, self.shown)
        if len(ks) == 0:
            return 0
        if self.shown is None:
            self.shown = cur.copy()
        else:
            self.shown[ks] = cur[ks]          # 動かなかった鍵は前の値のまま(apply_angles が同じ値を飛ばす)
        self.last = scene.set_angles(self.kbd, self.shown.ravel().tolist(), self.last)
        return len(ks)


# ====================================================================== 窓の隅の表示
def label_position(view_matrix) -> list:
    """カメラの画面の左上あたりの点(カメラの前 0.3 m)。view_matrix は getDebugVisualizerCamera()[2] と同じ形
    (列優先の 4×4)。回転の行 = カメラの右・上・後ろの向き(世界座標)、目の位置 = −Rᵀ·t。"""
    V = np.array(view_matrix, float).reshape(4, 4).T     # 列優先 → 行列
    R, t = V[:3, :3], V[:3, 3]
    right, up, back = R[0], R[1], R[2]
    eye = -R.T @ t
    d = 0.3
    half_h = d * math.tan(math.radians(45.0))     # GUI の視野角は縦 90°
    half_w = half_h * 16 / 9
    return (eye - back * d + up * half_h * 0.85 - right * half_w * 0.7).tolist()


LABEL = {PLAYING: "PLAYING", PAUSED: "PAUSED", START: "PAUSED"}


# ====================================================================== 本体
def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--midi", required=True)
    ap.add_argument("--instrument", choices=["piano", "harpsichord"], default="piano")
    ap.add_argument("--recompute", action="store_true")
    ap.add_argument("--camera", type=int, choices=[1, 2, 3], default=1)
    ap.add_argument("--fps", type=float, default=60.0, help="窓の更新の速さ(間に合わなければ 30 に下げる)")
    ap.add_argument("--seconds", type=float, default=None)
    args = ap.parse_args(argv)
    if args.instrument == "harpsichord":
        print("ハープシコードの MIDI 再生は、あとで対応する(今はピアノ 88 鍵だけ)")
        return
    midi = Path(args.midi)
    if not midi.exists():
        ap.error(f"MIDI ファイルがない: {midi}")

    from src.midi.smf import MidiError

    from .midi_cache import prepare
    t0 = time.perf_counter()
    try:
        c = prepare(midi, recompute=args.recompute)
    except MidiError as ex:
        ap.error(str(ex))
    log(f"① prepared in {time.perf_counter() - t0:.1f} s: {c.meta['notes']} notes, {c.meta['length']:.1f} s "
        f"({'computed' if c.computed else 'cache'})")
    with np.load(c.npz) as z:
        track = PoseTrack(z["poses"], float(z["fps"]))
    # M1b: 音は別のプロセスで鳴らす(GUI の GIL で音のコールバックが待たされないように。src/render/midi_audio.py)
    from .midi_audio import AudioProcess
    audio = AudioProcess(c.wav)
    ainfo = audio.start()
    for m in audio.logs:
        log("   " + m)
    try:
        _run_window(args, track, audio, ainfo)
    finally:
        audio.close()     # 窓を閉じる・Ctrl+C・例外のどれでも、音のプロセスを止める
        log(f"audio process: underruns {audio.final.get('underflow', audio.underflow)} "
            f"in {audio.final.get('callbacks', 0)} callbacks, exit code {audio.proc.exitcode}")


def _run_window(args, track: PoseTrack, audio, ainfo: dict) -> None:
    import pybullet as p

    from . import scene
    from .frames import GUI_WINDOW
    t1 = time.perf_counter()
    cid = p.connect(p.GUI, options=f"--width={GUI_WINDOW[0]} --height={GUI_WINDOW[1]}")
    for flag in (p.COV_ENABLE_GUI, p.COV_ENABLE_KEYBOARD_SHORTCUTS, p.COV_ENABLE_RGB_BUFFER_PREVIEW,
                 p.COV_ENABLE_DEPTH_BUFFER_PREVIEW, p.COV_ENABLE_SEGMENTATION_MARK_PREVIEW):
        p.configureDebugVisualizer(flag, 0)
    p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 0)
    log("② building 88 piano keys (about 30 s in the GUI) ...")
    kbd = scene.build_full_scene(cid, "piano")
    view = scene.load_full_view(instrument="piano")
    cam = args.camera
    p.resetDebugVisualizerCamera(**scene.gui_camera(view, cam))
    p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 1)
    log(f"   built in {time.perf_counter() - t1:.1f} s")
    upd = PoseUpdater(kbd)
    upd.update(track.at(0.0))

    fs, lat = float(ainfo["fs"]), float(ainfo["latency"])
    log(f"③ audio (separate process) {fs:g} Hz{' (resampled)' if ainfo['resampled'] else ''}, latency {lat * 1e3:.1f} ms. "
        f"keys: Space = play/pause | R = rewind | 1 2 3 = camera | mouse = PyBullet default")

    label_id = -1
    shown_label = None

    def show_label(force=False):
        nonlocal label_id, shown_label
        txt = LABEL[audio.state]
        if txt == shown_label and not force:
            return
        shown_label = txt
        pos = label_position(p.getDebugVisualizerCamera()[2])
        col = [0.1, 0.5, 0.1] if txt == "PLAYING" else [0.6, 0.1, 0.1]
        label_id = p.addUserDebugText(txt, pos, textColorRGB=col, textSize=1.4, replaceItemUniqueId=label_id)
    show_label(force=True)

    hz = args.fps
    period = 1.0 / hz
    reason = "window closed"
    t_start = time.perf_counter()
    win_t, win_n, win_work = time.perf_counter(), 0, 0.0
    stats = dict(frames=0, work=[], moved=[], hz_changes=[])
    next_t = time.perf_counter()
    last_state = audio.state
    try:
        while p.isConnected(cid):
            keys = p.getKeyboardEvents()
            if keys.get(SPACE, 0) & p.KEY_WAS_TRIGGERED:
                audio.toggle()
            if any(keys.get(k, 0) & p.KEY_WAS_TRIGGERED for k in R_KEYS):
                audio.reset()
            for code, n in CAMERA_KEYS.items():
                if keys.get(code, 0) & p.KEY_WAS_TRIGGERED:
                    cam = n
                    p.resetDebugVisualizerCamera(**scene.gui_camera(view, cam))
                    show_label(force=True)
            s_now, pos = audio.state, audio.pos
            if s_now != last_state:
                log(f"   {s_now} at {pos / fs:.2f} s (underruns so far {audio.underflow})")
                last_state = s_now
            show_label()
            # 時計 = 音の再生位置 − 出力の遅れ
            t_audio = pos / fs - (lat if s_now == PLAYING else 0.0)
            a = time.perf_counter()
            moved = upd.update(track.at(max(0.0, t_audio)))
            w = time.perf_counter() - a
            stats["frames"] += 1
            stats["work"].append(w)
            stats["moved"].append(moved)
            win_n += 1
            win_work += w
            now = time.perf_counter()
            if now - win_t >= 1.0:
                if hz > 30 and win_work / win_n > 0.8 / hz:   # 1 回の更新が間に合っていない → 30 Hz に下げる
                    hz = 30.0
                    period = 1.0 / hz
                    stats["hz_changes"].append(round(now - t_start, 1))
                    log(f"   window update too slow ({win_work / win_n * 1e3:.1f} ms) -> {hz:g} Hz")
                win_t, win_n, win_work = now, 0, 0.0
            if args.seconds and now - t_start >= args.seconds:
                reason = f"--seconds {args.seconds:g}"
                break
            next_t += period
            d = next_t - time.perf_counter()
            if d > 0:
                time.sleep(d)
            else:
                next_t = time.perf_counter()
    except KeyboardInterrupt:
        reason = "Ctrl+C"
    except p.error:
        reason = "window closed"
    if p.isConnected(cid):
        p.disconnect(cid)
    wk = np.array(stats["work"] or [0.0]) * 1e3
    el = time.perf_counter() - t_start
    log(f"stopped: {reason}. {stats['frames']} updates in {el:.1f} s ({stats['frames'] / max(el, 1e-9):.1f} Hz), "
        f"update mean {wk.mean():.2f} ms, max {wk.max():.2f} ms, moved keys max {max(stats['moved'] or [0])}, "
        f"songs finished {audio.ended}, rate drops at {stats['hz_changes']}")
    log(f"summary: window {stats['frames'] / max(el, 1e-9):.1f} Hz, audio underruns {audio.underflow}")


if __name__ == "__main__":
    main()
