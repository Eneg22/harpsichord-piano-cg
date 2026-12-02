"""E1a: 自動演奏の動画の書き出し。曲を最後まで先に計算し(物理 → 音 → 絵)、音付きの MP4 にする。

実行:  .venv/bin/python -m src.render.auto_video --instrument piano --demo --out tests/output/e1a/demo.mp4
         [--camera 1|2|3] [--width 1920 --height 1080] [--fps 60] [--supersample 2] [--seconds N] [--workers N]
  --demo        組み込みの試し弾き(src/render/score.py の demo_score、約 30 秒)。MIDI ファイルは M1
  --seconds N   先頭の N 秒だけ(試し用)
  --supersample 2 倍の大きさで描いて縮める(ギザギザを減らす)
  --workers     フレームを描くプロセスの数(既定 = CPU の数 − 2)
E1b: --instrument harpsichord = ハプシコード 61 鍵(F1〜F6)。試し弾きは score.harpsichord_demo_score、物理は
  record.run_physics_harpsichord、音は src/audio/harpsichord61.py(audio_export.to_keys61)、カメラは spec/view.yaml の harpsichord.keys61。
  段の流れはピアノと同じ。
M1: --midi <ファイル>.mid(--demo の代わり。ピアノ 88 鍵だけ)。① ② は src/render/midi_cache.py が行い、結果を
  renders/midi_cache/ に保存する(同じ MIDI と同じ値なら計算を飛ばす。--recompute で計算し直す)。--seconds は先頭の N 秒の
  フレームだけを描く(物理と音は曲全体の保存した結果を使う)。③ ④ は --demo と同じ。

段(どれも実時間の待ちなし。各段の時間と進み具合を端末に出す):
  ① 物理: 88 鍵の DIRECT で楽譜を最後まで回す(record.run_physics)→ <out>_poses.npz(フレームごとの姿勢と全イベント)
  ② 音:   イベントから WAV(48 kHz・24 bit、88 鍵。audio_export。E1a は C4〜C5 だけ)→ <out>.wav
  ③ 絵:   フレームを ER_TINY_RENDERER(DIRECT)で描く。プロセスを並べて描き、順番どおりに ffmpeg へパイプで渡す
          (PNG に書き溜めない)。GUI + ER_BULLET_HARDWARE_OPENGL は、この Mac では tiny より遅かった(1920×1080 × 2 倍で
          4.4 s / 1.7 s。組み立ても 31 s / 0.4 s)ので使わない(E1a の比較。tests/e1a_renderer_compare.py)
  ④ ffmpeg: H.264(libx264、yuv420p)+ AAC 320 kbps。ffmpeg は外部コマンド(Python の依存は足さない)
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

from src.physics.key import PROJECT_ROOT

OUT_DIR = PROJECT_ROOT / "tests" / "output" / "e1a"


def log(msg: str) -> None:
    print(msg, flush=True)


# ====================================================================== ③ フレームを描くプロセス
_W: dict = {}


def _worker_init(npz: str, width: int, height: int, ss: int, camera: int, instrument: str = "piano") -> None:
    import signal
    signal.signal(signal.SIGINT, signal.SIG_IGN)   # Ctrl+C は親が受けて止める
    from .frames import Renderer
    with np.load(npz) as z:
        _W["poses"] = z["poses"]
    _W["r"] = Renderer("tiny", width, height, ss, camera, instrument=instrument)


def _worker_frame(i: int) -> bytes:
    vals = _W["poses"][i].astype(np.float64).ravel().tolist()
    return _W["r"].frame(vals).tobytes()


def ffmpeg_cmd(out: Path, wav: Path, w: int, h: int, fps: float) -> list[str]:
    return ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-framerate", f"{fps:g}", "-i", "-",
            "-i", str(wav), "-map", "0:v", "-map", "1:a",
            "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "320k", "-ac", "2", "-shortest", "-movflags", "+faststart", str(out)]


def render_video(npz: Path, wav: Path, out: Path, n_frames: int, width: int, height: int, fps: float, ss: int,
                 camera: int, workers: int, instrument: str = "piano") -> dict:
    proc = subprocess.Popen(ffmpeg_cmd(out, wav, width, height, fps), stdin=subprocess.PIPE)
    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    done = 0
    try:
        with ctx.Pool(workers, initializer=_worker_init, initargs=(str(npz), width, height, ss, camera, instrument)) as pool:
            for buf in pool.imap(_worker_frame, range(n_frames), chunksize=1):   # imap は順番どおりに返す
                proc.stdin.write(buf)
                done += 1
                if done % max(1, int(fps)) == 0 or done == n_frames:
                    el = time.perf_counter() - t0
                    log(f"  [frames] {done}/{n_frames}  {el:.0f} s elapsed, {el / done:.3f} s/frame, "
                        f"eta {el / done * (n_frames - done):.0f} s")
    finally:
        proc.stdin.close()
    t1 = time.perf_counter()
    rc = proc.wait()
    t2 = time.perf_counter()
    if rc != 0:
        raise RuntimeError(f"ffmpeg が失敗した(終了コード {rc})")
    return dict(frames_s=t1 - t0, ffmpeg_tail_s=t2 - t1)


# ====================================================================== 全体
def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instrument", choices=["piano", "harpsichord"], required=True)
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--midi", default=None)            # M1: MIDI ファイル(ピアノ 88 鍵)
    ap.add_argument("--recompute", action="store_true")   # M1: 保存した結果を使わない
    ap.add_argument("--out", required=True)
    ap.add_argument("--camera", type=int, choices=[1, 2, 3], default=1)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--fps", type=float, default=60.0)
    ap.add_argument("--supersample", type=int, default=2)
    ap.add_argument("--seconds", type=float, default=None)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    args = ap.parse_args(argv)
    harp = args.instrument == "harpsichord"     # E1b: ハプシコード 61 鍵
    if args.demo == bool(args.midi):
        ap.error("--demo か --midi <ファイル> のどちらか 1 つ")
    if args.midi and harp:
        ap.error("ハープシコードの MIDI は、あとで対応する(今はピアノ 88 鍵だけ)")
    if shutil.which("ffmpeg") is None:
        ap.error("ffmpeg が見つからない(PATH)")
    if args.width % 2 or args.height % 2:
        ap.error("幅と高さは偶数(yuv420p のため)")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    npz, wav = out.with_name(out.stem + "_poses.npz"), out.with_suffix(".wav")

    if args.midi:
        main_midi(args, out, npz, wav)
        return

    from . import audio_export as A
    from .record import run_physics, run_physics_harpsichord
    from .score import demo_score, harpsichord_demo_score, truncate
    score = harpsichord_demo_score() if harp else demo_score()
    if args.seconds:
        score = truncate(score, args.seconds)
    T: dict = {}
    t_all = time.perf_counter()
    log(f"score '{score.name}': {len(score.notes)} notes, {len(score.pedal)} pedal changes, {score.length:.1f} s")

    # ① 物理
    t0 = time.perf_counter()

    def prog(t, L, awake):
        log(f"  [physics] {t:5.1f}/{L:.1f} s  {'pressed' if harp else 'awake'} {awake:2d}  "
            f"{time.perf_counter() - t0:5.1f} s elapsed")
    rec = (run_physics_harpsichord if harp else run_physics)(score, fps=args.fps, progress=prog)
    rec.save(npz)
    T["physics"] = time.perf_counter() - t0
    from src.events.types import EventKind
    log(f"① physics {T['physics']:.1f} s (step mean {rec.step_us.mean():.0f} us, max {rec.step_us.max():.0f} us), "
        f"{'pluck' if harp else 'hammer_strike'} {rec.count(EventKind.PLUCK if harp else EventKind.HAMMER_STRIKE)}"
        f"/{len(score.notes)} notes, frames {len(rec.t_frames)} "
        f"-> {npz} ({npz.stat().st_size / 1e6:.1f} MB)")

    # ② 音
    t0 = time.perf_counter()
    evs, dropped = A.to_keys61(rec.events) if harp else A.to_keys88(rec.events)
    y = A.render(evs, score.length, params=A.synth_params_harpsichord() if harp else None,
                 progress=lambda t, L: log(f"  [audio] {t:5.1f}/{L:.1f} s"))
    A.write_wav24(wav, y)
    T["audio"] = time.perf_counter() - t0
    log(f"② audio {T['audio']:.1f} s: {len(evs)} events to synth, {dropped} dropped "
        f"(not {'F1..F6' if harp else 'A0..C8'}), peak {20 * np.log10(max(1e-12, float(np.abs(y).max()))):.1f} dBFS -> {wav}")

    # ③ ④ 絵と ffmpeg
    log(f"③ frames: {len(rec.t_frames)} x {args.width}x{args.height} (supersample {args.supersample}), "
        f"camera {args.camera}, {args.workers} workers")
    t0 = time.perf_counter()
    r = render_video(npz, wav, out, len(rec.t_frames), args.width, args.height, args.fps, args.supersample,
                     args.camera, args.workers, args.instrument)
    T["frames+ffmpeg"] = time.perf_counter() - t0
    T["total"] = time.perf_counter() - t_all
    log(f"④ ffmpeg (after last frame) {r['ffmpeg_tail_s']:.1f} s -> {out} ({out.stat().st_size / 1e6:.1f} MB)")
    log("times [s]: " + ", ".join(f"{k} {v:.1f}" for k, v in T.items()))


def main_midi(args, out: Path, npz: Path, wav: Path) -> None:
    """M1: MIDI ファイルから。物理と音は保存した結果(なければ計算)、絵と ffmpeg は --demo と同じ。"""
    from src.midi.smf import MidiError

    from .midi_cache import prepare
    T: dict = {}
    t_all = time.perf_counter()
    midi = Path(args.midi)
    if not midi.exists():
        raise SystemExit(f"MIDI ファイルがない: {midi}")
    try:
        c = prepare(midi, recompute=args.recompute, fps=args.fps)
    except MidiError as ex:
        raise SystemExit(str(ex))
    T["physics+audio"] = time.perf_counter() - t_all
    shutil.copyfile(c.npz, npz)      # --demo と同じく、MP4 の横に姿勢の記録と WAV を残す
    shutil.copyfile(c.wav, wav)
    n_frames = int(c.meta["frames"])
    if args.seconds:
        n_frames = min(n_frames, int(round(args.seconds * args.fps)))
    log(f"①② {'computed' if c.computed else 'cache'} {T['physics+audio']:.1f} s: {c.meta['notes']} notes, "
        f"hammer_strike {c.meta['hammer_strike']}, {c.meta['length']:.1f} s -> {npz}, {wav}")
    log(f"③ frames: {n_frames} x {args.width}x{args.height} (supersample {args.supersample}), "
        f"camera {args.camera}, {args.workers} workers")
    t0 = time.perf_counter()
    r = render_video(npz, wav, out, n_frames, args.width, args.height, args.fps, args.supersample,
                     args.camera, args.workers, "piano")
    T["frames+ffmpeg"] = time.perf_counter() - t0
    T["total"] = time.perf_counter() - t_all
    log(f"④ ffmpeg (after last frame) {r['ffmpeg_tail_s']:.1f} s -> {out} ({out.stat().st_size / 1e6:.1f} MB)")
    log("times [s]: " + ", ".join(f"{k} {v:.1f}" for k, v in T.items()))


if __name__ == "__main__":
    main()
