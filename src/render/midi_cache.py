"""M1: MIDI ファイル → 楽譜 → 88 鍵の物理 → 音 を先に計算し、結果を renders/midi_cache/<曲名>_<ハッシュ>/ に保存する。

なぜ先に計算するか: 88 鍵はペダルで全鍵が起きると 1 ステップ 約 5 ms かかり、実時間に間に合わない(E1a)。
  再生の窓(midi_player)と動画の書き出し(auto_video --midi)は、どちらもこの結果を使う。
保存するもの: poses.npz(Recording.save と同じ形)、audio.wav(48 kHz・24 bit・モノラル)、score.json(変換した楽譜)、
  meta.json(数と時間。最後に書くので、これがあれば計算は終わっている)。
ハッシュ: MIDI ファイルの中身 + 物理・音の値のファイル(HASH_GLOBS)+ フレームの速さ + CACHE_VERSION。
  どれか 1 つでも変われば別のフォルダになり、計算し直す。コードを変えて結果が変わるときは CACHE_VERSION を上げる。
"""
from __future__ import annotations

import hashlib
import json
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.physics.key import PROJECT_ROOT

CACHE_ROOT = PROJECT_ROOT / "renders" / "midi_cache"
CACHE_VERSION = "m1-1"
HASH_GLOBS = ("spec/piano/*.yaml", "spec/audio/piano*.yaml", "tools/piano_strike_table.yaml",
              "tools/piano_press_timing.yaml", "tools/tone_presets/piano_*.yaml", "analysis/targets/piano_targets.yaml")
FPS = 60.0


def log(msg: str) -> None:
    print(msg, flush=True)


def input_files() -> list[Path]:
    out: set[Path] = set()
    for g in HASH_GLOBS:
        out.update(PROJECT_ROOT.glob(g))
    return sorted(out)


def cache_key(midi_bytes: bytes, fps: float = FPS) -> str:
    h = hashlib.sha256()
    h.update(f"{CACHE_VERSION}|fps={fps:g}|".encode())
    h.update(hashlib.sha256(midi_bytes).digest())
    for f in input_files():
        h.update(str(f.relative_to(PROJECT_ROOT)).encode())
        h.update(hashlib.sha256(f.read_bytes()).digest())
    return h.hexdigest()[:12]


@dataclass
class Cached:
    dir: Path
    npz: Path
    wav: Path
    score_json: Path
    meta: dict
    computed: bool       # True = 今回計算した / False = 保存した結果を使った


def strike_errors(planned: list[dict], events_t: np.ndarray, events_midi: np.ndarray, kinds: np.ndarray) -> dict:
    """予定(ノートオンの時刻)と hammer_strike の時刻の差。鍵ごとに順番で対にする。"""
    st = kinds == "hammer_strike"
    errs, missing, extra = [], 0, 0
    by_key: dict = {}
    for p in planned:
        by_key.setdefault(p["midi"], []).append(p["t_note"])
    for m, ts in by_key.items():
        s = np.sort(events_t[st & (events_midi == m)])
        ts = sorted(ts)
        missing += max(0, len(ts) - len(s))
        extra += max(0, len(s) - len(ts))
        errs += [float(a - b) for a, b in zip(s, ts)]
    e = np.array(errs) if errs else np.zeros(1)
    return dict(n=len(errs), missing=missing, extra=extra, mean_ms=float(e.mean() * 1e3),
                max_abs_ms=float(np.abs(e).max() * 1e3), p95_abs_ms=float(np.percentile(np.abs(e), 95) * 1e3))


def compute(midi_path: Path, out_dir: Path, fps: float = FPS) -> dict:
    from src.midi.convert import convert_file

    from . import audio_export as A
    from .record import run_physics
    T = {}
    t0 = time.perf_counter()
    song, conv = convert_file(midi_path)
    sc = conv.score
    log(f"score '{sc.name}': {len(sc.notes)} notes ({conv.out_of_range} out of A0..C8 not played, "
        f"{song.dropped_drum} drum notes dropped, {song.merged} merged), {len(sc.pedal)} pedal changes, "
        f"offset {conv.offset * 1e3:.0f} ms, {sc.length:.1f} s. flags {conv.counts}")
    T["convert"] = time.perf_counter() - t0

    t0 = time.perf_counter()

    def prog(t, L, awake):
        log(f"  [physics] {t:5.1f}/{L:.1f} s  awake {awake:2d}  {time.perf_counter() - t0:5.1f} s elapsed")
    rec = run_physics(sc, fps=fps, progress=prog)
    npz = out_dir / "poses.npz"
    rec.save(npz)
    T["physics"] = time.perf_counter() - t0
    from src.events.types import EventKind
    n_st = rec.count(EventKind.HAMMER_STRIKE)
    log(f"physics {T['physics']:.1f} s (step mean {rec.step_us.mean():.0f} us, max {rec.step_us.max():.0f} us), "
        f"hammer_strike {n_st}/{len(sc.notes)}")

    t0 = time.perf_counter()
    evs, dropped = A.to_keys88(rec.events)
    y = A.render(evs, sc.length, progress=lambda t, L: log(f"  [audio] {t:5.1f}/{L:.1f} s"))
    wav = out_dir / "audio.wav"
    A.write_wav24(wav, y)
    T["audio"] = time.perf_counter() - t0
    peak = 20 * np.log10(max(1e-12, float(np.abs(y).max())))
    log(f"audio {T['audio']:.1f} s, peak {peak:.1f} dBFS")

    cj = conv.to_json()
    (out_dir / "score.json").write_text(json.dumps(cj, ensure_ascii=False), encoding="utf-8")
    with np.load(npz) as z:
        err = strike_errors(cj["planned"], z["ev_t"], z["ev_midi"], z["ev_kind"])
    meta = dict(midi=str(midi_path), midi_name=midi_path.name, version=CACHE_VERSION, fps=fps, length=sc.length,
                offset=conv.offset, notes=len(sc.notes), hammer_strike=n_st, out_of_range=conv.out_of_range,
                drum_dropped=song.dropped_drum, merged=song.merged, pedal_changes=len(sc.pedal), flags=conv.counts,
                strike_error=err, peak_dbfs=peak, frames=len(rec.t_frames), times_s=T,
                step_us_mean=float(rec.step_us.mean()), step_us_max=float(rec.step_us.max()),
                song=dict(format=song.format, tracks=song.n_tracks, ticks_per_beat=song.ticks_per_beat,
                          tempos=song.tempos, length=song.length, notes_by_track=song.notes_by_track))
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"strike vs MIDI note on: mean {err['mean_ms']:+.1f} ms, max |err| {err['max_abs_ms']:.1f} ms, "
        f"missing {err['missing']}, extra {err['extra']}")
    return meta


def prepare(midi_path, recompute: bool = False, fps: float = FPS, root: Path = CACHE_ROOT) -> Cached:
    """保存した結果があれば使い、なければ(または recompute)計算する。"""
    midi_path = Path(midi_path)
    key = cache_key(midi_path.read_bytes(), fps)
    d = root / f"{midi_path.stem}_{key}"
    meta_p = d / "meta.json"
    if meta_p.exists() and not recompute:
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        log(f"cache hit: {d} (physics + audio skipped)")
        return Cached(d, d / "poses.npz", d / "audio.wav", d / "score.json", meta, False)
    if d.exists():
        shutil.rmtree(d)        # 途中で止まった計算の残り、または --recompute
    tmp = d.with_name(d.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    log(f"computing {midi_path.name} -> {d}")
    t0 = time.perf_counter()
    meta = compute(midi_path, tmp, fps)
    tmp.rename(d)               # 全部書けてから名前を変える(途中で止めても半端なフォルダを使わない)
    log(f"computed in {time.perf_counter() - t0:.1f} s")
    return Cached(d, d / "poses.npz", d / "audio.wav", d / "score.json", meta, True)
