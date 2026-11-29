"""ピアノの物理(13 鍵のヘッドレス)で弾いたイベントと、合成した音の測り方(テスト・解析の共通の道具)。

C2: analysis/piano_pa1.py(PA1 の音と P7 の仮の音の比較)と analysis/piano_pa2.py(PA1 と PA2 の比較)を消したときに、
  ほかのスクリプト・テストが使っていた関数だけをここへ移した(中身は変えていない。合成は今の音 src/audio/piano_unison.py)。
    piano_pa1.py から: physics_events / chord_events / scale_events / analyze_y、FORCES_GF・DUR_S
    piano_pa2.py から: chord_peak / callback_time / damper_stop、DUR_S → DECAY_DUR_S
  使っているところ: analysis/piano_pa6.py・k1_loudness.py、tests/test_piano_pa2.py・test_k1_switch.py。
  消した 2 つのスクリプトの本体(古い版との比較の記録)は Git の履歴に残る。
"""
from __future__ import annotations

import math
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))
import piano_pa0 as P  # noqa: E402

from src.audio.piano_unison import render_offline  # noqa: E402
from src.events.types import Event, EventKind as K  # noqa: E402

FS = 48000.0
FORCES_GF = (80, 120, 200, 300, 400, 600, 1000)   # 強さによる変化を測る押す力(PA1 と同じ 7 段)
NOTES = P.NOTES
KEY = P.SYN_KEY
DUR_S = 6.0          # 解析用の合成の長さ(0.1 s 後の値と基本周波数・B を測るには十分)
DECAY_DUR_S = 14.0   # 2 段の減衰を当てはめる長さ(録音 13〜16 s の終わりのフェードの手前まで)
BLOCK = 128


# ====================================================================== 物理 → イベント
def physics_events(notes=NOTES, forces=FORCES_GF, hold: float = 0.8, rest: float = 1.0) -> dict:
    """鍵ごと・押す力ごとに押したまま hold 秒(このあいだのイベントだけ使う)→ 離して rest 秒。PA0 の synth_all と同じ。
    戻り値: {(note, gf): (events(t = 0.05 s から), 打弦の速さ)}"""
    from src.physics.piano.keyboard import PianoKeyboard
    from src.physics.piano.rack import ramp
    kb = PianoKeyboard(share_pose=False)
    dt = kb.dt

    def run(sec, k=None, gf=0.0):
        for i in range(int(round(sec / dt))):
            if k is not None:
                kb.set_force(k, ramp(gf, (i + 1) * dt))
            kb.step()

    out = {}
    try:
        run(0.3)
        for note in notes:
            k = KEY[note]
            for gf in forces:
                n0 = len(kb.ev.events)
                run(hold, k, gf)
                evs = [e for e in kb.ev.events[n0:] if e.key_id == k]
                kb.set_force(k, 0.0)
                run(rest)
                st = [e for e in evs if e.kind == K.HAMMER_STRIKE]
                v = float(st[0].data["velocity"]) if st else float("nan")
                t0 = min(e.t_sim for e in evs)
                out[(note, gf)] = ([Event(e.kind, e.t_sim - t0 + 0.05, e.t_wall, e.key_id, e.string_id, e.data)
                                    for e in evs], v)
    finally:
        kb.close()
    return out


def chord_events(keys, gf: float, pedal: bool, hold: float = 0.6, rest: float = 1.4) -> list[Event]:
    """鍵 keys を同時に押す → 離す(ペダルは最初から踏む/踏まない)。P7 のテスト 6b と同じ作り方。"""
    from src.physics.piano.keyboard import PianoKeyboard
    from src.physics.piano.rack import ramp
    kb = PianoKeyboard(share_pose=False)
    dt = kb.dt
    try:
        # PA2 で直した: 記録の開始をペダルを踏む前にする(前は 300 ステップ後からで、ペダルで出る damper_lift が捨てられ、
        # 「ペダルあり」でも音源のダンパーが下りたままだった)。押し始めの時刻は t = 0.05 + 0.3 s になる
        n0 = len(kb.ev.events)
        kb.set_pedal(pedal)
        for _ in range(300):
            kb.step()
        for i in range(int(round((hold + rest) / dt))):
            for k in keys:
                kb.set_force(k, ramp(gf, (i + 1) * dt) if i * dt < hold else 0.0)
            kb.step()
        evs = list(kb.ev.events[n0:])
    finally:
        kb.close()
    t0 = min(e.t_sim for e in evs)
    return [Event(e.kind, e.t_sim - t0 + 0.05, e.t_wall, e.key_id, e.string_id, e.data) for e in evs]


def scale_events(keys, gf: float, step_s: float = 0.4, hold: float = 0.35) -> list[Event]:
    """鍵 keys を順に押す(step_s おき、hold 秒押す)。"""
    from src.physics.piano.keyboard import PianoKeyboard
    from src.physics.piano.rack import ramp
    kb = PianoKeyboard(share_pose=False)
    dt = kb.dt
    try:
        for _ in range(300):
            kb.step()
        n0 = len(kb.ev.events)
        n_tot = int(round((len(keys) * step_s + 1.0) / dt))
        for i in range(n_tot):
            t = i * dt
            for j, k in enumerate(keys):
                t_on = j * step_s
                kb.set_force(k, ramp(gf, t - t_on + dt) if t_on <= t < t_on + hold else 0.0)
            kb.step()
        evs = list(kb.ev.events[n0:])
    finally:
        kb.close()
    t0 = min(e.t_sim for e in evs)
    return [Event(e.kind, e.t_sim - t0 + 0.05, e.t_wall, e.key_id, e.string_id, e.data) for e in evs]


# ====================================================================== 合成した音の測り方
def analyze_y(y: np.ndarray, note: str, path: Path) -> dict:
    """WAV に書いて PA0 と同じ解析(analysis/piano_pa0.py の analyze)。大きさ・明るさ・倍音の傾き・第 1 倍音・B。"""
    sf.write(path, y.astype(np.float32), int(FS), subtype="FLOAT")
    r = P.analyze(path, note)
    keys = ("peak_dbfs", "rms01_dbfs", "centroid_hz", "slope_all_db_oct", "slope_low_n1_8_db_oct", "f1_fft",
            "cents_f1_et440", "B", "B_fit_rms_cents", "f0_fit")
    return {k: (float(r[k]) if r.get(k) is not None else None) for k in keys}


def chord_peak(pn, evs) -> float:
    """master_gain = 0 dB で 13 鍵の和音を合成したピーク [dBFS](±1 で切られないよう 40 dB 下げて合成し、戻す)。"""
    y = render_offline(evs, FS, 3.0, replace(pn, master_gain_db=-40.0))
    return 20 * math.log10(float(np.abs(y).max())) + 40.0


def callback_time(cls, pn, v: float = 3.5, seconds: float = 2.0, repeats: int = 3) -> dict:
    """13 鍵を同時に打ち(最初のブロックの頭で 13 本)、128 フレームずつ render する時間(オフライン、このプロセスで)。
    最大 / 平均をブロックの長さ(128/48000 = 2.67 ms)で割る。最初の 16 ブロック(43 ms)はハンマーのやり取りが重なる。"""
    res = []
    for _ in range(repeats):
        syn = cls(FS, pn)
        for k in range(13):
            syn.handle(Event(K.DAMPER_LIFT, 0.0, 0.0, k, k, {}))
        for _ in range(20):
            syn.render(BLOCK)
        for k in range(13):
            syn.handle(Event(K.HAMMER_STRIKE, 0.0, 0.0, k, k, dict(velocity=v)))
        ts = []
        for _ in range(int(seconds * FS / BLOCK)):
            t0 = time.perf_counter()
            syn.render(BLOCK)
            ts.append(time.perf_counter() - t0)
        res.append(np.array(ts))
    blk = BLOCK / FS
    return dict(block_ms=blk * 1e3, max_pct=float(np.median([r.max() for r in res])) / blk * 100,
                hammer_blocks_max_pct=float(np.median([r[:16].max() for r in res])) / blk * 100,
                after_pct=float(np.median([r[16:].max() for r in res])) / blk * 100,
                mean_pct=float(np.median([r.mean() for r in res])) / blk * 100)


def damper_stop(pn, pedal: bool) -> dict:
    """C4 を 400 gf で押して 0.8 s で離す(物理)。damper_touch から 40 dB 下がるまでの時間(弦の音、10 ms の RMS)。"""
    evs = chord_events([0], 400.0, pedal=pedal, hold=0.8, rest=3.0)
    y = render_offline(evs, FS, 4.0, pn, mech=False).astype(float)
    touch = [e.t_sim for e in evs if e.kind == K.DAMPER_TOUCH]
    h = int(0.01 * FS)
    env = np.sqrt(np.convolve(y ** 2, np.ones(h) / h, mode="same"))
    if not touch:
        # ペダルあり: 鍵が戻った(key_rest)時刻から 0.5 s で何 dB 下がるか(止まらなければ、弦の自然な減衰だけ)
        rest = [e.t_sim for e in evs if e.kind == K.KEY_REST]
        i0 = int(rest[0] * FS)
        return dict(touch=False, drop_after_0p5s_db=float(20 * np.log10(env[i0 + int(0.5 * FS)] / env[i0])))
    i0 = int(touch[0] * FS)
    ref = env[i0]
    below = np.where(env[i0:] < ref * 0.01)[0]
    return dict(touch=True, t_40db_s=float(below[0] / FS) if len(below) else None,
                drop_after_0p5s_db=float(20 * np.log10(env[i0 + int(0.5 * FS)] / ref)))
