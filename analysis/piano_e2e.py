"""E2e: ピアノの全音域の音の締め。確かめ用の WAV を tests/output/e2e/ に書く(音の値は変えない)。

実行:  .venv/bin/python analysis/piano_e2e.py
  noise_low_check.wav  A0・C2・F#3 を、決めた低音の雑音の値(spec/audio/piano88.yaml の strike_noise.range_offset)で。
                       E2d の noise_low.wav の該当部分(A0 7.0 s・C2 31.5 s・F#3 42.0 s)と同じ作り方(各 3 s、間 0.5 s、
                       2.2 s で離す、v8、C4 300 gf の物理の表のイベント)。E2d の WAV の該当部分との差も測って e2e_out.json に書く
  demo.wav             試し弾きの楽譜(src/render/score.py の demo_score、88 鍵、約 31.5 s)の音だけ(物理 → 音。動画と同じ経路)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))
import piano_e2b as B  # noqa: E402
import piano_e2b_verify as V  # noqa: E402
import piano_e2c as C  # noqa: E402

from src.audio import piano88 as Q  # noqa: E402
from src.render.audio_export import read_wav24, write_wav24  # noqa: E402

OUT = ROOT / "tests" / "output" / "e2e"
E2D_WAV = ROOT / "tests" / "output" / "e2d" / "noise_low.wav"
FS = B.FS
PRE = B.PRE_S
SEG, GAP, REL = 3.0, 0.5, 2.2                     # E2d の write_noise_low と同じ
E2D_START = {"A0": 7.0, "C2": 31.5, "F#3": 42.0}  # E2d の noise_low.wav で、人間が選んだ値の行の開始 [s]
E2D_ROW = {"A0": "低音 −12 dB(掛けた値 −12)", "C2": "なし(雑音・機構音なし)", "F#3": "低音 −12 dB(掛けた値 −6)"}


def log(*a):
    print(*a, flush=True)


def fade(z, s=0.03):
    return C.fade(z, s)      # E2d と同じフェード


def write_noise_low_check(p) -> dict:
    ref, _ = read_wav24(E2D_WAV) if E2D_WAV.exists() else (None, None)
    out, rows, t = [], [], 0.0
    for note in ("A0", "C2", "F#3"):
        m = B.midi_of(note)
        q = B.one_key(p, m)
        y, _ = C.render(q, V.table_events(0, PRE, PRE + REL, v=p.velocity_m_s[1]), SEG)
        y = fade(y)
        r = dict(start_s=round(t, 2), end_s=round(t + SEG, 2), note=note, applied_db=float(q.noise_mech_offset_db_k[0]),
                 e2d_row=E2D_ROW[note], e2d_start_s=E2D_START[note])
        if ref is not None:
            a = int(round(E2D_START[note] * FS))
            z = ref[a:a + len(y)].astype(float)
            yq = np.round(np.clip(y.astype(float), -1, 1) * 8388607.0) / 8388607.0     # 24 bit に丸めて比べる
            d = yq - z
            r["diff_vs_e2d_dbfs_peak"] = round(float(20 * np.log10(max(1e-12, np.abs(d).max()))), 1)
            r["diff_vs_e2d_rel_db"] = round(float(10 * np.log10(max(1e-24, np.sum(d ** 2)) / np.sum(z ** 2))), 1)
        rows.append(r)
        out += [y, np.zeros(int(GAP * FS), np.float32)]
        t += SEG + GAP
    write_wav24(OUT / "noise_low_check.wav", np.concatenate(out).astype(np.float32))
    return dict(file="noise_low_check.wav", rows=rows)


def write_demo(p) -> dict:
    from src.render import audio_export as A
    from src.render.record import run_physics
    from src.render.score import demo_score
    score = demo_score()
    t0 = time.perf_counter()
    rec = run_physics(score, fps=60.0)
    t_phys = time.perf_counter() - t0
    evs, dropped = A.to_keys88(rec.events)
    y = A.render(evs, score.length, params=p)
    A.write_wav24(OUT / "demo.wav", y)
    return dict(file="demo.wav", notes=len(score.notes), length_s=score.length, dropped=dropped,
                physics_s=round(t_phys, 1), peak_dbfs=round(float(20 * np.log10(np.abs(y).max())), 2))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    p = Q.load_piano88_params()
    W = dict(noise_low_check=write_noise_low_check(p))
    for r in W["noise_low_check"]["rows"]:
        log(r)
    W["demo"] = write_demo(p)
    log(W["demo"])
    W["elapsed_s"] = round(time.perf_counter() - t0, 1)
    (OUT / "e2e_out.json").write_text(json.dumps(W, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
