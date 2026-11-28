"""PA1: ハンマーと弦のやり取り(src/audio/piano.py、spec/audio/piano.yaml)の自動判定。

  1) C4・D#4・F#4・A4・C5 の基本周波数(第 1 倍音)が PA0 の目標の ±2 セント、B が PA0 の目標の ±10 %
     (200 gf の打弦の速さ 1.364 m/s で合成し、PA0 と同じ方法 analysis/piano_pa0.py の analyze で測る)
  2) C4、押す力 80〜1000 gf(物理のヘッドレスで打弦の速さを求める):
     倍音の傾きが押す力とともに単調に緩やか、80 gf で −20 dB/oct 以下、1000 gf で −14 ± 3 dB/oct、
     明るさの比(1000 gf ÷ 80 gf)≥ 1.8、大きさの幅(ピーク、80 → 1000 gf)15〜30 dB
     倍音の傾きは PA0 の slope_all(0.1 s 後、測れた倍音すべて)で判定する。指示の数値(録音の弱い音 −22〜−26、強い音 −14)が
     この値なので(n1〜8 の傾きでは録音の C4 は −18 → −9)。n1〜8 の値は記録だけ(analysis/piano_pa1.py)
  3) 13 鍵を 1000 gf・ペダルありで同時に弾いたピークが 0 dBFS 未満(spec の全体の音量で)
  4) 13 鍵を同時に打ったときの音声の計算時間(128 フレームの render、オフライン)がブロックの長さの 50 % 未満
  5) 音声の出力デバイスがあれば: 実際のコールバック(別のプロセス)で 13 鍵を同時に打つ・連打する:
     hammer_strike → 音(DAC の推定時刻)≤ 20 ms、コールバックの最大の計算時間 < ブロックの 50 %、アンダーラン 0
速く回すとき: pytest tests/test_piano_pa1.py -k "not realtime"
"""
from __future__ import annotations

import math
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import piano_pa0 as P  # noqa: E402
import piano_pa1 as A  # noqa: E402

from src.audio.piano import load_piano_params, render_offline  # noqa: E402
from src.events.types import Event, EventKind as K  # noqa: E402

OUT = ROOT / "tests" / "output" / "pa1"
FS = 48000.0
V_200GF = 1.364          # 200 gf の打弦の速さ [m/s](P6・PA0 の物理の値)
F0_TOL_CENTS = 2.0
B_TOL = 0.10
LATENCY_MAX_MS = 20.0
CB_MAX_FRAC = 0.5


def synth_strike(key: int, v: float, dur: float = 4.0) -> np.ndarray:
    pn, _ = load_piano_params()
    evs = [Event(K.DAMPER_LIFT, 0.04, 0.0, key, key, {}), Event(K.HAMMER_STRIKE, 0.05, 0.0, key, key, dict(velocity=v))]
    return render_offline(evs, FS, dur, pn, mech=False)


@pytest.fixture(scope="module")
def targets():
    return yaml.safe_load(P.TARGETS.read_text())["notes"]


@pytest.fixture(scope="module")
def five_notes():
    OUT.mkdir(parents=True, exist_ok=True)
    return {note: A.analyze_y(synth_strike(P.SYN_KEY[note], V_200GF), note, OUT / f"test_{note}.wav") for note in P.NOTES}


@pytest.mark.slow
def test_f0_within_2_cents_of_targets(five_notes, targets):
    err = {n: five_notes[n]["cents_f1_et440"] - targets[n]["first_partial_cents_vs_et440"]["value"] for n in P.NOTES}
    print("f1 - target [cents]:", {n: round(e, 3) for n, e in err.items()})
    assert all(abs(e) <= F0_TOL_CENTS for e in err.values()), err


@pytest.mark.slow
def test_B_within_10_percent_of_targets(five_notes, targets):
    ratio = {n: five_notes[n]["B"] / targets[n]["B"]["value"] for n in P.NOTES}
    print("B / target:", {n: round(r, 4) for n, r in ratio.items()})
    assert all(abs(r - 1) <= B_TOL for r in ratio.values()), ratio


@pytest.fixture(scope="module")
def c4_forces():
    """C4 を 7 段の押す力で: 物理 → イベント → PA1 の音(弦のみ)→ PA0 の解析。"""
    ev = A.physics_events(notes=("C4",))
    pn, _ = load_piano_params()
    out = []
    for gf in A.FORCES_GF:
        evs, v = ev[("C4", gf)]
        r = A.analyze_y(render_offline(evs, FS, A.DUR_S, pn, mech=False), "C4", OUT / f"test_C4_{gf}gf.wav")
        r.update(gf=gf, v=v)
        out.append(r)
    for r in out:
        print(f"C4 {r['gf']:5d} gf v {r['v']:.3f}: peak {r['peak_dbfs']:.1f} cent {r['centroid_hz']:.0f} "
              f"slope_all {r['slope_all_db_oct']:.2f} n1-8 {r['slope_low_n1_8_db_oct']:.2f}")
    return out


@pytest.mark.slow
def test_c4_slope_flattens_monotonically(c4_forces):
    s = [r["slope_all_db_oct"] for r in c4_forces]
    assert all(b > a for a, b in zip(s, s[1:])), s


@pytest.mark.slow
def test_c4_slope_80gf_and_1000gf(c4_forces):
    s80, s1k = c4_forces[0]["slope_all_db_oct"], c4_forces[-1]["slope_all_db_oct"]
    assert s80 <= -20.0, s80
    assert abs(s1k - (-14.0)) <= 3.0, s1k


@pytest.mark.slow
def test_c4_brightness_ratio(c4_forces):
    ratio = c4_forces[-1]["centroid_hz"] / c4_forces[0]["centroid_hz"]
    print(f"centroid 1000/80 gf = {ratio:.3f}")
    assert ratio >= 1.8, ratio


@pytest.mark.slow
def test_c4_level_range(c4_forces):
    rng = c4_forces[-1]["peak_dbfs"] - c4_forces[0]["peak_dbfs"]
    print(f"peak range 80 -> 1000 gf = {rng:.2f} dB")
    assert 15.0 <= rng <= 30.0, rng


def test_chord_1000gf_pedal_peak_below_0dbfs():
    pn, _ = load_piano_params()
    evs = A.chord_events(list(range(13)), 1000.0, pedal=True)
    assert sum(e.kind == K.HAMMER_STRIKE for e in evs) == 13
    peak = A.chord_peak(pn, evs) + pn.master_gain_db
    print(f"13 keys 1000 gf pedal: peak {peak:.2f} dBFS (master {pn.master_gain_db} dB)")
    assert peak < 0.0


@pytest.mark.realtime
def test_callback_compute_13_keys_offline():
    pn, _ = load_piano_params()
    cb = A.callback_time(pn)
    print(cb)
    assert cb["max_pct"] < CB_MAX_FRAC * 100, cb


def audio_available() -> bool:
    if os.environ.get("P6_NO_AUDIO"):
        return False
    try:
        import sounddevice as sd
        sd.query_devices(kind="output")
        return True
    except Exception:
        return False


@pytest.mark.realtime
@pytest.mark.skipif(not audio_available(), reason="音声の出力デバイスがない(または P6_NO_AUDIO)")
def test_realtime_audio_13_keys_latency_and_callback():
    """実際の音声プロセス(GUI と同じ AudioProcess)に hammer_strike を送る: 13 鍵同時 × 4 回、連打(1 鍵 20 回、50 ms おき)。"""
    from src.audio.process import AudioProcess
    from src.audio.stream import DEFAULT_BLOCKSIZE, DEFAULT_LATENCY
    pn, _ = load_piano_params()
    audio = AudioProcess(pn, blocksize=DEFAULT_BLOCKSIZE, latency=DEFAULT_LATENCY)
    sent = []
    try:
        time.sleep(0.5)
        for k in range(13):
            audio.post(Event(K.DAMPER_LIFT, 0.0, time.perf_counter(), k, k, {}))
        for rep in range(4):
            for k in range(13):
                e = Event(K.HAMMER_STRIKE, 0.0, time.perf_counter(), k, k, dict(velocity=3.5))
                audio.post(e)
                sent.append(e.t_wall)
            time.sleep(0.6)
        for i in range(20):
            e = Event(K.HAMMER_STRIKE, 0.0, time.perf_counter(), 0, 0, dict(velocity=1.4))
            audio.post(e)
            sent.append(e.t_wall)
            time.sleep(0.05)
        time.sleep(0.5)
    finally:
        final = audio.close()
    st = final.get("stats", {})
    recs = [r for r in final.get("records", []) if r.kind == "hammer_strike"]
    lat = np.array([(r.t_dac - r.t_event) * 1e3 for r in recs])
    blk = st["blocksize"] / st["fs"]
    msg = (f"strikes sent {len(sent)}, recorded {len(recs)}; strike->sound median {np.median(lat):.1f} ms, "
           f"max {lat.max():.1f} ms; callback max {st['cb_max_s'] * 1e3:.3f} ms = {st['cb_max_s'] / blk * 100:.1f} % of "
           f"block {blk * 1e3:.2f} ms; underflow {st['n_underflow']}, late {st['n_late']}, dac jumps {st['n_dac_jump']}")
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "realtime_audio.txt", "a") as fh:
        fh.write(f"{time.strftime('%H:%M:%S')} {msg}\n")
    print(msg)
    assert len(recs) == len(sent)
    assert lat.max() <= LATENCY_MAX_MS, msg
    assert st["cb_max_s"] < CB_MAX_FRAC * blk, msg
    assert st["n_underflow"] == 0, msg
