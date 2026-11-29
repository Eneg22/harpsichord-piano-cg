"""PA2: 1 音 3 本の弦 + 駒(src/audio/piano_unison.py、spec/audio/piano.yaml)の自動判定。

  1) 5 音の基本周波数(第 1 倍音、3 本の平均の音)が PA0 の目標の ±2 セント、B が ±10 %(200 gf の速さ 1.364 m/s、PA0 の analyze)
  2) C4(押す力 400 gf の速さ): PA2 の 1 と同じ当てはめ(analysis/piano_decay_fit.py)で、
     はじめの T60 / あとの T60 の比が目標の比の 0.5〜2 倍、うなりの周期が目標の 0.5〜2 倍(第 1〜6 倍音の中央値)
  3) 強さによる変化(C4、80 → 1000 gf、物理のヘッドレス): 大きさの幅 15〜30 dB、明るさの比 ≥ 1.6、倍音の傾き(slope_all)が単調に緩やか
  4) ペダルなしで離すと止まる(damper_touch から 40 dB 下がるまで 0.5 s 以内)。3 本とも(弦ごとの遅延線の大きさで)。
     ペダルありでは止まらない(damper_touch が出ず、鍵が戻ってから 0.5 s で 20 dB より小さい減衰)
  5) 13 鍵を 1000 gf・ペダルありで同時に弾いたピークが 0 dBFS 未満
  6) 13 鍵を同時に打ったときの音声の計算時間(オフライン、128 フレーム)がブロックの 50 % 未満
  7) 音声の出力デバイスがあれば: 実際のコールバック(別のプロセス)で 13 鍵同時・連打: hammer_strike → 音 ≤ 20 ms、
     コールバックの最大 < ブロックの 50 %、アンダーラン 0
速く回すとき: pytest tests/test_piano_pa2.py -k "not realtime"
音は spec の値(load_unison_params。演奏の既定の音色 piano_human_v1 を当てはめる前の、録音に合わせ込んだ値)。
C2: 測定の道具を analysis/piano_pa1.py・piano_pa2.py(削除)から analysis/piano_play.py に移した。守る内容は変えていない。
"""
from __future__ import annotations


import os
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import piano_decay_fit as F  # noqa: E402
import piano_pa0 as P  # noqa: E402
import piano_play as A  # noqa: E402

from src.audio.mechanism import MechanismParams  # noqa: E402
from src.audio.piano_unison import UnisonSynth, load_unison_params, render_offline  # noqa: E402
from src.events.types import Event, EventKind as K  # noqa: E402

OUT = ROOT / "tests" / "output" / "pa2"
FS = 48000.0
V_200GF = 1.364
V_400GF = 2.18          # 400 gf の打弦の速さ [m/s](物理の値。2 段の減衰の値は強さにほとんどよらない: pa2_summary.txt)
LATENCY_MAX_MS = 20.0
CB_MAX_FRAC = 0.5


def strike_events(key: int, v: float) -> list[Event]:
    return [Event(K.DAMPER_LIFT, 0.04, 0.0, key, key, {}), Event(K.HAMMER_STRIKE, 0.05, 0.0, key, key, dict(velocity=v))]


@pytest.fixture(scope="module")
def targets():
    return yaml.safe_load(P.TARGETS.read_text())


@pytest.fixture(scope="module")
def five_notes():
    OUT.mkdir(parents=True, exist_ok=True)
    pn, _ = load_unison_params()
    out = {}
    for note in P.NOTES:
        y = render_offline(strike_events(P.SYN_KEY[note], V_200GF), FS, 4.0, pn, mech=False)
        out[note] = A.analyze_y(y, note, OUT / f"test_{note}.wav")
    return out


@pytest.mark.slow
def test_f0_mean_of_3_strings_within_2_cents(five_notes, targets):
    err = {n: five_notes[n]["cents_f1_et440"] - targets["notes"][n]["first_partial_cents_vs_et440"]["value"] for n in P.NOTES}
    print("f1 - target [cents]:", {n: round(e, 3) for n, e in err.items()})
    assert all(abs(e) <= 2.0 for e in err.values()), err


@pytest.mark.slow
def test_B_within_10_percent(five_notes, targets):
    ratio = {n: five_notes[n]["B"] / targets["notes"][n]["B"]["value"] for n in P.NOTES}
    print("B / target:", {n: round(r, 4) for n, r in ratio.items()})
    assert all(abs(r - 1) <= 0.10 for r in ratio.values()), ratio


@pytest.fixture(scope="module")
def c4_decay():
    """C4 を 14 s 鳴らし(押したまま)、第 1〜6 倍音に 2 段の減衰 + うなりを当てはめる。"""
    OUT.mkdir(parents=True, exist_ok=True)
    pn, _ = load_unison_params()
    y = render_offline(strike_events(0, V_400GF), FS, A.DECAY_DUR_S, pn, mech=False)
    path = OUT / "test_C4_decay.wav"
    sf.write(path, y, int(FS), subtype="FLOAT")
    r = P.analyze(path, "C4", keep_tracks=True)
    t, Lm, _ = r["_tracks"]
    fits = F.fit_tracks(t, Lm, [p["floor_db"] for p in r["partials"]], r["note_end_s"], 6)
    nv = F.note_values(F.summarize_partials([fits], 6))
    print("C4 PA2:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in nv.items()})
    return nv


@pytest.mark.slow
def test_c4_early_late_ratio(c4_decay, targets):
    tg = targets["pa2_two_stage_beating"]["notes"]["C4"]["note_value"]["early_late_ratio"]
    q = c4_decay["early_late_ratio"] / tg
    print(f"ratio {c4_decay['early_late_ratio']:.3f} / target {tg} = {q:.2f}")
    assert 0.5 <= q <= 2.0, q


@pytest.mark.slow
def test_c4_beat_period(c4_decay, targets):
    tg = targets["pa2_two_stage_beating"]["notes"]["C4"]["note_value"]["beat_period_s"]
    assert c4_decay["beat_period_s"] is not None
    q = c4_decay["beat_period_s"] / tg
    print(f"beat {c4_decay['beat_period_s']:.3f} s / target {tg} = {q:.2f}")
    assert 0.5 <= q <= 2.0, q


@pytest.fixture(scope="module")
def c4_forces():
    ev = A.physics_events(notes=("C4",))
    pn, _ = load_unison_params()
    out = []
    for gf in A.FORCES_GF:
        evs, v = ev[("C4", gf)]
        r = A.analyze_y(render_offline(evs, FS, A.DUR_S, pn, mech=False), "C4", OUT / f"test_C4_{gf}gf.wav")
        r.update(gf=gf, v=v)
        out.append(r)
    for r in out:
        print(f"C4 {r['gf']:5d} gf: peak {r['peak_dbfs']:.1f} cent {r['centroid_hz']:.0f} slope_all {r['slope_all_db_oct']:.2f}")
    return out


@pytest.mark.slow
def test_c4_level_range(c4_forces):
    rng = c4_forces[-1]["peak_dbfs"] - c4_forces[0]["peak_dbfs"]
    assert 15.0 <= rng <= 30.0, rng


@pytest.mark.slow
def test_c4_brightness_ratio(c4_forces):
    ratio = c4_forces[-1]["centroid_hz"] / c4_forces[0]["centroid_hz"]
    assert ratio >= 1.6, ratio


@pytest.mark.slow
def test_c4_slope_flattens_monotonically(c4_forces):
    s = [r["slope_all_db_oct"] for r in c4_forces]
    assert all(b > a for a, b in zip(s, s[1:])), s


@pytest.mark.smoke
def test_damper_stops_all_3_strings():
    """音源を直接: 打って 1 s 後に damper_touch。0.5 s 後に、3 本それぞれの遅延線の RMS が 40 dB 以上下がっている。"""
    pn, _ = load_unison_params()
    syn = UnisonSynth(FS, replace(pn, mech=MechanismParams()))
    syn.handle(Event(K.DAMPER_LIFT, 0, 0, 0, 0, {}))
    syn.handle(Event(K.HAMMER_STRIKE, 0, 0, 0, 0, dict(velocity=V_400GF)))
    for _ in range(int(1.0 * FS / 128)):
        syn.render(128)
    before = np.sqrt((syn.buf[0:3] ** 2).mean(axis=1))
    syn.handle(Event(K.DAMPER_TOUCH, 0, 0, 0, 0, {}))
    for _ in range(int(0.5 * FS / 128)):
        syn.render(128)
    after = np.sqrt((syn.buf[0:3] ** 2).mean(axis=1))
    drop = 20 * np.log10(after / before)
    print("drop per string [dB]:", drop.round(1))
    assert np.all(drop <= -40.0), drop


@pytest.mark.slow
def test_damper_physics_no_pedal_stops_pedal_rings():
    pn, _ = load_unison_params()
    d = A.damper_stop(pn, pedal=False)
    dp = A.damper_stop(pn, pedal=True)
    print(d, dp)
    assert d["touch"] and d["t_40db_s"] is not None and d["t_40db_s"] <= 0.5, d
    assert not dp["touch"] and dp["drop_after_0p5s_db"] > -20.0, dp


def test_chord_1000gf_pedal_peak_below_0dbfs():
    pn, _ = load_unison_params()
    evs = A.chord_events(list(range(13)), 1000.0, pedal=True)
    assert sum(e.kind == K.HAMMER_STRIKE for e in evs) == 13
    assert sum(e.kind == K.DAMPER_LIFT for e in evs) >= 13      # ペダルで 13 鍵のダンパーが上がっている
    peak = A.chord_peak(pn, evs) + pn.master_gain_db
    print(f"13 keys 1000 gf pedal: peak {peak:.2f} dBFS (master {pn.master_gain_db} dB)")
    assert peak < 0.0


@pytest.mark.realtime
def test_callback_compute_13_keys_offline():
    pn, _ = load_unison_params()
    cb = A.callback_time(UnisonSynth, pn)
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
    """PA1 のテストと同じ: 実際の音声プロセスに hammer_strike を送る(13 鍵同時 × 4 回、連打 1 鍵 20 回 50 ms おき)。"""
    from src.audio.process import AudioProcess
    from src.audio.stream import DEFAULT_BLOCKSIZE, DEFAULT_LATENCY
    pn, _ = load_unison_params()
    audio = AudioProcess(pn, blocksize=DEFAULT_BLOCKSIZE, latency=DEFAULT_LATENCY)
    sent = []
    try:
        time.sleep(0.5)
        for k in range(13):
            audio.post(Event(K.DAMPER_LIFT, 0.0, time.perf_counter(), k, k, {}))
        for _ in range(4):
            for k in range(13):
                e = Event(K.HAMMER_STRIKE, 0.0, time.perf_counter(), k, k, dict(velocity=3.5))
                audio.post(e)
                sent.append(e.t_wall)
            time.sleep(0.6)
        for _ in range(20):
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
           f"block {blk * 1e3:.2f} ms; underflow {st['n_underflow']}, late {st['n_late']}")
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "realtime_audio.txt", "a") as fh:
        fh.write(f"{time.strftime('%H:%M:%S')} {msg}\n")
    print(msg)
    assert len(recs) == len(sent)
    assert lat.max() <= LATENCY_MAX_MS, msg
    assert st["cb_max_s"] < CB_MAX_FRAC * blk, msg
    assert st["n_underflow"] == 0, msg

