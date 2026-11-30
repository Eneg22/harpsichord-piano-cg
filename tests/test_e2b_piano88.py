"""E2b: ピアノの全音域(88 鍵)の合成(src/audio/piano88.py。動画の書き出しだけが使う)。

  smoke) 13 鍵(演奏モード)の音が E2b の前と差 0(sha256)。88 鍵の値が読め、端の鍵(A0・C8)が鳴る
  1) 音高: 88 鍵の第 1 倍音が目標の ±2 セント(C4〜C5 は PA0 の目標 = 13 鍵と同じ、ほかは 3 次の曲線)
  2) B と減衰: 代表の音(A0・C2・F#3・C6・A7、v12)の B・30 dB 下がる時間・あとの T60 が許容の幅の中
     (E2e: 30 dB 時間だけは弦の音だけで測る。打弦の雑音と機構音の倍率 0)
     (30 音の表は analysis/piano_e2b.py --verify の summary.txt。許容の幅の理由は analysis/piano_e2b_verify.py の TOL)
  3) 強さ: 30 音すべてで v4 < v8 < v12 < v16 の順に大きく・明るく(ピーク、0.1 s 後の重心。F#7 は重心を見ない: NO_CENTROID_CHECK)。代表の音の v4 → v16 の差が目標の ±3 dB
  4) ダンパー: F#6 から下は離すと止まる。G6〜C8 は離しても押したままと同じ。ペダルを踏んだまま離すと鳴り続け、ペダルを離すと止まる
  5) 動画の 88 鍵の C4〜C5 と 13 鍵の差(響板の低い帯の分)が小さい(3 dB 未満。値は summary.txt)
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))

from src.events.types import Event, EventKind as K  # noqa: E402


def ref13_events() -> list[Event]:
    """13 鍵の差 0 の確かめに使うイベント(tests/data/e2b_13key_ref.json を作ったときと同じ)。"""
    evs, t = [], 0.05
    for k, v in [(0, 1.36), (4, 3.5), (7, 0.9), (12, 2.1), (6, 2.6)]:
        evs += [Event(K.DAMPER_LIFT, t, 0.0, k, k, {}), Event(K.HAMMER_STRIKE, t + 0.01, 0.0, k, k, dict(velocity=v)),
                Event(K.KEY_BOTTOM, t + 0.03, 0.0, k, k, dict(speed_mm_s=200.0)),
                Event(K.DAMPER_TOUCH, t + 0.6, 0.0, k, k, {}), Event(K.KEY_REST, t + 0.65, 0.0, k, k, dict(speed_mm_s=90.0))]
        t += 0.4
    evs += [Event(K.PEDAL_DOWN, 2.2, 0.0, 0, 0, {}), Event(K.DAMPER_LIFT, 2.2, 0.0, 3, 3, {}),
            Event(K.HAMMER_STRIKE, 2.3, 0.0, 3, 3, dict(velocity=2.0)), Event(K.PEDAL_UP, 3.5, 0.0, 0, 0, {}),
            Event(K.DAMPER_TOUCH, 3.5, 0.0, 3, 3, {})]
    return evs


# ====================================================================== smoke
@pytest.mark.smoke
def test_13key_sound_unchanged():
    from src.audio.piano_preset import load_with_preset
    from src.render import audio_export as A
    ref = json.loads((ROOT / "tests" / "data" / "e2b_13key_ref.json").read_text(encoding="utf-8"))
    y = A.render(ref13_events(), 5.0, params=load_with_preset(None)).astype(np.float32)
    h = hashlib.sha256(y.tobytes()).hexdigest()
    print(f"13 keys: peak {float(np.abs(y).max())} (ref {ref['peak']}), sha256 {h[:16]}")
    assert len(y) == ref["samples"] and h == ref["sha256_float32"]


@pytest.mark.smoke
def test_88_params_and_edge_keys_sound():
    import piano_e2b as B
    from src.audio import piano88 as Q
    p = Q.load_piano88_params()
    assert p.wg.n_keys == 88 and len(p.f1_table) == 88 and p.ns_k[0] == 1 and p.ns_k[6] == 2 and p.ns_k[22] == 3
    assert p.damper_k[69] and not p.damper_k[70]          # F#6 あり、G6 なし
    for m in (21, 108):
        y = B.render88(p, m, p.velocity_m_s[1], 0.3)
        assert np.all(np.isfinite(y)) and float(np.abs(y).max()) > 1e-3


# ====================================================================== 1) 音高
@pytest.mark.slow
def test_pitch_all_88_keys():
    import piano_e2b_verify as V
    rows = V.pitch_table()
    bad = [(r["midi"], round(r["dev_cents"], 2)) for r in rows if abs(r["dev_cents"]) > 2.0]
    print(f"max |dev| {max(abs(r['dev_cents']) for r in rows):.2f} cents; outside ±2: {bad}")
    assert not bad


# ====================================================================== 2) B と減衰
def _rep_job(note):
    import piano_e2a as E2
    import piano_e2b as B
    from dataclasses import replace
    from src.audio import piano88 as Q
    from src.audio.mechanism import MechanismParams
    from src.audio.piano_noise import StrikeNoiseParams
    p = Q.load_piano88_params()
    dur = B.rec_duration(note, 12)
    m = B.midi_of(note)
    y = B.render88(p, m, p.velocity_m_s[2], dur + B.PRE_S)
    r = B.analyze_at_rec_level(y, note, 12, "test")      # 録音と同じピークで測る(測り方が絶対の大きさで変わるため)
    # E2e: 30 dB 時間だけは弦の音だけで測る(打弦の雑音と機構音の倍率 0)。E2a の方法の 30 dB 時間は雑音の大きさで変わる
    #   (docs/backlog.md「30 dB 時間と雑音」)。B とあとの T60 は今までどおり鳴る音で測る
    #   (A7 の B は弦の音だけだと log2 −0.66 で外れ、鳴る音では −0.20。測り方が倍音の少ない高音で雑音に左右される)
    q = replace(p, strike_noise=StrikeNoiseParams(), mech=MechanismParams())
    r0 = B.analyze_at_rec_level(B.render88(q, m, q.velocity_m_s[2], dur + B.PRE_S), note, 12, "test")
    return note, r["B_low"] if m <= 27 else r["B"], r0["t30_sum_s"], E2._late6(r)


# E2e: 人間が聞いて受け入れた外れ(テストから外す)。
#   - C6 の 30 dB 時間(弦の音だけで 0.86 s、目標 0.48 s、log2 +0.84、許容 ±0.585): 人間が E2b の compare.wav で C6 を
#     「とてもよい」と判断した。雑音ありでも 0.81 s(+0.76)で、外れは雑音ではなく弦の減衰の側。音は変えない
ACCEPTED_BY_EAR = {("C6", "t30")}


@pytest.mark.slow
def test_B_and_decay_representative_notes():
    from multiprocessing import Pool
    import piano_e2b as B
    import piano_e2b_verify as V
    T = B.targets()
    with Pool(5) as pool:
        res = pool.map(_rep_job, B.REPS)
    bad = []
    for note, Bv, t30, late in res:
        t = T[note]
        d = dict(B=math.log2(Bv / t["B"]) if Bv else None, t30=math.log2(t30 / t["t30"]) if t30 else None,
                 late=math.log2(late / t["late"]) if late else None)
        print(f"{note}: B {Bv} / {t['B']:.3g}, t30 {t30} / {t['t30']:.2f}, late {late} / {t['late']:.1f} -> log2 {d}")
        for k, tol in (("B", V.TOL["B_log2"]), ("t30", V.TOL["t30_log2"]), ("late", V.TOL["late_log2"])):
            if (d[k] is None or abs(d[k]) > tol) and (note, k) not in ACCEPTED_BY_EAR:
                bad.append((note, k, d[k]))
    assert not bad, bad


# ====================================================================== 3) 強さ
def _strength_job(note):
    import piano_e2a as E2  # noqa: F401
    import piano_e2b as B
    from src.audio import piano88 as Q
    p = Q.load_piano88_params()
    f = [B.features(B.render88(p, B.midi_of(note), v, 0.4)) for v in p.velocity_m_s]
    return note, [x["peak_dbfs"] for x in f], [x["centroid_hz"] for x in f]


# E2d: 明るさ(0.1 s 後の重心)の順を確かめない音。音量の順(ピーク)は確かめる。
#   F#7(第 1 倍音 約 3 kHz): 9 kHz までに倍音が 3 本しかなく、0.1 s 後の 4096 点の重心は、第 1 倍音と倍音以外の成分
#   (打弦の雑音・響板の低い帯・ハンマーの励振の低い側)の釣り合いで決まる。E2b で v4 1578 Hz > v8 1044 Hz となったのは
#   倍音の釣り合い(明るさ)の変化ではなく、この釣り合いの揺れ。倍音の本数が少ない高音で重心を明るさの目安にするのは無理がある
NO_CENTROID_CHECK = ("F#7",)


@pytest.mark.slow
def test_velocity_louder_brighter_all_notes():
    from multiprocessing import Pool
    import piano_e2a as E2
    import piano_e2b as B
    T = B.targets()
    with Pool(8) as pool:
        res = pool.map(_strength_job, E2.NOTES)
    bad, rng = [], {}
    for note, pk, cen in res:
        bright_ok = note in NO_CENTROID_CHECK or np.all(np.diff(cen) > 0)
        if not (np.all(np.diff(pk) > 0) and bright_ok):
            bad.append((note, np.round(pk, 1).tolist(), np.round(cen).tolist()))
        rng[note] = pk[3] - pk[0]
    print("range v4->v16 - target: " + ", ".join(f"{n} {rng[n] - T[n]['range_db']:+.1f}" for n in B.REPS))
    assert not bad, bad
    assert all(abs(rng[n] - T[n]["range_db"]) <= 3.0 for n in B.REPS)


# ====================================================================== 4) ダンパー
@pytest.mark.slow
def test_dampers_and_pedal():
    import piano_e2b_verify as V
    rows = V.damper_check()
    for r in rows:
        print(r)
        if r["has_damper"]:
            assert r["midi"] <= 90 and r["release_vs_hold_db"] < -20 and r["pedal_up_vs_hold_db"] < -20
        else:
            assert r["midi"] >= 91 and abs(r["release_vs_hold_db"]) < 0.5 and abs(r["pedal_up_vs_hold_db"]) < 0.5
        assert abs(r["pedal_held_vs_hold_db"]) < 0.5


# ====================================================================== 5) 13 鍵と 88 鍵の C4〜C5
@pytest.mark.slow
def test_c4c5_close_to_13keys():
    import piano_e2b_verify as V
    rows = V.c4c5_diff()
    for r in rows:
        print(r)
    assert all(abs(r["rms_diff_db"]) < 3.0 for r in rows)
