"""E2d: 88 鍵の低音の直し(analysis/piano_e2d.py)と、打弦の雑音の音域ごとの大きさ。合成は src/audio/piano88.py。

  smoke) E2d の値が読める(60 Hz 未満の帯 2 段・鍵ごとの損失の傾き・雑音の倍率)。演奏モード(13 鍵)は tests/test_e2b_piano88.py の smoke
  1) A0・C2: 帯ごとの減衰と第 1〜3 倍音の大きさが録音に近づく(E2b より誤差が小さいか、許容の幅の中)
     許容の幅 = 3 dB + 録音の左右の差(同じ録音でもマイクの位置でこれだけ違う = 録音側の測りのばらつき)。
     3 dB: 倍音の大きさ・帯の大きさの聞き分けの目安(1〜2 dB)より少し広く、合成と録音の部屋の違いを見込んだ値(assumed)
  2) C4〜C5: 88 鍵の音から 60 Hz 未満の帯を外すと E2b と差 0(sha256)。帯の分の差は 0.05 dB 以下
     E2e: 人間が聞いて受け入れた 4 点(ACCEPTED_BY_EAR)は外す
  3) 雑音: C6〜C8 が −12 dB、C5 → C6 は 1 半音あたり 1 dB ずつ(段なし)、C4〜C5 は 0。低音は A0 −12・C2 −60・F#3 −6 dB(smoke)
  4) は既存のテスト(tests/test_e2b_piano88.py の slow。F#7 の明るさは理由を書いて外した)と、ハプシコードのテスト
"""
from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))

TOL_BASE_DB = 3.0

# E2e: 人間が聞いて受け入れた外れ(テストから外す)。人間が E2d の step_A0.wav・step_C2.wav・compare.wav を聞き、
#   ピアノの音はこれで完成とした(これ以上の合わせ込みはしない)。値は E2d の summary.txt(合成 − 録音 v8)。
#   - A0 の第 3 倍音(−10.8 dB): 打点・ハンマー側の問題と思われ、直し 1〜3 の範囲では動かない(docs/backlog.md「A0 の第 3 倍音」)
#   - C2 の 20〜125 Hz(+10.1 dB): 第 1 倍音の減衰が速すぎる形(駒の G が周波数によらない)の影響。直す候補の直し 4 は
#     人間が聞いて採らなかった(docs/backlog.md「低音の第 1 倍音の減衰」)
#   - C2 の 1〜2 kHz(+6.4 dB)・2〜4 kHz(+3.9 dB): 直し 1(弦の損失)の結果。人間が compare.wav を聞いて今のままでよいとした
ACCEPTED_BY_EAR = {("A0", "n3"), ("C2", "20-125 Hz"), ("C2", "1000-2000 Hz"), ("C2", "2000-4000 Hz")}


# ====================================================================== smoke
@pytest.mark.smoke
def test_e2d_params():
    from src.audio import piano88 as Q
    p = Q.load_piano88_params()
    sp = Q.load_spec(Q.SPEC88)[0]["soundboard"]
    n_sub = len(sp["sub_freqs"])
    assert n_sub == 2 and tuple(p.soundboard.freqs_hz[:n_sub]) == tuple(sp["sub_freqs"])
    assert all(g < 0 for g in p.soundboard.gains_db[:n_sub])
    assert len(p.T60_exp_k) == 88 and all(np.isfinite(p.T60_exp_k))
    base = p.base13.wg.T60_exp
    assert all(p.T60_exp_k[m - 21] == base for m in range(60, 73))         # C4〜C5 は 13 鍵と同じ
    off = np.asarray(p.noise_mech_offset_db_k)
    assert off[60 - 21:73 - 21].tolist() == [0.0] * 13
    # E2e: 低音の雑音・機構音(人間が noise_low.wav で選んだ値): A0 −12、C2 なし(−60)、F#3 −6 dB
    assert np.allclose([off[21 - 21], off[36 - 21], off[54 - 21]], [-12.0, -60.0, -6.0])


# ====================================================================== 1) A0・C2 が録音に近づく
@pytest.fixture(scope="module")
def low_table():
    import piano_e2d as D
    return D.table_low(D.measure_all())


@pytest.mark.slow
def test_low_closer_to_recording(low_table):
    import piano_e2c as C
    bad = []
    for note, o in low_table.items():
        for b, (lo, hi) in enumerate(C.BANDS):
            e_b, e_d = o["E2b"]["drop_err"][b], o["E2d"]["drop_err"][b]
            tol = TOL_BASE_DB + o["lr_drop_diff"][b]
            print(f"{note} {lo}-{hi} Hz drop err: E2b {e_b:+.1f} -> E2d {e_d:+.1f} dB (tol {tol:.1f})")
            if not (abs(e_d) <= tol or abs(e_d) < abs(e_b)) and (note, f"{lo}-{hi} Hz") not in ACCEPTED_BY_EAR:
                bad.append((note, f"{lo}-{hi} Hz", round(e_b, 1), round(e_d, 1)))
        for n in (1, 2, 3):
            e_b, e_d = o["E2b"]["rel3_err"][n], o["E2d"]["rel3_err"][n]
            tol = TOL_BASE_DB + o["lr_rel3_diff"][n]
            print(f"{note} n{n} level err: E2b {e_b:+.1f} -> E2d {e_d:+.1f} dB (tol {tol:.1f})")
            if not (abs(e_d) <= tol or abs(e_d) < abs(e_b)) and (note, f"n{n}") not in ACCEPTED_BY_EAR:
                bad.append((note, f"n{n}", round(e_b, 1), round(e_d, 1)))
    assert not bad, bad


# ====================================================================== 2) C4〜C5
@pytest.mark.slow
def test_c4c5_same_as_e2b_except_sub_band():
    import piano_e2b as B
    from src.audio import piano88 as Q
    ref = json.loads((ROOT / "tests" / "data" / "e2d_c4c5_ref.json").read_text(encoding="utf-8"))
    fit = Q._fit_values()
    fit_nosub = {k: v for k, v in fit.items() if k != "soundboard_sub_db"}
    p_nosub = Q.load_piano88_params(fit=fit_nosub)
    p = Q.load_piano88_params()
    bad, diffs = [], []
    for m in range(60, 73):
        y0 = B.render88(p_nosub, m, ref["velocity"], ref["dur_s"]).astype(np.float32)
        if hashlib.sha256(y0.tobytes()).hexdigest() != ref["sha256_float32"][str(m)]:
            bad.append(m)
        y = B.render88(p, m, ref["velocity"], ref["dur_s"]).astype(np.float32)
        d = 20 * np.log10(np.sqrt(np.mean(y.astype(float) ** 2)) / np.sqrt(np.mean(y0.astype(float) ** 2)))
        diffs.append(d)
    print("C4..C5 RMS diff by the sub-60 Hz band [dB]: " + ", ".join(f"{m} {d:+.4f}" for m, d in zip(range(60, 73), diffs)))
    assert not bad, f"not identical to E2b: {bad}"
    assert max(abs(d) for d in diffs) <= 0.05


# ====================================================================== 3) 雑音の音域ごとの倍率
def _noise_only(p, m):
    """雑音 + 機構音だけ(雑音ありの合成 − 雑音なしの合成。リミッターなし、30 dB 下げて合成して戻す)。"""
    import piano_e2b as B
    import piano_e2c as C
    from src.audio.mechanism import MechanismParams
    from src.audio.piano_noise import StrikeNoiseParams
    q = B.one_key(p, m)
    ev = C.press_events(p.velocity_m_s[1], C.PRE + 0.6)
    y, _ = C.render(q, ev, 1.0, headroom=True)
    ys, _ = C.render(replace(q, strike_noise=StrikeNoiseParams(), mech=MechanismParams()), ev, 1.0, headroom=True)
    return y - ys


@pytest.mark.slow
def test_noise_offsets_high():
    from src.audio import piano88 as Q
    p = Q.load_piano88_params()
    off = np.asarray(p.noise_mech_offset_db_k)
    i = lambda m: m - 21  # noqa: E731
    assert np.allclose(off[i(84):], -12.0)
    assert np.allclose(off[i(60):i(73)], 0.0)
    step = np.diff(off[i(72):i(85)])
    print("C5->C6 steps:", np.round(step, 3).tolist())
    assert np.allclose(step, -1.0)
    zero = replace(p, noise_mech_offset_db_k=(0.0,) * 88)
    for m in (84, 96, 108):
        a, b = _noise_only(p, m), _noise_only(zero, m)
        d = 10 * np.log10(np.sum(a ** 2) / np.sum(b ** 2))
        print(f"MIDI {m}: noise + mechanism energy vs offset 0: {d:+.2f} dB")
        assert abs(d + 12.0) < 0.1
