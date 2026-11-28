"""PA3: 響板(spec/audio/piano.yaml の soundboard、src/audio/piano_unison.py)の検収テスト。

  1) 5 音・v8 前後(録音 v7〜v9 / 合成 400 gf の速さ)で、0.1 秒後の 1/3 オクターブのスペクトルの録音との差
     (100 Hz〜5 kHz の |差| の平均。測り方は analysis/piano_pa3.py の冒頭)が、5 音の平均で PA2 より小さい
  2) C4 の 80 gf と 1000 gf(物理のヘッドレス)で、大きさの差 15〜30 dB、明るさの比 1.6 以上
  3) 13 鍵を 1000 gf・ペダルありで同時に弾いて、ピークが 0 dBFS 未満
実行: pytest tests/test_piano_pa3.py(約 1 分。録音がなければ 1 は飛ばす)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import piano_pa0 as P  # noqa: E402
import piano_pa1 as A  # noqa: E402
import piano_pa3 as Q  # noqa: E402

from src.audio.piano_unison import load_unison_params  # noqa: E402
from src.events.types import EventKind as K  # noqa: E402

# PA4 で既定の音が PA4 になったので、PA3 の音(load_unison_params(pa3=True))を確かめる

pytestmark = pytest.mark.slow     # 1 件 10 秒を超える(WAV の合成と解析、物理のヘッドレス)


@pytest.mark.skipif(not P.REF_DIR.exists(), reason="参照音(reference/piano/salamander/)がない")
def test_spectrum_closer_to_recording_than_pa2():
    pn2, _ = load_unison_params(pa2=True)
    pn3, _ = load_unison_params(pa3=True)
    assert pn3.soundboard.enabled and not pn2.soundboard.enabled
    rec = {n: Q.rec_spectrum(n) for n in P.NOTES}
    c2, c3 = Q.compare(pn2, rec), Q.compare(pn3, rec)
    e2 = np.array([c2[n]["err"] for n in P.NOTES])
    e3 = np.array([c3[n]["err"] for n in P.NOTES])
    print("spectral error PA2:", dict(zip(P.NOTES, e2.round(2))), f"mean {e2.mean():.2f} dB")
    print("spectral error PA3:", dict(zip(P.NOTES, e3.round(2))), f"mean {e3.mean():.2f} dB")
    assert e3.mean() < e2.mean(), (e2, e3)


def test_c4_velocity_level_and_brightness():
    pn3, _ = load_unison_params(pa3=True)
    vp = Q.velocity_pair(pn3)
    print(f"C4 80→1000 gf: level {vp['level_range_db']:.1f} dB, brightness ×{vp['brightness_ratio']:.2f}")
    assert 15.0 <= vp["level_range_db"] <= 30.0, vp
    assert vp["brightness_ratio"] >= 1.6, vp


def test_chord_13_keys_1000gf_pedal_below_0dbfs():
    pn3, _ = load_unison_params(pa3=True)
    evs = A.chord_events(list(range(13)), 1000.0, pedal=True)
    assert sum(e.kind == K.HAMMER_STRIKE for e in evs) == 13
    assert sum(e.kind == K.DAMPER_LIFT for e in evs) >= 13      # ペダルで 13 鍵のダンパーが上がっている
    peak = Q.chord_peak0(pn3, evs) + pn3.master_gain_db
    print(f"13 keys 1000 gf pedal: peak {peak:.2f} dBFS (master {pn3.master_gain_db} dB)")
    assert peak < 0.0
