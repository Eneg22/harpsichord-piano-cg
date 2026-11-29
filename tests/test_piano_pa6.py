"""PA6: ピアノの音量・リミッター・既定の音色(piano_human_v1)の検収テスト。

  1) 200 gf の音階(C4〜C5、1 音 0.5 s、ペダルなし)の integrated loudness が目標 ± 1 LUFS
     (目標は指示の −14 から −24 LUFS にした。3) と両立しないため、人間が「強弱を優先」を選んだ。analysis/piano_pa6.py の冒頭)
  2) 13 鍵を 1000 gf・ペダルありで同時に弾いて、サンプルのピークが −1 dBFS 以下
  3) C4 を 1 音、80 gf と 1000 gf で弾いたとき、リミッターが下げた量が 1 dB 以下。大きさの差(80 → 1000 gf)が 15 dB 以上
  4) --preset を指定しないときの合成の値が、piano_human_v1 の値と同じ
イベントは物理(13 鍵のヘッドレス)で押して作る(analysis/piano_pa6.py と同じ)。
実行: pytest tests/test_piano_pa6.py(約 1 分)
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import piano_pa1 as A  # noqa: E402
import piano_pa6 as R  # noqa: E402

from src.audio import piano_preset as PP  # noqa: E402
from src.audio.piano_unison import load_unison_params  # noqa: E402

pytestmark = pytest.mark.slow     # 物理のヘッドレスで音階・和音を作る(10 秒を超える)


@pytest.fixture(scope="module")
def params():
    return PP.load_with_preset(None)


def test_scale_200gf_loudness_on_target(params):
    y, red = R.render(R.scale_events(), R.scale_dur(), params)
    s = R.stats(y, red)
    print(f"scale 200 gf: {s['lufs']:.2f} LUFS, peak {s['peak_dbfs']:.2f} dBFS, limiter −{red:.2f} dB")
    assert abs(s["lufs"] - R.TARGET_LUFS) <= 1.0


def test_13_keys_1000gf_pedal_peak_below_minus1_dbfs(params):
    y, red = R.render(A.chord_events(list(range(13)), 1000.0, pedal=True), 3.5, params)
    s = R.stats(y, red)
    print(f"13 keys 1000 gf pedal: peak {s['peak_dbfs']:.3f} dBFS, limiter −{red:.2f} dB")
    assert s["peak_dbfs"] <= -1.0 + 1e-6


def test_single_note_limiter_and_dynamics(params):
    out = {}
    for gf in (80, 1000):
        y, red = R.render(A.chord_events([0], float(gf), pedal=False, hold=2.0, rest=1.0), 3.5, params)
        out[gf] = R.stats(y, red)
        print(f"C4 {gf} gf: {out[gf]['lufs']:.2f} LUFS, peak {out[gf]['peak_dbfs']:.2f} dBFS, limiter −{red:.2f} dB")
    diff = out[1000]["lufs"] - out[80]["lufs"]
    print(f"80 → 1000 gf: {diff:.2f} dB")
    assert out[80]["reduction_db"] <= 1.0 and out[1000]["reduction_db"] <= 1.0
    assert diff >= 15.0


def test_default_is_piano_human_v1():
    hv = PP.load_preset("piano_human_v1")
    p = PP.load_with_preset(None)
    assert p == PP.apply(load_unison_params(pa6=True)[0], hv)
    # 当てはめた値が human_v1 のつまみの値になっている(倍率・差は PA4 の spec から)
    pa4 = load_unison_params(pa6=True)[0]
    assert p.p == pytest.approx(hv["felt_p"])
    assert p.hammer_mass == pytest.approx(pa4.hammer_mass * hv["hammer_mass_scale"])
    assert p.soundboard.strength == pytest.approx(hv["soundboard_strength"])
    assert p.limiter.enabled and p.limiter.ceiling_db == -1.0
