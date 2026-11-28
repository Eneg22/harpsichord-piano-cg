"""PA4: 打弦の雑音(spec/audio/piano.yaml の strike_noise、src/audio/piano_noise.py)と響板を通る機構音の検収テスト。

  1) C4・400 gf(録音 v8 相当)で、PA0 と同じ方法で測った打弦直後の雑音の比(20 ms の倍音以外 / 全体)が、録音 v8 の ±3 dB 以内
  2) C4 で、打弦の雑音の大きさ(同じ方法の残りの RMS、絶対値)が 80 → 1000 gf で増える
  3) 13 鍵を 1000 gf・ペダルありで同時に弾いて、ピークが 0 dBFS 未満
合成は物理(ヘッドレス)で押したイベントを音源に渡す(機構音も入る。analysis/piano_pa4.py と同じ)。
実行: pytest tests/test_piano_pa4.py(約 1 分。録音の解析の値は analysis/targets/piano_targets.yaml から読む)
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import piano_pa1 as A  # noqa: E402
import piano_pa3 as Q  # noqa: E402
import piano_pa4 as R  # noqa: E402

from src.audio.piano_unison import load_unison_params, render_offline  # noqa: E402
from src.events.types import EventKind as K  # noqa: E402

pytestmark = pytest.mark.slow     # 1 件 10 秒を超える(物理のヘッドレスと PA0 の解析)
FS = 48000.0
REL_TOL_DB = 3.0


@pytest.fixture(scope="module")
def c4_attack():
    pn, _ = load_unison_params()
    assert pn.strike_noise.enabled and pn.mech_through_board
    ev = A.physics_events(notes=("C4",), forces=(80, 400, 1000))
    out = {}
    for gf in (80, 400, 1000):
        evs, v = ev[("C4", gf)]
        assert sum(e.kind == K.HAMMER_STRIKE for e in evs) == 1
        out[gf] = R.syn_attack(render_offline(evs, FS, 3.0, pn), "C4", R.OUT / f"tmp_test_{gf}.wav")
        print(f"C4 {gf} gf (v {v:.3f} m/s): rel {out[gf]['res_rel_db']:.2f} dB, rms {out[gf]['res_rms_dbfs']:.1f} dBFS")
    for f in R.OUT.glob("tmp_test_*.wav"):
        f.unlink()
    return out


def test_c4_400gf_attack_noise_ratio_matches_v8(c4_attack):
    target = R.targets()["notes"]["C4"]["velocity"]["attack_noise_0_20ms_rel_db"][7]     # v8
    d = c4_attack[400]["res_rel_db"] - target
    print(f"rel {c4_attack[400]['res_rel_db']:.2f} dB vs recording v8 {target:.2f} dB: {d:+.2f} dB")
    assert abs(d) <= REL_TOL_DB, d


def test_c4_attack_noise_grows_with_force(c4_attack):
    a80, a1000 = c4_attack[80]["res_rms_dbfs"], c4_attack[1000]["res_rms_dbfs"]
    print(f"residual RMS 80 gf {a80:.1f} → 1000 gf {a1000:.1f} dBFS")
    assert a1000 > a80


def test_chord_13_keys_1000gf_pedal_below_0dbfs():
    pn, _ = load_unison_params()
    evs = A.chord_events(list(range(13)), 1000.0, pedal=True)
    assert sum(e.kind == K.HAMMER_STRIKE for e in evs) == 13
    assert sum(e.kind == K.DAMPER_LIFT for e in evs) >= 13      # ペダルで 13 鍵のダンパーが上がっている
    peak = Q.chord_peak0(pn, evs) + pn.master_gain_db
    print(f"13 keys 1000 gf pedal: peak {peak:.2f} dBFS (master {pn.master_gain_db} dB)")
    assert peak < 0.0
