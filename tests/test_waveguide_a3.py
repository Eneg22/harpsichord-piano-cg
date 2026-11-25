"""A3: 弾き始め(フィルタで作る励振・鋭いパルス・こすれ音)と高い倍音の T60 の補正のテスト(ヘッドレス、音は出さない)。"""
import numpy as np
import pytest

from src.audio.synths import load_synth_params
from src.audio.waveguide import (A2_OVERRIDE, WaveguideSynth, design_key, load_waveguide_params, render_offline)
from src.events.types import Event, EventKind

FS = 44100


def pluck(t, k=0):
    return [Event(EventKind.DAMPER_LIFT, t - 0.02, 0.0, k, 0), Event(EventKind.PLUCK, t, 0.0, k, 0)]


def band_db(y, lo, hi, t0=0.0, t1=0.05):
    s = y[int(t0 * FS):int(t1 * FS)].astype(float)
    X = np.abs(np.fft.rfft(s * np.hanning(len(s)))) ** 2
    f = np.fft.rfftfreq(len(s), 1 / FS)
    return 10 * np.log10(X[(f >= lo) & (f < hi)].sum() / X[f < 16000].sum())


def test_a2_synth_name_restores_a2():
    """--synth a2 は A3 の追加をすべて外す(A2 の励振、こすれ音なし、T60 の補正なし)。"""
    p = load_synth_params("a2")
    assert p.exc_method == "fourier" and p.noise_mode == "off" and p.pulse_cross_hz == 0 and p.T60_hf_exp == 0
    assert p.beat_enabled
    d = design_key(FS, 0, p)
    assert all(len(x.dry) == 0 for x in d)
    assert all(len(x.exc) == int(round(FS / x.f0)) for x in d)   # A2: 1 周期ぶんの励振


def test_default_is_a3():
    p, assumed = load_waveguide_params()
    assert p.exc_method == "modal" and p.noise_mode == "in" and p.pulse_cross_hz > 0
    assert "attack.pulse_cross_hz" in assumed and "attack.scrape.in.level_coef" in assumed


def test_T60_high_correction_only_above_knee():
    p, _ = load_waveguide_params()
    q, _ = load_waveguide_params(**A2_OVERRIDE)
    f = np.array([500.0, 3000.0, 6000.0, 12000.0])
    r = p.T60(f) / q.T60(f)
    assert np.allclose(r[:3], 1.0)
    assert r[3] == pytest.approx(2.0 ** p.T60_hf_exp)


@pytest.mark.parametrize("key", [0, 12])
def test_a3_brighter_attack_than_a2(key):
    """弾いた直後の 8〜16 kHz の割合が A2 より大きい(診断: A2 は参照音より 9〜13 dB 低かった)。"""
    a3 = render_offline(pluck(0.1, key), FS, 0.4, load_waveguide_params()[0])[int(0.1 * FS):]
    a2 = render_offline(pluck(0.1, key), FS, 0.4, load_waveguide_params(**A2_OVERRIDE)[0])[int(0.1 * FS):]
    # A3 の最終版((b) + 弱めたパルス)で C4 +10.2 dB、C5 +5.8 dB
    assert band_db(a3, 8000, 16000) - band_db(a2, 8000, 16000) > 4.0
    assert np.isfinite(a3).all()


def test_scrape_noise_once_per_pluck_and_voice_freed():
    """(a) こすれ音は pluck ごとに 1 回鳴って止まる。ダンパーのあと弦は計算を止める。"""
    p, _ = load_waveguide_params(noise_mode="out")
    syn = WaveguideSynth(FS, p)
    for e in pluck(0.0, 3):
        syn.handle(e)
    assert syn.dry_pos.max() == 0                      # 鍵 3 の 1 本目だけ
    assert (syn.dry_len > 0).sum() == p.n_keys         # こすれ音は 1 鍵に 1 本
    syn.render(int(1.0 * FS))
    assert syn.dry_pos.max() == -1
    syn.handle(Event(EventKind.DAMPER_TOUCH, 1.0, 0.0, 3, 0))
    for _ in range(40):
        syn.render(4096)
    assert syn.n_active == 0


def test_scrape_in_string_mode_runs():
    """(b) 弦の中に入れる方式も鳴る(比較用)。こすれ音は励振に足されるので dry は空。"""
    p, _ = load_waveguide_params(noise_mode="in", noise_level=1.0)
    d = design_key(FS, 0, p)
    assert all(len(x.dry) == 0 for x in d)
    y = render_offline(pluck(0.1), FS, 0.5, p)
    assert np.isfinite(y).all() and 0.01 < np.abs(y).max() < 0.5


def test_13_notes_same_sample_no_clip():
    """同じサンプルで 13 音を弾いてもクリップしない(鍵ごとに極性を交互にする理由。spec の alternate_polarity)。"""
    p, _ = load_waveguide_params()
    syn = WaveguideSynth(48000, p)
    for k in range(13):
        for e in pluck(0.0, k):
            syn.handle(e)
    peak = max(float(np.abs(syn.render(512)).max()) for _ in range(100))
    assert peak < 0.5
