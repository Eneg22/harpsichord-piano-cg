"""A4: 機構音と 4' の弦(試作)のテスト(ヘッドレス、音は出さない)。"""
from dataclasses import replace

import numpy as np
import pytest

from src.audio.mechanism import MechanismSource
from src.audio.soundboard import SoundboardParams
from src.audio.synths import load_synth_params
from src.audio.waveguide import WaveguideSynth, load_waveguide_params, render_offline
from src.events.types import Event, EventKind

FS = 48000


def ev(kind, t=0.0, k=0, **data):
    return Event(kind, t, 0.0, k, 0, data)


def mech_only(p):
    """弦を鳴らさず、機構音だけを取り出すための設定(響板なし)。"""
    return replace(p, soundboard=SoundboardParams())


def render_events(p, events, dur=0.5):
    return render_offline(events, FS, dur, p).astype(float)


@pytest.mark.smoke
def test_defaults():
    p, assumed = load_waveguide_params()
    assert p.mech.enabled and p.four_ft_db == -2.0                     # human_v1: 4' は既定で有効
    assert p.four_ft_beta == 0.405 and p.four_ft_T60_scale == 1.35 and p.beta == 0.15 and p.low_partial_db == -0.5
    assert load_synth_params("8ft").four_ft_db is None                 # --synth 8ft で 4' を外せる
    a4 = load_synth_params("a4")                                       # --synth a4 は human_v1 の前の A4 標準
    assert a4.four_ft_db is None and a4.beta == 0.12 and a4.low_partial_db == 0.0 and len(a4.soundboard.freqs_hz) == 6
    assert a4.mech.enabled
    assert {n for n, _ in p.mech.sounds} == {"key_bottom", "jack_rail", "key_rest", "pluck_click"}
    assert "mechanism.sounds.key_bottom.level_db" in assumed and "four_foot.level_db" in assumed
    assert not load_synth_params("a5").mech.enabled                    # --synth a5 で A5 に戻る
    assert load_synth_params("a5").soundboard.enabled
    assert not load_synth_params("a3").mech.enabled and not load_synth_params("a3").soundboard.enabled


def test_contact_sound_scales_with_speed():
    """当たる速さが 2 倍なら機構音の振幅も 2 倍(speed_exponent 1)。弦の音と違い、強く押すほど大きい。"""
    p = mech_only(load_waveguide_params()[0])
    a = render_events(p, [ev(EventKind.KEY_BOTTOM, 0.01, speed_mm_s=200.0)])
    b = render_events(p, [ev(EventKind.KEY_BOTTOM, 0.01, speed_mm_s=400.0)])
    assert np.abs(a).max() > 1e-4
    assert np.allclose(b, 2 * a, atol=1e-6)


def test_gain_cap_and_zero_speed():
    p = load_waveguide_params()[0]
    m = MechanismSource(FS, p.mech, p.n_keys, p.lowest_midi, p.rms)
    assert m.gain_for("key_bottom", 100.0) == p.mech.max_gain
    assert m.gain_for("key_bottom", 0.0) == 0.0
    assert m.gain_for("pluck_click", None) == 1.0                       # カチッは速さによらない


def test_mechanism_passes_through_soundboard():
    p = load_waveguide_params()[0]
    on = render_events(p, [ev(EventKind.JACK_RAIL, 0.01, speed_mm_s=300.0)])
    off = render_events(mech_only(p), [ev(EventKind.JACK_RAIL, 0.01, speed_mm_s=300.0)])
    assert np.abs(on).max() > 1e-4 and not np.allclose(on, off)


def test_mechanism_ends_and_frees_voices():
    p = load_waveguide_params()[0]
    syn = WaveguideSynth(FS, p)
    for k in range(13):
        for kind in (EventKind.KEY_BOTTOM, EventKind.JACK_RAIL, EventKind.KEY_REST):
            syn.handle(ev(kind, 0.0, k, speed_mm_s=2000.0))      # 上限 max_gain の強さ
    mech = syn.body_sources[0]
    assert len(mech.voices) == 39
    peak = max(float(np.abs(syn.render(512)).max()) for _ in range(150))
    assert peak < 0.9                                           # 13 鍵が同じサンプルで最強に当たっても割れない
    assert len(mech.voices) == 0                                # 1.6 s で全部鳴り終わる


def test_four_foot_adds_octave_without_changing_8ft():
    """4' の分(4' あり − なし。8' は同じ計算なので差がちょうど 4' の出力)の基音は 8' の 1 オクターブ上で、
    8' の基音の帯域には何も足さない。T60 も短くならない(C6 の設計の破綻の再発防止。four_foot.loss_fir_half_order)。"""
    base = load_synth_params("a5")
    evs = [ev(EventKind.DAMPER_LIFT, 0.03), ev(EventKind.PLUCK, 0.05)]
    for k in (0, 12):
        y8 = render_offline([replace(e, key_id=k) for e in evs], FS, 2.0, base).astype(float)
        y84 = render_offline([replace(e, key_id=k) for e in evs], FS, 2.0, replace(base, four_ft_db=-6.0)).astype(float)
        d = (y84 - y8)[int(0.3 * FS):]
        n = 1 << 20
        X = np.abs(np.fft.rfft(d * np.hanning(len(d)), n))
        fr = np.fft.rfftfreq(n, 1 / FS)
        f0 = base.f0(k)
        lev = lambda c: 20 * np.log10(X[(fr > 0.97 * c) & (fr < 1.03 * c)].max())     # noqa: E731
        assert lev(2 * f0) - lev(f0) > 40
        f4 = fr[(fr > 1.9 * f0) & (fr < 2.1 * f0)][np.argmax(X[(fr > 1.9 * f0) & (fr < 2.1 * f0)])]
        assert abs(1200 * np.log2(f4 / (2 * f0))) < 3                                 # 4' の音高(平均律の 1 オクターブ上)
        late = np.sqrt(np.mean(d[int(1.2 * FS):int(1.4 * FS)] ** 2)) / np.sqrt(np.mean(d[:int(0.2 * FS)] ** 2))
        assert late > 10 ** (-40 / 20)                                                # 1 s で 40 dB も減らない
