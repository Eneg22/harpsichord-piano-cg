import pytest
"""A5: 響板フィルタのテスト(ヘッドレス、音は出さない)。"""
from dataclasses import replace

import numpy as np

from src.audio.soundboard import Soundboard, response_db
from src.audio.synths import load_synth_params
from src.audio.waveguide import WaveguideSynth, load_waveguide_params, render_offline
from src.events.types import Event, EventKind

FS = 44100


def pluck(t, k=0):
    return [Event(EventKind.DAMPER_LIFT, t - 0.02, 0.0, k, 0), Event(EventKind.PLUCK, t, 0.0, k, 0)]


@pytest.mark.smoke
def test_default_has_soundboard():
    """既定(spec)と演奏の既定(load_synth_params)に響板が入っていて、こすれ音は (b) 弦の中。
    C2: 前の名前は test_default_has_soundboard_and_a3_removes_it。--synth a3 / a2 で響板を外せることも確かめていた
      (選択肢を消したので外した)。響板を外したときの違いは下の test_pitch_unchanged_by_soundboard などで確かめている。"""
    p, assumed = load_waveguide_params()
    assert p.soundboard.enabled and len(p.soundboard.freqs_hz) == len(p.soundboard.q) == len(p.soundboard.gains_db)
    assert "soundboard.resonances.gains_db" in assumed
    assert p.noise_mode == "in"                                # 人間の試聴でこすれ音 (b) にした(A3)
    g = load_synth_params()
    assert g.soundboard == p.soundboard and g.noise_mode == "in"


def test_response_follows_spec_at_isolated_resonance():
    """離れた共鳴の中心では、利得 ≈ 高さ + 全体の利得(隣の共鳴の裾を含むので ±1.5 dB)。
    human_v1 で 6.0 kHz・8.5 kHz を足し、6.0 / 6.8 / 8.5 kHz が近づいたので、隣が 0.5 オクターブ以内にある共鳴は除く。"""
    sb = load_waveguide_params()[0].soundboard
    fs_all = np.array(sb.freqs_hz)
    n_checked = 0
    for f, g in zip(sb.freqs_hz, sb.gains_db):
        if np.sort(np.abs(np.log2(fs_all / f)))[1] < 0.5:
            continue
        n_checked += 1
        H = response_db(FS, sb, np.array([f]))[0]
        assert abs(H - (g + sb.output_gain_db)) < 1.5 + 0.5 * abs(g)
    assert n_checked >= 4


def test_block_size_does_not_change_output():
    """状態をブロックの間で持ち越す(1 回で処理しても、細かく分けても同じ)。"""
    sb = load_waveguide_params()[0].soundboard
    x = np.random.default_rng(0).standard_normal(5000)
    a, b = Soundboard(FS, sb), Soundboard(FS, sb)
    y1 = x.copy()
    a.process(y1)
    y2 = x.copy()
    for i in range(0, 5000, 128):
        b.process(y2[i:i + 128])
    assert np.allclose(y1, y2)


def test_body_source_passes_through_soundboard():
    """弦以外の音源(A4 の機構音の入口)も響板を通る。"""
    class Click:
        def __init__(self):
            self.done = False

        def render_into(self, buf):
            if not self.done:
                buf[0] += 0.1
                self.done = True

    p, _ = load_waveguide_params()
    syn = WaveguideSynth(FS, p)
    syn.body_sources.append(Click())
    y = syn.render(2048).astype(float)
    assert y[0] != 0 and np.abs(y[1:200]).max() > 1e-4      # インパルスが響板の応答として尾を引く
    q = replace(p, soundboard=replace(p.soundboard, enabled=False))
    syn = WaveguideSynth(FS, q)
    syn.body_sources.append(Click())
    y = syn.render(2048).astype(float)
    assert y[0] == np.float32(0.1) and np.abs(y[1:]).max() == 0


def test_13_notes_with_soundboard_no_clip_and_finite():
    p, _ = load_waveguide_params()
    syn = WaveguideSynth(48000, p)
    for k in range(13):
        for e in pluck(0.0, k):
            syn.handle(e)
    peak = max(float(np.abs(syn.render(512)).max()) for _ in range(100))
    assert peak < 0.5


def test_pitch_unchanged_by_soundboard():
    """C4 の第 1 倍音の周波数(長い FFT の山)が響板で変わらない(±0.2 セント)。"""
    out = []
    for sb_on in (True, False):
        p, _ = load_waveguide_params()
        p = replace(p, soundboard=replace(p.soundboard, enabled=sb_on))
        y = render_offline(pluck(0.05), FS, 3.0, p)[int(0.3 * FS):].astype(float)
        n = 1 << 20
        X = np.abs(np.fft.rfft(y * np.hanning(len(y)), n))
        fr = np.fft.rfftfreq(n, 1 / FS)
        s = (fr > 240) & (fr < 285)
        k = np.argmax(X[s])
        out.append(fr[s][k])
    assert abs(1200 * np.log2(out[0] / out[1])) < 0.2
