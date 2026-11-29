"""A1: 導波管の弦の自動テスト(ヘッドレス・数秒)。詳しい評価は tests/eval_waveguide_a1.py〔C1 で削除。Git の履歴に残る〕。"""
from __future__ import annotations

import numpy as np
import pytest

from src.audio.waveguide import WaveguideSynth, design_string, load_waveguide_params, render_offline
from src.events.types import Event, EventKind


def ev(kind, t, key=0):
    return Event(kind, t, 0.0, key, 0)


def pluck(t, key=0):
    return [ev(EventKind.DAMPER_LIFT, t - 0.02, key), ev(EventKind.PLUCK, t, key)]


def rms_db(x):
    return 20 * np.log10(np.sqrt(np.mean(np.asarray(x, float) ** 2)) + 1e-30)


@pytest.mark.parametrize("fs", [44100, 48000])
@pytest.mark.parametrize("dispersion", [True, False])
def test_design_pitch_and_stability(fs, dispersion):
    """設計上: 第 1 倍音が平均律 ±2 セント以内、損失 FIR の利得が全周波数で 1 未満、遅延線の長さが正。"""
    p, _ = load_waveguide_params(dispersion=dispersion)
    for k in range(p.n_keys):
        d = design_string(fs, k, p)
        f1_target = d.f0 * np.sqrt(1 + d.B)
        assert abs(1200 * np.log2(d.partial_f[0] / f1_target)) < 0.01
        assert d.max_gain < 1.0
        assert d.n_int >= 1
        # 端数は 0.5〜1.5 に置くが、ニュートン法の補正で少しはみ出すことがある。1 次 Thiran は d > 0 で安定(|a| < 1)
        assert 0.4 <= d.d_frac <= 1.6
        r = d.partial_T60 / d.partial_T60_target
        assert np.all((r > 0.9) & (r < 1.1)), (d.name, r.min(), r.max())


@pytest.mark.smoke
def test_pitch_measured_c4_c5():
    """合成した音の第 1 倍音の周波数(長い FFT の山)が ±2 セント以内。

    A1 の音(うなりなし)で確かめる。A2 では 2 本の山が ±beat/2 に分かれ、2 s の窓では分離できず山の位置が
    減衰の差で偏る(A2 の音高は tests/test_waveguide_a2.py〔C1 で削除。Git の履歴に残る〕 で長い窓と A0 の方法で確かめる)。
    """
    fs = 44100
    p, _ = load_waveguide_params(beat_enabled=False)
    for k in (0, 12):
        y = render_offline(pluck(0.05, k), fs, 2.05, p).astype(float)[int(0.1 * fs):]
        n_fft = 1 << 20
        X = np.abs(np.fft.rfft(y * np.hanning(len(y)), n=n_fft))
        f = np.fft.rfftfreq(n_fft, 1 / fs)
        f0 = p.f0(k)
        sel = (f > f0 * 0.97) & (f < f0 * 1.03)
        i = np.argmax(X[sel])
        assert abs(1200 * np.log2(f[sel][i] / f0)) < 2.0


def test_damper_stops_within_100ms_and_no_nan():
    fs = 48000
    p, _ = load_waveguide_params()
    y = render_offline(pluck(0.05) + [ev(EventKind.DAMPER_TOUCH, 1.0)], fs, 1.3, p)
    assert np.all(np.isfinite(y))
    before = rms_db(y[int(0.98 * fs):int(1.0 * fs)])
    after = rms_db(y[int(1.1 * fs):int(1.12 * fs)])
    assert after < before - 60


def test_13_notes_bounded_and_voices_freed():
    fs = 48000
    p, _ = load_waveguide_params()
    syn = WaveguideSynth(fs, p)
    for k in range(13):
        for e in pluck(0.0, k):
            syn.handle(e)
    peak = max(float(np.abs(syn.render(512)).max()) for _ in range(200))
    assert peak < 0.5
    assert syn.n_active == 13
    for k in range(13):
        syn.handle(ev(EventKind.DAMPER_TOUCH, 0.0, k))
    for _ in range(int(0.5 * fs / 512)):
        syn.render(512)
    assert syn.n_active == 0   # ダンパーのあと、十分小さくなった弦は計算を止める


def test_repeated_plucks_do_not_blow_up():
    """180 ms 周期の連打(H4 の限界)と、ダンパーなしの重ね弾き。"""
    fs = 44100
    p, _ = load_waveguide_params()
    e = []
    for i in range(10):
        t = 0.05 + 0.18 * i
        e += pluck(t) + [ev(EventKind.DAMPER_TOUCH, t + 0.09)]
    e += [ev(EventKind.DAMPER_LIFT, 2.0)] + [ev(EventKind.PLUCK, 2.02 + 0.03 * i) for i in range(5)]
    y = render_offline(e, fs, 3.0, p)
    assert np.all(np.isfinite(y)) and np.abs(y).max() < 0.5
