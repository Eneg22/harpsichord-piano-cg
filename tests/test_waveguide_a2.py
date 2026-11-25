"""A2: うなり(2 本の導波管)の自動テスト(ヘッドレス・数秒)。詳しい評価は tests/eval_waveguide_a2.py。"""
from __future__ import annotations

import numpy as np

from src.audio.waveguide import (NO_4FT_OVERRIDE, WaveguideSynth, design_key, load_waveguide_params, polarizations,
                                 render_offline)
from src.events.types import Event, EventKind


def ev(kind, t, key=0):
    return Event(kind, t, 0.0, key, 0)


def pluck(t, key=0):
    return [ev(EventKind.DAMPER_LIFT, t - 0.02, key), ev(EventKind.PLUCK, t, key)]


def test_variation_is_fixed_per_note():
    """ばらつきは音ごとに決まった値(毎回同じ)。音どうしでは違う。範囲は spec のとおり。"""
    p, _ = load_waveguide_params()
    a = [polarizations(k, p) for k in range(13)]
    b = [polarizations(k, load_waveguide_params()[0]) for k in range(13)]
    assert a == b
    beats = [q[1].shift_hz - q[0].shift_hz for q in a]
    assert len(set(np.round(beats, 6))) == 13
    assert all(p.beat_hz[0] - 1e-9 <= x <= p.beat_hz[1] + 1e-9 for x in beats)
    for q in a:
        assert abs(q[0].weight + q[1].weight - 1.0) < 1e-12


def test_design_two_first_partials_straddle_target():
    """2 本の第 1 倍音が目標 f1 の ±beat/2 にあり、平均が目標(音高の中心がずれない)。"""
    for fs in (44100, 48000):
        p, _ = load_waveguide_params()
        for k in range(13):
            v, h = design_key(fs, k, p)
            f1 = p.f0(k) * np.sqrt(1 + p.B(p.f0(k)))
            assert abs(1200 * np.log2((v.partial_f[0] + h.partial_f[0]) / 2 / f1)) < 0.01
            assert abs((h.partial_f[0] - v.partial_f[0]) - (h.shift_hz - v.shift_hz)) < 1e-3
            assert v.max_gain < 1 and h.max_gain < 1
            # V は低い倍音だけ速く減る。高い倍音(2 kHz 以上)では 2 本の T60 がほぼ同じ
            assert v.partial_T60[0] < 0.5 * h.partial_T60[0]
            hi_v = v.partial_T60[v.partial_f > 2000][:10]
            hi_h = h.partial_T60[h.partial_f > 2000][:10]
            assert np.all(np.abs(hi_v / hi_h - 1) < 0.1)


def test_pitch_long_window_c4_c5():
    """6 s の長い FFT の第 1 倍音の山(2 本が分離できる窓)が平均律 ±2 セント以内。"""
    fs = 44100
    p, _ = load_waveguide_params()
    for k in (0, 12):
        y = render_offline(pluck(0.05, k), fs, 6.05, p).astype(float)[int(0.05 * fs):]
        n_fft = 1 << 22
        X = np.abs(np.fft.rfft(y * np.hanning(len(y)), n=n_fft))
        f = np.fft.rfftfreq(n_fft, 1 / fs)
        f0 = p.f0(k)
        sel = (f > f0 * 0.99) & (f < f0 * 1.01)
        assert abs(1200 * np.log2(f[sel][np.argmax(X[sel])] / f0)) < 2.0


def test_beating_present_and_a1_switch():
    """A2 では第 3 倍音の包絡が揺れる(A1 ではほぼ直線)。beat_enabled=False で 1 鍵 1 本に戻る。"""
    fs = 44100

    def ripple_db(p, k=0, n=3):
        y = render_offline(pluck(0.05, k), fs, 5.05, p).astype(float)
        f = n * p.f0(k) * np.sqrt(1 + p.B(p.f0(k)) * n * n)
        t = np.arange(len(y)) / fs
        z = y * np.exp(-2j * np.pi * f * t)        # 第 n 倍音を 0 Hz に移して低域通過 → 包絡
        w = int(0.1 * fs)
        env = np.abs(np.convolve(z, np.ones(w) / w, mode="same"))[int(0.3 * fs):int(4.5 * fs):int(0.02 * fs)]
        L = 20 * np.log10(env + 1e-20)
        tt = np.arange(len(L))
        res = L - np.polyval(np.polyfit(tt, L, 1), tt)
        return res.max() - res.min()

    # 弦(8')のうなりだけを見るので 4' は外す(4' の弦のうなりが第 3 倍音の近くに裾を出すため)
    p2, _ = load_waveguide_params(**NO_4FT_OVERRIDE)
    p1, _ = load_waveguide_params(beat_enabled=False, **NO_4FT_OVERRIDE)
    assert WaveguideSynth(fs, p1).n_per_key == 1 and WaveguideSynth(fs, p2).n_per_key == 2
    for k in (0, 4):   # C4, E4(山谷の幅 [dB]。測定: A1 0.7〜2.0, A2 20〜27)
        r1, r2 = ripple_db(p1, k), ripple_db(p2, k)
        assert r1 < 3.0 and r2 > 8.0 and r2 > 3 * r1, (k, r1, r2)


def test_a2_13_notes_bounded_and_damper_stops_both():
    fs = 48000
    p, _ = load_waveguide_params()
    syn = WaveguideSynth(fs, p)
    for k in range(13):
        for e in pluck(0.0, k):
            syn.handle(e)
    peak = max(float(np.abs(syn.render(512)).max()) for _ in range(200))
    assert peak < 0.5
    assert syn.n_active == 13            # 鍵の数(導波管 26 本ではない)
    for k in range(13):
        syn.handle(ev(EventKind.DAMPER_TOUCH, 0.0, k))
    for _ in range(int(0.5 * fs / 512)):
        syn.render(512)
    assert syn.n_active == 0
    assert not syn.active.any()          # V と H の両方が止まる
