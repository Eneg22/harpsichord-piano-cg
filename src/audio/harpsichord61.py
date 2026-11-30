"""E1b: ハプシコード 61 鍵(F1〜F6)の音。動画の書き出し(src/render/audio_export.py)だけが使う。仕様: spec/audio/harpsichord61.yaml。

音源は 13 鍵と同じ WaveguideSynth(src/audio/waveguide.py)。値は演奏の既定(human_v1 + K1 の出力。src/audio/synths.py の
  load_synth_params)を読み、鍵の数・最低音と、範囲の外(C4 より下・C5 より上)の鍵だけに効く規則を替える。
  規則の中身は spec/audio/harpsichord61.yaml の説明(T60 の上限、低音の 2 段の減衰、うなりの周波数、損失 FIR の長さ、極性)。
鍵の番号: 音源の鍵 k = MIDI 29 + k(F1 = 0、C4 = 31、C5 = 43、F6 = 60)。
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from src.physics.key import PROJECT_ROOT
from src.physics.units import load_spec

from .waveguide import WaveguideParams, load_waveguide_params

HARP61_SPEC = PROJECT_ROOT / "spec" / "audio" / "harpsichord61.yaml"


def load_harpsichord61_params(path: str | Path = HARP61_SPEC, **override) -> WaveguideParams:
    si, _ = load_spec(path)
    base = load_waveguide_params(k1=True)[0]          # 演奏の既定(13 鍵)と同じ読み方
    r = si["rules"]
    p = replace(base, lowest_midi=int(si["keys"]["lowest_midi"]), n_keys=int(si["keys"]["keys"]),
                ref_lo_midi=int(si["reference"]["lo_midi"]), ref_hi_midi=int(si["reference"]["hi_midi"]),
                T60_max=float(r["T60_max"]), bass_fast_T60_exp=float(r["bass_fast_T60_exponent"]),
                beat_follow_pitch=bool(r["beat_follow_pitch"]), fir_follow_pitch=bool(r["fir_follow_pitch"]),
                polarity_by_midi=bool(r["polarity_by_midi"]),
                master_gain_db=float(si["output"]["master_gain"]))
    return replace(p, **override)
