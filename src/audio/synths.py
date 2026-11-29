"""音源の切り替え。waveguide = 導波管の弦 8' + 4' + うなり + 弾き始め + 響板 + 機構音(既定。人間の聴感調整 human_v1)/
8ft = 既定から 4' を外す / a4 = A4 の標準(human_v1 の前。4' なし)/ a5 = A5 の音(機構音なし)/ a3 = A3 の最終版(響板なし)/
a2 = A2 の音(A3 の励振・こすれ音・高い倍音の T60 の補正と響板を外す)/ a1 = A1 の導波管 1 本 / toy = H5 の仮の音(比較用)。

音声プロセスへは「パラメータ(frozen dataclass、pickle できる)」だけを渡し、音源はそのプロセスの中で作る。
どちらの音源も handle(ev) / render(n) / n_active を持つ。
"""
from __future__ import annotations

from .toy_synth import ToySynth, VoiceParams, load_voice_params
from .waveguide import (A2_OVERRIDE, A3_OVERRIDE, A4_OVERRIDE, A5_OVERRIDE, NO_4FT_OVERRIDE, WaveguideParams,
                        WaveguideSynth, load_waveguide_params)

SYNTH_NAMES = ("waveguide", "8ft", "a4", "a5", "a3", "a2", "a1", "toy")


def load_synth_params(name: str = "waveguide") -> VoiceParams | WaveguideParams:
    if name == "waveguide":
        return load_waveguide_params(k1=True)[0]            # K1: 全体の音量 + リミッター(ピアノと大きさをそろえる)
    if name == "8ft":
        return load_waveguide_params(**NO_4FT_OVERRIDE)[0]     # 4' を外す(聞き比べ用)
    if name == "a4":
        return load_waveguide_params(**A4_OVERRIDE)[0]         # A4 の標準(human_v1 の前)に戻す
    if name == "a5":
        return load_waveguide_params(**A5_OVERRIDE)[0]         # A5 の音(機構音なし)に戻す
    if name == "a3":
        return load_waveguide_params(**A3_OVERRIDE)[0]         # A3 の最終版(響板なし)に戻す
    if name == "a2":
        return load_waveguide_params(**A2_OVERRIDE)[0]         # A2 の音に戻す
    if name == "a1":
        return load_waveguide_params(beat_enabled=False, **A2_OVERRIDE)[0]   # A1 の音(うなりなし)に戻す
    if name == "toy":
        return load_voice_params()[0]
    raise ValueError(f"unknown synth {name!r} (choices: {SYNTH_NAMES})")


def make_synth(fs: float, params):
    """パラメータの型で音源を選ぶ。P6: PianoTempParams ならピアノの仮の音(src/audio/piano_temp.py)。
    PA1: PianoParams ならピアノの音(src/audio/piano.py)。PA2: UnisonParams なら 1 音 3 本の弦(src/audio/piano_unison.py)。
    K1: DualParams ならハプシコードとピアノの 2 つ(src/audio/dual.py)。"""
    from .dual import DualParams, DualSynth
    from .piano import PianoParams, PianoSynth
    from .piano_temp import PianoTempParams, PianoTempSynth
    from .piano_unison import UnisonParams, UnisonSynth
    if isinstance(params, DualParams):           # K1: ハプシコードとピアノを 1 つの出力に(src/audio/dual.py)
        return DualSynth(fs, params)
    if isinstance(params, UnisonParams):         # PA2: 1 音 3 本の弦 + 駒
        return UnisonSynth(fs, params)
    if isinstance(params, PianoParams):          # PA1: ピアノの音(ハンマーと弦のやり取り。src/audio/piano.py)
        return PianoSynth(fs, params)
    if isinstance(params, PianoTempParams):
        return PianoTempSynth(fs, params)
    if isinstance(params, WaveguideParams):
        return WaveguideSynth(fs, params)
    return ToySynth(fs, params)
