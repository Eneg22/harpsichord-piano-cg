"""音源の選び方。演奏の既定の音だけを持つ(C2 で古い版の選択肢 --synth 8ft・a1〜a5・toy、ピアノの pa1〜pa3・piano_temp を消した。
Git の履歴に残る)。
  ハプシコード: 導波管の弦 8' + 4' + うなり + 弾き始め + 響板 + 機構音(人間の聴感調整 human_v1)+ K1 の出力(全体の音量 + リミッター)
  ピアノ:       src/audio/piano_preset.py の load_with_preset(piano_human_v1 + PA6 の出力)

音声プロセスへは「パラメータ(frozen dataclass、pickle できる)」だけを渡し、音源はそのプロセスの中で作る。
どの音源も handle(ev) / render(n) / n_active を持つ。
"""
from __future__ import annotations

from .waveguide import WaveguideParams, WaveguideSynth, load_waveguide_params


def load_synth_params() -> WaveguideParams:
    """演奏の既定のハプシコードの音(human_v1 + K1 の全体の音量 + リミッター。ピアノと大きさをそろえる)。"""
    return load_waveguide_params(k1=True)[0]


def make_synth(fs: float, params):
    """パラメータの型で音源を選ぶ。WaveguideParams = ハプシコード(src/audio/waveguide.py)、
    UnisonParams = ピアノ(1 音 3 本の弦 + 駒 + 響板。src/audio/piano_unison.py)、
    DualParams = ハプシコードとピアノの 2 つ(K1。src/audio/dual.py)、
    Piano88Params = ピアノの 88 鍵(E2b。動画の書き出しだけ。src/audio/piano88.py)。"""
    from .dual import DualParams, DualSynth
    from .piano88 import Piano88Params, Piano88Synth
    from .piano_unison import UnisonParams, UnisonSynth
    if isinstance(params, DualParams):           # K1: ハプシコードとピアノを 1 つの出力に
        return DualSynth(fs, params)
    if isinstance(params, Piano88Params):        # E2b: 88 鍵(動画の書き出しだけ)。UnisonParams の子なので先に見る
        return Piano88Synth(fs, params)
    if isinstance(params, UnisonParams):
        return UnisonSynth(fs, params)
    if isinstance(params, WaveguideParams):
        return WaveguideSynth(fs, params)
    raise TypeError(f"音源のパラメータの型が分からない: {type(params).__name__}")
