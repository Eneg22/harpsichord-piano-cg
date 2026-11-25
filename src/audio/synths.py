"""音源の切り替え(A1)。waveguide = 導波管の弦(既定)/ toy = H5 の仮の音(比較用に残す)。

音声プロセスへは「パラメータ(frozen dataclass、pickle できる)」だけを渡し、音源はそのプロセスの中で作る。
どちらの音源も handle(ev) / render(n) / n_active を持つ。
"""
from __future__ import annotations

from .toy_synth import ToySynth, VoiceParams, load_voice_params
from .waveguide import WaveguideParams, WaveguideSynth, load_waveguide_params

SYNTH_NAMES = ("waveguide", "toy")


def load_synth_params(name: str = "waveguide") -> VoiceParams | WaveguideParams:
    if name == "waveguide":
        return load_waveguide_params()[0]
    if name == "toy":
        return load_voice_params()[0]
    raise ValueError(f"unknown synth {name!r} (choices: {SYNTH_NAMES})")


def make_synth(fs: float, params: VoiceParams | WaveguideParams):
    """パラメータの型で音源を選ぶ。"""
    if isinstance(params, WaveguideParams):
        return WaveguideSynth(fs, params)
    return ToySynth(fs, params)
