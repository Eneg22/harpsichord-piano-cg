"""E1a・E2b: 記録したイベントから WAV を作る(sounddevice を使わず、実時間の音源と同じ部品をブロックごとに回す)。

音源(E2b): ピアノの 88 鍵(src/audio/piano88.py。C4〜C5 は演奏の既定 piano_human_v1 + PA6 の出力と同じ値、ほかの鍵は E2b の値。
  響板だけは全鍵に 250 Hz 未満の帯を足したもの)。E1a では 13 鍵の音源で C4〜C5 以外を落としていた(to_c4c5。E2b で消した)。
  実時間の演奏では DualSynth の和のリミッター(先読みなし、−1 dBFS)も通るが、ピアノだけが鳴っているときはピアノの
  リミッターで −1 dBFS 以下になっているので何もしない(src/audio/dual.py の説明)。ここではピアノの音源だけを回す。
音を出す鍵: A0〜C8(MIDI 21〜108)。音源の鍵の番号 0〜87 に直す(to_keys88)。範囲の外の鍵のイベントは数えて捨てる。
  ペダルのイベントは鍵によらず通す(どの鍵の検出器から出るかに意味はない)。
E1b: ハプシコード 61 鍵(F1〜F6、MIDI 29〜89)は to_keys61 と synth_params_harpsichord(src/audio/harpsichord61.py)。
  render は音源の型で選ぶので同じ関数を使う。
置き方: イベントを t_sim のサンプルに置く(piano_unison.render_offline と同じ)。実時間ではブロックの境目で handle する
  (音声のコールバックが受け取った時点)ので、そこだけが違う(物理 → 音の遅れ 約 7 ms と、ブロック内の位置)。
"""
from __future__ import annotations

import wave
from dataclasses import replace
from pathlib import Path

import numpy as np

from src.events.types import Event, EventKind

FS = 48000.0              # 書き出しのサンプリング周波数(固定)
BLOCK = 128               # 1 回の render の長さ [サンプル]。実時間の既定のブロック(src/audio/stream.py の DEFAULT_BLOCKSIZE)と同じ。
                          # 音源は「鳴り終わった鍵の計算を止める」判定を render の呼び出しの最後に行うので(piano_unison.py)、
                          # ブロックの長さで止まる時刻が変わり、−100 dB 以下の残りがわずかに違う(512 では最大 3.8e-6 = −108 dBFS。E1a)。
                          # 実時間と同じ 128 にして、同じ回し方にそろえる。イベントの位置でも切る
SOUND_LOW, SOUND_HIGH = 21, 108   # 音を出す MIDI の範囲(A0〜C8。E2b。E1a は 60〜72)
PEDAL_KINDS = (EventKind.PEDAL_DOWN, EventKind.PEDAL_UP)


def to_keys88(events: list[Event]) -> tuple[list[Event], int]:
    """(音源に渡すイベント(鍵の番号 0〜87 = A0〜C8), 落とした数)。入力の key_id は MIDI のノート番号。"""
    out, dropped = [], 0
    for e in events:
        if e.kind in PEDAL_KINDS:
            out.append(replace(e, key_id=0, string_id=0))
        elif SOUND_LOW <= e.key_id <= SOUND_HIGH:
            k = e.key_id - SOUND_LOW
            out.append(replace(e, key_id=k, string_id=k))
        else:
            dropped += 1
    return out, dropped


HARP_LOW, HARP_HIGH = 29, 89      # E1b: ハプシコードの音を出す MIDI の範囲(F1〜F6)


def to_keys61(events: list[Event]) -> tuple[list[Event], int]:
    """E1b: (音源に渡すイベント(鍵の番号 0〜60 = F1〜F6), 落とした数)。入力の key_id は MIDI のノート番号。"""
    out, dropped = [], 0
    for e in events:
        if HARP_LOW <= e.key_id <= HARP_HIGH:
            k = e.key_id - HARP_LOW
            out.append(replace(e, key_id=k, string_id=k))
        else:
            dropped += 1
    return out, dropped


def synth_params_harpsichord():
    """E1b: ハプシコード 61 鍵の音のパラメータ(組み立てに 約 7 秒)。"""
    from src.audio.harpsichord61 import load_harpsichord61_params
    return load_harpsichord61_params()


def synth_params():
    """88 鍵の音のパラメータ(組み立てに 約 30 秒: 264 本の弦の設計)。"""
    from src.audio.piano88 import load_piano88_params
    return load_piano88_params()


def render(events: list[Event], duration: float, fs: float = FS, params=None, block: int = BLOCK,
           progress=None) -> np.ndarray:
    """イベント(音源の鍵の番号に直したもの)を t_sim のサンプルに置き、block ごとに合成する。float32 のモノラル。"""
    from src.audio.synths import make_synth
    syn = make_synth(fs, params if params is not None else synth_params())
    total = int(round(duration * fs))
    out = np.zeros(total, np.float32)
    pos = 0
    evs = sorted(events, key=lambda e: e.t_sim)
    ei = 0
    next_report = fs
    while pos < total:
        while ei < len(evs) and int(round(evs[ei].t_sim * fs)) <= pos:
            syn.handle(evs[ei])
            ei += 1
        end = min(total, pos + block)
        if ei < len(evs):
            end = min(end, max(pos + 1, int(round(evs[ei].t_sim * fs))))   # 次のイベントの位置で切る
        out[pos:end] = syn.render(end - pos)
        pos = end
        if progress is not None and pos >= next_report:
            progress(pos / fs, duration)
            next_report += fs
    return out


def write_wav24(path: str | Path, y: np.ndarray, fs: float = FS) -> None:
    """24 bit の PCM(モノラル)。標準ライブラリの wave で書く(依存を足さない)。"""
    q = np.round(np.clip(y.astype(np.float64), -1.0, 1.0) * 8388607.0).astype("<i4")
    b = q.view(np.uint8).reshape(-1, 4)[:, :3]       # リトルエンディアンの下位 3 バイト
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(3)
        w.setframerate(int(fs))
        w.writeframes(np.ascontiguousarray(b).tobytes())


def read_wav24(path: str | Path) -> tuple[np.ndarray, float]:
    with wave.open(str(path), "rb") as w:
        fs, n, raw = w.getframerate(), w.getnframes(), w.readframes(w.getnframes())
    b = np.frombuffer(raw, np.uint8).reshape(n, 3)
    q = (b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16))
    q = np.where(q >= 1 << 23, q - (1 << 24), q)
    return q / 8388607.0, float(fs)
