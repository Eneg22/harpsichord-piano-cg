"""ピアノの GUI の共通の部品(13 鍵の src/physics/piano/keyboard_gui.py と、楽器の切り替え src/physics/dual_gui.py が使う):
押す力の段(↑↓)、描画・物理の周期、共有する関節の角度の数、ターミナルの状態の行、音声の起動と音の選び方。

C2: 1 鍵の GUI(P6。環境変数 PIANO_KEYS=1 のときだけ使っていた)と、古い音の選択肢 --synth pa1・pa2・pa3・piano_temp、
--preset pa4 を消した(Git の履歴に残る)。--instrument piano の入口は 13 鍵(keyboard_gui.main_piano13)。
"""
from __future__ import annotations

import shutil
import sys
import time

# ↑↓ で選ぶ押す力 [gf]。DW(50 gf)の前後は細かく、強い側は粗く(ハプシコードの 10〜200 gf は変えない)。
# P0: 範囲 60〜1000 gf、既定 200 gf(人間が P6 で試聴して決めた。CLAUDE.md)。
#   key.yaml の input.press_force(120 gf)は変えない(レットオフ・バックチェックの合わせとテストがその値を使うため)。
#   GUI の既定だけをここで持つ
FORCE_LEVELS_GF = (60, 70, 80, 100, 120, 150, 200, 250, 300, 400, 500, 600, 800, 1000)
DEFAULT_FORCE_GF = 200.0
N_POSE = 7         # 共有する関節の角度: 鍵、ウィペン、ジャック(ウィペンから)、ハンマー、レペティションレバー(ウィペンから。P4b)、
                   #   ダンパー(P5)、リフトレールの高さ(P5。休止から [m])。並びは PianoAction.pose_angles
PUBLISH_EVERY_S = 0.002
RENDER_HZ = 60.0
KEY_POLL_S = 0.002


def step_force(gf: float, sign: int) -> float:
    """↑↓ 1 回で次の段へ(今の値が段の間にあれば、その向きで一番近い段)。"""
    if sign > 0:
        return next((x for x in FORCE_LEVELS_GF if x > gf), FORCE_LEVELS_GF[-1])
    return next((x for x in reversed(FORCE_LEVELS_GF) if x < gf), FORCE_LEVELS_GF[0])


class StatusLine:
    r"""ターミナルの 1 行の状態表示。

    P2 の不具合: 先頭の \r と 150 文字の詰め物で上書きしていた。端末の幅が 150 文字より狭いと行が折り返し、
    \r は折り返した最後の行の先頭にしか戻らないので、表示がつながって流れた。
    直し方: 端末の幅 − 1 で切り、\r で行頭へ戻ってから書き、\x1b[K(行末まで消す)で前の表示の残りを消す。
    端末でない(ファイルへの書き出しなど)ときは、1 秒ごとに改行して出す。"""

    def __init__(self):
        self.tty = sys.stdout.isatty()
        self._last = -1e9
        self.shown = False

    def write(self, text: str) -> None:
        if self.tty:
            cols = shutil.get_terminal_size((100, 20)).columns
            sys.stdout.write("\r" + text[:max(20, cols - 1)] + "\x1b[K")
            sys.stdout.flush()
            self.shown = True
        else:
            now = time.monotonic()
            if now - self._last >= 1.0:
                print(text, flush=True)
                self._last = now

    def line(self, text: str) -> None:
        """状態の行を消してから 1 行を出す(打弦の表示など)。次の write で状態の行を描き直す。"""
        if self.tty and self.shown:
            sys.stdout.write("\r\x1b[K")
        print(text, flush=True)
        self.shown = False


# ====================================================================== 音声
def audio_cfg(args) -> dict:
    """音声のプロセスへ渡す設定(pickle できる dict)。--preset = ピアノの音色のプリセット(既定 piano_human_v1)。"""
    return dict(mute=args.mute, blocksize=args.blocksize, latency=args.latency, audio=args.audio,
                preset=getattr(args, "preset", None))


def start_audio(cfg: dict):
    """ピアノの音声(既定は別のプロセス。ハプシコードの keyboard_split と同じ作り方)。--mute なら None。
    音は演奏の既定(piano_synth_params)。"""
    if cfg["mute"]:
        return None
    from src.audio.process import AudioProcess, AudioThread
    from src.audio.stream import DEFAULT_BLOCKSIZE, DEFAULT_LATENCY
    lat = cfg["latency"] or DEFAULT_LATENCY
    lat = lat if lat in ("low", "high") else float(lat)
    cls = AudioProcess if cfg["audio"] == "process" else AudioThread
    params, label = piano_synth_params(cfg)
    audio = cls(params, blocksize=cfg["blocksize"] or DEFAULT_BLOCKSIZE, latency=lat)
    print(audio.describe() + "  synth: " + label, flush=True)
    return audio


def piano_synth_params(cfg: dict):
    """(ピアノの音源のパラメータ, 表示用の名前)。K1: 楽器の切り替え(src/physics/dual_gui.py)でも使うので start_audio から分けた。
    演奏の既定の音 = 人間が決めた音色(--preset、既定 piano_human_v1)+ PA6 の全体の音量 + リミッター。"""
    from src.audio.piano_preset import DEFAULT_PRESET, load_with_preset
    preset = cfg.get("preset")
    params = load_with_preset(preset)
    label = f"preset {preset or DEFAULT_PRESET}(全体の音量 {params.master_gain_db:+.1f} dB + リミッター)"
    return params, label


def main_piano(args) -> None:
    """src/physics/keyboard_gui.py の --instrument piano --no-switch(または --single-process)から呼ばれる。13 鍵の GUI。"""
    from .keyboard_gui import main_piano13
    main_piano13(args)
