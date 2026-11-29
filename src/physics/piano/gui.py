"""ピアノの GUI の共通の部品(楽器の切り替え src/physics/dual_gui.py・dual.py と、src/physics/piano/keyboard_gui.py が使う):
押す力の段(↑↓)、共有する関節の角度の数、ターミナルの状態の行、音の選び方。

C2: 1 鍵の GUI(P6。環境変数 PIANO_KEYS=1 のときだけ使っていた)と、古い音の選択肢 --synth pa1・pa2・pa3・piano_temp、
--preset pa4 を消した(Git の履歴に残る)。C2 の 2 回目で、ピアノだけの GUI(--no-switch・--single-process)の入口
main_piano と、その音声の起動(start_audio・audio_cfg)、それだけが使っていた値(DEFAULT_FORCE_GF・PUBLISH_EVERY_S・
RENDER_HZ・KEY_POLL_S)を消した。切り替えの音声は dual_gui.start_dual_audio、周期は dual_gui・dual.py・rack.py が持つ。
"""
from __future__ import annotations

import shutil
import sys
import time

# ↑↓ で選ぶ押す力 [gf]。DW(50 gf)の前後は細かく、強い側は粗く(ハプシコードの 10〜200 gf は変えない)。
# P0: 範囲 60〜1000 gf、既定 200 gf(人間が P6 で試聴して決めた。CLAUDE.md)。
#   key.yaml の input.press_force(120 gf)は変えない(レットオフ・バックチェックの合わせとテストがその値を使うため)。
#   GUI の既定(200 gf)は src/physics/dual.py の PIANO_DEFAULT_GF
FORCE_LEVELS_GF = (60, 70, 80, 100, 120, 150, 200, 250, 300, 400, 500, 600, 800, 1000)
N_POSE = 7         # 共有する関節の角度: 鍵、ウィペン、ジャック(ウィペンから)、ハンマー、レペティションレバー(ウィペンから。P4b)、
                   #   ダンパー(P5)、リフトレールの高さ(P5。休止から [m])。並びは PianoAction.pose_angles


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
def piano_synth_params(cfg: dict):
    """(ピアノの音源のパラメータ, 表示用の名前)。楽器の切り替え(src/physics/dual_gui.py の start_dual_audio)が使う。
    演奏の既定の音 = 人間が決めた音色(--preset、既定 piano_human_v1)+ PA6 の全体の音量 + リミッター。"""
    from src.audio.piano_preset import DEFAULT_PRESET, load_with_preset
    preset = cfg.get("preset")
    params = load_with_preset(preset)
    label = f"preset {preset or DEFAULT_PRESET}(全体の音量 {params.master_gain_db:+.1f} dB + リミッター)"
    return params, label

