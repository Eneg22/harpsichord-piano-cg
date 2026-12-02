"""演奏の入口: 13 鍵(C4〜C5)を PC キーボードで弾き、演奏中に Tab でハプシコード ⇔ ピアノを切り替える(K1・K2)。
A W S E D F T G Y H U J K = C4 C#4 D4 D#4 E4 F4 F#4 G4 G#4 A4 A#4 B4 C5。

実行:  .venv/bin/python -m src.physics.keyboard_gui [--instrument harpsichord|piano] [--camera 1|2|3] [--seconds N]
                                                   [--speed 1.0] [--mute] [--log-keys] [--auto scale|chord|gliss]
                                                   [--auto-switch S] [--preset 名前]
  中身は src/physics/dual_gui.py(描画・物理・音声の 3 プロセス。操作・表示・終了時の出力もそこに書いた)。
  音は演奏の既定だけ(ハプシコード human_v1、ピアノ piano_human_v1。src/audio/synths.py)。
  C2: 1 つの楽器だけの起動(--no-switch)、1 プロセス版(--single-process)、それ専用の --view を消した(Git の履歴に残る)。
      1 鍵の表示は Shift + Tab(K2)。
  --instrument  起動したときに選んでいる楽器(既定 harpsichord)
  --camera      起動したときのカメラ(1 正面 / 2 真横 / 3 後ろ斜め。spec/view.yaml)
  --speed       実時間に対する進み方の倍率(0.1 なら 10 倍のスローモーション)。物理の 1 ステップは変えず、待ち時間だけ延ばす
  --seconds     実時間で N 秒たったら自動終了(動作確認用)
  --mute        音を出さない(イベントは作って数える)
  --log-keys    PC キーボードから受け取ったキーの通知(時刻・キー・TRIG/DOWN/REL)をすべて tests/output/k1/gui_keys.csv に残す。
                同時押しで鳴らない鍵があったとき: その鍵の TRIG がログに無ければキーボード(機種の同時押しの制限)か OS の段階で
                落ちている。TRIG があるのに鳴らなければ、こちらの処理の問題。
  --auto        キーボードの代わりに決まった弾き方を繰り返す(計算時間・遅れの測定用。auto_down)
  --auto-switch S 秒ごとに楽器を切り替える(Tab の代わり。測定用)
  --preset      ピアノの音色のプリセット(tools/tone_presets/<名前>.yaml。既定 piano_human_v1)
  --mode full   H1: ピアノ 88 鍵とハープシコード 61 鍵(F1〜F6)のリアルタイム演奏。Tab で切り替え(src/physics/full_dual.py。
                ← → = オクターブ)。既定はピアノから、--instrument harpsichord でハープシコードから。
                既定(--mode play)は今の演奏モードのまま(--instrument の既定は harpsichord)

PyBullet 標準のキーボードショートカット(w = ワイヤーフレーム、s = 影、g = グリッド など)は無効にしている
(鍵盤のキーと重なるため)。
"""
from __future__ import annotations

import argparse


def auto_down(mode: str, t: float, n: int) -> set[int]:
    """--auto のとき、時刻 t に押されているべき鍵。"""
    if mode == "scale":       # 0.25 s ごとに次の鍵。各鍵 0.2 s 押す。最後の鍵のあと 0.5 s 休む
        period = 0.25 * n + 0.5
        tr = t % period
        k = int(tr // 0.25)
        return {k} if k < n and tr - k * 0.25 < 0.2 else set()
    if mode == "chord":       # 全鍵を 0.3 s 押して 0.5 s 休む
        return set(range(n)) if t % 0.8 < 0.3 else set()
    if mode == "gliss":       # 30 ms 間隔で順に押し、各鍵 0.15 s。周期 1.2 s
        tr = t % 1.2
        return {k for k in range(n) if k * 0.03 <= tr < k * 0.03 + 0.15}
    raise ValueError(mode)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dt", type=float, default=None)
    ap.add_argument("--seconds", type=float, default=None)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--mute", action="store_true")
    ap.add_argument("--blocksize", type=int, default=None)
    ap.add_argument("--latency", default=None)
    ap.add_argument("--audio", choices=["process", "thread"], default="process")
    ap.add_argument("--log-keys", action="store_true")
    ap.add_argument("--auto", choices=["scale", "chord", "gliss"], default=None)
    ap.add_argument("--camera", type=int, choices=[1, 2, 3], default=1)   # K2: 最初のカメラ(spec/view.yaml)
    # K1: 演奏中に Tab で 2 つの楽器を切り替える(src/physics/dual_gui.py)。--instrument は起動したときに選んでいる楽器
    # H1: 既定は --mode play ならハープシコード(今のまま)、--mode full ならピアノ
    ap.add_argument("--instrument", choices=["harpsichord", "piano"], default=None)
    # PA5: ピアノの音色のプリセット(tools/tone_presets/<名前>.yaml、音色調整ツールで保存したもの)。指定しなければ piano_human_v1
    ap.add_argument("--preset", default=None)
    ap.add_argument("--auto-switch", type=float, default=None)   # K1: S 秒ごとに切り替える(測定用)
    ap.add_argument("--mode", choices=["play", "full"], default="play")   # E1a: full = 88 鍵の表示
    args = ap.parse_args()
    if args.mode == "full":
        # H1: ピアノ 88 鍵とハープシコード 61 鍵の演奏、Tab で切り替え(src/physics/full_dual.py)。
        #   R1b〜R1c のピアノだけの演奏(play88.main_play88)と、E1b の 61 鍵の表示(full_view.main_full)はこれに置き換えた
        args.instrument = args.instrument or "piano"
        from .full_dual import main_full_dual
        main_full_dual(args)
        return
    args.instrument = args.instrument or "harpsichord"
    if not args.speed > 0:
        ap.error("--speed は正の数")
    if args.auto_switch is not None and not args.auto_switch > 0:
        ap.error("--auto-switch は正の数")
    if args.preset:
        # 物理・音声のプロセスを起動する前に確かめる(見つからないときに子プロセスの Traceback にしない)
        from src.audio.piano_preset import check_preset
        msg = check_preset(args.preset)
        if msg:
            ap.error(msg)
    from .dual_gui import main_dual
    main_dual(args)


if __name__ == "__main__":
    main()
