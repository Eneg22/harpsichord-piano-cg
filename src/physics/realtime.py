"""実時間に合わせて待つ(物理のプロセスの 1 ms ごとの待ちと、描画のプロセスのキーの読み取りの待ち)。

C2: H1 の 1 鍵の GUI(src/physics/key_gui.py、C2 で削除)から移した。
"""
from __future__ import annotations

import time

SLEEP_MIN_S = 0.002   # これ以上先に進みすぎたときだけ time.sleep を使う


def wait_until(t_target: float) -> None:
    """perf_counter が t_target になるまで待つ。

    なぜ短い sleep を使わないか: macOS では 1 ms 未満の time.sleep が 100 ms 前後に引き延ばされる
    ことがある(タイマーをまとめる省電力機能などによると推定)。その間はキーも読まれない。
    そこで 2 ms 以上あるときだけ「残り − 1 ms」を sleep し、残りは時刻を見ながら待つ。
    待つループで time.sleep(0) を呼ぶのは、GIL を手放して他のスレッドに実行を譲るため
    (sounddevice の音声コールバックを待たせないため)。代わりに CPU を 1 コア使う。
    """
    remain = t_target - time.perf_counter()
    if remain >= SLEEP_MIN_S:
        time.sleep(remain - 0.001)
    while time.perf_counter() < t_target:
        time.sleep(0)
