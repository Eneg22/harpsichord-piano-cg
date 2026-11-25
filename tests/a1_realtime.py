"""A1: 別プロセスの音声で 13 音を同時に鳴らし、CPU 使用率と途切れを測る(実際にスピーカーから音が出る)。

実行:  .venv/bin/python tests/a1_realtime.py [--synth waveguide|8ft|a4|a5|a3|a2|a1|toy] [--rounds 3] [--hold 4.0]
手順: 起動 → 1 s 無音 → 13 鍵に damper_lift + pluck を同時に送る → hold 秒鳴らす → damper_touch → 1 s …を rounds 回。
測るもの(音声プロセスが 10 Hz で送る統計から):
  CPU 使用率 = 音声プロセスの CPU 時間(全スレッド)の増分 / 実時間の増分(1 コア = 100%)
  合成の負荷 = コールバックの処理時間の合計の増分 / 実時間の増分(コールバックの持ち時間に対する割合)
  途切れ = output_underflow、コールバックの間隔が 2 ブロックを超えた回数、DAC 時刻の飛び
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.audio.process import AudioProcess  # noqa: E402
from src.audio.stream import DEFAULT_BLOCKSIZE, DEFAULT_LATENCY  # noqa: E402
from src.audio.synths import load_synth_params  # noqa: E402
from src.events.types import Event, EventKind  # noqa: E402

N_KEYS = 13


def send_all(audio: AudioProcess, kind: EventKind, **data) -> None:
    now = time.perf_counter()
    for k in range(N_KEYS):
        audio.post(Event(kind, 0.0, now, k, 0, data))


def wait_stats(audio: AudioProcess, seconds: float) -> dict:
    """seconds 待って、最新の統計を返す(統計は 10 Hz で届く)。"""
    t_end = time.perf_counter() + seconds
    while time.perf_counter() < t_end:
        time.sleep(0.05)
        audio.poll_stats()
    time.sleep(0.15)
    return dict(audio.poll_stats())


def load(a: dict, b: dict) -> tuple[float, float]:
    wall = b["wall_s"] - a["wall_s"]
    return (b["proc_cpu_s"] - a["proc_cpu_s"]) / wall * 100, (b["cb_sum_s"] - a["cb_sum_s"]) / wall * 100


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synth", choices=["waveguide", "8ft", "a4", "a5", "a3", "a2", "a1", "toy"], default="waveguide")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--hold", type=float, default=4.0)
    args = ap.parse_args()
    t0 = time.perf_counter()
    audio = AudioProcess(load_synth_params(args.synth), blocksize=DEFAULT_BLOCKSIZE, latency=DEFAULT_LATENCY)
    print(audio.describe(), f"synth: {args.synth}  (start-up {time.perf_counter() - t0:.2f} s)")
    print("これから 13 音を同時に鳴らします(音量は小さめ)。")
    s_idle0 = wait_stats(audio, 0.5)
    s_idle1 = wait_stats(audio, 1.0)
    cpu_idle, dsp_idle = load(s_idle0, s_idle1)
    print(f"idle: CPU {cpu_idle:.1f}% , synth {dsp_idle:.2f}% of real time")
    rows = []
    for r in range(args.rounds):
        send_all(audio, EventKind.DAMPER_LIFT)
        send_all(audio, EventKind.PLUCK)
        # A4: 機構音も同時に(押す力 ×4 の速さ。物理では pluck の 3〜4 ms 後)
        send_all(audio, EventKind.KEY_BOTTOM, speed_mm_s=857.0)
        send_all(audio, EventKind.JACK_RAIL, speed_mm_s=685.0)
        a = wait_stats(audio, 0.3)          # 13 音が鳴り始めたところ
        b = wait_stats(audio, args.hold - 0.3)
        cpu, dsp = load(a, b)
        rows.append((cpu, dsp, b["voices"]))
        print(f"round {r + 1}: 13 notes sounding (voices now {b['voices']}, max {b['voices_max']}): "
              f"CPU {cpu:.1f}% , synth {dsp:.2f}% of real time, callback max {b['cb_max_s'] * 1e3:.2f} ms")
        send_all(audio, EventKind.DAMPER_TOUCH)
        send_all(audio, EventKind.KEY_REST, speed_mm_s=100.0)
        wait_stats(audio, 1.0)
    final = audio.close()
    st = final.get("stats", {})
    block_ms = st["blocksize"] / st["fs"] * 1e3
    print(f"total: callbacks {st['n_callbacks']}, underflow {st['n_underflow']}, other status {st['n_other_status']}, "
          f"late (gap > 2 blocks) {st['n_late']}, DAC time jumps {st['n_dac_jump']}, "
          f"callback max {st['cb_max_s'] * 1e3:.2f} ms (block {block_ms:.2f} ms), max gap {st['cb_gap_max_s'] * 1e3:.1f} ms")
    cpus = [c for c, _, _ in rows]
    dsps = [d for _, d, _ in rows]
    print(f"13 notes: CPU {min(cpus):.1f}–{max(cpus):.1f}% (idle {cpu_idle:.1f}%), "
          f"synth {min(dsps):.2f}–{max(dsps):.2f}% of real time")


if __name__ == "__main__":
    main()
