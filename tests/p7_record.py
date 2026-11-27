"""P7: 判定しない記録(tests/output/p7/)。

  per_key.txt     鍵ごと: 打弦の速さ(200 gf、1 回目)、押す → 離す 5 回のイベントの数、仮の音の第 1 倍音とセントの誤差
  chords.txt      13 鍵を同時に押す → 離す(ペダルなし・あり)のイベントの数
  chord.wav / chord_pedal.wav / scale.wav   イベントから合成(機構音あり。オフライン = イベントの時刻どおり)
  play60.txt      60 秒の演奏(音階・和音・ペダルを繰り返す。200 gf)を、物理(DIRECT)を実時間で進めて音声のプロセスで鳴らす:
                  アンダーラン、押す → 音 / hammer_strike → 音 の遅れ、物理の 1 ステップの時間、実時間の遅れ
                  (GUI の物理のプロセスと同じ流れ。描画なし。音が鳴る)

実行: .venv/bin/python tests/p7_record.py [--no-play]
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from src.audio.mechanism import MechanismParams  # noqa: E402
from src.audio.piano_temp import load_piano_temp_params, render_offline  # noqa: E402
from src.events.types import Event, EventKind as K  # noqa: E402
from src.physics.piano.keyboard import PianoKeyboard  # noqa: E402
from src.physics.piano.rack import ramp  # noqa: E402
from test_piano_keyboard_p7 import FIVE, measure_f0_all, press_cycles  # noqa: E402

OUT = ROOT / "tests" / "output" / "p7"
FS = 48000.0
GF200 = 200.0


def wav(name: str, evs: list[Event], dur: float) -> None:
    pt, _ = load_piano_temp_params()
    t0 = min(e.t_sim for e in evs)
    evs = [Event(e.kind, e.t_sim - t0 + 0.05, e.t_wall, e.key_id, e.string_id, e.data) for e in evs]
    y = render_offline(evs, FS, dur, pt)
    peak = float(np.abs(y).max())
    wavfile.write(OUT / f"{name}.wav", int(FS), (np.clip(y, -1, 1) * 32767).astype(np.int16))
    return peak


def per_key_and_chords() -> list[str]:
    kb = PianoKeyboard(share_pose=False)
    names = [kb.note_name(k) for k in range(kb.n)]
    f0 = measure_f0_all()
    L = ["P7 per key (200 gf, 5 presses: hold 0.3 s, release 0.4 s)",
         "key  note  sharp  strike_m_s  " + " ".join(f"{x.value:>12s}" for x in FIVE) + "   f0_target  f0_meas   cents"]
    scale_evs = []
    for k in range(kb.n):
        n0 = len(kb.acts[k].log.strikes)
        wins = press_cycles(kb, [k], 5)
        v = kb.acts[k].log.strikes[n0].speed
        c = [kb.ev.count(kd, k, wins[0][0], wins[-1][1]) for kd in FIVE]
        ft, fm = f0[k]
        L.append(f"{k:3d}  {names[k]:4s}  {'yes' if kb.kb.is_sharp(k) else 'no ':5s}  {v:10.4f}  "
                 + " ".join(f"{x:12d}" for x in c) + f"   {ft:9.3f}  {fm:8.3f}  {1200 * math.log2(fm / ft):+.3f}")
        scale_evs += [e for e in kb.ev.events if e.key_id == k and wins[0][0] <= e.t_sim < wins[0][1]]
    # 和音(ペダルなし → あり)
    L.append("\nchord: 13 keys together, 200 gf, hold 0.6 s, release 1.4 s (counts summed over the 13 keys)")
    t0 = kb.t
    w = press_cycles(kb, range(kb.n), 1, hold=0.6, rest=1.4)
    ev_chord = [e for e in kb.ev.events if w[0][0] <= e.t_sim < w[0][1]]
    L.append("  no pedal: " + ", ".join(f"{x.value} {sum(1 for e in ev_chord if e.kind == x)}" for x in FIVE))
    kb.set_pedal(True)
    for _ in range(200):
        kb.step()
    w2 = press_cycles(kb, range(kb.n), 1, hold=0.6, rest=1.4)
    t_up = kb.t
    kb.set_pedal(False)
    for _ in range(1000):
        kb.step()
    ev_ped = [e for e in kb.ev.events if w2[0][0] - 0.3 <= e.t_sim < kb.t + 1e-9]
    L.append("  pedal held, released at 2.0 s: " + ", ".join(
        f"{x.value} {sum(1 for e in ev_ped if e.kind == x and e.t_sim < t_up)}" for x in FIVE)
        + f" | after pedal up: damper_touch {sum(1 for e in ev_ped if e.kind == K.DAMPER_TOUCH and e.t_sim >= t_up)}")
    vs = [e.data["velocity"] for e in ev_chord if e.kind == K.HAMMER_STRIKE]
    L.append(f"  chord strike speed: min {min(vs):.4f}, max {max(vs):.4f} m/s")
    kb.close()
    # WAV(オフライン合成。和音のピークで割れないか)
    OUT.mkdir(parents=True, exist_ok=True)
    pk = wav("chord", ev_chord, 2.2)
    pk2 = wav("chord_pedal", ev_ped, 3.5)
    # 音階: 1 鍵ずつの 1 回目の押下を 0.35 s ごとに並べ直す
    evs, t = [], 0.0
    for k in range(13):
        mine = [e for e in scale_evs if e.key_id == k]
        a = min(e.t_sim for e in mine)
        evs += [Event(e.kind, e.t_sim - a + t, e.t_wall, e.key_id, e.string_id, e.data) for e in mine]
        t += 0.35
    pk3 = wav("scale", evs, t + 1.0)
    L.append(f"\nWAV peak [dBFS]: chord {20 * math.log10(pk):.1f}, chord_pedal {20 * math.log10(pk2):.1f}, "
             f"scale {20 * math.log10(pk3):.1f}  (-> chord.wav, chord_pedal.wav, scale.wav)")
    return L


# ====================================================================== 60 秒の演奏(実時間 + 音声のプロセス)
def plan_60s(seconds: float = 60.0):
    """(時刻, "press"/"release"/"pedal", 鍵 or 踏む) の列。10 秒の型を繰り返す:
    0〜4.55 s 音階 C4→C5(0.35 s ごと、0.3 s 押す)/ 5.0 s C-E-G を 0.5 s / 6.0 s ペダル → 6.2 s 13 鍵 0.8 s → 離して 1.5 s 響かせる →
    8.5 s ペダルを離す / 9.0 s 13 鍵を 0.15 s ごとに 3 回(ペダルなし、連打)"""
    out = []
    for c in range(int(seconds // 10)):
        b = c * 10.0
        for k in range(13):
            out += [(b + 0.35 * k, "press", k), (b + 0.35 * k + 0.3, "release", k)]
        for k in (0, 4, 7):
            out += [(b + 5.0, "press", k), (b + 5.5, "release", k)]
        out += [(b + 6.0, "pedal", True), (b + 8.5, "pedal", False)]
        for k in range(13):
            out += [(b + 6.2, "press", k), (b + 7.0, "release", k)]
        for r in range(3):
            for k in range(13):
                out += [(b + 9.0 + 0.3 * r, "press", k), (b + 9.0 + 0.3 * r + 0.15, "release", k)]
    return sorted(out, key=lambda x: x[0])


def play_60s(seconds: float = 60.0) -> list[str]:
    from src.audio.process import AudioProcess
    from src.audio.stream import DEFAULT_BLOCKSIZE, DEFAULT_LATENCY
    from src.physics.key_gui import wait_until
    pt, _ = load_piano_temp_params()
    audio = AudioProcess(pt, blocksize=DEFAULT_BLOCKSIZE, latency=DEFAULT_LATENCY)
    kb = PianoKeyboard(share_pose=True, sink=audio.post)
    plan = plan_60s(seconds)
    dt = kb.dt
    down = [False] * kb.n
    t_on = [0] * kb.n                    # 押し始めのステップ(ramp 用)
    press_wall: list[list[float]] = [[] for _ in range(kb.n)]
    i_plan = 0
    n_steps = int(round((seconds + 0.5) / dt))
    step_us = np.zeros(n_steps)
    lag = np.zeros(n_steps)
    t_start = time.perf_counter()
    for n in range(n_steps):
        t = n * dt
        while i_plan < len(plan) and plan[i_plan][0] <= t + 1e-9:
            _, what, arg = plan[i_plan]
            if what == "press":
                down[arg], t_on[arg] = True, n
                press_wall[arg].append(time.perf_counter())
            elif what == "release":
                down[arg] = False
            else:
                kb.set_pedal(arg)
            i_plan += 1
        a = time.perf_counter()
        for k in range(kb.n):
            kb.set_force(k, ramp(GF200, (n - t_on[k] + 1) * dt) if down[k] else 0.0)
        kb.step()
        b = time.perf_counter()
        step_us[n] = (b - a) * 1e6
        target = t_start + (n + 1) * dt
        lag[n] = max(0.0, b - target)
        wait_until(target)
    kb.close()
    final = audio.close()
    st = final.get("stats", {})
    recs = {r.t_event: r for r in final.get("records", []) if r.kind == "hammer_strike"}
    k2s, s2s = [], []
    strikes = [e for e in kb.ev.events if e.kind == K.HAMMER_STRIKE]
    for e in strikes:
        r = recs.get(e.t_wall)
        prev = [x for x in press_wall[e.key_id] if x <= e.t_wall]
        if r is not None:
            s2s.append((r.t_dac - e.t_wall) * 1e3)
            if prev:
                k2s.append((r.t_dac - prev[-1]) * 1e3)
    n_press = sum(1 for x in plan if x[1] == "press")
    q = lambda a: f"median {np.median(a):.1f} / p95 {np.percentile(a, 95):.1f} / max {np.max(a):.1f} ms (n={len(a)})"  # noqa: E731
    L = [f"\nplay 60 s (scale, chord, 13-key chord with pedal, repeated 13-key chords; 200 gf), audio: {audio.describe()}",
         f"  presses {n_press}, hammer_strike {len(strikes)}, damper_touch {kb.ev.count(K.DAMPER_TOUCH)}, "
         f"rejected {kb.ev.n_rejected}, max voices {st.get('voices_max', st.get('voices'))}",
         f"  audio: underflow {st.get('n_underflow')}, DAC time jumps {st.get('n_dac_jump')}, late callbacks {st.get('n_late')}, "
         f"callback max {st.get('cb_max_s', 0) * 1e3:.2f} ms",
         f"  press (physics starts pushing) -> sound (DAC): {q(k2s)}",
         f"  hammer_strike -> sound (DAC): {q(s2s)}",
         f"  physics step (13 keys, forces+step+events+pose): mean {step_us.mean():.0f} us, p99 {np.percentile(step_us, 99):.0f} us, "
         f"max {step_us.max():.0f} us",
         f"  realtime: max lag {lag.max() * 1e3:.2f} ms, steps late {int((lag > 0).sum())} ({(lag > 0).mean() * 100:.3f} %), "
         f"lag in last 100 steps {lag[-100:].max() * 1e3:.2f} ms"]
    return L


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-play", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    L = per_key_and_chords()
    print("\n".join(L), flush=True)
    if not a.no_play:
        L2 = play_60s()
        print("\n".join(L2))
        L += L2
    (OUT / "p7_record.txt").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
