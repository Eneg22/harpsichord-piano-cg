"""K1: ハプシコードとピアノの聞こえの大きさをそろえる(ハプシコードの全体の音量 + リミッター)。

  音階: C4〜C5 の 13 音、1 音 0.5 s(押したまま 0.5 s → 次の鍵)、物理(13 鍵のヘッドレス)のイベント
    → integrated loudness(BS.1770、src/audio/loudness.py)。目標はピアノの PA6 と同じ −24 LUFS
  ハプシコードの弦の音量は鍵の強さで変わらない(機構音だけが変わる)ので、既定の押す力(50 gf。spec/harpsichord/key.yaml の
    input.press_force)で合わせる。参考に 200 gf(↑↓ の上限)の値も出す
  ピアノは PA6 のまま(200 gf の音階。analysis/piano_pa6.py と同じイベント)
  強い和音: 13 鍵を同時に、ハプシコード 200 gf(↑↓ の上限)/ ピアノ 1000 gf・ペダルあり → ピーク(−1 dBFS 以下)

実行:
  .venv/bin/python analysis/k1_loudness.py         測って tests/output/k1/ に summary.txt と WAV 1 個
  .venv/bin/python analysis/k1_loudness.py --fit   ハプシコードの音階が −24 LUFS になる全体の音量を求めて表示する
                                                   (spec は書き換えない)
"""
from __future__ import annotations

import argparse
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))

from src.audio.loudness import integrated_loudness  # noqa: E402
from src.audio.waveguide import WaveguideParams, WaveguideSynth  # noqa: E402

OUT = ROOT / "tests" / "output" / "k1"
FS = 48000.0
TARGET_LUFS = -24.0          # ピアノの PA6 と同じ(analysis/piano_pa6.py の TARGET_LUFS)
STEP_S = 0.5
HARP_DEFAULT_GF = 50.0       # ハプシコードの既定の押す力(key.yaml の input.press_force。下で読んで確かめる)
HARP_MAX_GF = 200.0          # ↑↓ の上限(src/physics/key_gui.py の FORCE_MAX_GF)
RAMP_S = 0.01                # 押す力を 10 ms で立ち上げる(P6 のテストの harpsichord_levels と同じ)


# ====================================================================== ハプシコードのイベント(物理のヘッドレス)
def harp_events(presses: list[tuple[int, float, float]], gf: float, dur: float):
    """presses = [(鍵, 押す時刻, 離す時刻)] を 13 鍵の鍵盤(DIRECT)で弾き、イベントの列を返す(時刻は押し始め = 0.05 s)。"""
    import pybullet as p

    from src.events.keyboard_events import KeyboardEventLayer
    from src.events.types import Event
    from src.input.commands import GF
    from src.physics.keyboard import build_keyboard
    cid = p.connect(p.DIRECT)
    try:
        kbd, _, _ = build_keyboard(cid)
        kbd.settle(0.3)
        dt = kbd.sim.time_step
        ev = KeyboardEventLayer(kbd.n)
        ev.update(0.0, kbd.event_samples())
        n = 0
        for i in range(int(round(dur / dt))):
            t = i * dt
            for k in range(kbd.n):
                f = 0.0
                for kk, t_on, t_off in presses:
                    if kk == k and t_on <= t < t_off:
                        f = gf * GF * min(1.0, (t - t_on + dt) / RAMP_S)
                kbd.set_force(k, f)
            kbd.step()
            n += 1
            ev.update(n * dt, kbd.event_samples())
        evs = list(ev.events)
    finally:
        p.disconnect(cid)
    return [Event(e.kind, e.t_sim + 0.05, e.t_wall, e.key_id, e.string_id, e.data) for e in evs]


def harp_scale_events(gf: float = HARP_DEFAULT_GF):
    return harp_events([(k, k * STEP_S, (k + 1) * STEP_S) for k in range(13)], gf, 13 * STEP_S + 1.0)


def harp_chord_events(gf: float = HARP_MAX_GF, hold: float = 0.6, rest: float = 1.4):
    return harp_events([(k, 0.0, hold) for k in range(13)], gf, hold + rest)


def scale_dur() -> float:
    return 13 * STEP_S + 1.5      # ピアノの PA6 と同じ長さ


def harp_render(evs, dur: float, params: WaveguideParams) -> tuple[np.ndarray, float]:
    """合成した音と、リミッターが下げた量の最大値 [dB](waveguide.render_offline と同じ置き方。音源を返すために書き直した)。"""
    syn = WaveguideSynth(FS, params)
    total = int(round(dur * FS))
    out = np.zeros(total)
    pos = 0
    for e in sorted(evs, key=lambda e: e.t_sim):
        at = min(total, max(pos, int(round(e.t_sim * FS))))
        while at > pos:
            m = min(4096, at - pos)
            out[pos:pos + m] = syn.render(m)
            pos += m
        syn.handle(e)
    while total > pos:
        m = min(4096, total - pos)
        out[pos:pos + m] = syn.render(m)
        pos += m
    return out, syn.limiter.max_reduction_db


def harp_params(master_db: float | None = None) -> WaveguideParams:
    """演奏の既定(human_v1 + K1 の出力。src/audio/synths.py の load_synth_params)。master_db を渡すと全体の音量だけを差し替える。"""
    from src.audio.synths import load_synth_params
    p = load_synth_params()
    return p if master_db is None else replace(p, master_gain_db=master_db)


def stats(y: np.ndarray, red: float) -> dict:
    return dict(lufs=integrated_loudness(y, FS), peak_dbfs=20 * math.log10(max(np.abs(y).max(), 1e-12)), reduction_db=red)


def fit_master(evs, dur: float, g0: float, iters: int = 4) -> float:
    """音階が TARGET_LUFS になる全体の音量 [dB](リミッターも通す。くり返し直す。PA6 と同じ)。"""
    g = g0
    for _ in range(iters):
        y, _ = harp_render(evs, dur, harp_params(g))
        g += TARGET_LUFS - integrated_loudness(y, FS)
    return g


# ====================================================================== ピアノ(PA6 のまま)
def piano_scale():
    import piano_pa6 as R
    from src.audio.piano_preset import load_with_preset
    params = load_with_preset(None)
    return R.render(R.scale_events(), R.scale_dur(), params)


def piano_chord():
    import piano_pa6 as R
    import piano_play as A
    from src.audio.piano_preset import load_with_preset
    return R.render(A.chord_events(list(range(13)), 1000.0, pedal=True), 3.5, load_with_preset(None))


def check_default_gf() -> float:
    from src.input.commands import GF
    from src.physics.jack import load_mechanism
    inp = load_mechanism()[2]
    return inp.press_force / GF


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", action="store_true")
    args = ap.parse_args()
    gf0 = check_default_gf()
    if abs(gf0 - HARP_DEFAULT_GF) > 1e-6:
        raise SystemExit(f"ハプシコードの既定の押す力が {gf0} gf(このスクリプトは {HARP_DEFAULT_GF} gf を想定)")
    print("物理でハプシコードの音階を弾く ...", flush=True)
    evs = harp_scale_events()
    if args.fit:
        p0 = harp_params(0.0)
        y0, red0 = harp_render(evs, scale_dur(), p0)
        s0 = stats(y0, red0)
        print(f"全体の音量 0 dB: {s0['lufs']:.2f} LUFS、ピーク {s0['peak_dbfs']:.2f} dBFS、リミッター −{red0:.2f} dB")
        g = fit_master(evs, scale_dur(), TARGET_LUFS - s0["lufs"])
        print(f"{TARGET_LUFS:.0f} LUFS になる全体の音量: {g:+.2f} dB(spec/audio/waveguide_string.yaml の output.master_gain_db)")
        return
    hp = harp_params()
    res, ys = {}, {}
    y, red = harp_render(evs, scale_dur(), hp)
    ys["harp_scale_50gf"], res["harp_scale_50gf"] = y, stats(y, red)
    y, red = harp_render(harp_scale_events(HARP_MAX_GF), scale_dur(), hp)
    ys["harp_scale_200gf"], res["harp_scale_200gf"] = y, stats(y, red)
    y, red = harp_render(harp_chord_events(), 2.5, hp)
    ys["harp_13keys_200gf"], res["harp_13keys_200gf"] = y, stats(y, red)
    y0, red0 = harp_render(evs, scale_dur(), replace(hp, master_gain_db=0.0, limiter=replace(hp.limiter, enabled=False)))
    res["harp_scale_50gf_before_K1"] = stats(y0, red0)
    print("ピアノ(PA6 のまま)...", flush=True)
    y, red = piano_scale()
    ys["piano_scale_200gf"], res["piano_scale_200gf"] = y, stats(y, red)
    y, red = piano_chord()
    ys["piano_13keys_1000gf_pedal"], res["piano_13keys_1000gf_pedal"] = y, stats(y, red)
    for name, r in res.items():
        print(f"{name:28s} {r['lufs']:7.2f} LUFS  peak {r['peak_dbfs']:6.2f} dBFS  limiter −{r['reduction_db']:.2f} dB")
    OUT.mkdir(parents=True, exist_ok=True)
    import soundfile as sf
    gap = np.zeros(int(0.5 * FS))
    wav = OUT / "scale_harpsichord_then_piano.wav"
    sf.write(wav, np.concatenate([ys["harp_scale_50gf"], gap, ys["piano_scale_200gf"]]).astype(np.float32), int(FS),
             subtype="FLOAT")
    L = ["K1: ハプシコードとピアノの大きさ(analysis/k1_loudness.py)",
         f"ハプシコード: 全体の音量 {hp.master_gain_db:+.2f} dB、リミッター 上限 {hp.limiter.ceiling_db} dBFS・"
         f"先読み {hp.limiter.lookahead_s * 1e3:.1f} ms・戻り {hp.limiter.release_s} s(音色は human_v1 のまま)",
         "ピアノ: PA6 のまま(piano_human_v1 + 全体の音量 + リミッター)",
         "音階 = C4〜C5 の 13 音、1 音 0.5 s(物理のイベント)。LUFS = BS.1770-4(モノラル)。下げた量 = リミッターがいちばん下げた量",
         "", f"{'':30s} {'LUFS':>8s} {'ピーク dBFS':>11s} {'下げた量 dB':>11s}"]
    for name, r in res.items():
        L.append(f"{name:30s} {r['lufs']:8.2f} {r['peak_dbfs']:11.2f} {r['reduction_db']:11.2f}")
    d = res["harp_scale_50gf"]["lufs"] - res["piano_scale_200gf"]["lufs"]
    L += ["", f"音階の大きさの差(ハプシコード 50 gf − ピアノ 200 gf): {d:+.2f} dB",
          "harp_scale_50gf_before_K1 = 全体の音量 0 dB・リミッターなし(K1 の前の音)",
          "", f"WAV: {wav.name}(ハプシコードの音階 → 0.5 s の間 → ピアノの音階)"]
    (OUT / "summary.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}/summary.txt, {wav.name}")


if __name__ == "__main__":
    main()
