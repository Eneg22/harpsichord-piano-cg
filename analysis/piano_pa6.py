"""PA6: ピアノの音量(音階 −24 LUFS)とリミッターの確かめ。既定の音(piano_human_v1 + PA6 の全体の音量 + リミッター)で、
物理(13 鍵のヘッドレス)のイベントを鳴らして測る。

  音階: C4〜C5 の 13 音、200 gf、1 音 0.5 s(押したまま 0.5 s → 次の鍵)、ペダルなし → integrated loudness(目標 −24 LUFS)
  目標を −14 から −24 LUFS にした理由: piano_human_v1 の単音はピークがラウドネスより 18〜20 dB 高く(打弦の立ち上がり)、
    音階を −14 LUFS にすると C4・1000 gf の単音でもリミッターが 10.7 dB 下げ、80 → 1000 gf の差が 11.9 dB に縮んだ
    (検収 3: 1 dB 以下・15 dB 以上を満たせない)。人間が「強弱を優先」を選んだ(2026-11-29)。
    −24 LUFS: C4・1000 gf の単音のピークが上限 −1 dBFS にほぼ届く大きさ(下げる量 0.01 dB。検収 3 の 1 dB に対して余裕)。
    リミッターは主に和音に効く(C-E-G-C5 200 gf で 2.9 dB、13 鍵 1000 gf で 19 dB)
  単音: C4 を 80 / 200 / 1000 gf(2 s 押したまま)→ LUFS・ピーク・リミッターが下げた量
  和音: C-E-G-C5 を 200 / 1000 gf、13 鍵を 1000 gf(ペダルあり)→ ピーク(−1 dBFS 以下)・下げた量
  LUFS は src/audio/loudness.py(BS.1770-4)。リミッターが下げた量は、音源のリミッターが記録した最大値。

実行:
  .venv/bin/python analysis/piano_pa6.py         測って tests/output/pa6/ に summary.txt と WAV 2 個
  .venv/bin/python analysis/piano_pa6.py --fit   音階が TARGET_LUFS になる全体の音量を求めて表示する(spec は書き換えない)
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
import piano_play as A  # noqa: E402

from src.audio.loudness import integrated_loudness  # noqa: E402
from src.audio.piano_preset import load_with_preset  # noqa: E402
from src.audio.piano_unison import UnisonParams, render_offline  # noqa: E402

OUT = ROOT / "tests" / "output" / "pa6"
FS = 48000.0
TARGET_LUFS = -24.0   # 音階の目標。指示は −14 だったが、人間の判断で「強弱を優先」にした(下の説明)
SCALE_GF, SCALE_STEP = 200.0, 0.5
CHORD = [0, 4, 7, 12]


def scale_events():
    return A.scale_events(list(range(13)), SCALE_GF, step_s=SCALE_STEP, hold=SCALE_STEP)


def scale_dur() -> float:
    return 13 * SCALE_STEP + 1.5


def all_events() -> dict:
    """名前 → (イベント, 長さ [s])。"""
    ev = {"scale_200gf": (scale_events(), scale_dur())}
    for gf in (80, 200, 1000):
        ev[f"C4_{gf}gf"] = (A.chord_events([0], float(gf), pedal=False, hold=2.0, rest=1.0), 3.5)
    for gf in (200, 1000):
        ev[f"CEGC_{gf}gf_pedal"] = (A.chord_events(CHORD, float(gf), pedal=True), 3.5)
    ev["13keys_1000gf_pedal"] = (A.chord_events(list(range(13)), 1000.0, pedal=True), 3.5)
    return ev


def render(evs, dur: float, params: UnisonParams) -> tuple[np.ndarray, float]:
    """合成した音と、リミッターが下げた量の最大値 [dB]。"""
    so: list = []
    y = render_offline(evs, FS, dur, params, synth_out=so).astype(float)
    return y, so[0].limiter.max_reduction_db


def stats(y: np.ndarray, red: float) -> dict:
    return dict(lufs=integrated_loudness(y, FS), peak_dbfs=20 * math.log10(max(np.abs(y).max(), 1e-12)), reduction_db=red)


def fit_master(params: UnisonParams, evs, dur: float, iters: int = 4) -> float:
    """音階が TARGET_LUFS になる全体の音量 [dB](リミッターも通す。下げると LUFS が少し減るので、くり返し直す)。"""
    g = params.master_gain_db
    for _ in range(iters):
        y, _ = render(evs, dur, replace(params, master_gain_db=g))
        g += TARGET_LUFS - integrated_loudness(y, FS)
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", action="store_true")
    args = ap.parse_args()
    params = load_with_preset(None)
    print(f"既定の音: master {params.master_gain_db:+.2f} dB, limiter {params.limiter}", flush=True)
    print("物理でイベントを作る ...", flush=True)
    if args.fit:
        evs = scale_events()
        g = fit_master(params, evs, scale_dur())
        # spec の値は「プリセットの master_db(差)を足す前」の値なので、プリセットの差を引いて表示する
        from src.audio.piano_preset import DEFAULT_PRESET, load_preset
        d = load_preset(DEFAULT_PRESET).get("master_db", 0.0)
        print(f"{TARGET_LUFS:.0f} LUFS になる全体の音量: {g:+.2f} dB(spec の output.pa6_master_gain_db = {g - d:+.2f})")
        return
    ev = all_events()
    OUT.mkdir(parents=True, exist_ok=True)
    import soundfile as sf
    res, ys = {}, {}
    for name, (evs, dur) in ev.items():
        y, red = render(evs, dur, params)
        ys[name] = y
        res[name] = stats(y, red)
        print(f"{name:22s} {res[name]['lufs']:7.2f} LUFS  peak {res[name]['peak_dbfs']:6.2f} dBFS  "
              f"limiter −{res[name]['reduction_db']:.2f} dB", flush=True)
    sf.write(OUT / "scale_C4_C5_200gf.wav", ys["scale_200gf"].astype(np.float32), int(FS), subtype="FLOAT")
    gap = np.zeros(int(0.3 * FS))
    chords = [ys["CEGC_200gf_pedal"], gap, ys["CEGC_1000gf_pedal"], gap, ys["13keys_1000gf_pedal"]]
    sf.write(OUT / "chords_CEGC_200gf_1000gf_13keys_1000gf_pedal.wav", np.concatenate(chords).astype(np.float32),
             int(FS), subtype="FLOAT")
    L = ["PA6: 既定の音(piano_human_v1 + 全体の音量 + リミッター)の大きさ。analysis/piano_pa6.py",
         f"全体の音量 {params.master_gain_db:+.2f} dB、リミッター: 上限 {params.limiter.ceiling_db} dBFS、"
         f"先読み {params.limiter.lookahead_s * 1e3:.1f} ms、戻り {params.limiter.release_s} s",
         "LUFS = BS.1770-4 の integrated loudness(モノラル 1 チャンネル)。下げた量 = リミッターがいちばん下げた量",
         "", f"{'':24s} {'LUFS':>8s} {'ピーク dBFS':>11s} {'下げた量 dB':>11s}"]
    for name, r in res.items():
        L.append(f"{name:24s} {r['lufs']:8.2f} {r['peak_dbfs']:11.2f} {r['reduction_db']:11.2f}")
    L += ["", f"C4 の大きさの差 80 → 1000 gf: {res['C4_1000gf']['lufs'] - res['C4_80gf']['lufs']:.2f} dB(LUFS)",
          f"リミッターが下げた量の最大値(全部): {max(r['reduction_db'] for r in res.values()):.2f} dB",
          "", "WAV: scale_C4_C5_200gf.wav、chords_CEGC_200gf_1000gf_13keys_1000gf_pedal.wav(C-E-G-C5 200 gf → 1000 gf → "
          "13 鍵 1000 gf、ペダルあり、0.3 s の間)"]
    (OUT / "summary.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}/summary.txt")


if __name__ == "__main__":
    main()
