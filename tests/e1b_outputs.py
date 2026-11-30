"""E1b: 人間が確かめるための出力(tests/output/e1b/)。判定はしない(判定は tests/test_e1b_harpsichord61.py)。

  scale.wav    F1〜F6 の半音階(1 音 0.5 s、押したまま 0.5 s → 次の鍵、50 gf。物理 61 鍵 → 音 61 鍵)
  demo.wav     ハプシコードの試し弾き(score.harpsichord_demo_score、音だけ)
  frame.png    61 鍵のカメラ 1 の 1 フレーム(試し弾きの 15.2 s、和音を押している途中。1920×1080、supersample 2)
  summary.txt  決めた規則と値、音の大きさ(LUFS)、書き出しの時間の見込み
音の大きさ: 13 鍵の音階(C4〜C5、K1 の測り方と同じ)と 61 鍵の音階(F1〜F6)の integrated loudness(BS.1770)。
  61 鍵の全体の音量は、61 鍵の音階が −24 LUFS ± 0.5 なら 13 鍵と同じ 6.6 dB のまま(spec/audio/harpsichord61.yaml)。
  外れたときは、合う値を表示する(spec は書き換えない)。

実行:  .venv/bin/python tests/e1b_outputs.py        (約 5 分)
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.audio.loudness import integrated_loudness  # noqa: E402
from src.events.types import EventKind  # noqa: E402
from src.render import audio_export as A  # noqa: E402
from src.render.record import run_physics_harpsichord  # noqa: E402
from src.render.score import chromatic_score, harpsichord_demo_score  # noqa: E402

OUT = ROOT / "tests" / "output" / "e1b"
TARGET_LUFS = -24.0
TOL_LU = 0.5
FRAME_T = 15.2


def lufs(y: np.ndarray) -> float:
    return integrated_loudness(y.astype(np.float64), A.FS)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    T: dict[str, float] = {}

    def log(s: str = "") -> None:
        print(s, flush=True)
        lines.append(s)

    params = A.synth_params_harpsichord()

    # ---- 音階(61 鍵と、比べる 13 鍵の範囲)
    res = {}
    for name, lo, hi in (("scale", 29, 89), ("scale_c4c5", 60, 72)):
        sc = chromatic_score(lo, hi)
        t0 = time.perf_counter()
        rec = run_physics_harpsichord(sc, fps=10.0)
        evs, dropped = A.to_keys61(rec.events)
        y = A.render(evs, sc.length, params=params)
        T[f"{name} (physics+audio)"] = time.perf_counter() - t0
        n_pl = rec.count(EventKind.PLUCK)
        res[name] = dict(lufs=lufs(y), peak=20 * np.log10(max(1e-12, float(np.abs(y).max()))), plucks=n_pl,
                         notes=len(sc.notes))
        if name == "scale":
            A.write_wav24(OUT / "scale.wav", y)
            # 鍵ごとの大きさ(最初の 0.5 s の RMS)。低音・高音の目安
            per = []
            for i, n in enumerate(sc.notes):
                a, b = int(n.t_on * A.FS), int((n.t_on + 0.5) * A.FS)
                per.append(20 * np.log10(max(1e-12, float(np.sqrt(np.mean(y[a:b].astype(np.float64) ** 2))))))
            res[name]["per_key_db"] = per

    # ---- 試し弾き
    sc = harpsichord_demo_score()
    t0 = time.perf_counter()
    rec = run_physics_harpsichord(sc, fps=60.0)
    T["demo physics (60 fps)"] = time.perf_counter() - t0
    npz = OUT / "demo_poses.npz"
    rec.save(npz)
    t0 = time.perf_counter()
    evs, dropped = A.to_keys61(rec.events)
    y = A.render(evs, sc.length, params=params)
    T["demo audio"] = time.perf_counter() - t0
    A.write_wav24(OUT / "demo.wav", y)
    demo = dict(lufs=lufs(y), peak=20 * np.log10(float(np.abs(y).max())), plucks=rec.count(EventKind.PLUCK),
                notes=len(sc.notes), rejected=None, step_mean=float(rec.step_us.mean()),
                step_max=float(rec.step_us.max()), frames=len(rec.t_frames))

    # ---- 1 フレーム(カメラ 1、動画と同じ大きさ)
    from src.render.frames import Renderer
    t0 = time.perf_counter()
    r = Renderer("tiny", 1920, 1080, 2, 1, instrument="harpsichord")
    T["renderer build"] = time.perf_counter() - t0
    i = int(round(FRAME_T * rec.fps))
    t0 = time.perf_counter()
    img = r.frame(rec.poses[i].astype(np.float64).ravel().tolist())
    for _ in range(4):
        r.frame(rec.poses[i + 1 + _].astype(np.float64).ravel().tolist())
    per_frame = (time.perf_counter() - t0) / 5
    r.close()
    import matplotlib.pyplot as plt
    plt.imsave(OUT / "frame.png", img)
    workers = max(1, (os.cpu_count() or 4) - 2)

    # ---- 要約
    s61, s13 = res["scale"], res["scale_c4c5"]
    log("E1b: ハプシコード 61 鍵(F1〜F6、MIDI 29〜89)")
    log("")
    log("[音の規則](spec/audio/harpsichord61.yaml。C4〜C5 は 13 鍵の音源と差 0)")
    log("  音高        A4 = 440 Hz の平均律(ストレッチなし)。B = 2.42e-5·(f0/261.71 Hz)^1.67 をそのまま全鍵に")
    log("  倍音の T60  5.73 s·(f/1 kHz)^−0.75(倍音の周波数で決まる → 低音ほど長い)。上限 30 s(110 Hz 未満だけに効く)")
    log("  2 段の減衰  V の fast_T60 2.5 s を C4 より下で (f/f_C4)^−0.75 倍(F1 で 9.6 s)。高音は今のまま")
    log("  うなり      0.12〜0.30 Hz を範囲の外で音高に比例(F1 0.02〜0.05 Hz、F6 0.32〜0.80 Hz)")
    log("  損失 FIR    半分の次数(8' 32、4' 16)を範囲の外で周期に比例(F1 192、F6 12、4' の F7 6)")
    log("  爪の励振    形は今のまま(β 0.15、パルス、こすれ音)。極性の交代は MIDI の偶奇で")
    log("  4'・響板・機構音・ダンパー(80 ms)・リミッター: 今のまま全鍵に。4' −2 dB(F6 の 4' は F7)")
    log(f"  全体の音量  {params.master_gain_db:+.1f} dB(13 鍵と同じ)")
    log("")
    log("[音の大きさ](BS.1770 integrated、1 音 0.5 s の音階、50 gf)")
    log(f"  13 鍵の範囲 C4〜C5: {s13['lufs']:6.2f} LUFS  peak {s13['peak']:6.1f} dBFS  (K1 の目標 −24)")
    log(f"  61 鍵 F1〜F6:       {s61['lufs']:6.2f} LUFS  peak {s61['peak']:6.1f} dBFS")
    d = TARGET_LUFS - s61["lufs"]
    if abs(d) <= TOL_LU:
        log(f"  → ±{TOL_LU} LU 以内なので全体の音量は 13 鍵と同じ {params.master_gain_db:+.1f} dB のまま")
    else:
        log(f"  → 外れ {d:+.2f} LU。合う全体の音量の目安 {params.master_gain_db + d:+.1f} dB(spec は書き換えていない)")
    per = s61["per_key_db"]
    names = ["F1", "C2", "F2", "C3", "F3", "C4", "F4", "C5", "F5", "C6", "F6"]
    idx = [0, 7, 12, 19, 24, 31, 36, 43, 48, 55, 60]
    log("  鍵ごとの最初の 0.5 s の RMS [dBFS]: " + "  ".join(f"{n} {per[i]:.1f}" for n, i in zip(names, idx)))
    log(f"  pluck: 音階 {s61['plucks']}/{s61['notes']}、試し弾き {demo['plucks']}/{demo['notes']}")
    log("")
    log("[試し弾き] score.harpsichord_demo_score(31.5 s、172 音、ペダルなし、50 gf)")
    log(f"  {demo['lufs']:.2f} LUFS  peak {demo['peak']:.1f} dBFS")
    log(f"  物理 1 ステップ 平均 {demo['step_mean']:.0f} µs、最大 {demo['step_max']:.0f} µs")
    log("")
    log("[書き出しの時間の見込み](動画 1920×1080、60 fps、supersample 2、カメラ 1)")
    est_frames = demo["frames"] * per_frame / workers * 1.15   # 1.15 = プロセスの受け渡しと ffmpeg の分(E1a の実測の比)
    log(f"  ① 物理 {T['demo physics (60 fps)']:.0f} s  ② 音 {T['demo audio']:.0f} s(音源の組み立て 約 7 s を含む)")
    log(f"  ③ 絵 1 フレーム {per_frame:.2f} s(1 プロセス)× {demo['frames']} フレーム ÷ {workers} プロセス ≈ {est_frames / 60:.1f} 分")
    log(f"  合計 約 {(T['demo physics (60 fps)'] + T['demo audio'] + est_frames) / 60:.0f} 分(--supersample 1 なら絵は約 1/4)")
    log("")
    log("[時間] " + ", ".join(f"{k} {v:.1f} s" for k, v in T.items()))
    (OUT / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
