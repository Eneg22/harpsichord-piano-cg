"""H5 追加: 連打(周期 300 / 200 / 150 / 100 ms)をオフラインで合成し、プツッ(クリック)が合成側で出るかを調べる。

物理(DIRECT)→ KeyEventDetector → render_offline。デバイスを使わないので、GUI の音の途切れは入らない。
ここでクリックが出なければ、GUI で聞こえるプツッは音声の途切れ(GIL 待ち)が原因とみなす。

クリックの指標: 4 kHz より上(高域通過)のピーク [dBFS]。仮の音の倍音は 4 倍音(約 1.05 kHz)までなので、
  定常の音はこの帯域にほとんど出ず、波形の折れ・とびがあるとここに出る。
  基準 = ふつうの周期(仕様書の input、人間が h5_events.wav で OK を出した条件)の最大値。これ + CLICK_MARGIN_DB を超えたら「クリック」。

pytest:   .venv/bin/python -m pytest tests/test_events_h5_fast.py -s
単体実行: .venv/bin/python tests/test_events_h5_fast.py
出力: tests/output/h5_fast_{300,200,150,100}.wav、h5_fast.csv
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile
from scipy.signal import butter, sosfilt

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from test_events_h5 import OFFLINE_FS, OUT_DIR, run_cycles  # noqa: E402

from src.audio.toy_synth import load_voice_params, render_offline  # noqa: E402
from src.events.types import EventKind  # noqa: E402

PERIODS_MS = (300, 200, 150, 100)
N_CYCLES = 20
HP_CUTOFF_HZ = 4000.0
CLICK_MARGIN_DB = 6.0   # 基準よりこれだけ大きければクリックとみなす(仮置き)
WIN_S = 0.060           # イベントの前 2 ms 〜 後ろ 58 ms を見る(damper_touch の 50 ms のフェードを含む)


def hp_peaks(y: np.ndarray, fs: float, times: list[float]) -> np.ndarray:
    sos = butter(4, HP_CUTOFF_HZ, "hp", fs=fs, output="sos")
    h = np.abs(sosfilt(sos, y.astype(float)))
    out = []
    for t in times:
        a = max(0, int((t - 0.002) * fs))
        seg = h[a:a + int(WIN_S * fs)]
        out.append(seg.max() if len(seg) else 0.0)
    return np.array(out)


def db(x: float) -> float:
    return 20 * np.log10(max(x, 1e-12))


def run_one(period_ms: float | None, vp, fs: float = OFFLINE_FS) -> dict:
    det, press_t, period, t_rel = run_cycles(N_CYCLES, None if period_ms is None else period_ms / 1e3)
    y = render_offline(det.events, fs, len(press_t) * period, vp)
    ev = det.events
    plucks = [e.t_sim for e in ev if e.kind == EventKind.PLUCK]
    touches = [e.t_sim for e in ev if e.kind == EventKind.DAMPER_TOUCH]
    # pluck の時点で前の音がまだ鳴っていたか(鳴らし直し = retrigger が起きた回数)
    retrig = 0
    for t in plucks:
        prev_p = [x for x in plucks if x < t]
        prev_t = [x for x in touches if x < t]
        if prev_p and (not prev_t or prev_t[-1] < prev_p[-1] or t - prev_t[-1] < vp.damper_release):
            retrig += 1
    hp_p, hp_t = hp_peaks(y, fs, plucks), hp_peaks(y, fs, touches)
    return dict(period_ms=period_ms, presses=len(press_t), plucks=len(plucks), touches=len(touches),
                passes=det.count(EventKind.PASS_DOWN), rejected=det.n_rejected, retrigger=retrig,
                hp_pluck_db=db(hp_p.max()) if len(hp_p) else float("nan"),
                hp_touch_db=db(hp_t.max()) if len(hp_t) else float("nan"),
                hp_all_db=db(float(np.abs(sosfilt(butter(4, HP_CUTOFF_HZ, "hp", fs=fs, output="sos"),
                                                   y.astype(float))).max())),
                y=y)


def run_all(vp=None, tag: str = "") -> tuple[list[dict], float]:
    vp = vp or load_voice_params()[0]
    ref = run_one(None, vp)
    ref_db = max(ref["hp_pluck_db"], ref["hp_touch_db"])
    rows = []
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ms in PERIODS_MS:
        r = run_one(ms, vp)
        r["click"] = int(r["hp_all_db"] > ref_db + CLICK_MARGIN_DB)
        wavfile.write(OUT_DIR / f"h5_fast_{ms}{tag}.wav", int(OFFLINE_FS), (np.clip(r.pop("y"), -1, 1) * 32767).astype(np.int16))
        rows.append(r)
    cols = ["period_ms", "presses", "plucks", "touches", "passes", "rejected", "retrigger", "hp_pluck_db",
            "hp_touch_db", "hp_all_db", "click"]
    with open(OUT_DIR / f"h5_fast{tag}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for r in rows:
            w.writerow([f"{r[c]:.1f}" if isinstance(r[c], float) else r[c] for c in cols])
    return rows, ref_db


def summary(rows: list[dict], ref_db: float) -> str:
    L = [f"reference (normal period) HP>{HP_CUTOFF_HZ / 1e3:.0f}kHz peak {ref_db:.1f} dBFS; click if > {ref_db + CLICK_MARGIN_DB:.1f}"]
    for r in rows:
        L.append(f"{r['period_ms']:4d} ms: presses {r['presses']}, plucks {r['plucks']}, touch {r['touches']}, "
                 f"pass_down {r['passes']}, rejected {r['rejected']}, retrigger {r['retrigger']}, "
                 f"HP peak {r['hp_all_db']:.1f} dBFS, click {r['click']}")
    return "\n".join(L)


@pytest.fixture(scope="module")
def result():
    rows, ref_db = run_all()
    print("\n" + summary(rows, ref_db))
    return rows


def test_no_click_in_synthesis(result):
    assert not any(r["click"] for r in result)


def test_every_press_plucks_at_slow_periods(result):
    # 物理の連打の限界は約 180 ms(H4)。それより長い周期では毎回弾ける
    for r in result:
        if r["period_ms"] >= 200:
            assert r["plucks"] == r["presses"], r


if __name__ == "__main__":
    rows, ref_db = run_all()
    print(summary(rows, ref_db))
