"""A4: 参照音の機構音(「ゴトッ」)の候補の診断。

見るもの: 1 kHz 未満で、倍音の帯域の外(倍音 ±0.15 f0 を除く)にあるエネルギー。
  - 時間: 発音の 0.3 s 前〜1 s 後を 5 ms 刻み(窓 20 ms)。床 = 発音の 1.5〜2.5 s 後の同じ帯域(弦の尾と部屋の雑音)
  - 周波数の分布: 発音の 0〜60 ms の「倍音の外」のスペクトル(1/3 オクターブ)
  - 長さ: ピークから −20 dB まで下がる時間
  - 倍音に対する大きさ: 0〜60 ms の倍音の外(< 1 kHz)のパワー ÷ 同じ窓の倍音全体のパワー [dB]
  倍音の帯域を除くのは、弦の音そのもの(基音・第 2〜3 倍音)を機構音と取り違えないため。
  窓 20 ms の周波数分解能は約 50 Hz(Hann の主ローブ半幅 100 Hz)。f0 が低い音ほど倍音の外が狭く不確か。

実行:  .venv/bin/python tests/diag_a4.py
出力:  表を標準出力に。tests/output/a4_diag/*.png
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import harpsichord_a0 as a0  # noqa: E402

warnings.filterwarnings("ignore")
OUT = ROOT / "tests" / "output" / "a4_diag"
F_HI = 1000.0
WIN_S, HOP_S = 0.020, 0.005
BANDS = [(20, 63), (63, 125), (125, 250), (250, 500), (500, 1000)]


def harm_mask(fr, f0, B, f_hi=F_HI, half=0.15):
    m = np.zeros(len(fr), bool)
    n = 1
    while True:
        fc = n * f0 * np.sqrt(1 + B * n * n)
        if fc > f_hi + f0:
            break
        # 窓 20 ms の主ローブの漏れ(±約 100 Hz)の半分ほどを足して除く。低い音では隣の倍音との間の 2 割は残す
        m |= np.abs(fr - fc) < min(half * f0 + 60.0, 0.4 * f0)
        n += 1
    return m


def analyze(path, name, f0):
    """path の音を測る(参照音と合成音で同じ手順)。"""
    x, sr, _ = a0.load(path)
    m = x.mean(axis=1)
    onset, _ = a0.detect_onset(m, sr)
    B = 3e-5
    nw, hop = int(WIN_S * sr), int(HOP_S * sr)
    n_fft = 4 * nw
    w = np.hanning(nw)
    fr = np.fft.rfftfreq(n_fft, 1 / sr)
    hm = harm_mask(fr, f0, B)
    sel = (fr >= 20) & (fr < F_HI) & ~hm
    t_axis = np.arange(-0.3, 1.0, HOP_S)
    E, Eh = [], []
    for t in t_axis:
        i = int((onset + t) * sr) - nw // 2
        if i < 0:
            E.append(np.nan)
            Eh.append(np.nan)
            continue
        X = np.abs(np.fft.rfft(m[i:i + nw] * w, n=n_fft)) ** 2
        E.append(X[sel].sum())
        Eh.append(X[(fr < 16000)].sum())
    E, Eh = np.array(E), np.array(Eh)
    # 床: 1.5〜2.5 s の同じ帯域
    fl = []
    for t in np.arange(1.5, 2.5, 0.05):
        i = int((onset + t) * sr)
        X = np.abs(np.fft.rfft(m[i:i + nw] * w, n=n_fft)) ** 2
        fl.append(X[sel].sum())
    floor = np.median(fl)
    Ldb = 10 * np.log10(E / floor)
    k = int(np.nanargmax(np.where((t_axis > -0.05) & (t_axis < 0.15), Ldb, -np.inf)))
    pk = Ldb[k]
    after = np.nonzero(Ldb[k:] < pk - 20)[0]
    dur20 = float(after[0] * HOP_S) if len(after) else np.nan
    # 発音前: 参照音のファイルは発音の 7〜19 ms 前から始まるので測れない(nan)
    pr = Ldb[(t_axis > -0.3) & (t_axis < -0.03)]
    pre = float(np.nanmax(pr)) if np.isfinite(pr).any() else np.nan
    # 0〜60 ms の倍音の外のスペクトル(長い窓 60 ms で)
    i0, i1 = int(onset * sr), int((onset + 0.06) * sr)
    n2 = 1 << 15
    X = np.abs(np.fft.rfft(m[i0:i1] * np.hanning(i1 - i0), n=n2)) ** 2
    fr2 = np.fft.rfftfreq(n2, 1 / sr)
    hm2 = harm_mask(fr2, f0, B)
    tot = X[fr2 < 16000].sum()
    band_db = [10 * np.log10(X[(fr2 >= lo) & (fr2 < hi) & ~hm2].sum() / tot + 1e-30) for lo, hi in BANDS]
    rel = 10 * np.log10(X[(fr2 >= 20) & (fr2 < F_HI) & ~hm2].sum() / tot)
    # 同じ窓を 1.0〜1.06 s に置いたとき(弦の尾だけ)
    j0 = int((onset + 1.0) * sr)
    Xl = np.abs(np.fft.rfft(m[j0:j0 + (i1 - i0)] * np.hanning(i1 - i0), n=n2)) ** 2
    rel_late = 10 * np.log10(Xl[(fr2 >= 20) & (fr2 < F_HI) & ~hm2].sum() / tot)
    # ピーク周波数(倍音の外、20〜1000 Hz)
    s = (fr2 >= 20) & (fr2 < F_HI) & ~hm2
    f_pk = float(fr2[s][np.argmax(X[s])])
    cen = float((fr2[s] * X[s]).sum() / X[s].sum())
    return dict(note=name, f0=f0, t_peak_ms=t_axis[k] * 1e3, peak_db=pk, pre_db=pre, dur20_ms=dur20 * 1e3,
                rel_db=rel, rel_late_db=rel_late, band_db=band_db, f_pk=f_pk, centroid=cen), (t_axis, Ldb)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pm = a0.load_pitch_map()
    rows, curves = [], {}
    for fn, e in pm.items():
        r, c = analyze(a0.REF_DIR / fn, e["sounding_note"], e["measured_f0_hz"])
        rows.append(r)
        curves[r["note"]] = c
    print("### 参照音の 1 kHz 未満・倍音の外の成分(ゴトッの候補)")
    print("| 音 | f0 Hz | 山の時刻 ms | 山 dB(床から) | 発音前の最大 dB | −20 dB までの長さ ms | 0–60 ms の大きさ dB(倍音全体に対して) "
          "| 同じ窓を 1 s 後に置いたとき dB | 最大の周波数 Hz | 重心 Hz | 帯域 dB: 20–63 / 63–125 / 125–250 / 250–500 / 500–1k |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['note']} | {r['f0']:.0f} | {r['t_peak_ms']:+.0f} | {r['peak_db']:.1f} | {r['pre_db']:.1f} | "
              f"{r['dur20_ms']:.0f} | {r['rel_db']:.1f} | {r['rel_late_db']:.1f} | {r['f_pk']:.0f} | {r['centroid']:.0f} | "
              + " / ".join(f"{b:.0f}" for b in r["band_db"]) + " |")
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for nm, (t, L) in curves.items():
        ax.plot(t * 1e3, L, lw=.9, label=nm)
    ax.set_xlabel("time from onset ms")
    ax.set_ylabel("dB re 1.5-2.5 s floor")
    ax.set_title("energy < 1 kHz outside partial bands (20 ms window)")
    ax.set_xlim(-300, 600)
    ax.grid(alpha=.3)
    ax.legend(fontsize=7, ncol=3)
    fig.tight_layout()
    fig.savefig(OUT / "low_band_time.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
