"""4 フィート弦の検証(解析): 参照音の偶数倍音にだけ「別の弦」らしい性質があるかを調べる。

仮説: 録音では 8' の弦と同時に、1 オクターブ上の弦(4')が鳴っている。
  4' の弦の倍音 m は 8' の偶数倍音 n = 2m とほぼ同じ周波数に来る。だから 4' があれば、偶数倍音だけが
  (1) 周波数: 奇数倍音から求めた非調和の列から、一定のセント(2 本の調律の差)や別の B の分だけずれる
  (2) B: 偶数倍音だけで m = n/2 として B を求めると、8' の弦なら B' = 4·B_奇(同じ弦の偶数倍音)、4' なら別の値
  (3) T60: 同じ周波数の奇数倍音(の滑らかな線)と比べて、長い・短い
  (4) うなり・山の割れ: 2 本の弦が数セント離れていれば、偶数倍音だけうなりが深く、山が 2 つに割れる
  (5) 強さ: 偶数倍音が両隣の奇数倍音の平均より強い(4' の分が足される)。時間とともに変われば、減衰の違う成分がある
  奇数倍音(対照)にも同じ量を測り、偶数と奇数の差だけを見る(響板・マイクの影響は両方に同じようにかかる)。

4' の音量の推定: 偶数倍音の「上乗せ」 e = L_偶 − (隣の奇数の平均) [dB] を、8' の偶数倍音が奇数の線の上にある
  (= 上乗せ 0)と仮定して、4' の分のパワー = P_偶 · (1 − 10^(−e/10))(e > 0 のときだけ)とし、
  4' の全パワー / 8' の全パワー を dB にする。e は弾く位置のくし形・響板の山でも ±数 dB 揺れるので、目安。

実行:  .venv/bin/python tests/diag_4ft.py
出力:  表を標準出力に。tests/output/a4ft_diag/*.png(偶数・奇数の周波数のずれ、T60、上乗せの時間変化)
"""
from __future__ import annotations

import csv
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.signal import find_peaks  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from analysis import harpsichord_a0 as a0  # noqa: E402

warnings.filterwarnings("ignore")
OUT = ROOT / "tests" / "output" / "a4ft_diag"
WINDOWS = ((0.03, 0.33), (0.5, 1.0), (1.5, 2.5))   # 偶数倍音の上乗せを測る時間窓 [s](発音から)
N_MAX = 24


def levels(x, sr, onset, f_list, f0, t0, t1):
    """窓 [t0, t1] の倍音の強さ(L/R のパワー平均、±0.25 f0 の帯域)[dB]。"""
    i0, i1 = int((onset + t0) * sr), int((onset + t1) * sr)
    n_fft = 1 << int(np.ceil(np.log2((i1 - i0) * 2)))
    w = np.hanning(i1 - i0)
    P = sum(np.abs(np.fft.rfft(x[i0:i1, c] * w, n=n_fft)) ** 2 for c in range(x.shape[1])) / x.shape[1]
    fr = np.fft.rfftfreq(n_fft, 1 / sr)
    return np.array([10 * np.log10(P[(fr >= f - 0.25 * f0) & (fr < f + 0.25 * f0)].sum() + 1e-30) for f in f_list])


def excess(L, n):
    """各倍音の、両隣の平均に対する上乗せ [dB](両端は nan)。"""
    e = np.full(len(L), np.nan)
    for i in range(1, len(L) - 1):
        if n[i - 1] == n[i] - 1 and n[i + 1] == n[i] + 1:
            e[i] = L[i] - 0.5 * (L[i - 1] + L[i + 1])
    return e


def split_info(freqs, mag, fc, f0):
    """倍音の ±12 セントに、最大から 12 dB 以内の別の山があるか。あれば (間隔 セント, 2 番目の山の差 dB)。"""
    df = freqs[1]
    k_lo, k_hi = int(fc * 2 ** (-12 / 1200) / df), int(fc * 2 ** (12 / 1200) / df) + 1
    seg = mag[k_lo:k_hi]
    pk, _ = find_peaks(seg, prominence=3)
    if len(pk) < 2:
        return None
    order = pk[np.argsort(seg[pk])[::-1]]
    a, b = order[0], order[1]
    if seg[b] < seg[a] - 12:
        return None
    return float(1200 * np.log2((k_lo + b) / (k_lo + a))), float(seg[b] - seg[a])


def analyze(fn, entry):
    name = entry["sounding_note"]
    x, sr, _ = a0.load(a0.REF_DIR / fn)
    m = x.mean(axis=1)
    onset, _ = a0.detect_onset(m, sr)
    f0p, _, _ = a0.f0_pyin(m, sr, onset, entry["nominal_hz_A440"])
    nmax = int(min(N_MAX, 12000 / f0p))
    rows, (freqs, mag) = a0.partial_peaks(m, sr, onset, f0p, nmax=nmax)
    ok = [r for r in rows if r["ok"]]
    odd = [r for r in ok if r["n"] % 2 == 1]
    even = [r for r in ok if r["n"] % 2 == 0]
    res = dict(note=name, f0=f0p, n_odd=len(odd), n_even=len(even))
    if len(odd) < 4 or len(even) < 4:
        return res, None
    f0o, Bo, Bo_se = a0.fit_B(odd)
    # 偶数倍音を m = n/2 の列として求める(4' の弦なら、その弦の f0' と B')
    f0e, Be, Be_se = a0.fit_B([{"n": r["n"] // 2, "f": r["f"]} for r in even])
    res.update(B_odd=Bo, B_odd_se=Bo_se, B_even_m=Be, B_even_m_se=Be_se, B_ratio=Be / (4 * Bo) if Bo > 0 else np.nan,
               f0_even_vs_2f0_cents=1200 * np.log2(f0e / (2 * f0o)))
    # 偶数倍音の周波数の、奇数の列からのずれ [セント]
    dev = {r["n"]: 1200 * np.log2(r["f"] / (r["n"] * f0o * np.sqrt(1 + Bo * r["n"] ** 2))) for r in ok}
    res["dev_even_med_cents"] = float(np.median([dev[r["n"]] for r in even]))
    res["dev_odd_mad_cents"] = float(np.median(np.abs([dev[r["n"]] for r in odd])))
    res["dev_even_mad_cents"] = float(np.median(np.abs([dev[r["n"]] - res["dev_even_med_cents"] for r in even])))
    # 山の割れ
    sp = {r["n"]: split_info(freqs, mag, r["f"], f0o) for r in ok if r["n"] <= 12}
    for par, lab in ((0, "even"), (1, "odd")):
        s = [v for k, v in sp.items() if k % 2 == par]
        res[f"split_{lab}_frac"] = sum(v is not None for v in s) / max(1, len(s))
    # T60・うなり(A0 の倍音ごとの CSV)
    T, Bd = {}, {}
    with open(a0.OUT_DIR / f"{name}_partials.csv") as fh:
        for r in csv.DictReader(fh):
            n = int(r["n"])
            try:
                T[n] = (float(r["f_hz"]), float(r["T60_first30_s"] or r["T60_s"]))
                Bd[n] = float(r["beat_depth_db"] or "nan")
            except ValueError:
                pass
    no = np.array([n for n in T if n % 2 == 1 and np.isfinite(T[n][1]) and 0 < T[n][1] < 100])
    ne = np.array([n for n in T if n % 2 == 0 and np.isfinite(T[n][1]) and 0 < T[n][1] < 100])
    if len(no) >= 3 and len(ne) >= 3:
        c = np.polyfit(np.log([T[n][0] for n in no]), np.log([T[n][1] for n in no]), 1)
        r_e = [np.log(T[n][1]) - np.polyval(c, np.log(T[n][0])) for n in ne]
        r_o = [np.log(T[n][1]) - np.polyval(c, np.log(T[n][0])) for n in no]
        res["T60_even_over_oddline"] = float(np.exp(np.median(r_e)))
        res["T60_odd_scatter"] = float(np.exp(np.median(np.abs(r_o))))
    res["beat_even_med_db"] = float(np.nanmedian([Bd[n] for n in Bd if n % 2 == 0 and n <= 10]))
    res["beat_odd_med_db"] = float(np.nanmedian([Bd[n] for n in Bd if n % 2 == 1 and n <= 10]))
    # 偶数倍音の上乗せ(時間窓ごと)と 4' の音量の目安
    n_all = np.array([r["n"] for r in rows])
    f_all = np.array([r["f"] for r in rows])
    ex_t = []
    for t0, t1 in WINDOWS:
        if onset + t1 > len(m) / sr - 0.1:
            ex_t.append((np.nan, np.nan, np.nan))
            continue
        L = levels(x, sr, onset, f_all, f0o, t0, t1)
        e = excess(L, n_all)
        ev = (n_all % 2 == 0) & np.isfinite(e)
        od = (n_all % 2 == 1) & np.isfinite(e)
        P = 10 ** (L / 10)
        p4 = (P[ev] * np.maximum(0, 1 - 10 ** (-e[ev] / 10))).sum()
        lvl = 10 * np.log10(p4 / max(P.sum() - p4, 1e-30) + 1e-12)
        ex_t.append((float(np.median(e[ev])), float(np.median(e[od])), float(lvl)))
    res["excess"] = ex_t
    return res, dict(dev=dev, T=T, f0=f0o)


def fmt(v, f=".2f"):
    return "—" if v is None or not np.isfinite(v) else format(v, f)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pm = a0.load_pitch_map()
    out, extra = [], {}
    for fn, e in pm.items():
        r, x = analyze(fn, e)
        out.append(r)
        extra[r["note"]] = x
    print("### 表 A: 周波数と B(奇数倍音の列を基準に)")
    print("| 音 | 奇数 / 偶数の本数 | B(奇数) | 偶数の B'(m=n/2)÷ 4B(奇数) | 偶数の f0' − 2·f0(奇数) セント | "
          "偶数のずれの中央値 セント | 奇数のばらつき / 偶数のばらつき セント |")
    print("|---|---|---|---|---|---|---|")
    for r in out:
        if "B_odd" not in r:
            print(f"| {r['note']} | {r['n_odd']} / {r['n_even']} | 倍音が少なく測れない |||||")
            continue
        print(f"| {r['note']} | {r['n_odd']} / {r['n_even']} | {r['B_odd']:.2e} ± {r['B_odd_se']:.0e} | "
              f"{fmt(r['B_ratio'])} | {fmt(r['f0_even_vs_2f0_cents'], '+.2f')} | {fmt(r['dev_even_med_cents'], '+.2f')} | "
              f"{fmt(r['dev_odd_mad_cents'])} / {fmt(r['dev_even_mad_cents'])} |")
    print("\n### 表 B: 減衰・うなり・山の割れ(偶数 vs 奇数)")
    print("| 音 | T60 偶数 ÷ 奇数の線 | (奇数のばらつき ×) | うなりの深さ 偶数 / 奇数 dB(第 1〜10) | 割れた山の割合 偶数 / 奇数(第 1〜12) |")
    print("|---|---|---|---|---|")
    for r in out:
        if "B_odd" not in r:
            continue
        print(f"| {r['note']} | {fmt(r.get('T60_even_over_oddline', np.nan))} | {fmt(r.get('T60_odd_scatter', np.nan))} | "
              f"{fmt(r['beat_even_med_db'], '.1f')} / {fmt(r['beat_odd_med_db'], '.1f')} | "
              f"{r['split_even_frac']:.2f} / {r['split_odd_frac']:.2f} |")
    print("\n### 表 C: 偶数倍音の上乗せ(両隣の奇数の平均との差の中央値)と 4' の音量の目安")
    print("| 音 | " + " | ".join(f"{a}–{b} s: 偶数 / 奇数(対照) dB, 4' の目安 dB" for a, b in WINDOWS) + " |")
    print("|---|---|---|---|")
    for r in out:
        if "excess" not in r:
            continue
        print(f"| {r['note']} | " + " | ".join(f"{fmt(a, '+.1f')} / {fmt(b, '+.1f')}, {fmt(c, '.0f')}" for a, b, c in r["excess"]) + " |")
    # まとめの数字
    ok = [r for r in out if "B_odd" in r]
    print("\nまとめ(測れた音の中央値): B'/4B =", fmt(np.median([r["B_ratio"] for r in ok])),
          " f0' − 2f0 =", fmt(np.median([r["f0_even_vs_2f0_cents"] for r in ok]), "+.2f"), "セント",
          " T60 偶/奇 =", fmt(np.nanmedian([r.get("T60_even_over_oddline", np.nan) for r in ok])),
          " 上乗せ 0.03 s: 偶数", fmt(np.nanmedian([r["excess"][0][0] for r in ok]), "+.1f"),
          "/ 奇数", fmt(np.nanmedian([r["excess"][0][1] for r in ok]), "+.1f"),
          " 4' の目安", fmt(np.nanmedian([r["excess"][0][2] for r in ok]), ".0f"), "dB")
    # グラフ: 周波数のずれ
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for nm, x in extra.items():
        if x is None:
            continue
        ns = sorted(x["dev"])
        ax[0].plot([n for n in ns if n % 2 == 0], [x["dev"][n] for n in ns if n % 2 == 0], "o-", ms=3, lw=.8, label=nm)
        ax[0].plot([n for n in ns if n % 2 == 1], [x["dev"][n] for n in ns if n % 2 == 1], "x", ms=4, color="gray")
        ne = sorted(n for n in x["T"] if n % 2 == 0)
        no = sorted(n for n in x["T"] if n % 2 == 1)
        ax[1].loglog([x["T"][n][0] for n in no], [x["T"][n][1] for n in no], "x", color="gray", ms=4)
        ax[1].loglog([x["T"][n][0] for n in ne], [x["T"][n][1] for n in ne], "o", ms=3, label=nm)
    ax[0].set_xlabel("partial n (o = even, x = odd)")
    ax[0].set_ylabel("cents from odd-partial fit")
    ax[0].set_ylim(-15, 15)
    ax[0].grid(alpha=.3)
    ax[0].legend(fontsize=7, ncol=2)
    ax[1].set_xlabel("frequency Hz")
    ax[1].set_ylabel("T60 (first 30 dB) s (o even, x odd)")
    ax[1].grid(alpha=.3, which="both")
    fig.tight_layout()
    fig.savefig(OUT / "even_odd.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()


def even_excess(path, f0, windows=WINDOWS[:2]):
    """合成音・参照音で同じ量: 窓ごとの(偶数倍音の上乗せ − 奇数倍音の上乗せ)/ 2 の中央値 [dB]。
    偶数と奇数の上乗せは互いに逆符号になりやすい(隣どうしを比べるため)ので、差の半分を「偶数の強さ」とする。"""
    x, sr, _ = a0.load(path)
    m = x.mean(axis=1)
    onset, _ = a0.detect_onset(m, sr)
    rows, _ = a0.partial_peaks(m, sr, onset, f0, nmax=int(min(N_MAX, 12000 / f0)))
    n_all = np.array([r["n"] for r in rows])
    f_all = np.array([r["f"] for r in rows])
    out = []
    for t0, t1 in windows:
        e = excess(levels(x, sr, onset, f_all, f0, t0, t1), n_all)
        ev = (n_all % 2 == 0) & np.isfinite(e)
        od = (n_all % 2 == 1) & np.isfinite(e)
        out.append(float((np.median(e[ev]) - np.median(e[od])) / 2))
    return out
