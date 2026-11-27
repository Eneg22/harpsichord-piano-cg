"""PA2 の 3: 合わせ込み。C4 で、調律のずれ・駒のアドミタンス・弦ごとの損失を調整し、PA2 の 1 の目標(はじめと後の T60、
切り替わりの大きさ、うなりの周期と深さ)に近づける。

方法(2 段):
  (a) 簡易モデル(倍音ごとの 3 × 3 の固有値の計算)で探す。導波管の合成 + 当てはめは 1 回 30 秒かかるが、こちらは 1 回 1 ms。
      倍音 n ごとに、3 本の弦の複素振幅 x_j の 1 周あたりの変化を連続時間の式にしたもの:
        dx/dt = [diag(iω_j − σ_s) − g·f1·J] x,   g = 2ZY/(1 + NZY),  Y = G + iω_n/K_b,  J = すべて 1 の 3 × 3
        ω_j = 2π f_n·2^(c_j/1200)(弦 j の調律のずれ c_j)、σ_s = ln(1000)/T60_string(f_n)(弦そのものの損失)
        (導波管の駒の式 out_j = u_j − g·Σu を、1 周 = 1/f1 秒ごとの変化として微分方程式にした。g が小さいので近似がよい)
      ハンマーは 3 本を同じに打つ(x(0) = (1, 1, 1))、出力は 3 本の和。固有値 = 成分の減衰率と周波数、固有ベクトル = 成分の大きさ。
      成分の大きさ・減衰率・周波数を analysis/piano_decay_fit.py の derive にそのまま渡し、録音と同じ定義で値を出す。
      探す値: c_1, c_3(c_2 = 0。平均は合成のときに 0 にずらす。差だけが効く)、G、K_b、T60_1k、exponent(6 個)。
      誤差 = 音の代表値(第 1〜6 倍音の中央値)の対数の差(T60 は 2 倍の重み)+ 切り替わりの大きさ・うなりの深さの dB の差
             + 0.2 × 倍音ごとの差(第 1〜8 倍音)。Nelder–Mead を 30 か所から始めて、最もよいもの。
  (b) 導波管(src/audio/piano_unison.py)で C4 を合成し、録音と同じ解析(PA0 の analyze → piano_decay_fit)で確かめる。
ほかの 12 鍵への広げ方:
  (c) 5 音それぞれで (a) をやり、値が音高でどう変わるかを見る(採らない。参考)。
      → G は音高とともにほぼ 1/f1 で下がり、調律のずれ(セント)と弦の損失の指数は似た値、K_b はばらつく(tune.txt)。
  (d) そこで 13 鍵を 1 本の式にする: G、K_b、弦の T60_1k は v(f1) = v_C4·(f1/f1_C4)^e(v_C4 は (a) の C4 の値のまま)、
      調律のずれ・指数・高い倍音の補正は C4 の値で共通。指数 e の 3 つだけを、D#4〜C5 の 4 音の誤差の合計が最小になるよう探す。
      測っていない 8 音はこの式で決まる。
      5 音の目標がある音は analysis/piano_pa2.py(導波管)で確かめる。

実行: .venv/bin/python analysis/piano_pa2_tune.py [--global] [--notes]   (約 1 分。--global で (d)、--notes で (c) も。各 3〜5 分)
出力: tests/output/pa2/tune.txt
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np
import yaml
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))
import piano_decay_fit as F  # noqa: E402
import piano_pa0 as P  # noqa: E402

OUT = ROOT / "tests" / "output" / "pa2"
Z = 2.06
N = 3
F1 = {"C4": 261.71, "D#4": 311.51, "F#4": 369.2, "A4": 440.11, "C5": 524.53}   # PA0 の第 1 倍音(目安)
B = {"C4": 2.921e-4, "D#4": 3.685e-4, "F#4": 5.114e-4, "A4": 6.445e-4, "C5": 8.196e-4}
NP_COST = 8


def targets(note: str) -> tuple[dict, dict]:
    T = yaml.safe_load(P.TARGETS.read_text())["pa2_two_stage_beating"]["notes"][note]
    return T["note_value"], T["per_partial"]


def string_T60(f, T60_1k, ex, knee=0.0, hf_exp=0.0):
    """弦そのものの T60(src/audio/waveguide.py の WaveguideParams.T60 と同じ式)。"""
    T = T60_1k * (f / 1000) ** (-ex)
    if knee > 0 and hf_exp != 0:
        T = T * max(f / knee, 1.0) ** hf_exp
    return T


def modes(note: str, n: int, cents, G, K_b, T60_1k, ex, knee=0.0, hf_exp=0.0):
    """倍音 n の 3 つの成分(冒頭 (a) の式)。戻り値: 固有値(減衰率と角周波数)、出力の中の複素振幅。"""
    f1 = F1[note]
    fn = n * f1 / math.sqrt(1 + B[note]) * math.sqrt(1 + B[note] * n * n)
    om = 2 * np.pi * fn * 2.0 ** (np.asarray(cents) / 1200)
    sig = math.log(1000) / string_T60(fn, T60_1k, ex, knee, hf_exp)
    Y = G + 1j * 2 * np.pi * fn / K_b
    g = 2 * Z * Y / (1 + N * Z * Y)
    A = np.diag(1j * om - sig) - g * f1 * np.ones((N, N))
    lam, V = np.linalg.eig(A)
    c = np.linalg.solve(V, np.ones(N, complex))
    return lam, (np.ones(N) @ V) * c


def derived(note, n, *a) -> dict:
    lam, amp = modes(note, n, *a)
    o = np.argsort(-np.abs(amp))
    lam, amp = lam[o], amp[o]
    A = np.abs(amp)
    p = [10 * np.log10((A ** 2).sum())] + list(-lam.real)
    for j in (1, 2):
        p += [20 * np.log10(max(A[j] / A[0], 1e-6)), (lam[j].imag - lam[0].imag) / (2 * np.pi), float(np.angle(amp[j] / amp[0]))]
    return F.derive(p, 3, 10.0)


def unpack(x):
    c1, c3, lg, lk, lt, ex = x
    return [c1, 0.0, c3], 10 ** lg, 10 ** lk, 10 ** lt, ex


def model_rows(note, a, n_max=NP_COST) -> list[dict]:
    rows = []
    for n in range(1, n_max + 1):
        d = derived(note, n, *a) if len(a) == 5 else derived(note, n, *a)
        d.update(rms_db=0.0, rms2_db=0.0, rms_line_db=0.0, k=3)
        rows.append(d)
    return rows


def _ld(a, b):
    return math.log(a / b) if a and b else 1.0


def cost(x, note, nv_t, pp_t) -> float:
    a = unpack(x)
    if not (0.0 < a[4] < 1.5):
        return 1e3
    return cost_a(a, note, nv_t, pp_t)


def cost_a(a, note, nv_t, pp_t) -> float:
    """a = (cents, G, K_b, T60_1k, exponent[, knee, hf_exp]) の誤差(冒頭 (a) の誤差の式)。"""
    rows = model_rows(note, a)
    nv = F.note_values(F.summarize_partials([rows], NP_COST))
    e = 2 * _ld(nv["T60_early_s"], nv_t["T60_early_s"]) ** 2 + 2 * _ld(nv["T60_late_s"], nv_t["T60_late_s"]) ** 2
    e += ((nv["drop_db"] - nv_t["drop_db"]) / 5) ** 2 + _ld(nv["beat_period_s"], nv_t["beat_period_s"]) ** 2
    e += (((nv["beat_depth_db"] or 0.0) - nv_t["beat_depth_db"]) / 4) ** 2
    for i, d in enumerate(rows):
        e1 = _ld(d["T60_early_s"] or 0.5, pp_t["T60_early_s"][i]) ** 2 + _ld(d["T60_late_s"], pp_t["T60_late_s"][i]) ** 2
        e1 += ((d["drop_db"] - (pp_t["drop_db"][i] or 0)) / 10) ** 2
        if pp_t["beat_period_s"][i] and pp_t["beat_fraction"][i] > 0.5:
            e1 += 0.5 * _ld(d["beat_period_s"] or 30, pp_t["beat_period_s"][i]) ** 2
        e += 0.2 * e1
    return float(e)


def search(note: str, n_start: int = 30, seed: int = 2) -> tuple[np.ndarray, float]:
    nv_t, pp_t = targets(note)
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_start):
        x0 = [rng.uniform(-1.5, 0), rng.uniform(0, 1.5), rng.uniform(-3.5, -2.9), rng.uniform(5.5, 7.5),
              rng.uniform(1.2, 1.7), rng.uniform(0.2, 0.8)]
        r = minimize(cost, x0, args=(note, nv_t, pp_t), method="Nelder-Mead",
                     options=dict(maxiter=4000, xatol=1e-4, fatol=1e-7))
        if best is None or r.fun < best.fun:
            best = r
    return best.x, float(best.fun)


# ---------------------------------------------------------------------- (d) 13 鍵の式
# 値 v(f1) = v_C4 · (f1 / f1_C4)^e(G、K_b、弦の T60_1k の 3 つ)。v_C4 は (a) の C4 の値のまま。調律のずれ(セント)・弦の損失の
# 指数・高い倍音の補正も C4 の値で 13 鍵共通。指数 e の 3 つだけを、C4 以外の 4 音の誤差の合計が最小になるよう探す。
def per_note(a_c4, e, note):
    cents, G, K_b, T60, ex, knee, hx = a_c4
    r = F1[note] / F1["C4"]
    return (cents, G * r ** e[0], K_b * r ** e[1], T60 * r ** e[2], ex, knee, hx)


def cost_global(e, a_c4, T) -> float:
    return float(sum(cost_a(per_note(a_c4, e, n), n, *T[n]) for n in P.NOTES if n != "C4"))


def search_global(a_c4):
    T = {n: targets(n) for n in P.NOTES}
    best = None
    for e0 in ([0.0, 0.0, 0.0], [-1.0, 0.0, -0.5], [-0.5, 0.8, -0.5], [-1.0, 1.0, -1.0], [-0.7, 0.4, -0.8]):
        r = minimize(cost_global, e0, args=(a_c4, T), method="Nelder-Mead", options=dict(maxiter=3000, xatol=1e-4, fatol=1e-7))
        if best is None or r.fun < best.fun:
            best = r
    return best.x, float(best.fun), {n: cost_a(per_note(a_c4, best.x, n), n, *T[n]) for n in P.NOTES}


def search_hf(note: str, a, n_lo: int = 9, n_hi: int = 20) -> tuple[float, float, float]:
    """(a') 高い倍音の補正: T60 × max(f/knee, 1)^hf_exp(A3 と同じ形)の knee と hf_exp を、第 n_lo〜n_hi 倍音のあとの T60
    (録音)に合わせる。(a) の値は固定(knee を第 8 倍音より上に置くので、(a) で合わせた倍音はほとんど変わらない)。"""
    _, pp_t = targets(note)

    def c(y):
        knee, hx = 10 ** y[0], y[1]
        if knee < 8.5 * F1[note] or hx > 0:
            return 1e3
        e = 0.0
        for n in range(n_lo, n_hi + 1):
            t = pp_t["T60_late_s"][n - 1]
            if t:
                e += math.log(derived(note, n, *a, knee, hx)["T60_late_s"] / t) ** 2
        return e
    best = min((minimize(c, [math.log10(k0), x0], method="Nelder-Mead") for k0 in (2500, 3500) for x0 in (-0.5, -1.0)),
               key=lambda r: r.fun)
    return 10 ** best.x[0], float(best.x[1]), float(best.fun)


def describe(note, a, n_max=NP_COST) -> str:
    rows = model_rows(note, a, n_max)
    nv = F.note_values(F.summarize_partials([rows], n_max))
    nv_t, pp_t = targets(note)
    L = [f"  note value (n1-6): model / target"]
    for k in ("T60_early_s", "T60_late_s", "early_late_ratio", "drop_db", "beat_period_s", "beat_depth_db"):
        v = nv[k]
        L.append(f"    {k:16s} {v if v is None else round(v, 3)} / {nv_t[k]}")
    L.append("  per partial: n  early(m/t)  late(m/t)  drop(m/t)  beat(m/t)  depth(m/t)")
    for i, d in enumerate(rows):
        L.append(f"    {i + 1:2d} {d['T60_early_s'] or 0:5.2f}/{pp_t['T60_early_s'][i]}  {d['T60_late_s']:5.1f}/{pp_t['T60_late_s'][i]}  "
                 f"{d['drop_db']:5.1f}/{pp_t['drop_db'][i]}  {d['beat_period_s'] or 0:5.2f}/{pp_t['beat_period_s'][i]}  "
                 f"{d['beat_depth_db']:5.1f}/{pp_t['beat_depth_db'][i]}")
    return "\n".join(L)


def main(argv=None):
    argv = argv or []
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    L = [f"PA2 tune ({time.strftime('%Y-%m-%d %H:%M')}). 簡易モデル(analysis/piano_pa2_tune.py の冒頭)"]
    x, fun = search("C4")
    a = unpack(x)
    L.append(f"C4 best (cost {fun:.3f}): detune c1 {a[0][0]:+.3f}, c3 {a[0][2]:+.3f} cents (c2 = 0), G {a[1]:.3e} s/kg, "
             f"K_b {a[2]:.3e} N/m, T60_1k {a[3]:.2f} s, exponent {a[4]:.3f}")
    knee, hx, fh = search_hf("C4", a)
    L.append(f"C4 high partials (n9-20, late T60): T60_hf_knee {knee:.0f} Hz, T60_hf_exp {hx:.3f} (cost {fh:.3f})")
    L.append(describe("C4", tuple(a) + (knee, hx), 20))
    if "--global" in argv:
        a_c4 = tuple(a) + (knee, hx)
        e, fg, per = search_global(a_c4)
        L.append("")
        L.append(f"(d) 13 鍵の式(C4 の値は (a) のまま。指数だけを D#4〜C5 で。cost 合計 {fg:.2f}、音ごと "
                 f"{', '.join(f'{n} {v:.2f}' for n, v in per.items())}):")
        L.append(f"  G = G_C4·(f1/f1_C4)^{e[0]:.3f}; K_b = K_b_C4·(f1/f1_C4)^{e[1]:.3f}; T60_1k = T60_1k_C4·(f1/f1_C4)^{e[2]:.3f}")
        for note in P.NOTES[1:]:
            L.append(f"  -- {note}")
            L.append(describe(note, per_note(a_c4, e, note), 8))
    if "--notes" in argv:
        L.append("")
        L.append("5 音それぞれで探した値(参考。採らない):")
        for note in P.NOTES:
            xn, fn = search(note, n_start=15)
            an = unpack(xn)
            L.append(f"  {note:3s} cost {fn:.2f}: c1 {an[0][0]:+.2f}, c3 {an[0][2]:+.2f}, G {an[1]:.2e}, K_b {an[2]:.2e}, "
                     f"T60_1k {an[3]:.1f}, exp {an[4]:.2f}; C4 の値での cost {cost(x, note, *targets(note)):.2f}")
    L.append(f"elapsed {time.perf_counter() - t0:.0f} s")
    (OUT / "tune.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1:])
