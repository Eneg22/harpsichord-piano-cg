"""PA2: 倍音ごとの大きさの時間変化に「2 段の減衰 + うなり」を同時に当てはめる(PA0 の backlog「2 段の減衰とうなりの切り分け」)。

なぜ: PA0 の折れ線(analysis/piano_pa0.py の two_stage)は、うなりの谷を「はじめの速い減衰」と見ることがある
  (例: C4 の第 1 倍音は 1.2 s に深い谷があり、折れ線はそこを折れ点にする)。
  1 音に複数の弦があると、駒でつながった弦の振動は「周波数がわずかに違い、減衰の速さも違う、いくつかの成分(モード)」の和になる
  (Weinreich 1977)。そこで、倍音ごとに、近い周波数の成分の和そのものを当てはめる。

式(倍音 1 本の帯域の振幅。帯域の幅 ±f0/4 の中に、周波数が数 Hz 以内の成分がすべて入る):
    z(t) = Σ_k a_k · exp(−σ_k t) · exp(i(2π Δf_k t + φ_k))      (k = 1..K、Δf_1 = φ_1 = 0 を基準)
    大きさ [dB] = 10·log10(|z(t)|² + P_floor)                       (P_floor = PA0 と同じ床 = 5 パーセンタイル)
  K = 2: 速く減る成分 + 遅く減る成分。2 つの周波数の差 Δf が、はじめの谷(切り替わりのところの打ち消し)を作る。
  K = 3: 遅く減る成分が 2 つ → その差の周波数で、あとの段に周期的なうなりが出る(1 音 3 本の弦の、最小の形)。
  K = 3 は、誤差が 2 成分より 25 % 以上、かつ 0.3 dB 以上減るときだけ採る(成分を増やしすぎない)。
  当てはめは dB の誤差の最小二乗(soft_l1、深い谷の外れ値に強くする)。はじめの値を何通りか変えて最もよいものを採る。
  区間: PA0 と同じ(ピーク〜床 +10 dB を下回るまで、または録音の終わりのフェードの手前 note_end まで)。

当てはめた成分から求める値(録音と合成で同じ定義):
  - 成分を σ の大きい順に並べ、いちばん速い成分を「はじめの段」、残りを「あとの段」とする。
    T60_early = ln(1000)/σ_fast。T60_late = あとの段の成分のパワーの和(打ち消しを無視した包絡)を、切り替わりから区間の終わりまで
    dB の直線で当てはめた傾きから。
  - 切り替わり: はじめの成分のパワー = あとの段のパワーの和 となる時刻 t_x。
    切り替わりの大きさ drop_db = (打ち消しを無視した全体のパワー) の t = 0 と t_x の差 [dB](何 dB 下がってから後の段になるか)。
    はじめの成分があとの段より小さい(t_x ≤ 0)なら 2 段ではない(drop_db = 0、T60_early は記録しない)。
  - うなり(あとの段): あとの段の成分が 2 つのとき、周期 = 1/|Δf_a − Δf_b|、深さ = 20·log10((A_a + A_b)/|A_a − A_b|)
    (切り替わりの時刻での大きさ A。上限 40 dB)。成分が 1 つならあとの段のうなりなし。
  - はじめの谷: はじめの成分とあとの段の最大の成分の周波数の差の逆数(early_beat_s。参考)。
  - 誤差: 当てはめの dB の誤差の RMS(rms_db)。比べるため、直線 1 本(rms_line_db)、2 成分(rms2_db)も記録する。
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import least_squares

LN1000 = math.log(1000.0)
DF_MAX_HZ = 4.0          # 成分どうしの周波数の差の上限(駒でつながった弦の分かれ方は数 Hz 以内。これより速い揺れは窓で均される)
SIGMA_MAX = 30.0         # 減衰率の上限 [1/s](T60 = 0.23 s)
DEPTH_CAP_DB = 40.0
K3_GAIN = 1.25           # 3 成分を採る条件: 誤差が 1/1.25 以下に減る
K3_MIN_DB = 0.3          # かつ 0.3 dB 以上減る
MIN_RANGE_S = 1.5        # 区間がこれより短い倍音は当てはめない
MIN_DYN_DB = 15.0        # 区間の中の大きさの幅がこれより小さい倍音は当てはめない


def _z(p, t, k):
    """p = [L0, σ_1..σ_k, (rdb_j, Δf_j, φ_j) × (k−1)]。L0 = t = 0 での打ち消しを無視したパワーの合計 [dB]、
    rdb_j = 成分 j の大きさ(成分 1 に対する dB)。"""
    sig = p[1:1 + k]
    amps = np.ones(k)
    for j in range(k - 1):
        amps[j + 1] = 10 ** (p[1 + k + 3 * j] / 20)
    amps = amps * 10 ** (p[0] / 20) / math.sqrt(float((amps ** 2).sum()))
    z = amps[0] * np.exp(-sig[0] * t).astype(complex)
    dfs, phs = [0.0], [0.0]
    for j in range(k - 1):
        df, ph = p[2 + k + 3 * j], p[3 + k + 3 * j]
        z = z + amps[j + 1] * np.exp(-sig[j + 1] * t + 1j * (2 * np.pi * df * t + ph))
        dfs.append(df)
        phs.append(ph)
    return z, amps, np.asarray(sig, float), np.asarray(dfs), np.asarray(phs)


def model_db(p, t, pf, k):
    z = _z(p, t, k)[0]
    return 10 * np.log10(np.abs(z) ** 2 + pf)


def fit_window(t, L, floor_db, note_end):
    """PA0 の fit_decay と同じ区間(ピーク〜床 +10 dB、note_end まで)。時刻はピークを 0 にする。"""
    sm = np.convolve(L, np.ones(9) / 9, mode="same")
    i_pk = int(np.argmax(sm[t < 0.5]))
    below = np.where(sm[i_pk:] < floor_db + 10)[0]
    i_end = i_pk + (below[0] if len(below) else len(sm) - i_pk) - 1
    if note_end is not None:
        i_end = min(i_end, int(np.searchsorted(t, note_end)) - 1)
    return t[i_pk:i_end + 1] - t[i_pk], L[i_pk:i_end + 1], float(t[i_pk])


def _run(tt, LL, pf, k, starts):
    lb = [LL.max() - 20] + [0.0] * k
    ub = [LL.max() + 25] + [SIGMA_MAX] * k
    for _ in range(k - 1):
        lb += [-60.0, -DF_MAX_HZ, -4 * np.pi]
        ub += [40.0, DF_MAX_HZ, 4 * np.pi]
    lb, ub = np.array(lb), np.array(ub)
    best = None
    for x0 in starts:
        x0 = np.clip(np.asarray(x0, float), lb + 1e-9, ub - 1e-9)
        r = least_squares(lambda p: model_db(p, tt, pf, k) - LL, x0, bounds=(lb, ub), loss="soft_l1", f_scale=2.0,
                          max_nfev=300)
        rms = float(np.sqrt(np.mean((model_db(r.x, tt, pf, k) - LL) ** 2)))
        if best is None or rms < best[0]:
            best = (rms, r.x)
    return best


def fit_partial(t, L, floor_db, note_end) -> dict | None:
    """1 本の倍音の当てはめ。戻り値は冒頭の値(と、グラフ用の曲線を作るための params)。"""
    tt, LL, t_pk = fit_window(t, L, floor_db, note_end)
    if len(tt) < 50 or tt[-1] < MIN_RANGE_S or LL.max() - LL.min() < MIN_DYN_DB:
        return None
    pf = 10 ** (floor_db / 10)
    p1 = np.polyfit(tt, LL, 1)
    rms_line = float(np.sqrt(np.mean((LL - np.polyval(p1, tt)) ** 2)))
    s = max(-p1[0] * math.log(10) / 20, 0.02)
    L0 = float(LL[:5].mean())
    starts2 = [[L0, s * 3, s * 0.6, r, df, ph] for df in (0.0, 0.15, 0.4, 1.0, 2.5) for ph in (0.3, np.pi)
               for r in (-20.0, -5.0)]
    rms2, p2 = _run(tt, LL, pf, 2, starts2)
    # 3 つめの成分: 2 成分の残差の揺れの周波数から始める
    res = LL - model_db(p2, tt, pf, 2)
    r = res - res.mean()
    n_fft = 1 << int(np.ceil(np.log2(len(r) * 8)))
    R = np.abs(np.fft.rfft(r * np.hanning(len(r)), n_fft))
    fm = np.fft.rfftfreq(n_fft, tt[1] - tt[0])
    sel = (fm > 1.0 / tt[-1]) & (fm < DF_MAX_HZ)
    fb = float(fm[sel][np.argmax(R[sel])]) if sel.any() else 0.5
    L0b, s1, s2, rdb, df, ph = p2
    starts3 = [[L0b, s1, s2, s2, rdb, df, ph, rdb - 6, f3, ph3]
               for f3 in (fb, df + fb, df - fb) for ph3 in (0.0, np.pi / 2, np.pi, 1.5 * np.pi)]
    rms3, p3 = _run(tt, LL, pf, 3, starts3)
    use3 = rms3 * K3_GAIN <= rms2 and rms2 - rms3 >= K3_MIN_DB
    k, p, rms = (3, p3, rms3) if use3 else (2, p2, rms2)
    out = derive(p, k, tt[-1])
    out.update(k=k, rms_db=rms, rms2_db=rms2, rms3_db=rms3, rms_line_db=rms_line, range_s=float(tt[-1]),
               t_peak_s=t_pk, floor_db=float(floor_db), params=[float(x) for x in p])
    return out


def derive(p, k, t_end) -> dict:
    """当てはめた成分 → はじめと後の T60、切り替わりの大きさ、うなり(冒頭の定義)。"""
    _, A, sig, dfs, _ = _z(np.asarray(p, float), np.zeros(1), k)
    keep = A >= A.max() * 10 ** (-40 / 20)           # 40 dB より小さい成分は数えない
    idx = [i for i in np.argsort(-sig) if keep[i]]
    fast, late = idx[0], idx[1:]
    if not late:                                      # 成分が実質 1 つ = 1 段
        T = LN1000 / max(sig[fast], 1e-9)
        return dict(two_stage=False, T60_early_s=None, T60_late_s=T, drop_db=0.0, t_x_s=0.0,
                    beat_period_s=None, beat_depth_db=0.0, early_beat_s=None, n_late=0)
    a_f, s_f = A[fast], sig[fast]
    tg = np.linspace(0.0, max(t_end, 0.1), 2000)
    P_late = sum(A[i] ** 2 * np.exp(-2 * sig[i] * tg) for i in late)
    P_fast = a_f ** 2 * np.exp(-2 * s_f * tg)
    cross = np.where(P_fast <= P_late)[0]
    two = bool(P_fast[0] > P_late[0] and len(cross))
    i_x = int(cross[0]) if two else 0
    t_x = float(tg[i_x])
    P_tot = P_fast + P_late
    drop = float(10 * np.log10(P_tot[0] / P_tot[i_x])) if two else 0.0
    seg = slice(i_x, len(tg))
    if tg[-1] - tg[i_x] > 0.2:
        sl = np.polyfit(tg[seg], 10 * np.log10(P_late[seg]), 1)[0]
    else:
        sl = 10 * np.log10(P_late[-1] / P_late[0]) / max(tg[-1], 1e-9)
    T_late = float(-60.0 / sl) if sl < 0 else float("inf")
    out = dict(two_stage=two, T60_early_s=float(LN1000 / s_f) if two else None, T60_late_s=T_late, drop_db=drop,
               t_x_s=t_x, n_late=len(late))
    main_late = max(late, key=lambda i: A[i] * math.exp(-sig[i] * t_x))
    out["early_beat_s"] = float(1 / abs(dfs[fast] - dfs[main_late])) if two and abs(dfs[fast] - dfs[main_late]) > 1e-3 else None
    if len(late) >= 2:
        a, b = sorted(late, key=lambda i: -A[i] * math.exp(-sig[i] * t_x))[:2]
        tm = 0.5 * (t_x + tg[-1])
        Aa, Ab = A[a] * math.exp(-sig[a] * tm), A[b] * math.exp(-sig[b] * tm)
        dfab = abs(dfs[a] - dfs[b])
        out["beat_period_s"] = float(1 / dfab) if dfab > 1e-3 else None
        out["beat_depth_db"] = float(min(DEPTH_CAP_DB, 20 * math.log10((Aa + Ab) / max(abs(Aa - Ab), 1e-12))))
    else:
        out["beat_period_s"], out["beat_depth_db"] = None, 0.0
    return out


def curve_db(fit: dict, tt: np.ndarray) -> np.ndarray:
    """グラフ用: 当てはめた曲線(時刻はピークからの秒)。"""
    return model_db(np.asarray(fit["params"]), tt, 10 ** (fit["floor_db"] / 10), fit["k"])


# ====================================================================== 1 音のまとめ

NOTE_PARTIALS = (1, 2, 3, 4, 5, 6)    # 音ごとの代表値に使う倍音(どの段階でもよく当てはまる、強い倍音)


def _med(v):
    v = [x for x in v if x is not None and np.isfinite(x)]
    return float(np.median(v)) if v else None


def summarize_partials(fits_by_layer: list[list[dict | None]], n_max: int) -> list[dict]:
    """fits_by_layer[layer][n−1] → 倍音ごとの中央値(段階をまたいで)。"""
    rows = []
    for i in range(n_max):
        fs_ = [fl[i] for fl in fits_by_layer if i < len(fl) and fl[i] is not None]
        two = [f for f in fs_ if f["two_stage"]]
        bt = [f for f in fs_ if f["beat_period_s"] is not None and f["beat_depth_db"] > 1.0]
        rows.append(dict(
            n=i + 1, n_fits=len(fs_), two_stage_frac=len(two) / max(len(fs_), 1),
            T60_early_s=_med([f["T60_early_s"] for f in two]), T60_late_s=_med([f["T60_late_s"] for f in fs_]),
            drop_db=_med([f["drop_db"] for f in fs_]), t_x_s=_med([f["t_x_s"] for f in two]),
            beat_frac=len(bt) / max(len(fs_), 1), beat_period_s=_med([f["beat_period_s"] for f in bt]),
            beat_depth_db=_med([f["beat_depth_db"] for f in bt]), early_beat_s=_med([f["early_beat_s"] for f in two]),
            rms_db=_med([f["rms_db"] for f in fs_]), rms2_db=_med([f["rms2_db"] for f in fs_]),
            rms_line_db=_med([f["rms_line_db"] for f in fs_]), k3_frac=sum(f["k"] == 3 for f in fs_) / max(len(fs_), 1)))
    return rows


def note_values(partial_rows: list[dict], ns=NOTE_PARTIALS) -> dict:
    """音の代表値: 倍音 ns の中央値。比(T60_early / T60_late)は倍音ごとの比の中央値。"""
    rr = [r for r in partial_rows if r["n"] in ns]
    ratios = [r["T60_early_s"] / r["T60_late_s"] for r in rr
              if r["T60_early_s"] and r["T60_late_s"] and np.isfinite(r["T60_late_s"])]
    return dict(T60_early_s=_med([r["T60_early_s"] for r in rr]), T60_late_s=_med([r["T60_late_s"] for r in rr]),
                early_late_ratio=_med(ratios), drop_db=_med([r["drop_db"] for r in rr]),
                beat_period_s=_med([r["beat_period_s"] for r in rr]), beat_depth_db=_med([r["beat_depth_db"] for r in rr]),
                rms_db=_med([r["rms_db"] for r in rr]), partials=list(ns))


def fit_tracks(t, Lm, floors, note_end, n_max) -> list[dict | None]:
    return [fit_partial(t, Lm[i], floors[i], note_end) for i in range(min(n_max, len(Lm)))]
