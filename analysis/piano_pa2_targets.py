"""PA2 の 1: 録音(Salamander、5 音 × v4〜v16)の倍音ごとに「2 段の減衰 + うなり」を当てはめ(analysis/piano_decay_fit.py)、
目標値を analysis/targets/piano_targets.yaml に足す(PA0 の値は消さない。新しい項目 pa2_two_stage_beating として最後に足す)。

実行: .venv/bin/python analysis/piano_pa2_targets.py    (8 プロセスで約 7 分)
      .venv/bin/python analysis/piano_pa2_targets.py --from-json   (当てはめはやり直さず、求める値の定義だけ変えたとき)
出力: analysis/output/piano/pa2/rec_fits.json            当てはめの全結果(合成の解析 analysis/piano_pa2.py〔C2 で削除〕が読んでいた)
      analysis/output/piano/pa2/C4_fit_n1_n2.png          C4 の第 1・第 2 倍音: 当てはめた曲線と録音(v4・v8・v12・v16)
      analysis/targets/piano_targets.yaml                  pa2_two_stage_beating を足す(書き直す)
v1〜v3 は高い倍音の SNR が低い(PA0 と同じ理由)ので使わない。
"""
from __future__ import annotations

import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import piano_decay_fit as F  # noqa: E402
import piano_pa0 as P  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402  (piano_pa0 の import で Agg に設定済み)

OUT = P.OUT_DIR / "pa2"
FITS_JSON = OUT / "rec_fits.json"
V_MIN = 4
N_FIT = 20                # 当てはめる倍音の数の上限(9 kHz まで。C5 は 16 本)
MARK = "# ---- PA2: 2 段の減衰とうなりの当てはめ"
SHOW_V = (4, 8, 12, 16)


def analyze_file(item):
    """1 ファイル: PA0 の analyze で倍音の大きさの時間変化(モノラル)を作り、倍音ごとに当てはめる。"""
    path, note, v = item
    r = P.analyze(Path(path), note, keep_tracks=True)
    t, Lm, f_list = r["_tracks"]
    floors = [p["floor_db"] for p in r["partials"]]
    fits = F.fit_tracks(t, Lm, floors, r["note_end_s"], N_FIT)
    keep = dict(t=t.tolist(), L=[Lm[i].tolist() for i in range(2)]) if v in SHOW_V and note == "C4" else None
    return dict(note=note, v=v, f_hz=[float(x) for x in f_list[:N_FIT]], note_end_s=r["note_end_s"], fits=fits,
                tracks12=keep, pa0=[{k: p.get(k) for k in ("ts_T60_1_s", "ts_T60_2_s", "ts_drop_at_break_db", "beat_period_s",
                                                         "beat_depth_db", "ts_is_two_stage")} for p in r["partials"][:N_FIT]])


def summarize(R: list[dict]) -> dict:
    S = {}
    for note in P.NOTES:
        rs = sorted([r for r in R if r["note"] == note], key=lambda r: r["v"])
        rows = F.summarize_partials([r["fits"] for r in rs], N_FIT)
        for row, i in zip(rows, range(N_FIT)):
            row["f_hz"] = F._med([r["f_hz"][i] for r in rs if i < len(r["f_hz"])])
        nv = F.note_values(rows)
        # 段階ごとの音の代表値(段階による違いを見るため)
        per_v = []
        for r in rs:
            rr = F.summarize_partials([r["fits"]], N_FIT)
            per_v.append(dict(v=r["v"], **F.note_values(rr)))
        # PA0 の折れ線(比較用): 同じ倍音の中央値
        pa0 = []
        for i in range(N_FIT):
            ps = [r["pa0"][i] for r in rs if i < len(r["pa0"]) and r["pa0"][i].get("ts_is_two_stage")]
            pa0.append(dict(n=i + 1, T60_1_s=F._med([p["ts_T60_1_s"] for p in ps]), T60_2_s=F._med([p["ts_T60_2_s"] for p in ps]),
                            drop_db=F._med([p["ts_drop_at_break_db"] for p in ps])))
        S[note] = dict(partials=rows, note=nv, per_v=per_v, pa0_broken_line=pa0)
    return S


def r3(x, k=3):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return None
    return float(f"{x:.{k}g}")


def write_targets(S: dict) -> None:
    T = {"method": ("倍音ごとの大きさ(PA0 と同じ帯域の振幅、モノラル)に、近い周波数の成分の和 |Σ a_k e^(−σ_k t) e^(i(2πΔf_k t + φ_k))|² + 床 "
                    "を dB で当てはめた(2 成分、または誤差が 25 % 以上減るときは 3 成分)。定義と式は analysis/piano_decay_fit.py の冒頭。"
                    "区間は PA0 と同じ(ピーク〜床 +10 dB、録音の終わりのフェードの手前)。v4..v16 の中央値"),
         "script": "analysis/piano_pa2_targets.py",
         "note_partials": list(F.NOTE_PARTIALS),
         "notes": {}}
    for note in P.NOTES:
        d = S[note]
        nv = d["note"]
        rows = d["partials"]
        T["notes"][note] = {
            "note_value": {"from": f"第 {F.NOTE_PARTIALS[0]}〜{F.NOTE_PARTIALS[-1]} 倍音の中央値(比は倍音ごとの比の中央値)",
                           "T60_early_s": r3(nv["T60_early_s"]), "T60_late_s": r3(nv["T60_late_s"]),
                           "early_late_ratio": r3(nv["early_late_ratio"]), "drop_db": r3(nv["drop_db"]),
                           "beat_period_s": r3(nv["beat_period_s"]), "beat_depth_db": r3(nv["beat_depth_db"]),
                           "fit_rms_db": r3(nv["rms_db"])},
            "per_partial": {
                "n": [r["n"] for r in rows], "f_hz": [r3(r["f_hz"], 5) for r in rows],
                "n_fits": [r["n_fits"] for r in rows],
                "two_stage_fraction": [round(r["two_stage_frac"], 2) for r in rows],
                "T60_early_s": [r3(r["T60_early_s"]) for r in rows], "T60_late_s": [r3(r["T60_late_s"]) for r in rows],
                "drop_db": [r3(r["drop_db"]) for r in rows], "t_switch_s": [r3(r["t_x_s"]) for r in rows],
                "beat_fraction": [round(r["beat_frac"], 2) for r in rows],
                "beat_period_s": [r3(r["beat_period_s"]) for r in rows], "beat_depth_db": [r3(r["beat_depth_db"]) for r in rows],
                "early_dip_period_s": [r3(r["early_beat_s"]) for r in rows],
                "fit_rms_db": [r3(r["rms_db"]) for r in rows], "fit_rms_2modes_db": [r3(r["rms2_db"]) for r in rows],
                "fit_rms_line_db": [r3(r["rms_line_db"]) for r in rows], "three_mode_fraction": [round(r["k3_frac"], 2) for r in rows]},
            "by_velocity_note_value": {k: [r3(p[k]) for p in d["per_v"]] for k in
                                       ("T60_early_s", "T60_late_s", "early_late_ratio", "drop_db", "beat_period_s")},
            "velocity_layers": [p["v"] for p in d["per_v"]],
        }
    head = (f"\n{MARK}(analysis/piano_pa2_targets.py が書き足す。PA0 の値はそのまま。手で直さない)\n"
            "# PA0 の two_stage(折れ線)はうなりの谷を「はじめの速い減衰」と見ることがある → 成分の和で当てはめ直した値\n")
    body = yaml.safe_dump({"pa2_two_stage_beating": T}, allow_unicode=True, sort_keys=False, width=200, default_flow_style=None)
    txt = P.TARGETS.read_text()
    # E2a(analysis/piano_e2a.py)が後ろに書き足した項目は残す
    e2a_mark = "# ---- E2a:"
    tail = ("\n" + txt[txt.index(e2a_mark):]) if e2a_mark in txt else ""
    if e2a_mark in txt:
        txt = txt[:txt.index(e2a_mark)].rstrip("\n") + "\n"
    if MARK in txt:
        txt = txt[:txt.index(MARK)].rstrip("\n") + "\n"
    P.TARGETS.write_text(txt + head + body + tail)


def plot_c4(R: list[dict]) -> None:
    rs = sorted([r for r in R if r["note"] == "C4" and r["tracks12"]], key=lambda r: r["v"])
    fig, axes = plt.subplots(2, len(rs), figsize=(4.2 * len(rs), 7), squeeze=False)
    for j, r in enumerate(rs):
        t = np.array(r["tracks12"]["t"])
        for i in range(2):
            ax = axes[i, j]
            L = np.array(r["tracks12"]["L"][i])
            ax.plot(t, L, lw=0.7, color="0.3", label="recording")
            f = r["fits"][i]
            if f:
                tt = np.linspace(0, f["range_s"], 1500)
                ax.plot(tt + f["t_peak_s"], F.curve_db(f, tt), color="C3", lw=1.1,
                        label=f"fit K={f['k']} (rms {f['rms_db']:.2f} dB)")
                txt = (f"T60 early {f['T60_early_s'] or float('nan'):.2f} s, late {f['T60_late_s']:.1f} s\n"
                       f"drop {f['drop_db']:.1f} dB at {f['t_x_s']:.2f} s\n"
                       f"beat {f['beat_period_s'] or float('nan'):.2f} s / {f['beat_depth_db']:.1f} dB")
                ax.text(0.98, 0.97, txt, transform=ax.transAxes, ha="right", va="top", fontsize=7)
            ax.set_title(f"C4 v{r['v']}  partial {i + 1}")
            ax.set_xlabel("time from onset [s]")
            ax.grid(alpha=0.3)
            if j == 0:
                ax.set_ylabel("dB")
                ax.legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT / "C4_fit_n1_n2.png", dpi=110)
    plt.close(fig)


def rederive(R: list[dict]) -> None:
    """保存した当てはめの params から、求める値だけを計算し直す(定義を変えたとき。当てはめはやり直さない)。"""
    for r in R:
        for f in r["fits"]:
            if f:
                f.update(F.derive(f["params"], f["k"], f["range_s"]))


def main(argv=None):
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    if argv and "--from-json" in argv:
        R = json.load(open(FITS_JSON))["recordings"]
        rederive(R)
    else:
        items = [(str(f["path"]), f["note"], f["v"]) for f in P.file_list() if f["v"] >= V_MIN]
        with Pool(8) as pool:
            R = []
            for r in pool.imap_unordered(analyze_file, items):
                R.append(r)
                print(f"  {r['note']} v{r['v']}", flush=True)
    S = summarize(R)
    json.dump(dict(recordings=R, summary=S), open(FITS_JSON, "w"), default=lambda o: None)
    write_targets(S)
    plot_c4(R)
    for note in P.NOTES:
        nv = S[note]["note"]
        print(f"{note:3s} early {nv['T60_early_s']}, late {nv['T60_late_s']}, ratio {nv['early_late_ratio']}, drop {nv['drop_db']}, "
              f"beat {nv['beat_period_s']} s / {nv['beat_depth_db']} dB, rms {nv['rms_db']}")
    print(f"elapsed {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main(sys.argv[1:])
