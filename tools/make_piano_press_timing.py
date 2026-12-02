"""M1: MIDI の自動演奏で使う「押す → 打弦の時間」と「連打で離しておく時間」の表を、88 鍵の物理で測る。

なぜ測るか: 物理では、鍵を押してからハンマーが弦に当たるまで 27〜170 ms かかる(押す力しだい)。MIDI のノートオンの時刻に
  音が鳴るよう、その分だけ前に押す(src/midi/convert.py)。同じ音の連打では、鍵が戻ってジャックがナックルの下に戻る
  までの時間が要り、短いと打弦が出ない・時刻がずれる。
測り方: 動画と同じ流れ(src/render/record.run_physics、88 鍵の DIRECT、押した瞬間から一定の力)で、
  ① lead: 休止の鍵を押す力 gf で押し、押した時刻から hammer_strike までの時間。A0・C4・C8 で測り、平均を表にする
          (88 鍵とも C4 の機構なので差は 1 ms 程度のはず。差も残す)
  ② 連打: 1 回目を押し、打弦の HOLD_AFTER 秒後に離し、gap 秒後に同じ力で押し直す。gap を 30〜250 ms で振る。
          hold(打弦から離すまで)は 0.015・0.05・0.3 s の 3 通り。
     gap_strike_s: それ以上のどの gap でも、どの hold でも 2 回目の打弦が出る最小の gap
     gap_timing_s: それ以上のどの gap でも 2 回目の打弦の時刻が「休止から押したとき」の ±TIMING_TOL 以内になる最小の gap
出力: tools/piano_press_timing.yaml(物理を変えたら作り直す)。
実行: .venv/bin/python tools/make_piano_press_timing.py   (約 1〜2 分)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.events.types import EventKind as K  # noqa: E402
from src.render.record import run_physics  # noqa: E402
from src.render.score import Note, Score  # noqa: E402

OUT = ROOT / "tools" / "piano_press_timing.yaml"
LEAD_FORCES = (80, 90, 100, 110, 120, 135, 150, 175, 200, 250, 300, 350, 400, 500, 600, 700, 800, 900, 1000)
LEAD_KEYS = (21, 60, 108)            # A0・C4・C8
GAP_FORCES = (100, 200, 400, 700, 1000)
GAPS_MS = tuple(range(30, 251, 10))
HOLDS_S = (0.015, 0.05, 0.3)
TIMING_TOL_S = 0.004                 # 検収の ±5 ms に、ステップの丸め(1 ms)の余裕を残す


def strikes(rec, midi, t0, t1):
    return [e for e in rec.events if e.kind == K.HAMMER_STRIKE and e.key_id == midi and t0 <= e.t_sim < t1]


def measure_lead():
    notes, trials, t = [], [], 0.3
    for gf in LEAD_FORCES:
        for m in LEAD_KEYS:
            notes.append(Note(t, t + 0.4, m, float(gf)))
            trials.append((gf, m, t))
            t += 0.35          # 鍵を替えながら進める(同じ鍵は 1 s 以上あけて、休止に戻ってから押す)
    rec = run_physics(Score(notes, [], length=t + 1.0))
    rows = []
    for gf in LEAD_FORCES:
        leads, vels = [], []
        for g, m, t0 in trials:
            if g != gf:
                continue
            s = strikes(rec, m, t0, t0 + 0.4)
            if len(s) != 1:
                raise RuntimeError(f"lead {gf} gf {m}: hammer_strike {len(s)} 回")
            leads.append(s[0].t_sim - t0)
            vels.append(float(s[0].data["velocity"]))
        rows.append(dict(force_gf=gf, lead_s=round(float(np.mean(leads)), 4),
                         lead_spread_s=round(float(np.ptp(leads)), 4), velocity_m_s=round(float(np.mean(vels)), 4)))
        print(f"  lead {gf:5d} gf: {np.mean(leads) * 1e3:6.1f} ms (spread {np.ptp(leads) * 1e3:.1f} ms), "
              f"{np.mean(vels):.3f} m/s", flush=True)
    return rows


def measure_gap(lead_of):
    res = {}     # (gf, hold, gap) → 2 回目の時刻のずれ [s](打弦なしは None、3 回以上は "extra")
    for hold in HOLDS_S:
        notes, trials, t = [], [], 0.3
        for gf in GAP_FORCES:
            L = lead_of(gf)
            for g in GAPS_MS:
                m = 21 + len(trials) % 88      # 鍵を替えながら(同じ鍵は 88 回ごと)
                r = t + L + hold
                p2 = r + g / 1000
                notes += [Note(t, r, m, float(gf)), Note(p2, p2 + 0.3, m, float(gf))]
                trials.append((gf, g, m, t, p2))
                t += 0.12
        rec = run_physics(Score(notes, [], length=t + 1.5))
        for gf, g, m, t0, p2 in trials:
            s = strikes(rec, m, t0, p2 + 0.5)
            second = [e for e in s if e.t_sim > p2]
            if len(s) > 2:
                res[(gf, hold, g)] = "extra"
            else:
                res[(gf, hold, g)] = (second[0].t_sim - p2 - lead_of(gf)) if second else None
        print(f"  gap: hold {hold:.3f} s done", flush=True)
    rows = []
    for gf in GAP_FORCES:
        def ok_strike(g):
            return all(isinstance(res[(gf, h, g)], float) for h in HOLDS_S)

        def ok_timing(g):
            return ok_strike(g) and all(abs(res[(gf, h, g)]) <= TIMING_TOL_S for h in HOLDS_S)

        def smallest(pred):
            best = None
            for g in reversed(GAPS_MS):      # 大きい方から、ずっと満たす範囲の下端
                if not pred(g):
                    break
                best = g
            return best
        gs, gt = smallest(ok_strike), smallest(ok_timing)
        if gs is None or gt is None:
            raise RuntimeError(f"gap {gf} gf: 250 ms でも満たさない")
        worst = {h: max(abs(res[(gf, h, g)]) for g in GAPS_MS if g >= gs) for h in HOLDS_S}
        rows.append(dict(force_gf=gf, gap_strike_s=gs / 1000, gap_timing_s=gt / 1000,
                         worst_error_above_gap_strike_ms={h: round(v * 1e3, 1) for h, v in worst.items()}))
        print(f"  gap {gf:5d} gf: strike >= {gs} ms, timing (±{TIMING_TOL_S * 1e3:.0f} ms) >= {gt} ms", flush=True)
    return rows


def main():
    t_start = time.perf_counter()
    lead = measure_lead()
    fs = [r["force_gf"] for r in lead]
    ls = [r["lead_s"] for r in lead]

    def lead_of(gf):
        return float(np.interp(gf, fs, ls))
    gap = measure_gap(lead_of)
    head = (
        "# M1: MIDI の自動演奏の「押す → 打弦の時間」と「連打で離しておく時間」(tools/make_piano_press_timing.py が作る。\n"
        "# src/midi/convert.py が読む。手で書き換えない。物理を変えたら作り直す)。\n"
        "# 測り方: 88 鍵の物理(record.run_physics、押した瞬間から一定の力、ペダルなし)。\n"
        "#   lead: 休止の鍵を押してから hammer_strike まで [s](A0・C4・C8 の平均。spread は 3 鍵の差)\n"
        "#   gap_strike_s: 打弦の後に離してから押し直すまで、これ以上あけると 2 回目の打弦が必ず出る(hold 0.015/0.05/0.3 s)\n"
        "#   gap_timing_s: これ以上あけると 2 回目の打弦が lead どおり(±4 ms)に出る。gap_strike〜gap_timing のあいだは\n"
        "#     打弦は出るが、時刻が最大 worst_error だけずれる(鍵とハンマーが戻りきる前に押すため)\n"
        f"# 作った日: {time.strftime('%Y-%m-%d')}、{time.perf_counter() - t_start:.0f} 秒\n")
    OUT.write_text(head + yaml.safe_dump(dict(lead=lead, gap=gap, timing_tol_s=TIMING_TOL_S,
                                               holds_s=list(HOLDS_S)), allow_unicode=True, sort_keys=False),
                   encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)} ({time.perf_counter() - t_start:.0f} s)")


if __name__ == "__main__":
    main()
