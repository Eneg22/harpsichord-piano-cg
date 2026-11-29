"""E2a: ピアノの全音域の解析(analysis/piano_e2a.py)の自動判定。合成は変えない段階なので、録音の解析の結果だけを確かめる。

  smoke) 30 音 × v4・v8・v12・v16 の 120 ファイルがすべて読め(48 kHz・ステレオ)、目標値が YAML(e2a_full_range)に 30 音ぶん入る
  1) 目標値の欠け: 30 音すべてに第 1 倍音と減衰(30 dB 下がる時間)がある。B・打弦の雑音の欠けは、理由が YAML に書いてある音だけ
  2) C4・D#4・F#4・A4・C5: 同じ関数(全音域に広げたもの)で解析し直した値が、PA0・PA2 の目標値と一致する(同じ桁に丸めて)
  3) B と T60 が音高に対して大きく飛ばない: 両隣の音の log の平均からのずれがしきい値を超える音は、下の EXPLAINED に理由を書いた音だけ

解析は重い(8 プロセスで約 15 分)ので、ここでは解析の出力(tests/output/e2a/e2a_results.json と YAML)を読む。
先に .venv/bin/python analysis/piano_e2a.py を実行する(出力がなければ skip)。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import soundfile as sf
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import piano_e2a as E  # noqa: E402

RES = E.RES_JSON
TARGETS = ROOT / "analysis" / "targets" / "piano_targets.yaml"

# 検収 3 で外れた音と、その理由(analysis/piano_e2a.py の出力を見て書いた。summary.txt の「外れた音」)
EXPLAINED: dict[str, dict[str, str]] = {
    "B": {},
    "B_low": {},
    "T60_first30_s": {
        "A0": "録音の性質: 4 段階で 19〜22 s とそろう。端の音なので C1・D#1 から延ばした基準と比べている(C1 が 27 s と長い)",
        "A4": "隣の影響: C5 が短い(下)ために外れと出た。A4 は 4 段階で 2.8〜5.2 s と強さで単調",
        "C5": "録音の性質: 強さで単調に短くなる(1.9 → 0.9 s)。はじめの深いうなりの谷で 30 dB に早く届く(PA2 の backlog と同じ)",
        "F#7": "録音の性質: 4 段階で 1.2〜1.7 s とそろう",
    },
    "t30_sum_s": {
        "C2": "録音の性質: 4 段階で 1.6〜2.0 s とそろう(この音だけはじめが速い)。D#2 はその隣で外れと出た",
        "D#2": "隣の影響: C2 が短い。D#2 自身は 4 段階で 4.1〜6.4 s",
        "A2": "録音の性質: 4 段階で 4.4〜4.9 s とそろう",
        "C4": "録音の性質: 4 段階で 0.96〜1.08 s とそろう(第 1 倍音の深い谷。PA2 の backlog「C4 の第 1 倍音の深い谷」)",
        "D#5": "録音の性質: 4 段階で 1.1〜1.3 s とそろう",
    },
    "T60_late": {
        "F#5": "録音の性質: 強さで単調に短くなる(28 → 14 s)",
        "A5": "測り方: v4 だけが 32 s(v8〜v16 は 6〜8 s)。弱い段階はあとの段が床に近く、当てはめが定まらない",
        "C6": "測り方: v4 が 43 s、v8 が 18 s、v12・v16 が 7 s。A5 と同じ",
    },
}


def _res():
    if not RES.exists():
        pytest.skip("先に analysis/piano_e2a.py を実行する")
    return json.loads(RES.read_text())


def _e2a():
    T = yaml.safe_load(TARGETS.read_text())
    if "e2a_full_range" not in T:
        pytest.skip("先に analysis/piano_e2a.py を実行する")
    return T["e2a_full_range"]


@pytest.mark.smoke
def test_files_readable_and_yaml_has_30_notes():
    bad = []
    for n in E.NOTES:
        for v in E.LAYERS:
            p = E.P.REF_DIR / f"{n}v{v}.wav"
            if not p.exists():
                bad.append(f"{p.name}: なし")
                continue
            i = sf.info(p)
            if i.samplerate != 48000 or i.channels != 2 or i.duration < 2.0:
                bad.append(f"{p.name}: {i.samplerate} Hz、{i.channels} ch、{i.duration:.1f} s")
    assert not bad, bad
    T = _e2a()
    assert list(T["notes"]) == list(E.NOTES)


def test_targets_complete_or_explained():
    T = _e2a()
    for n, d in T["notes"].items():
        assert d["f1_hz"] and d["f1_hz"] > 0, n
        assert d["time_to_minus30dB_s"] and d["time_to_minus30dB_s"] > 0, n
    # B が決まらない音・打弦の雑音が測れない音は、決め方の説明(validity)と一緒に null で入っている
    assert "B" in T["validity"] and "attack_noise" in T["validity"]
    for n, d in T["notes"].items():
        if d["B"] is None:
            assert d["B_determined_layers"] == 0, n
        if d["attack_noise"]["unmeasurable_reason_v8"] is None:
            assert d["attack_noise"]["valid_v4_8_12_16"][1], n


def test_pa0_notes_match_pa0_targets():
    R = _res()
    c0, c2 = R["check_pa0"], R["check_pa2"]
    assert c0["n_compared"] >= 50 and c0["n_equal"] == c0["n_compared"], c0["mismatch"]
    assert c2["n_compared"] >= 30 and c2["n_equal"] == c2["n_compared"], c2["mismatch"]


def test_B_T60_smooth_over_pitch():
    R = _res()
    unexplained = {k: [n for n in v["flagged"] if n not in EXPLAINED.get(k, {})] for k, v in R["smoothness"].items()}
    assert not any(unexplained.values()), unexplained
