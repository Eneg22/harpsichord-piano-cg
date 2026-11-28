"""PA0: ピアノの参照音の解析(analysis/piano_pa0.py)の自動判定。

  1) 80 ファイル(5 音 × 16 段階)すべてで解析が最後まで動く
  2) 測った基本周波数(pyin と倍音の当てはめ)がすべて、ファイル名の音(平均律 A=440)から ±50 セント以内
  3) B がすべて正、目標に書いた T60 がすべて正(有限)
  4) analysis/targets/piano_targets.yaml が読み込める
解析は約 1〜2 分かかる(仮の音の合成は省く: --no-synth 相当)。results.json は上書きしないよう、出力は main を通さずに直接解析する。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import piano_pa0 as P  # noqa: E402

pytestmark = [pytest.mark.skipif(not P.REF_DIR.exists(), reason="参照音(reference/piano/salamander/)がない"),
              pytest.mark.slow]   # PA3: テストの整理


@pytest.fixture(scope="module")
def results():
    out = []
    for f in P.file_list():
        r = P.analyze(f["path"], f["note"])
        r["v"] = f["v"]
        out.append(r)
    return out


def test_all_80_files_analyzed(results):
    assert len(results) == 80
    assert {(r["note"], r["v"]) for r in results} == {(n, v) for n in P.NOTES for v in range(1, 17)}


def test_f0_within_50_cents(results):
    bad = [(r["file"], round(r["cents_pyin_et440"], 1), round(r["cents_fit_et440"], 1)) for r in results
           if not (abs(r["cents_pyin_et440"]) <= 50 and abs(r["cents_fit_et440"]) <= 50 and abs(r["cents_f1_et440"]) <= 50)]
    assert not bad, bad


def test_B_positive(results):
    bad = [(r["file"], r["B"]) for r in results if not r["B"] > 0]
    assert not bad, bad


def test_T60_positive(results):
    # 当てはめを採った倍音(r² > 0.5)の T60 はすべて正
    bad = [(r["file"], p["n"], p["T60_s"]) for r in results for p in r["partials"]
           if p.get("r2", 0) > 0.5 and p.get("T60_s") is not None and not p["T60_s"] > 0]
    assert not bad, bad


def test_targets_yaml_loads_and_positive():
    T = yaml.safe_load(P.TARGETS.read_text())
    assert set(T["notes"]) == set(P.NOTES)
    for note, d in T["notes"].items():
        assert d["B"]["value"] > 0, note
        for key in ("T60_single_s", "T60_early_s", "T60_late_s"):
            vals = [x for x in d["T60_per_partial"][key] if x is not None]
            assert vals and all(np.isfinite(x) and x > 0 for x in vals), (note, key)
        assert abs(d["first_partial_cents_vs_et440"]["value"]) <= 50
