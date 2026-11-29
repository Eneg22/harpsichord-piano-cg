"""PA5: 音色調整ツールのピアノ版(tools/tone_tuner_piano.py、src/audio/piano_preset.py)の検収テスト。

  1) プリセットを保存して読み込むと、同じ値に戻る
  2) つまみがすべて既定値のプリセットで鳴らした音が、spec の値の音(+ PA6 の出力)と同じ(GUI の --preset と同じ読み込み方。差がごく小さい)
     C2: 前は「--preset pa4(PA4 の音色)とも同じ」も確かめていた(選択肢を消したので外した)。比べる相手は同じ
  3) ハプシコードのツール(tools/tone_tuner.py)の動作が変わっていない(専用の既存テストがなかったので足した:
     human_v1 を読んだ値が spec の既定値と同じ = 「spec の値に戻す」と human_v1 が同じ音)
実行: pytest tests/test_tone_tuner_pa5.py(約 10 秒。プリセットは一時フォルダに書く。tools/tone_presets/ には書かない)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
pytest.importorskip("sounddevice")
import matplotlib  # noqa: E402

matplotlib.use("Agg")       # 画面を開かない
import tone_tuner as tt  # noqa: E402
import tone_tuner_piano as tp  # noqa: E402

from src.audio import piano_preset as PP  # noqa: E402
from src.audio.piano_unison import load_unison_params, render_offline  # noqa: E402

FS = 48000.0


@pytest.fixture(scope="module")
def base():
    return load_unison_params()[0]


def test_save_load_roundtrip(tmp_path, base):
    # 既定値と違う値(刻みに乗った値)を保存して読む
    vals = PP.defaults(base)
    vals.update(felt_K_scale=1.35, felt_p=2.8, hammer_mass_scale=0.85, contact_pos=0.135, soundboard_strength=0.65,
                detune_scale=1.4, T60_scale=0.75, strike_noise_db=-3.5, key_bottom_db=2.0, master_db=-1.5)
    path = PP.save_preset("pa5_test", vals, "D#4", 400, directory=tmp_path)
    got = PP.load_preset(str(path))
    assert set(got) == set(PP.NAMES)
    for k in PP.NAMES:
        assert got[k] == pytest.approx(vals[k], abs=1e-9), k
    assert PP.apply(base, got) == PP.apply(base, vals)       # 同じ値 → 同じ音のパラメータ


def test_default_knobs_preset_sounds_like_spec(tmp_path, base):
    """C2: 前の名前は test_default_preset_sounds_like_pa4。"""
    path = PP.save_preset("pa5_defaults", PP.defaults(base), "C4", 200, directory=tmp_path)
    params = PP.load_with_preset(str(path))                  # GUI の --preset と同じ読み込み方
    # 既定値のプリセットは spec の値の音色そのもの(出力は PA6 の全体の音量 + リミッター)
    assert params == load_unison_params(pa6=True)[0]
    base = params
    evs = tp.strike_events(tp.load_table()[200], 0)
    y_spec = render_offline(evs, FS, 1.5, base).astype(float)
    y_pre = render_offline(evs, FS, 1.5, params).astype(float)
    y_tool = tp.render(params, 0, tp.load_table()[200], FS)[:len(y_spec)]   # ツールの合成(設計のキャッシュ付き)
    peak = np.abs(y_spec).max()
    assert peak > 1e-4
    assert np.abs(y_pre - y_spec).max() <= 1e-6 * peak
    assert np.abs(y_tool - y_spec).max() <= 1e-6 * peak


def test_harpsichord_tool_unchanged():
    base, _ = tt.load_waveguide_params()
    d = tt.defaults(base)
    v = dict(d)
    v.update(__import__("yaml").safe_load((tt.PRESET_DIR / "human_v1.yaml").read_text())["params"])
    for k in d:
        assert v[k] == pytest.approx(d[k]), k                # human_v1 は spec に反映済み
    assert set(tt.NOTES) == {"C4", "E4", "G4", "C5"}
    assert len(tt.SLIDERS) == 11
