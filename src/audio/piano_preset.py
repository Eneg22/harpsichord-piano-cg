"""PA5: ピアノの音色のプリセット(音色調整ツールのつまみの値)を、PA4 の音のパラメータ(UnisonParams)に当てはめる。

音色調整ツール(tools/tone_tuner.py --instrument piano)と GUI(--preset)の両方がここを使う(同じ値なら同じ音にするため)。
つまみはすべて「PA4 の spec(spec/audio/piano.yaml)からの倍率または差」で持つ。既定値(倍率 1・差 0 dB・spec と同じ値)なら
PA4 の音と同じパラメータになる(spec は書き換えない。人間が決めた値は、あとで spec に反映するかを相談する)。

プリセットの YAML はハプシコード(tools/tone_presets/human_v1.yaml)と同じ形: name / saved / note / params(+ instrument: piano)。
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import yaml

from .piano_unison import UnisonParams

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PRESET_DIR = PROJECT_ROOT / "tools" / "tone_presets"
DEFAULT_PRESET = "piano_human_v1"   # PA6: --preset を指定しないときの音色(人間が音色調整ツールで決めた値)
PA4_PRESET = "pa4"                  # PA6: --preset pa4 で PA4 の音色(つまみがすべて既定値。ファイルは要らない)

# (名前, 表示, 最小, 最大, 刻み, 既定値)。既定値 = PA4 の音(倍率 1、差 0、p と α と響板は spec の値)
KNOBS = [
    ("felt_K_scale", "フェルトの硬さ K ×", 0.25, 4.0, 0.05, 1.0),
    ("felt_p", "フェルトの指数 p", 2.0, 3.5, 0.05, 2.5),
    ("hammer_mass_scale", "ハンマーの質量 ×", 0.5, 2.0, 0.05, 1.0),
    ("contact_pos", "打点 α", 0.06, 0.20, 0.005, 0.12),
    ("soundboard_strength", "響板の効き", 0.0, 1.0, 0.05, 0.4),
    ("detune_scale", "3 本の調律のずれ ×", 0.0, 3.0, 0.05, 1.0),
    ("T60_scale", "弦の減衰 T60 ×", 0.25, 3.0, 0.05, 1.0),
    ("strike_noise_db", "打弦の雑音 dB", -18.0, 12.0, 0.5, 0.0),
    ("key_bottom_db", "鍵の底の音 dB", -18.0, 12.0, 0.5, 0.0),
    ("master_db", "全体の音量 dB", -12.0, 12.0, 0.5, 0.0),
]
NAMES = [k[0] for k in KNOBS]


def defaults(base: UnisonParams) -> dict:
    """つまみの既定値。p・α・響板の効きは spec の値から読む(spec を変えたらそれに従う)。"""
    out = {k[0]: k[5] for k in KNOBS}
    out.update(felt_p=base.p, contact_pos=base.alpha, soundboard_strength=base.soundboard.strength)
    return out


def ref_compression(base: UnisonParams) -> float:
    """p を変えるときに力の大きさを保つ基準の圧縮 δ_ref [m]。
    なぜ要るか: F = K·δ^p で K を固定したまま p だけ変えると、δ が 1 mm 未満なので力の桁が変わる(p を 0.5 上げると
      約 1/40)。p のつまみは「明るさの変わり方」だけを変えたいので、δ_ref での力が同じになるよう K を直す:
      K' = K·δ_ref^(p0 − p)。
    δ_ref: spec の値(p0・K・質量)のハンマーが v_ref で 3 本の弦に当たったときの最大の圧縮の見積もり
      (弦が動かないとした運動エネルギーの釣り合い ½·M·v² = N·K·δ^(p+1)/(p+1))。C4 で 約 0.58 mm。"""
    N = base.n_strings
    return ((base.p + 1.0) * base.hammer_mass * base.v_ref ** 2 / (2.0 * N * base.K)) ** (1.0 / (base.p + 1.0))


def apply(base: UnisonParams, vals: dict) -> UnisonParams:
    """つまみの値 vals(足りない名前は既定値)を PA4 のパラメータ base に当てはめる。base は spec から読んだ PA4 の音。"""
    v = defaults(base)
    v.update({k: float(x) for k, x in vals.items() if k in NAMES})
    p_new = v["felt_p"]
    K_new = base.K * v["felt_K_scale"] * ref_compression(base) ** (base.p - p_new)
    sb = replace(base.soundboard, strength=v["soundboard_strength"])
    sn = replace(base.strike_noise, level_db=base.strike_noise.level_db + v["strike_noise_db"])
    # 鍵の底の音(key_bottom)だけ大きさを変える。鍵の戻り(key_rest)はそのまま
    sounds = tuple((name, replace(s, level_db=s.level_db + v["key_bottom_db"]) if name == "key_bottom" else s)
                   for name, s in base.mech.sounds)
    mech = replace(base.mech, sounds=sounds)
    # 弦の減衰: 弦そのものの損失(decay.T60_at_1khz)だけに掛ける。駒を通して失われる分(はじめの段の減衰)は変わらない
    wg = replace(base.wg, T60_1k=base.wg.T60_1k * v["T60_scale"], beta=v["contact_pos"])
    return replace(base, wg=wg, K=K_new, p=p_new, hammer_mass=base.hammer_mass * v["hammer_mass_scale"],
                   alpha=v["contact_pos"], detune_cents=tuple(d * v["detune_scale"] for d in base.detune_cents),
                   soundboard=sb, strike_noise=sn, mech=mech, master_gain_db=base.master_gain_db + v["master_db"])


def preset_path(name_or_path: str) -> Path:
    """名前(tools/tone_presets/<名前>.yaml)またはファイルのパス。"""
    p = Path(name_or_path)
    if p.suffix in (".yaml", ".yml") and (p.exists() or p.is_absolute() or len(p.parts) > 1):
        return p
    return PRESET_DIR / f"{name_or_path}.yaml"


def check_preset(name_or_path: str) -> str | None:
    """起動の前に確かめる(GUI の --preset)。問題があれば、人間向けの説明の文字列。なければ None。
    なぜ: 音声のプロセスの中で読むと、見つからないときに子プロセスの Traceback だけが出て分かりにくい。"""
    if name_or_path == PA4_PRESET:
        return None
    path = preset_path(name_or_path)
    if not path.exists():
        names = sorted(q.stem for q in PRESET_DIR.glob("*.yaml") if _is_piano(q))
        return (f"プリセットが見つかりません: {path}\n"
                f"  ピアノのプリセット: {', '.join(names) if names else '(まだない)'}\n"
                f"  作り方: .venv/bin/python tools/tone_tuner.py --instrument piano で音を決め、"
                f"名前の欄に {path.stem} と入れて「保存」")
    if not _is_piano(path):
        return f"{path} はピアノのプリセットではない(instrument: piano がない。ハプシコードのプリセット?)"
    return None


def _is_piano(path: Path) -> bool:
    try:
        return (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("instrument") == "piano"
    except (OSError, yaml.YAMLError):
        return False


def load_preset(name_or_path: str) -> dict:
    """プリセットの params(つまみの値)を読む。ピアノのプリセットでなければ ValueError。"""
    path = preset_path(name_or_path)
    d = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if d.get("instrument") != "piano":
        raise ValueError(f"{path} はピアノのプリセットではない(instrument: piano がない)")
    return {k: float(x) for k, x in (d.get("params") or {}).items() if k in NAMES}


def save_preset(name: str, vals: dict, note: str, force_gf: float, measured: dict | None = None,
                directory: Path = PRESET_DIR) -> Path:
    """ハプシコードのプリセットと同じ形で書く(name / saved / note / params)。ピアノは instrument と force_gf を足す。"""
    import time
    directory.mkdir(parents=True, exist_ok=True)
    out = dict(name=name, instrument="piano", saved=time.strftime("%Y-%m-%d %H:%M"), note=note,
               force_gf=float(force_gf), params={k: round(float(vals[k]), 4) for k in NAMES if k in vals})
    if measured:
        out["measured"] = measured
    path = directory / f"{name}.yaml"
    path.write_text("# 音色調整ツール(tools/tone_tuner.py --instrument piano)のプリセット。spec ではない"
                    "(人間が決めてから spec に反映する)。\n# 値は PA4 の spec からの倍率・差(src/audio/piano_preset.py の KNOBS)\n"
                    + yaml.safe_dump(out, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path


def load_with_preset(name_or_path: str | None = None) -> UnisonParams:
    """PA6 の既定の音のパラメータ: PA6 の出力(全体の音量 + リミッター)の上に、音色のプリセットを当てはめる。
    None(--preset を指定しない)なら piano_human_v1(人間が決めた音色)。"pa4" なら PA4 の音色のまま(出力は PA6)。
    なぜ spec に写さずプリセットとして読むか: 人間が決めた値を 1 か所(プリセットのファイル)にだけ置き、spec は PA4 の
      測った・合わせ込んだ値のまま残す(写すと 2 か所の値がずれうる。PA4 に戻すのも簡単)。"""
    from .piano_unison import load_unison_params
    base = load_unison_params(pa6=True)[0]
    name = name_or_path or DEFAULT_PRESET
    return base if name == PA4_PRESET else apply(base, load_preset(name))
