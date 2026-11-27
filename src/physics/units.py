"""仕様書(mm・g)→ PyBullet(SI: m, kg, s)への単位変換。変換はこのファイルにだけ置く。

YAML のキー名の末尾が単位を表す(例: length_mm)。spec_to_si() は末尾を見て SI に変換し、
末尾を取り除いた名前(例: length)で返す。知らない末尾はエラーにする(変換漏れを防ぐため)。
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import yaml

GRAVITY_STD = 9.80665  # gf → N の換算に使う標準重力 [m/s^2]

# (末尾, SI での係数)。長い末尾を先に照合する(_g_per_cm3 を _g より先に見るため)。
_SUFFIXES: list[tuple[str, float]] = [
    ("_Nmm_s_per_rad", 1e-3),   # N·mm·s/rad → N·m·s/rad
    ("_Nmm_per_rad", 1e-3),     # N·mm/rad → N·m/rad(ねじりばね)
    ("_Nmm", 1e-3),             # N·mm → N·m(トルク)
    ("_N_s_per_mm", 1e3),       # N·s/mm → N·s/m(接触の減衰など)
    ("_N_per_mm", 1e3),         # N/mm → N/m(接触の硬さ)
    ("_GPa", 1e9),              # GPa → Pa(ヤング率)
    ("_deg", math.pi / 180),    # 度 → rad
    ("_mm_per_s2", 1e-3),       # mm/s^2 → m/s^2
    ("_mm_per_s", 1e-3),        # mm/s → m/s(機構音の基準の速さ)
    ("_g_per_cm3", 1e3),        # g/cm^3 → kg/m^3
    ("_g_cm2", 1e-7),           # g·cm² → kg·m²(慣性モーメント。P2 のピアノのアクション)
    ("_mm", 1e-3),              # mm → m
    ("_gf", GRAVITY_STD * 1e-3),  # gf → N
    ("_g", 1e-3),               # g → kg
    ("_N_per_m_p", 1.0),        # N/m^p(PA1 のハンマーのフェルト F = K·δ^p の K。SI のまま書く。変換しない)
    ("_N_per_m", 1.0),          # N/m(PA2 の駒のばねの硬さ。SI のまま書く。変換しない)
    ("_s_per_kg", 1.0),         # s/kg = m/(N·s)(PA2 の駒の動きやすさ = アドミタンス。SI のまま書く。変換しない)
    ("_cents", 1.0),            # セント(PA2 の弦の調律のずれ。変換しない)
    ("_N", 1.0),                # N(PA1 の弦の張力。変換しない)
    ("_hz", 1.0),               # Hz → Hz(音の設定。変換しない)
    ("_db", 1.0),               # dB(音の利得。変換しない)
    ("_s", 1.0),                # s → s
    ("_coef", 1.0),             # 無次元の係数(反発係数・摩擦係数)。変換しない
    ("_count", 1.0),            # 個数(音の同時発音数など)。変換しない
]


def _convert_key(name: str, value: float | list[float]) -> tuple[str, float | list[float]]:
    for suffix, factor in _SUFFIXES:
        if name.endswith(suffix):
            if isinstance(value, list):  # 数値の並び(倍音の振幅など)は要素ごとに変換する
                return name[: -len(suffix)], [float(v) * factor for v in value]
            return name[: -len(suffix)], float(value) * factor
    raise KeyError(f"単位の末尾が分からないキー: {name!r}(units.py の _SUFFIXES に追加する)")


def spec_to_si(raw: dict[str, Any], _path: str = "") -> tuple[dict[str, Any], list[str]]:
    """仕様書の dict を SI に変換する。戻り値は (SI の dict, assumed な項目のパス一覧)。

    {value: x, assumed: bool} の形の項目は数値として扱い、単位変換する。
    それ以外の dict は再帰的にたどる。bool などの単位なしの値はそのまま返す。
    """
    out: dict[str, Any] = {}
    assumed: list[str] = []
    for name, v in raw.items():
        path = f"{_path}.{name}" if _path else name
        if isinstance(v, dict) and "value" in v:
            si_name, si_val = _convert_key(name, v["value"])
            out[si_name] = si_val
            if v.get("assumed", False):
                assumed.append(path)
        elif isinstance(v, dict):
            sub, sub_assumed = spec_to_si(v, path)
            out[name] = sub
            assumed += sub_assumed
        else:
            out[name] = v
    return out, assumed


def load_spec(path: str | Path) -> tuple[dict[str, Any], list[str]]:
    with open(path, encoding="utf-8") as f:
        return spec_to_si(yaml.safe_load(f))
