"""E2b: ピアノの全音域(88 鍵 A0〜C8)の音源。動画の書き出し(src/render/audio_export.py)だけが使う。仕様: spec/audio/piano88.yaml
(手で決めた値)+ spec/audio/piano88_fit.yaml(analysis/piano_e2b.py --fit が合わせ込んだ値)。

作り: 13 鍵の音源 UnisonSynth(src/audio/piano_unison.py)をそのまま使い、鍵ごとの値のフック(_n_strings・_hammer・_Z・_alpha・
  _has_damper・_design・bridge_of)だけを上書きする。合成のループ(numba)は 13 鍵と同じもの。
  C4〜C5(MIDI 60〜72)の鍵は 13 鍵(演奏の既定 = piano_human_v1 + PA6 の出力)と同じ値。違うのは響板の低い帯(250 Hz 未満)だけ。
  演奏モード(13 鍵)の音源は変えない(このファイルを使わない)。

鍵ごとの値(m = MIDI 番号。詳しくは spec のコメント):
  音高:   3 次の曲線(e2a_full_range.stretch)+ 駒のばねの補正(fit の pitch_correction_cents)
  B:      目標の log10 B の 3 次式(A0〜D#1 は B_low、F#6 から上は D#5〜F#6 の傾きで延ばす。target_B)
  弦:     1 本 A0〜D1、2 本 D#1〜F#2、3 本 G2〜C8。調律のずれは 13 鍵の値から
  ハンマー: 「1 mm 押したときの力」・p・1 本あたりの質量をアンカーで MIDI 番号の直線(正の量は log)につなぐ。K = F1 / (1 mm)^p
  駒・損失: 13 鍵の式(C4 の値 × (f1/f1_C4)^指数)× アンカーでつないだ log10 の倍率(fit の decay)
  ダンパー: G6〜C8 はなし(damper_touch・damper_lift を無視)
  出力:   鍵ごとの倍率 level_db、打弦の雑音の倍率 noise_db(fit の値と曲線)
  E2c:    打弦の雑音と機構音に、音域ごとの倍率(spec の strike_noise.range_offset_db)
  E2d:    弦の損失の周波数の傾き(T60_exp)も鍵ごと(fit の decay.T60_exp_delta をアンカーでつなぐ。C4〜C5 は 13 鍵の値)。
          響板に 60 Hz 未満を下げる帯(fit の soundboard_sub。なければ帯なし = E2b と同じ)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import yaml

from src.audio.limiter import LimiterParams
from src.audio.mechanism import MechanismParams, MechanismSource
from src.audio.piano_noise import StrikeNoiseParams, StrikeNoiseSource
from src.audio.piano_unison import PianoWGParams, UnisonParams, UnisonSynth, unison_key_tables, UNISON_SPEC
from src.audio.soundboard import SoundboardParams
from src.audio.waveguide import Polarization, StringDesign, design_string
from src.events.types import EventKind
from src.physics.key import PROJECT_ROOT
from src.physics.units import load_spec

SPEC88 = PROJECT_ROOT / "spec" / "audio" / "piano88.yaml"
FIT88 = PROJECT_ROOT / "spec" / "audio" / "piano88_fit.yaml"
TARGETS = PROJECT_ROOT / "analysis" / "targets" / "piano_targets.yaml"
LOWEST, N88 = 21, 88
C4C5 = (60, 72)
MM = 1e-3      # 「1 mm 押したときの力」の 1 mm [m]


# ====================================================================== 目標の曲線(録音の目標から。音源と解析の両方が使う)

def load_e2a() -> dict:
    with open(TARGETS, encoding="utf-8") as f:
        return yaml.safe_load(f)["e2a_full_range"]


def note_value(E: dict, path: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """30 音の (MIDI, 値, 音名)。値がない音は NaN。path は 'B'・'two_stage.T60_late_s' など。"""
    names = list(E["notes"])
    m, v = [], []
    for n in names:
        d = E["notes"][n]
        m.append(d["midi"])
        for k in path.split("."):
            d = d.get(k) if isinstance(d, dict) else None
        v.append(np.nan if d is None else float(d))
    return np.array(m, float), np.array(v, float), names


def stretch_cents(E: dict, midi) -> np.ndarray:
    """目標の第 1 倍音の、平均律 A = 440 からのずれ [セント](3 次の曲線 + 録音の A4 のずれ)。"""
    c = E["stretch"]["poly3_rel_A4_coef"]
    a4 = E["notes"]["A4"]["f1_cents_vs_et440"]
    return np.polyval(c, np.asarray(midi, float) - 69.0) + a4


def target_f1(E: dict, midi) -> np.ndarray:
    midi = np.asarray(midi, float)
    return 440.0 * 2.0 ** ((midi - 69.0) / 12.0) * 2.0 ** (stretch_cents(E, midi) / 1200.0)


def target_B(E: dict, midi, sp: dict | None = None) -> np.ndarray:
    """目標の B の曲線(spec の inharmonicity の決まり)。"""
    ih = (sp or load_spec(SPEC88)[0])["inharmonicity"]
    m, B, _ = note_value(E, "B")
    _, Bl, _ = note_value(E, "B_low")
    Bu = np.where(m <= ih["low_B_up_to_midi"], Bl, B)
    ok = np.isfinite(Bu) & (Bu > 0)
    p = np.polyfit(m[ok] - 69.0, np.log10(Bu[ok]), int(ih["poly_degree"]))
    lo, hi = ih["extend_slope_midi"]
    sel = ok & (m >= lo) & (m <= hi)
    slope = np.polyfit(m[sel], np.log10(Bu[sel]), 1)[0]        # D#5〜F#6 の傾き
    x = np.asarray(midi, float)
    e = float(ih["extend_from_midi"])
    y = np.where(x <= e, np.polyval(p, x - 69.0), np.polyval(p, e - 69.0) + slope * (x - e))
    return 10.0 ** y


def smooth_curve(E: dict, path: str, midi, degree: int = 3, log: bool = True, exclude=(), floor_midi=None) -> np.ndarray:
    """30 音の値の、MIDI 番号の多項式の曲線(log=True なら log10 で)。exclude の音・値のない音は外す。
    floor_midi: それより低い鍵は floor_midi の値(打弦の雑音: C3 より下は測れない)。測った音の範囲の外は端の値のまま延ばさない
    (多項式の外挿で暴れないように)。"""
    m, v, names = note_value(E, path)
    ok = np.isfinite(v) & np.array([n not in exclude for n in names])
    if log:
        ok &= v > 0
    y = np.log10(v[ok]) if log else v[ok]
    p = np.polyfit(m[ok], y, degree)
    x = np.clip(np.asarray(midi, float), m[ok].min(), m[ok].max())
    if floor_midi is not None:
        x = np.maximum(x, floor_midi)
    r = np.polyval(p, x)
    return 10.0 ** r if log else r


def anchor_interp(midi, xs, ys, log: bool, extrapolate: bool = False) -> np.ndarray:
    """アンカー (xs, ys) の間を MIDI 番号で直線につなぐ(log=True なら log で)。外は端の値(extrapolate なら端の傾きで延ばす)。"""
    xs = np.asarray(xs, float)
    ys = np.asarray(ys, float)
    yy = np.log(ys) if log else ys
    x = np.asarray(midi, float)
    r = np.interp(x, xs, yy)
    if extrapolate:
        lo = x < xs[0]
        hi = x > xs[-1]
        r = np.where(lo, yy[0] + (yy[1] - yy[0]) / (xs[1] - xs[0]) * (x - xs[0]), r)
        r = np.where(hi, yy[-1] + (yy[-1] - yy[-2]) / (xs[-1] - xs[-2]) * (x - xs[-1]), r)
    return np.exp(r) if log else r


# ====================================================================== パラメータ

@dataclass(frozen=True)
class Piano88Params(UnisonParams):
    """88 鍵の音源の値(鍵ごとの表)。UnisonParams の値は C4〜C5 と共通の部分(出力・響板・雑音・機構音・リミッター)。"""
    base13: UnisonParams | None = None      # 13 鍵の値(音量の基準 ref_rms を 13 鍵と同じにするため)
    ns_k: tuple = ()                        # 弦の本数
    detune_k: tuple = ()                    # 鍵ごとの調律のずれ [セント](ns 個、平均 0)
    hK_k: tuple = ()                        # フェルトの K [N/m^p](1 本ぶん)
    hp_k: tuple = ()
    hmass_k: tuple = ()                     # ハンマー全体の質量 [kg](1 本あたり × 本数)
    alpha_k: tuple = ()
    Z_k: tuple = ()
    G_k: tuple = ()
    Kb_k: tuple = ()
    T60_1k_k: tuple = ()
    T60_exp_k: tuple = ()                   # E2d: 弦の損失の周波数の傾き T60(f) ∝ f^(−T60_exp)(鍵ごと)
    fir_half_k: tuple = ()
    disp_fit_k: tuple = ()
    damper_k: tuple = ()
    level_db_k: tuple = ()
    noise_db_k: tuple = ()
    noise_mech_offset_db_k: tuple = ()      # E2c: 打弦の雑音と機構音に足す音域ごとの倍率 [dB](spec の strike_noise.range_offset)
    velocity_m_s: tuple = ()                # 録音の v4・v8・v12・v16 に対応するハンマーの速さ(C4 の対応)
    vel_exp_k: tuple = ()                   # 強さによる励振の倍率の指数 γ: 弦に入れる波 × (v / v_gain_ref)^γ(C4〜C5 は 0)
    v_gain_ref: float = 1.684               # その基準の速さ [m/s](録音の v8 の速さ。v8 の大きさは level_db で決まる)


def _fit_values() -> dict:
    if FIT88.exists():
        with open(FIT88, encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}


def _strings(sp, m):
    s = sp["strings"]
    return 1 if m < s["two_from_midi"] else (2 if m < s["three_from_midi"] else 3)


def load_piano88_params(fit: dict | None = None, **override) -> Piano88Params:
    """88 鍵の音のパラメータ。fit を渡すと spec/audio/piano88_fit.yaml の代わりに使う(合わせ込みの途中)。"""
    from src.audio.piano_preset import load_with_preset
    base = load_with_preset(None)          # 13 鍵の演奏の既定(piano_human_v1 + PA6 の出力)
    sp, _ = load_spec(SPEC88)
    si, _ = load_spec(UNISON_SPEC)
    fit = _fit_values() if fit is None else fit
    E = load_e2a()
    midi = np.arange(LOWEST, LOWEST + N88)
    in13 = (midi >= C4C5[0]) & (midi <= C4C5[1])
    i13 = np.clip(midi - C4C5[0], 0, 12)
    edge = np.clip(midi, *C4C5)

    # ---- 音高と B
    f1_13, B_13, _ = unison_key_tables(si)
    corr = np.asarray(fit.get("pitch_correction_cents", [0.0] * N88), float)
    f1 = np.where(in13, np.asarray(f1_13)[i13], target_f1(E, midi) * 2.0 ** (corr / 1200.0))
    B = np.where(in13, np.asarray(B_13)[i13], target_B(E, midi, sp))
    f0 = f1 / np.sqrt(1.0 + B)
    wg = replace(base.wg, lowest_midi=LOWEST, n_keys=N88, f0_table=tuple(float(x) for x in f0),
                 B_table=tuple(float(x) for x in B))

    # ---- 弦の本数と調律のずれ
    ns = [_strings(sp, int(m)) for m in midi]
    d3 = np.asarray(base.detune_cents, float)
    det = []
    for n in ns:
        d = d3 if n == 3 else (d3[[0, 2]] if n == 2 else d3[:1] * 0.0)
        det.append(tuple(float(x) for x in d - d.mean()))

    # ---- ハンマー(C4〜C5 は 13 鍵の値)
    hm = sp["hammer"]
    F1_h = base.K * MM ** base.p
    m1_h = base.hammer_mass / base.n_strings
    xs = hm["anchors_midi"]
    fh = fit.get("hammer", {})

    def anchors(name, human):
        v = [human if (isinstance(y, float) and math.isnan(y)) else float(y) for y in hm[name]]
        for x, y in zip(fh.get("midi", []), fh.get(name, [])):
            v[xs.index(x)] = float(y)
        return v
    F1 = anchor_interp(midi, xs, anchors("force_at_1mm", F1_h), log=True)
    pp = anchor_interp(midi, xs, anchors("p", base.p), log=False)
    m1 = anchor_interp(midi, xs, anchors("mass_per_string", m1_h), log=True)
    K = F1 / MM ** pp
    K = np.where(in13, base.K, K)
    pp = np.where(in13, base.p, pp)
    hmass = np.where(in13, base.hammer_mass, m1 * np.array(ns))
    # 強さによる励振の倍率の指数 γ(合わせ込んだ代表の音のアンカー + C4・C5 で 0。間は直線、外は端の値)
    gx = [C4C5[0], C4C5[1]] + list(fh.get("midi", []))
    gy = [0.0, 0.0] + list(fh.get("vel_exp", [0.0] * len(fh.get("midi", []))))
    o = np.argsort(gx)
    vel_exp = np.where(in13, 0.0, anchor_interp(midi, np.asarray(gx)[o], np.asarray(gy)[o], log=False))
    alpha = np.where(in13, base.alpha, anchor_interp(midi, hm["contact_anchors_midi"], hm["contact_pos"], log=False))

    # ---- 弦の Z
    st = sp["string"]
    zs = [base.Z if math.isnan(z) else z for z in st["Z"]]
    Z = np.where(in13, base.Z, anchor_interp(midi, st["Z_anchors_midi"], zs, log=True, extrapolate=bool(st["Z_extrapolate"])))

    # ---- 駒と損失: 13 鍵の式 × アンカーの倍率(log10)
    r = f1 / f1_13[0]
    dc = sp["decay"]
    fd = fit.get("decay", {})
    gcorr = anchor_interp(midi, dc["anchors_midi"], fd.get("G_log10", [0.0] * len(dc["anchors_midi"])), log=False)
    tcorr = anchor_interp(midi, dc["anchors_midi"], fd.get("T60_log10", [0.0] * len(dc["anchors_midi"])), log=False)
    G = base.G * r ** base.G_exp * 10.0 ** np.where(in13, 0.0, gcorr)
    Kb = base.K_b * r ** base.K_b_exp
    T60 = base.wg.T60_1k * r ** base.T60_exp_pitch * 10.0 ** np.where(in13, 0.0, tcorr)
    # E2d: 損失の傾きの差(アンカーの間は直線。値がなければ 0 = 13 鍵と同じ傾き)
    ecorr = anchor_interp(midi, dc["anchors_midi"], fd.get("T60_exp_delta", [0.0] * len(dc["anchors_midi"])), log=False)
    T60_exp = base.wg.T60_exp + np.where(in13, 0.0, ecorr)
    P = 48000.0 / f1        # 1 周のサンプル数(48 kHz で決める。書き出しは 48 kHz 固定)
    hmax = int(dc["fir_half_max"])
    half = np.where(P >= 3 * hmax + 6, hmax, np.maximum(1, np.floor((P - 6) / 3))).astype(int)
    half = np.where(in13, base.wg.fir_half, half)
    nfit = float(sp["inharmonicity"]["fit_partials_max"])
    dfit = np.minimum(base.wg.disp_fit_hz, (nfit + 0.5) * f0)
    dfit = np.where(in13, base.wg.disp_fit_hz, dfit)

    # ---- ダンパー・出力の倍率・打弦の雑音
    damper = midi < sp["damper"]["none_from_midi"]
    level = np.asarray(fit.get("level_db", [0.0] * N88), float)
    sn = sp["strike_noise"]
    att = _att_curve(E, midi, sn)
    att_e = _att_curve(E, edge, sn)
    noise = np.where(in13, 0.0, level + (att - att_e))
    # E2c: 音域ごとの雑音・機構音の倍率(C4〜C5 にも掛かる。値が 0 なら E2b と同じ)
    nm_off = anchor_interp(midi, sn["range_offset_anchors_midi"], sn["range_offset"], log=False)

    # ---- 響板: 今の 15 段 + 250 Hz 未満の帯
    sb = sp["soundboard"]
    low_g = fit.get("soundboard_low_db", [0.0] * len(sb["low_freqs"]))
    s = base.soundboard.strength
    fq, qq, gg = list(sb["low_freqs"]), list(sb["low_q"]), [float(g) / s for g in low_g]   # 低い帯は効き s を掛けた後の値
    sub = fit.get("soundboard_sub_db")
    if sub:   # E2d: 60 Hz 未満を下げる帯(A0 の第 1・2 倍音)。fit になければ足さない(E2b と同じ 18 段)
        fq = list(sb["sub_freqs"]) + fq
        qq = list(sb["sub_q"]) + qq
        gg = [float(g) / s for g in sub] + gg
    board = replace(base.soundboard, freqs_hz=tuple(fq) + tuple(base.soundboard.freqs_hz),
                    q=tuple(qq) + tuple(base.soundboard.q), gains_db=tuple(gg) + tuple(base.soundboard.gains_db))

    vel = tuple(fit.get("velocity_m_s", [np.nan, np.nan, np.nan, float(sp["velocity"]["v16"])]))
    T = lambda a: tuple(float(x) for x in a)                       # noqa: E731
    p = Piano88Params(**{f: getattr(base, f) for f in UnisonParams.__dataclass_fields__},)
    p = replace(p, wg=wg, f1_table=T(f1), base13=base, ns_k=tuple(int(n) for n in ns), detune_k=tuple(det),
                hK_k=T(K), hp_k=T(pp), hmass_k=T(hmass), alpha_k=T(alpha), Z_k=T(Z), G_k=T(G), Kb_k=T(Kb),
                T60_1k_k=T(T60), T60_exp_k=T(T60_exp), fir_half_k=tuple(int(h) for h in half), disp_fit_k=T(dfit),
                damper_k=tuple(bool(d) for d in damper), level_db_k=T(level), noise_db_k=T(noise),
                noise_mech_offset_db_k=T(nm_off),
                velocity_m_s=vel, soundboard=board, vel_exp_k=T(vel_exp),
                master_gain_db=base.master_gain_db + float(fit.get("master_offset_db", 0.0)),
                v_gain_ref=float(vel[1]) if np.isfinite(vel[1]) else 1.684)
    return replace(p, **override)


def _att_curve(E, midi, sn):
    """打弦の雑音の目標(v8 の 打弦直後 20 ms の倍音以外 / 全体 [dB])の 3 次式。C3 より下は C3 の値。"""
    m, _, names = note_value(E, "midi")
    v = np.array([E["notes"][n]["attack_noise"]["rel_db_v4_8_12_16"][1] for n in names], dtype=object)
    v = np.array([np.nan if x is None else float(x) for x in v])
    ok = np.isfinite(v)
    pc = np.polyfit(m[ok], v[ok], int(sn["curve_degree"]))
    x = np.clip(np.asarray(midi, float), max(m[ok].min(), sn["floor_midi"]), m[ok].max())
    return np.polyval(pc, x)


# ====================================================================== 音源

class StrikeNoise88(StrikeNoiseSource):
    """打弦の雑音(13 鍵と同じ形)。鍵ごとに、弦の励振と同じ (v / v_gain_ref)^γ を掛ける(雑音の全体に対する比を、強さによらず
    13 鍵と同じように保つため)。γ = 0 の鍵は 13 鍵と同じ。"""

    def __init__(self, fs, p, n_keys, lowest_midi, rms, vel_exp, v_ref):
        super().__init__(fs, p, n_keys, lowest_midi, rms)
        self.vel_exp = vel_exp
        self.v_gain_ref = v_ref

    def handle(self, ev):
        super().handle(ev)
        v = float(ev.data.get("velocity", 0.0)) if ev.kind == EventKind.HAMMER_STRIKE else 0.0
        if v > 0 and 0 <= ev.key_id < self.n_keys and self.vel_exp[ev.key_id] != 0.0:
            a = (v / self.v_gain_ref) ** self.vel_exp[ev.key_id]
            self.voices[-1][3] *= a          # 今足した雑音(super().handle が最後に足す)
            self.voices[-1][4] *= a


class Piano88Synth(UnisonSynth):
    """88 鍵(key_id 0 = A0 … 87 = C8)。使い方は UnisonSynth と同じ(handle / render / n_active)。"""

    def __init__(self, fs: float, params: Piano88Params):
        self._d0: dict[int, StringDesign] = {}
        super().__init__(fs, params)
        # 鍵ごとの出力の倍率(弦)と、打弦の雑音の倍率
        self.gain *= 10.0 ** (np.asarray(params.level_db_k) / 20.0)
        for i, src in enumerate(self.board_sources):
            if isinstance(src, StrikeNoiseSource):
                src = StrikeNoise88(self.fs, params.strike_noise, self.n_keys, params.wg.lowest_midi, self.ref_rms,
                                    params.vel_exp_k, params.v_gain_ref)
                self.board_sources[i] = src
                for k, g in enumerate(params.noise_db_k):
                    a = 10.0 ** (g / 20.0)
                    lo, hi = src.shapes[k]
                    src.shapes[k] = (lo * a, hi * a)
        # E2c: 音域ごとの雑音・機構音の倍率(0 dB の鍵は掛けない = E2b と同じ値のまま)
        off = params.noise_mech_offset_db_k or (0.0,) * self.n_keys
        for src in self.board_sources + self.body_sources:
            for k, g in enumerate(off):
                if g == 0.0:
                    continue
                a = 10.0 ** (g / 20.0)
                if isinstance(src, StrikeNoiseSource):
                    lo, hi = src.shapes[k]
                    src.shapes[k] = (lo * a, hi * a)
                elif isinstance(src, MechanismSource):
                    for key in [kk for kk in src.shapes if kk[1] == k]:
                        src.shapes[key] = src.shapes[key] * a

    # ---- 鍵ごとの値(UnisonSynth のフック)
    def _n_strings(self, k):
        return self.p.ns_k[k]

    def _hammer(self, k):
        return self.p.hK_k[k], self.p.hp_k[k], self.p.hmass_k[k]

    def _Z(self, k):
        return self.p.Z_k[k]

    def _alpha(self, k):
        return self.p.alpha_k[k]

    def _has_damper(self, k):
        return self.p.damper_k[k]

    def _strike_gain(self, k, v):
        g = self.p.vel_exp_k[k]
        return 1.0 if g == 0.0 else (max(v, 1e-6) / self.p.v_gain_ref) ** g

    def bridge_of(self, k):
        return self.p.G_k[k], self.p.Kb_k[k]

    def _design(self, k: int, j: int) -> StringDesign:
        """鍵 k の弦 j(13 鍵の _design と同じ作り。損失・FIR の次数・分散を合わせる倍音の上限が鍵ごと)。
        本数より後ろの枠(j ≥ ns)は計算しないので、弦 0 の設計を入れておく(配列の形をそろえるだけ)。"""
        if j >= self.p.ns_k[k]:
            return self._d0[k]
        texp = self.p.T60_exp_k[k] if self.p.T60_exp_k else self.p.wg.T60_exp
        wg = replace(self.p.wg, T60_1k=self.p.T60_1k_k[k], T60_exp=texp, fir_half=self.p.fir_half_k[k], disp_fit_hz=self.p.disp_fit_k[k])
        f1 = self.p.f1_table[k]
        shift = f1 * (2.0 ** (self.p.detune_k[k][j] / 1200.0) - 1.0)
        pol = Polarization("-", shift, 1.0, None, 1.0, 1.0)
        m = max(1, int(round(self.p.alpha_k[k] * self.fs / (f1 + shift))))
        for ms in range(wg.max_sections, -1, -1):
            d = design_string(self.fs, k, replace(wg, max_sections=ms), pol)
            if m < d.n_int - 1:
                if j == 0:
                    self._d0[k] = d
                return d
        raise ValueError(f"鍵 {k}: 分散なしでも打点が遅延線に収まらない")

    def _reference_rms(self) -> float:
        """音量の基準は 13 鍵と同じ(C4 を v_ref で打った 1 周期の RMS。UnisonSynth._reference_rms と同じ計算を 13 鍵の値で)。"""
        b = self.p.base13
        tmp = UnisonSynth(self.fs, replace(b, wg=replace(b.wg, n_keys=1), mech=MechanismParams(), master_gain_db=0.0,
                                           soundboard=SoundboardParams(), strike_noise=StrikeNoiseParams(),
                                           limiter=LimiterParams()), _calibrate=False)
        tmp.strike(0, b.v_ref)
        y = tmp.render(int(round(self.fs / b.f1_table[0])))
        return float(np.sqrt(np.mean(y.astype(float) ** 2)))
