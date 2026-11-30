"""A1: 導波管の弦(単一遅延ループ)。1 鍵 1 弦、13 本(C4〜C5)。仕様: spec/audio/waveguide_string.yaml。

1 本の弦のループ(1 周 = 弦を往復する時間 = 1/f0):

    励振 x ─(+)─────────────┬──> 出力 y ──> 差分 (y[n] − y[n−1]) ──> 音
             ↑               │
        ρ(ダンパー)          遅延線(整数 N サンプル)
             ↑               │
     Thiran 全域通過(端数) <─ 分散: 1 次全域通過 × K <─ 損失: 線形位相 FIR(65 タップ)

- 遅延線の長さ: 1 周の位相遅れの合計(N + FIR の遅れ + 分散 + Thiran)が第 1 倍音でちょうど 2π になるように
  N と端数 d を決める(_tune)。端数は 1 次 Thiran 全域通過 a = (1 − d)/(1 + d)(d を 0.5〜1.5 に置く)。
- 損失: 倍音 n の 1 周あたりの利得を g_n = 10^(−3·(n/f_n)/T60(f_n)) にしたい(1 秒に f_n/n 周するので
  T60 秒で −60 dB)。線形位相 FIR は全周波数で遅れが同じ(32 サンプル)なので、音高と B を乱さない。
  振幅特性 G(ω) = h0 + 2Σ h_k cos kω を、各倍音での「減衰率の相対誤差」が小さくなるよう最小二乗で決める。
- 分散(非調和性 B): 硬い弦は高い倍音ほど速く伝わる → 1 周の遅れが周波数とともに減ればよい。
  1 次全域通過 (a + z⁻¹)/(1 + a z⁻¹) は a < 0 で低い周波数ほど遅れが大きい。同じ a を K 段つなぎ、
  倍音の周波数 f_n = n f0 √(1 + B n²) とのずれ(セント)が最小になる K と a を探す。
- 励振: 弾く位置 β で折れた三角形の弦の形(初速 0)。弦の両端を固定とすると、ループを回る波は
  s(ξ) = ½ Σ b_n sin(2π n ξ), b_n = 2 sin(nπβ) / (n²π² β(1−β))(ξ = ループ上の位置 0〜1)。
  sin(nπβ) が「弾く位置のくし形」。フーリエ級数で作るので fs/2 を超える成分を含まない(折り返しなし)。
  これを最初の 1 周期だけループに足し込む(以後はループが勝手に回る)。
  1 周期の切れ目は ξ = 1/2(β を測る端と反対の端 = 駒の側。三角形の傾きが緩い側)に置く。
  なぜ: 分散ありでは 2 周目以降の波形が少しずつ崩れるので、1 周目の終わりと 2 周目の始まりの継ぎ目がずれ、
  その段が広帯域の余分な成分になる(大きさは切れ目での傾きに比例)。急な側 1/β で切ると、C4 の第 40 倍音付近で
  +19 dB の余分な成分が出て、明るさが音ごとに不規則になった(A1 の測定)。緩い側 1/(1−β) なら β/(1−β) 倍に減る。
  音側では β をナット側(鍵盤側)から測り、出力(駒)を反対の端とみなす(ハプシコードのジャックはナットの近く)。
- 出力: 駒に掛かる力は弦の傾き ∝ 速度の波なので、ループの信号(変位の波)を差分する。スペクトルは sin(nπβ)/n。
- damper_touch: ρ を ramp_s かけて 1 → ρ_d に下げる。ρ_d = 10^(−3/(f0·T60_d))(1 周に 1 回掛かるので T60_d で −60 dB)。
  damper_lift で ρ → 1 に戻す。起動時はダンパーが弦に乗っている(ρ = ρ_d)。
- pluck: その弦に励振を足すだけ(鳴っている振動とは重ね合わせ)。ふつうは damper_touch で消えたあとに来る。

A2: うなりと 2 段の減衰(spec の beating)。1 鍵に上のループを 2 本(V と H)持たせ、出力で混ぜる。
- 2 本の第 1 倍音を f1 ∓ beat/2 に置く(第 n 倍音の差 ≈ n·beat → 周期 ≈ 1/(n·beat))。H は B も少し変える。
- 低い周波数だけ 2 本の損失を変える(形 w(f) = 1 / (1 + (f/knee)^order)、高い倍音では 0):
  V: 減衰率 σ_V(f) = σ(f) + (ln 1000 / fast_T60)·w(f)(速く減る)
  H: T60_H(f) = T60(f)·(1 + (slow_T60_scale − 1)·w(f))(少し長い尾)
  高い倍音では 2 本の減衰が同じなので、うなりの深さが一定で全体の T60(f) は A1 と同じ。
- 出力 = (V + mix·H) / (1 + mix)。2 本とも同じ励振で弾く(始めは同位相 → 最初の 1 周期の RMS は A1 と同じ)。
- 音ごとのばらつき(beat, mix, B, fast_T60)は seed と MIDI 番号で決まる乱数(毎回同じ)。
- 実装: 2 本を独立な「弦」として同じカーネルで回す(鍵 k → 弦 2k, 2k+1)。重みは弦ごとの gain に入れる。
- 特定の倍音だけに 2 次共振器を足す方式は採らなかった。A0 の周期が低い倍音でほぼ 1/n で、2 本の導波管なら
  パラメータ 1 つ(beat)でその形が出る。共振器は倍音ごとに周波数・減衰・振幅が要り、2 段の減衰も別に作る必要がある。

A3: 弾き始めの音と高い倍音(spec の attack と decay.T60_hf_*)。
- 励振を「くし形 × 積分器」のフィルタで作る(_excitation_modal)。非調和な倍音にも狙いの強さが入る。
  三角形に鋭いパルス(2.5 kHz より上で 6 dB/オクターブ明るい成分、10 kHz で低域通過)を足す。
- こすれ音: 帯域通過の雑音の短い音。既定は (b) 弦の中(積分して励振に足す)。(a) 弦の外(カーネルの dry)も選べる。
- 6 kHz より上の倍音の T60 を少し長くする(参照音の測定。13.5 kHz で 1.25 倍)。
- 奇数番目の鍵の極性を反転する(同じサンプルで和音を弾いたときに立ち上がりの山が重なるのを防ぐ)。

A4: 機構音(src/audio/mechanism.py。spec の mechanism)。物理の接触イベントで鳴らし、body_sources から
  響板に通す。4' の弦(FourFootRank。spec の four_foot。human_v1 で既定にした)。
A5: 響板(src/audio/soundboard.py。spec の soundboard)。全鍵の出力の和に、共鳴 6 個の
  縦続フィルタを 1 回かける。弦以外の音源(A4 の機構音)は body_sources から同じ入口に足す。

合成のループは numba(_render_kernel)。handle() は状態の数値を書き換えるだけ(コールバックの中で配列を作らない)。
フィルタの設計(scipy)は起動時に 1 回だけ。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from numba import njit
from scipy.optimize import minimize_scalar
from scipy.signal import butter, lfilter, sosfilt

from src.audio.limiter import Limiter, LimiterParams
from src.audio.mechanism import MechanismParams, MechanismSource, MechSound
from src.audio.soundboard import Soundboard, SoundboardParams
from src.events.types import Event, EventKind
from src.physics.key import PROJECT_ROOT
from src.physics.units import load_spec

WAVEGUIDE_SPEC = PROJECT_ROOT / "spec" / "audio" / "waveguide_string.yaml"
BUF_LEN = 4096     # 遅延線のリング長(2 のべき乗。& で折り返す)。C4 を 192 kHz でも 734 サンプルなので余裕がある
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def midi_name(m: int) -> str:
    return f"{NOTE_NAMES[m % 12]}{m // 12 - 1}"


@dataclass(frozen=True)
class WaveguideParams:
    a4: float
    lowest_midi: int
    n_keys: int
    B_ref: float
    B_f_ref: float
    B_exp: float
    dispersion: bool
    max_sections: int
    disp_fit_hz: float
    T60_1k: float
    T60_exp: float
    fir_half: int
    max_loop_gain: float
    beta: float
    rms: float
    max_harmonic_hz: float
    damper_T60: float
    damper_ramp: float
    silent_rel: float
    # A2: うなり(spec の beating。説明は冒頭)
    beat_enabled: bool = False
    beat_hz: tuple[float, float] = (0.12, 0.30)
    beat_mix: float = 0.35
    mix_spread: float = 0.25
    B_spread: float = 0.3
    fast_T60: float = 2.5
    fast_T60_spread: float = 0.4
    slow_T60_scale: float = 1.3
    fast_knee: float = 600.0
    fast_order: float = 4.0
    seed: int = 2026
    mix_scale: float = 1.0        # 聞き比べ用(弱め/強め)。mix に掛ける。spec には書かない
    # A3: 弾き始め(spec の attack。説明は _excitation_modal)
    exc_method: str = "fourier"   # "fourier" = A1/A2 の三角形(フーリエ級数)/ "modal" = A3 のフィルタで作る励振
    leak_coef: float = 0.25       # 積分器の漏れの周波数(f0 に対する比)
    pulse_cross_hz: float = 0.0   # 鋭いパルスが三角形と同じ強さになる周波数(0 = パルスなし)
    pulse_lp_hz: float = 0.0      # パルスの上の端(2 次の低域通過。0 = なし)
    noise_mode: str = "off"       # こすれ音: "off" / "out"(a: 弦の外で出力に足す)/ "in"(b: 弦の中に入れる)
    noise_level: float = 0.0       # こすれ音の包絡のピークの RMS(rms_coef に対する比)
    noise_lo_hz: float = 1000.0
    noise_hi_hz: float = 12000.0
    noise_rise_s: float = 0.001
    noise_decay_s: float = 0.015  # 包絡の時定数(振幅が 1/e になる時間)
    noise_seed: int = 3
    alternate_polarity: bool = False   # A3: 奇数番目の鍵の出力の極性を反転する(下の design_string の説明)
    soundboard: SoundboardParams = SoundboardParams()   # A5: 響板(src/audio/soundboard.py)
    mech: MechanismParams = MechanismParams()          # A4: 機構音(src/audio/mechanism.py)
    four_ft_db: float | None = None   # 4' の弦の音量(8' に対する dB)。None = 4' なし(既定)。下の FourFootRank
    four_ft_fir_half: int = 16        # 4' の弦の損失フィルタの半分の次数(下の FourFootRank の説明)
    # 音色調整ツール(tools/tone_tuner.py)用。spec には書かない。既定値では音は変わらない
    four_ft_beta: float | None = None  # 4' の弦の弾く位置(None = 8' と同じ beta)
    four_ft_T60_scale: float = 1.0     # 4' の弦の T60 の倍率(T60_1k と低い倍音の fast_T60 に掛ける)
    low_partial_db: float = 0.0        # 8' の低い倍音(第 1〜3)の強さ。励振に低域シェルフ(下の _low_shelf)をかける
    T60_hf_knee: float = 0.0      # A3: これより上の倍音の T60 を (f/knee)^hf_exp 倍にする(0 = 補正なし = A1/A2)
    T60_hf_exp: float = 0.0
    # K1: 出力の全体の音量とリミッター(ピアノの PA6 と同じ作り)。既定は 0 dB・無効 = K1 の前の音のまま。
    #   load_waveguide_params(k1=True)(= 演奏の既定。src/audio/synths.py の load_synth_params)で spec の output を使う。音色は変えない
    master_gain_db: float = 0.0
    limiter: LimiterParams = LimiterParams()
    # E1b: 61 鍵(F1〜F6)へ広げる規則(spec/audio/harpsichord61.yaml、src/audio/harpsichord61.py)。
    #   既定はすべて無効 = 13 鍵の音・ピアノの弦のまま。ref_lo_midi〜ref_hi_midi(MIDI)の鍵は今の値のまま、外側の鍵だけを
    #   「範囲の端の鍵との周波数の比 r」(pitch_ratio)で変える。
    ref_lo_midi: int | None = None
    ref_hi_midi: int | None = None
    T60_max: float = 0.0               # T60(f) の上限 [s](0 = なし)。低い倍音の T60 の法則が長くなりすぎないように
    bass_fast_T60_exp: float = 0.0     # 範囲より低い鍵: V の fast_T60 × r^(−この値)(低音ほど 2 段目までが長い)
    beat_follow_pitch: bool = False    # 範囲の外: うなりの周波数 × r(2 本のずれをセントで一定にする)
    fir_follow_pitch: bool = False     # 範囲の外: 損失 FIR の半分の次数 ÷ r(1 周期に対する長さをそろえる)
    polarity_by_midi: bool = False     # A3 の極性の交代を「鍵の番号」でなく MIDI 番号の偶奇で決める(C4 = 偶数 = 13 鍵と同じ)

    def pitch_ratio(self, key: int) -> float:
        """E1b: 鍵の周波数 ÷ 範囲の端の鍵の周波数(範囲の中、または範囲なしなら 1)。平均律の比。"""
        m = self.lowest_midi + key
        if self.ref_lo_midi is not None and m < self.ref_lo_midi:
            return 2.0 ** ((m - self.ref_lo_midi) / 12.0)
        if self.ref_hi_midi is not None and m > self.ref_hi_midi:
            return 2.0 ** ((m - self.ref_hi_midi) / 12.0)
        return 1.0

    def fir_half_for(self, key: int) -> int:
        """E1b: 鍵の損失 FIR の半分の次数。範囲の外では周期に比例(低音は長く、高音は短く。高音は 1 周期に収めるため)。"""
        r = self.pitch_ratio(key)
        if not self.fir_follow_pitch or r == 1.0:
            return self.fir_half
        return max(4, int(round(self.fir_half / r)))

    @property
    def damper_release(self) -> float:
        """damper_touch から音が消えるまでの目安 [s](H5 の押下ごとの切り分けで使う)。"""
        return self.damper_T60 + self.damper_ramp

    def f0(self, key: int) -> float:
        return self.a4 * 2.0 ** ((self.lowest_midi + key - 69) / 12.0)

    def B(self, f0: float) -> float:
        return self.B_ref * (f0 / self.B_f_ref) ** self.B_exp

    def T60(self, f: np.ndarray | float):
        f = np.asarray(f)
        T = self.T60_1k * (f / 1000.0) ** (-self.T60_exp)
        if self.T60_hf_knee > 0 and self.T60_hf_exp != 0:
            T = T * np.maximum(f / self.T60_hf_knee, 1.0) ** self.T60_hf_exp   # A3: 高い倍音の補正(spec の decay)
        if self.T60_max > 0:
            T = np.minimum(T, self.T60_max)   # E1b: 上限(13 鍵の C4〜C5 の倍音は 15.6 s 以下なので効かない)
        return T


def load_waveguide_params(path: str | Path = WAVEGUIDE_SPEC, k1: bool = False,
                          **override) -> tuple[WaveguideParams, list[str]]:
    """override で一部を差し替える(聞き比べ用: beta=0.08, dispersion=False など)。
    k1=True で K1 の出力(spec の output: 全体の音量 + リミッター。ピアノと聞こえの大きさをそろえる)を使う。
    既定(False)は K1 の前の出力のまま(テスト・評価・音色調整ツールの値を変えないため)。"""
    si, assumed = load_spec(path)
    pt, ih, dc, pl, dm, vo = si["pitch"], si["inharmonicity"], si["decay"], si["pluck"], si["damper"], si["voice"]
    p = WaveguideParams(
        a4=pt["a4"], lowest_midi=int(pt["lowest_midi"]), n_keys=int(pt["keys"]),
        B_ref=ih["B_ref"], B_f_ref=ih["f_ref"], B_exp=ih["exponent"], dispersion=bool(ih["dispersion_enabled"]),
        max_sections=int(ih["max_sections"]), disp_fit_hz=ih["fit_up_to"],
        T60_1k=dc["T60_at_1khz"], T60_exp=dc["exponent"], fir_half=int(dc["loss_fir_half_order"]),
        max_loop_gain=dc["max_loop_gain"],
        beta=pl["beta"], rms=pl["rms"], max_harmonic_hz=pl["max_harmonic"], low_partial_db=pl.get("low_partials", 0.0),
        damper_T60=dm["T60"], damper_ramp=dm["ramp"], silent_rel=vo["silent_rel"])
    bt = si.get("beating")
    if bt is not None:
        p = replace(p, beat_enabled=bool(bt["enabled"]), beat_hz=tuple(bt["beat"]), beat_mix=bt["mix"],
                    mix_spread=bt["mix_spread"], B_spread=bt["B_spread"], fast_T60=bt["fast_T60"],
                    fast_T60_spread=bt["fast_T60_spread"], slow_T60_scale=bt["slow_T60_scale"], fast_knee=bt["fast_knee"],
                    fast_order=bt["fast_knee_order"], seed=int(bt["seed"]))
    if "T60_hf_knee" in dc:
        p = replace(p, T60_hf_knee=dc["T60_hf_knee"], T60_hf_exp=dc["T60_hf_exponent"])
    at = si.get("attack")
    if at is not None:
        sc = at["scrape"]
        mode = str(override.get("noise_mode", sc["mode"]))
        nz = sc.get(mode, sc["in"])        # 方式ごとの値(off のときは使わない)
        p = replace(p, exc_method=str(at["method"]), leak_coef=at["leak"], pulse_cross_hz=at["pulse_cross"],
                    pulse_lp_hz=at["pulse_lowpass"], noise_mode=mode, noise_level=nz["level"],
                    noise_lo_hz=nz["band_low"], noise_hi_hz=nz["band_high"], noise_rise_s=nz["rise"],
                    noise_decay_s=nz["decay"], noise_seed=int(sc["seed"]),
                    alternate_polarity=bool(at["alternate_polarity"]))
    sb = si.get("soundboard")
    if sb is not None:
        r = sb["resonances"]
        p = replace(p, soundboard=SoundboardParams(enabled=bool(sb["enabled"]), freqs_hz=tuple(r["freqs"]),
                                                   q=tuple(r["q"]), gains_db=tuple(r["gains"]),
                                                   output_gain_db=sb["output_gain"]))
    mc = si.get("mechanism")
    if mc is not None:
        snd = []
        for name, d in mc["sounds"].items():
            snd.append((name, MechSound(level_db=d["level"], speed_dependent=bool(d["speed_dependent"]),
                                        contact_s=d["contact"], modes_hz=tuple(d["modes"]), T60_s=tuple(d["T60"]),
                                        amps_db=tuple(d["amps"]), noise_db=d["noise"], noise_lo_hz=d["noise_low"],
                                        noise_hi_hz=d["noise_high"], noise_decay_s=d["noise_decay"])))
        p = replace(p, mech=MechanismParams(enabled=bool(mc["enabled"]), ref_speed=mc["ref_speed"],
                                            speed_exp=mc["speed_exponent"], max_gain=mc["max_gain"],
                                            key_spread=mc["key_spread"], seed=int(mc["seed"]),
                                            ir_len_s=mc["shape_length"], sounds=tuple(snd)))
    ff = si.get("four_foot")
    if ff is not None:
        p = replace(p, four_ft_fir_half=int(ff["loss_fir_half_order"]), four_ft_beta=ff.get("beta"),
                    four_ft_T60_scale=ff.get("T60_scale", 1.0))
        if ff["enabled"]:
            p = replace(p, four_ft_db=ff["level"])
    out = si.get("output")
    if k1 and out is not None:
        from src.audio.piano_unison import limiter_params   # ピアノと同じ読み方(上限・先読み・戻り)
        p = replace(p, master_gain_db=float(out["master_gain"]), limiter=limiter_params(out.get("limiter")))
    return replace(p, **override), assumed


# ====================================================================== 設計(起動時に 1 回。numpy / scipy)

def allpass1_phase(w: np.ndarray, a: float) -> np.ndarray:
    """1 次全域通過 (a + z⁻¹)/(1 + a z⁻¹) の位相の遅れ [rad](w = rad/サンプル)。DC での遅れ (1−a)/(1+a) サンプル。"""
    return w - 2.0 * np.arctan2(a * np.sin(w), 1.0 + a * np.cos(w))


def thiran1_coef(d: float) -> float:
    """1 次 Thiran(最大平坦な群遅延)の係数。d サンプルの遅れ(低い周波数で)。"""
    return (1.0 - d) / (1.0 + d)


@dataclass
class StringDesign:
    """1 本の弦の設計結果(報告用の値も持つ)。"""
    key: int
    name: str
    f0: float                 # 目標の基本周波数 [Hz](平均律)
    B: float                  # 目標の B(分散なしなら 0 を目標に使う)
    fs: float
    n_int: int                # 遅延線の整数部
    d_frac: float             # Thiran の遅れ(サンプル)
    thiran_a: float
    fir: np.ndarray           # 損失 FIR のタップ(2·half+1 本、対称)
    ap_a: float               # 分散の 1 次全域通過の係数
    ap_k: int                 # 段数(0 = 分散なし)
    rho_damped: float         # ダンパーが乗っているときの 1 周あたりの利得
    exc: np.ndarray           # 励振(ループに足す変位の波。A2: 1 周期ぶん、A3: 数十 ms)
    gain: float               # 出力の倍率(最初の 1 周期の RMS = rms_coef)
    loop_len: float           # 第 1 倍音での 1 周の遅れ [サンプル] = fs / f_1
    partial_n: np.ndarray     # 報告用: 倍音番号
    partial_f: np.ndarray     # 実際にループが鳴らす倍音の周波数 [Hz]
    partial_f_target: np.ndarray
    partial_T60: np.ndarray   # 設計上の T60 [s](フィルタの応答から)
    partial_T60_target: np.ndarray
    max_gain: float           # 全周波数での損失 FIR の最大利得(< 1 なら安定)
    dry: np.ndarray = field(default_factory=lambda: np.zeros(0))   # A3: 弦の外で出力に足す音(出力の単位)
    weight: float = 1.0       # A2: 出力の重み(V = 1/(1+mix), H = mix/(1+mix))。gain に掛け込み済み
    pol: str = "-"            # A2: "V" / "H" / "-"(A1 の 1 本)
    shift_hz: float = 0.0     # A2: 第 1 倍音を目標からずらした量 [Hz]


@dataclass(frozen=True)
class Polarization:
    """A2: 1 本の導波管の、A1 からの変更点。"""
    pol: str
    shift_hz: float          # 第 1 倍音のずれ [Hz]
    B_scale: float           # B の倍率
    extra_T60: float | None  # 低い周波数に足す損失の T60 [s](None = 足さない)
    slow_scale: float        # 低い周波数の T60 の倍率(1 = A1 のまま)
    weight: float            # 出力の重み


def polarizations(key: int, p: WaveguideParams) -> list[Polarization]:
    """鍵ごとの導波管の一覧。うなりなしなら A1 と同じ 1 本。ばらつきは seed と MIDI 番号で決まる(毎回同じ)。"""
    if not p.beat_enabled:
        return [Polarization("-", 0.0, 1.0, None, 1.0, 1.0)]
    rng = np.random.default_rng([p.seed, p.lowest_midi + key])
    beat = math.exp(rng.uniform(math.log(p.beat_hz[0]), math.log(p.beat_hz[1])))
    mix = p.beat_mix * p.mix_scale * rng.uniform(1 - p.mix_spread, 1 + p.mix_spread)
    b_scale = 1.0 + rng.uniform(-p.B_spread, p.B_spread)
    fast = p.fast_T60 * math.exp(rng.uniform(-1, 1) * math.log1p(p.fast_T60_spread))
    r = p.pitch_ratio(key)          # E1b: 範囲の外の鍵だけ(範囲の中・既定では 1。乱数の引き方は変えない)
    if r != 1.0:
        if p.beat_follow_pitch:
            beat *= r
        if r < 1.0 and p.bass_fast_T60_exp:
            fast *= r ** (-p.bass_fast_T60_exp)
    return [Polarization("V", -beat / 2, 1.0, fast, 1.0, 1.0 / (1 + mix)),
            Polarization("H", +beat / 2, b_scale, None, p.slow_T60_scale, mix / (1 + mix))]


def _loop_phase(w, n_int, half, ap_a, ap_k, th_a):
    """1 周の位相の遅れ [rad](損失 FIR は線形位相なので half·w)。"""
    ph = w * (n_int + half) + allpass1_phase(w, th_a)
    if ap_k:
        ph = ph + ap_k * allpass1_phase(w, ap_a)
    return ph


def _tune(fs, f1, half, ap_a, ap_k):
    """第 1 倍音 f1 で 1 周の位相がちょうど 2π になる (n_int, d)。d は 0.5〜1.5 に置く(Thiran の精度がよい範囲)。"""
    w1 = 2 * math.pi * f1 / fs
    rest = 2 * math.pi / w1 - half - (ap_k * allpass1_phase(np.array(w1), ap_a) / w1 if ap_k else 0.0)
    n_int = int(math.floor(rest - 0.5))
    d = rest - n_int
    # Thiran の位相遅れは低い周波数で d に近いが、ぴったりではない → ニュートン法で合わせる
    for _ in range(20):
        ph = _loop_phase(np.array(w1), n_int, half, ap_a, ap_k, thiran1_coef(d))
        err = float(ph) - 2 * math.pi
        if abs(err) < 1e-13:
            break
        dd = 1e-6
        ph2 = _loop_phase(np.array(w1), n_int, half, ap_a, ap_k, thiran1_coef(d + dd))
        d -= err / ((float(ph2) - float(ph)) / dd)
    return n_int, d


def _partials(fs, n, n_int, half, ap_a, ap_k, th_a, f_guess):
    """ループの固有振動数: 1 周の位相 = 2πn となる周波数(ニュートン法、全倍音を同時に)。"""
    w = 2 * math.pi * np.asarray(f_guess, float) / fs
    target = 2 * math.pi * n
    for _ in range(30):
        ph = _loop_phase(w, n_int, half, ap_a, ap_k, th_a)
        dw = 1e-7
        slope = (_loop_phase(w + dw, n_int, half, ap_a, ap_k, th_a) - ph) / dw
        step = (ph - target) / slope
        w = np.clip(w - step, 1e-6, math.pi - 1e-6)
        if np.max(np.abs(step)) < 1e-12:
            break
    return w * fs / (2 * math.pi)


def _design_dispersion(fs, f0, B, half, p: WaveguideParams):
    """分散の (a, K)。fit_up_to_hz までの倍音で、目標の倍音周波数とのずれ(セント)の二乗平均が最小のもの。"""
    n = np.arange(1, int(min(p.disp_fit_hz, 0.45 * fs) // f0) + 1)
    f_t = n * f0 * np.sqrt(1 + B * n * n)

    def cost(a, k):
        n_int, d = _tune(fs, f_t[0], half, a, k)
        if n_int < 1:
            return 1e9
        f = _partials(fs, n, n_int, half, a, k, thiran1_coef(d), f_t)
        return float(np.mean((1200 * np.log2(f / f_t)) ** 2))

    best = (cost(0.0, 0), 0.0, 0)
    for k in range(1, p.max_sections + 1):
        r = minimize_scalar(lambda a: cost(a, k), bounds=(-0.95, 0.0), method="bounded",
                            options={"xatol": 1e-6})
        if r.fun < best[0] * 0.98:   # ほぼ同じなら段数の少ない方(2% 以上よくならなければ増やさない)
            best = (r.fun, float(r.x), k)
    return best[1], best[2]


def _design_loss_fir(fs, f_part, n_part, half, p: WaveguideParams, T60_fn=None):
    """線形位相 FIR(2·half+1 タップ)。各倍音で 1 周の利得 g_n を目標にする。

    誤差の重み: 利得 ≈ 1 なので減衰率 ∝ (1 − G)。(G − g)/(1 − g) は「減衰率の相対誤差」= T60 の相対誤差にほぼ等しい。
    """
    T60 = (T60_fn or p.T60)(f_part)
    g = 10.0 ** (-3.0 * (n_part / f_part) / T60)       # 1 周の時間 = n/f_n 秒
    w = 2 * math.pi * f_part / fs
    A = np.hstack([np.ones((len(w), 1))] + [2 * np.cos(k * w)[:, None] for k in range(1, half + 1)])
    wt = 1.0 / (1.0 - g)
    c, *_ = np.linalg.lstsq(A * wt[:, None], g * wt, rcond=None)
    # 安定の確認: 全周波数(細かい格子)で利得が max_loop_gain を超えないこと。超えたら全体を縮める
    wg = np.linspace(0, math.pi, 8193)
    Gg = c[0] + 2 * sum(c[k] * np.cos(k * wg) for k in range(1, half + 1))
    gmax = float(np.max(np.abs(Gg)))
    if gmax > p.max_loop_gain:
        c = c * (p.max_loop_gain / gmax)
        gmax = p.max_loop_gain
    taps = np.concatenate([c[:0:-1], c])               # h_{-half..half}: 対称(線形位相、遅れ half サンプル)
    G = c[0] + 2 * sum(c[k] * np.cos(k * w) for k in range(1, half + 1))
    T60_design = 3.0 * (n_part / f_part) / -np.log10(np.maximum(G, 1e-12))
    return taps, T60_design, T60, gmax


def _excitation(fs, f0, beta, p: WaveguideParams):
    """弾く位置 β の三角形(初速 0)から、ループを 1 周する変位の波を 1 周期ぶん作る。"""
    period = fs / f0
    n_len = int(round(period))
    nh = int(min(p.max_harmonic_hz, 0.95 * fs / 2) // f0)
    n = np.arange(1, nh + 1)
    b = 2 * np.sin(n * math.pi * beta) / (n * n * math.pi ** 2 * beta * (1 - beta))   # 弦の形のフーリエ係数
    b = b * (-1.0) ** n   # ξ を半周ずらす(sin(2πn(ξ + 1/2)) = (−1)^n sin(2πnξ))。切れ目を緩い側の端に置くため(上の説明)
    t = np.arange(n_len)
    s = 0.5 * (b[:, None] * np.sin(2 * math.pi * n[:, None] * t[None, :] / period)).sum(axis=0)
    return s


def _excitation_modal(fs, f0, beta, p: WaveguideParams):
    """A3: 弾く位置のくし形 × 漏れのある積分器 2 段 を、インパルスに掛けて作る励振(数 ms〜数十 ms の波形)。

    なぜ: A2 の励振(_excitation)は「整数倍の倍音 n·f0」のフーリエ級数を 1 周期だけ足す。弦のループは非調和
      (f_n = n f0 √(1 + B n²))なので、高い倍音ほど励振の周波数とずれる(C4 の第 35 倍音で約 f0/2)。
      1 周期だけの励振のスペクトルは隣の倍音の係数の補間になり、くし形の符号の交代で打ち消し合う
      → 第 30〜40 倍音より上がほとんど鳴らなかった(A3 の診断。C4 で 10 kHz 以上が参照音より 13 dB 低い)。
    ここでは励振を「連続なスペクトル D(f) を持つフィルタ」で作る。ループの固有振動は、自分の周波数 f_n で
      D(f_n) を受け取るので、非調和でも各倍音に狙いどおりの強さが入る。
      D(f) = |1 − e^{−j2πf·βT}| · |I(f)|²,  I = 1 / (1 − r z⁻¹)(T = 1/f0)
      くし形: 弾く位置 β で弦を押すと、反対向きの 2 つの波が βT ずれてループを回る(|sin(πfβT)|)。
      積分器 2 段: f ≫ f_leak で 1/f²(三角形の変位 b_n ∝ sin(nπβ)/n² と同じ傾き)。
      漏れ r = exp(−2π·leak·f0/fs): 直流で発散させないため。第 1 倍音の強さは 1/(1 + leak²) 倍(0.25 で −0.3 dB)。
    鋭いパルス(pulse_cross_hz > 0): 同じくし形 × 積分器 1 段 × 低域通過 P を、三角形に足す。
      D(f) = |comb| · |I| · |I + κ P|,  κ = fs / (2π f_x)(f_x = pulse_cross_hz で |I| = κ)。
      f_x より上では変位が 1/f(出力では平ら)になり、低域通過 P(pulse_lp_hz)より上で再び下がる。
      I(位相 −90°)と κP(0°)は直交して足されるので、f_x で打ち消し合わない(+3 dB で滑らかにつながる)。
      意味づけ: 爪が弦を離す瞬間の角の鋭さ・弦の局所的な速い動きを、まとめて「三角形より明るい成分」として表す
      パラメトリックな近似(物理の導出ではない。値は参照音のスペクトルに合わせる)。
    """
    M = max(1, int(round(beta * fs / f0)))           # くし形の遅れ βT [サンプル]
    r = math.exp(-2 * math.pi * p.leak_coef * f0 / fs)
    n_len = int(math.ceil(math.log(1e-7) / math.log(r))) + M + 2   # 2 段の積分の尾が 1e-7 程度になるまで
    c = np.zeros(n_len)
    c[0], c[M] = 1.0, -1.0
    ci = lfilter([1.0], [1.0, -r], c)                 # くし形 × I
    x = lfilter([1.0], [1.0, -r], ci)                 # くし形 × I²(三角形)
    if p.pulse_cross_hz > 0:
        kappa = fs / (2 * math.pi * p.pulse_cross_hz)
        pulse = ci
        if 0 < p.pulse_lp_hz < 0.45 * fs:
            pulse = sosfilt(butter(2, p.pulse_lp_hz, "low", fs=fs, output="sos"), ci)
        x = x + kappa * pulse
    return x


def _scrape_noise(fs, key, p: WaveguideParams):
    """A3: こすれ音(出力の単位)。帯域通過した白色雑音 × 包絡(立ち上がり rise、時定数 decay の指数減衰)。

    雑音は鍵ごとに固定(seed と鍵の番号)。毎回同じ音になるが、コールバックの中で乱数を作らずに済む。
    包絡のピークでの RMS = noise_level · rms_coef。
    """
    n = int(math.ceil((p.noise_rise_s + 9.2 * p.noise_decay_s) * fs))   # 包絡が 1e-4 になるまで
    rng = np.random.default_rng([p.noise_seed, p.lowest_midi + key])
    hi = min(p.noise_hi_hz, 0.45 * fs)
    w = sosfilt(butter(2, [p.noise_lo_hz, hi], "bandpass", fs=fs, output="sos"), rng.standard_normal(n + 2048))[2048:]
    w /= np.sqrt(np.mean(w ** 2))
    t = np.arange(n) / fs
    nr = max(1, int(p.noise_rise_s * fs))
    env = np.exp(-np.maximum(t - p.noise_rise_s, 0.0) / p.noise_decay_s)
    env[:nr] = 0.5 - 0.5 * np.cos(np.pi * np.arange(nr) / nr)
    return w * env * p.noise_level * p.rms


def _periodize(x, period):
    """x を周期 period(サンプル、整数に丸める)で畳む = 調和なループが 1 周目に持つ波形の近似。"""
    n = int(round(period))
    out = np.zeros(n)
    for i in range(0, len(x), n):
        seg = x[i:i + n]
        out[:len(seg)] += seg
    return out


def design_string(fs: float, key: int, p: WaveguideParams, pol: Polarization | None = None) -> StringDesign:
    pol = pol or Polarization("-", 0.0, 1.0, None, 1.0, 1.0)
    f0 = p.f0(key)
    B0 = p.B(f0) if p.dispersion else 0.0
    B = B0 * pol.B_scale
    # A2: 第 1 倍音を、A1 の第 1 倍音 f0·√(1+B0) から shift_hz ずらす(B を変えた H でも基準は同じ)
    f0 = (f0 * math.sqrt(1 + B0) + pol.shift_hz) / math.sqrt(1 + B)
    half = p.fir_half_for(key)      # E1b: 範囲の外では周期に比例(既定は p.fir_half のまま)
    nmax = int(0.5 * fs // f0)
    n = np.arange(1, nmax + 1)
    if p.dispersion:
        ap_a, ap_k = _design_dispersion(fs, f0, B, half, p)
    else:
        ap_a, ap_k = 0.0, 0
    f_t = n * f0 * np.sqrt(1 + B * n * n)
    n_int, d = _tune(fs, f_t[0], half, ap_a, ap_k)
    th_a = thiran1_coef(d)
    f_real = _partials(fs, n, n_int, half, ap_a, ap_k, th_a, f_t)
    keep = f_real < 0.5 * fs * 0.999
    n, f_real, f_t = n[keep], f_real[keep], f_t[keep]
    T60_fn = None
    if pol.extra_T60 is not None or pol.slow_scale != 1.0:
        def T60_fn(f, _x=pol.extra_T60, _k=pol.slow_scale):
            f = np.asarray(f)
            w = 1.0 / (1.0 + (f / p.fast_knee) ** p.fast_order)    # 低い周波数だけ 1 に近い
            T = p.T60(f) * (1.0 + (_k - 1.0) * w)
            if _x is None:
                return T
            return 6.907755 / (6.907755 / T + (6.907755 / _x) * w)
    fir, T60_d, T60_t, gmax = _design_loss_fir(fs, f_real, n, half, p, T60_fn)
    if p.exc_method == "modal":
        exc = _excitation_modal(fs, f0, p.beta, p)
        per = _periodize(exc, fs / f0)     # 最初の 1 周期に近い形(調和とみなして周期で畳む)。音量の基準に使う
    else:
        exc = _excitation(fs, f0, p.beta, p)
        per = exc
    dexc = np.diff(per, prepend=per[-1])
    g0 = p.rms / float(np.sqrt(np.mean(dexc ** 2)))     # 鍵全体の出力の倍率(重みを掛ける前)
    parity = (p.lowest_midi + key) if p.polarity_by_midi else key   # E1b: 61 鍵では MIDI の偶奇(C4〜C5 は 13 鍵と同じ符号)
    sign = -1.0 if (p.alternate_polarity and parity % 2) else 1.0
    gain = g0 * pol.weight * sign
    dry = np.zeros(0)
    if p.noise_mode != "off" and p.noise_level > 0:
        nz = _scrape_noise(fs, key, p)
        if p.noise_mode == "out":
            # (a) 弦の外: 出力に直接足す。1 鍵の 1 本目の導波管にだけ持たせる(鍵で 1 回だけ鳴る)
            if pol.pol in ("-", "V"):
                dry = nz * sign
        elif p.noise_mode == "in":
            # (b) 弦の中: 出力の差分と倍率を戻した形(積分 / g0)でループに足す。ループを通らなければ
            #   出力 Σ weight·g0·diff(x) = nz になる量。実際はループの共振で倍音の位置が強まり、倍音の T60 で残る
            x_in = np.cumsum(nz) / g0
            m = max(len(exc), len(x_in))
            exc = np.pad(exc, (0, m - len(exc))) + np.pad(x_in, (0, m - len(x_in)))
            exc = _fade_tail(exc, fs)   # C2: 積分の残り(直流)を、急に切らずに 0 へ下げる(_fade_tail の説明)
        else:
            raise ValueError(f"noise_mode {p.noise_mode!r}")
    if p.low_partial_db != 0.0:
        # 低い倍音だけの強さの調整(音色調整ツール用)。g0 を決めた後にかけるので、高い倍音の大きさは変わらない
        exc = _low_shelf(exc, fs, LOW_SHELF_N * f0, p.low_partial_db)
    rho_d = 10.0 ** (-3.0 / (f0 * p.damper_T60))
    return StringDesign(key=key, name=midi_name(p.lowest_midi + key), f0=f0, B=B, fs=fs, n_int=n_int, d_frac=d,
                        thiran_a=th_a, fir=fir, ap_a=ap_a, ap_k=ap_k, rho_damped=rho_d, exc=exc, gain=gain,
                        loop_len=fs / f_t[0], partial_n=n, partial_f=f_real, partial_f_target=f_t,
                        partial_T60=T60_d, partial_T60_target=T60_t, max_gain=gmax,
                        weight=pol.weight, pol=pol.pol, shift_hz=pol.shift_hz, dry=dry)


LOW_SHELF_N = 3.5     # 境目 = 第 3.5 倍音(第 1〜3 倍音にほぼ全部、第 5 倍音より上はほぼ 0)
EXC_FADE_S = 0.1      # C2: 励振の終わりに足すフェードの長さ [s](下の _fade_tail)。assumed: 試した長さと残る音の大きさ
                      #   (tests/test_events_h5.py の 100 打鍵、ダンパーが止めたあとの最大値): 0.03 s 1.8e-4 / 0.05 s 1.3e-4 /
                      #   0.08 s 8.7e-5 / 0.1 s 7.2e-5 / 0.15 s 4.9e-5(長さにほぼ反比例)。判定 1e-4(−80 dBFS)に余裕がある 0.1 s。
                      #   長くすると連打(H5 の周期 0.61 s)で次の弾き始めと重なる
EXC_FADE_MIN = 1e-9   # 終わりの値がこれより小さければ段差なし(フェードを足さない)


def _fade_tail(x, fs):
    """C2: 励振が 0 でない値で終わるとき、その値から 0 へ半コサインでなめらかに下げる部分を後ろに足す。

    なぜ: こすれ音を弦の中に入れる形(noise_mode "in")は雑音の積分(cumsum)を足すので、雑音が消えたあとも
      積分の残り(直流)が一定の値で続き、励振の終わりで急に 0 になる。ループに入る値の段差は、出力(差分)では
      1 サンプルのパルスになり、発音の約 0.46 s 後の小さな音(C4 の 4' で弾いた直後のピークの −17 dB)になっていた。
      8' は、その後の低い倍音の調整(_low_shelf、50 ms の 0 を足してからフィルタ)で段差が丸められていたが、
      16 次のフィルタの揺れが小さく残っていた(約 1.2e-4)。そこで 8'・4' とも、雑音の積分を足した直後(_low_shelf の前)に呼ぶ。
    前の部分は変えない(後ろに足すだけ)。残る音は直流を抜く速さで決まり、フェードの長さにほぼ反比例する(EXC_FADE_S の説明)。
    終わりの値が EXC_FADE_MIN 未満(段差なし)ならそのまま返す。ピアノの弦(noise_mode "off")は通らない。
    """
    if len(x) == 0 or abs(x[-1]) < EXC_FADE_MIN:
        return x
    n = max(2, int(round(EXC_FADE_S * fs)))
    w = 0.5 + 0.5 * np.cos(np.pi * np.arange(1, n + 1) / n)   # 1 → 0(最後のサンプルで 0)
    return np.concatenate([x, x[-1] * w])


def _low_shelf(x, fs, fc, gain_db):
    """低い倍音だけの強さを変える: g·LP(x) + HP(x)。LP・HP は Linkwitz-Riley(8 次バターワースを 2 回 = 16 次)。

    LR の低域と高域は位相がそろっていて、和は全域通過(振幅 1)になる。だから通過域はちょうど g 倍、阻止域は 1 倍で、
    境目も急(第 3 倍音 = 0.86 fc でほぼ g、第 4 倍音 = 1.14 fc でほぼ 1)。因果的なのでリアルタイムでも同じ形で使える。
    試した別案: 2 次のシェルフ(RBJ)は傾きが緩すぎた(−3 dB で第 3 倍音 −1.9 dB)。位相 0 の前後がけ(sosfiltfilt)は、
    鋭い立ち上がりの前に出る部分を切ると高い倍音まで ±1〜3 dB の誤差が出た。
    ループは線形なので、励振にかけると倍音の初めの大きさに倍率が掛かる(全域通過の位相は弾き始めの形を少し変えるだけ)。
    """
    lo = butter(8, fc, btype="low", fs=fs, output="sos")
    hi = butter(8, fc, btype="high", fs=fs, output="sos")
    xp = np.pad(x, (0, int(0.05 * fs)))      # 励振は短い(数十 ms)ので、フィルタの尾が切れないよう 50 ms 足す
    return 10 ** (gain_db / 20) * sosfilt(lo, sosfilt(lo, xp)) + sosfilt(hi, sosfilt(hi, xp))


def design_key(fs: float, key: int, p: WaveguideParams) -> list[StringDesign]:
    """1 鍵の導波管(A1: 1 本、A2: V と H の 2 本)。"""
    return [design_string(fs, key, p, q) for q in polarizations(key, p)]


# ====================================================================== 合成(numba)

@njit(cache=True)
def _render_kernel(out, n, active, buf, wpos, n_int, fir, n_fir, ap_a, ap_k, ap_z, th_a, th_z,
                   rho, rho_target, rho_step, exc, exc_len, exc_pos, gain, yprev, env, env_decay, silent,
                   dry, dry_len, dry_pos):
    mask = buf.shape[1] - 1
    for s in range(active.shape[0]):
        if not active[s]:
            continue
        for i in range(n):
            # 損失 FIR: 遅延線の n_int + k サンプル前を重みづけして足す(FIR を遅延線のタップとして実装)
            base = wpos[s] - n_int[s]
            u = 0.0
            for k in range(n_fir[s]):
                u += fir[s, k] * buf[s, (base - k) & mask]
            # 分散: 1 次全域通過 × K(1 状態の形: v = x − a·z, y = a·v + z, z ← v)
            a = ap_a[s]
            for j in range(ap_k[s]):
                v = u - a * ap_z[s, j]
                u = a * v + ap_z[s, j]
                ap_z[s, j] = v
            # 端数: Thiran 1 次全域通過
            v = u - th_a[s] * th_z[s]
            u = th_a[s] * v + th_z[s]
            th_z[s] = v
            # ダンパー: 1 周あたりの利得 ρ を目標へ直線で近づける(段にするとクリック音になる)
            r = rho[s]
            if r < rho_target[s]:
                r = min(r + rho_step[s], rho_target[s])
            elif r > rho_target[s]:
                r = max(r - rho_step[s], rho_target[s])
            rho[s] = r
            y = r * u
            p = exc_pos[s]
            if p >= 0:
                y += exc[s, p]
                p += 1
                exc_pos[s] = p if p < exc_len[s] else -1
            buf[s, wpos[s] & mask] = y
            wpos[s] += 1
            o = (y - yprev[s]) * gain[s]   # 差分 = 速度の波(駒に掛かる力 ∝ 弦の傾き)
            yprev[s] = y
            q = dry_pos[s]
            if q >= 0:                     # A3 (a): 弦の外のこすれ音(ループを通らない)
                o += dry[s, q]
                q += 1
                dry_pos[s] = q if q < dry_len[s] else -1
            out[i] += o
            e = abs(o)
            env[s] = e if e > env[s] * env_decay else env[s] * env_decay
        if env[s] < silent[s] and exc_pos[s] < 0 and dry_pos[s] < 0:
            active[s] = False   # 十分小さくなった弦は計算を止める(遅延線の中身は −100 dB 以下なので残してよい)


class WaveguideSynth:
    """ほかの音源と同じ使い方(handle / render / n_active)。key_id k → 鍵 k(C4 + k 半音)の導波管(A1: 1 本、A2: 2 本)。"""

    def __init__(self, fs: float, params: WaveguideParams):
        self.fs = float(fs)
        self.p = params
        per_key = [design_key(self.fs, k, params) for k in range(params.n_keys)]
        self.n_per_key = len(per_key[0])
        self.designs = [d for ds in per_key for d in ds]       # 弦 s = 鍵 s // n_per_key
        S = len(self.designs)
        nf = max(len(d.fir) for d in self.designs)
        ne = max(len(d.exc) for d in self.designs)
        kmax = max(1, max(d.ap_k for d in self.designs))
        if max(d.n_int + nf for d in self.designs) >= BUF_LEN:
            raise ValueError("遅延線が BUF_LEN に収まらない(fs が高すぎる)")
        self.active = np.zeros(S, np.bool_)
        self.buf = np.zeros((S, BUF_LEN))
        self.wpos = np.zeros(S, np.int64)
        self.n_int = np.array([d.n_int for d in self.designs], np.int64)
        self.fir = np.zeros((S, nf))
        self.n_fir = np.array([len(d.fir) for d in self.designs], np.int64)
        self.ap_a = np.array([d.ap_a for d in self.designs])
        self.ap_k = np.array([d.ap_k for d in self.designs], np.int64)
        self.ap_z = np.zeros((S, kmax))
        self.th_a = np.array([d.thiran_a for d in self.designs])
        self.th_z = np.zeros(S)
        self.rho_d = np.array([d.rho_damped for d in self.designs])
        self.rho = self.rho_d.copy()          # 起動時はダンパーが弦に乗っている
        self.rho_target = self.rho_d.copy()
        self.rho_step = (1.0 - self.rho_d) / max(1.0, params.damper_ramp * self.fs)
        self.exc = np.zeros((S, ne))
        self.exc_len = np.array([len(d.exc) for d in self.designs], np.int64)
        self.exc_pos = np.full(S, -1, np.int64)
        nd = max(1, max(len(d.dry) for d in self.designs))
        self.dry = np.zeros((S, nd))
        self.dry_len = np.array([len(d.dry) for d in self.designs], np.int64)
        self.dry_pos = np.full(S, -1, np.int64)
        self.gain = np.array([d.gain for d in self.designs])
        self.yprev = np.zeros(S)
        self.env = np.zeros(S)
        self.env_decay = math.exp(-1.0 / (0.02 * self.fs))   # 包絡の追従(時定数 20 ms)
        self.silent = np.array([params.rms * params.silent_rel * d.weight for d in self.designs])
        for s, d in enumerate(self.designs):
            self.fir[s, :len(d.fir)] = d.fir
            self.exc[s, :len(d.exc)] = d.exc
            self.dry[s, :len(d.dry)] = d.dry
        self._out = np.zeros(4096)
        # A5: 響板。入口は 1 本のバッファ(弦の出力の和)。弦以外の音源(A4 の機構音)は body_sources に足すと、
        #   render() の中で同じバッファに足されてから響板を通る。音源は render_into(buf: np.ndarray) を持つこと
        self.soundboard = Soundboard(self.fs, params.soundboard)
        self.body_sources: list = []
        # A4: 機構音。イベントは handle() から body_sources のうち handle を持つものにも渡す
        if params.mech.enabled:
            self.body_sources.append(MechanismSource(self.fs, params.mech, params.n_keys, params.lowest_midi, params.rms))
        # 4' の弦(試作。既定では作らない)
        if params.four_ft_db is not None:
            self.body_sources.append(FourFootRank(self.fs, params))
        # K1: 全体の音量とリミッター(既定は 1 倍・無効 = 何もしない)
        self.master = 10.0 ** (params.master_gain_db / 20.0)
        self.limiter = Limiter(self.fs, params.limiter)
        self.render(16)   # numba のコンパイル(初回だけ)をここで済ませる。コールバックの中でコンパイルさせない
        self.limiter.reset_stats()

    # ------------------------------------------------------------------ イベント(状態を書き換えるだけ)
    def handle(self, ev: Event) -> None:
        for src in self.body_sources:
            h = getattr(src, "handle", None)
            if h is not None:
                h(ev)
        k = ev.key_id
        if not 0 <= k < self.p.n_keys:
            return
        for s in range(k * self.n_per_key, (k + 1) * self.n_per_key):   # 1 鍵の導波管すべてに同じ操作
            if ev.kind == EventKind.PLUCK:
                self.exc_pos[s] = 0
                if self.dry_len[s] > 0:
                    self.dry_pos[s] = 0
                self.active[s] = True
                self.env[s] = 1.0
            elif ev.kind == EventKind.DAMPER_TOUCH:
                self.rho_target[s] = self.rho_d[s]
            elif ev.kind == EventKind.DAMPER_LIFT:
                self.rho_target[s] = 1.0

    @property
    def n_active(self) -> int:
        """鳴っている鍵の数(導波管の本数ではない)。"""
        return int(self.active.reshape(self.p.n_keys, self.n_per_key).any(axis=1).sum())

    def render(self, n: int) -> np.ndarray:
        if len(self._out) < n:
            self._out = np.zeros(n)
        out = self._out[:n]
        out[:] = 0.0
        _render_kernel(out, n, self.active, self.buf, self.wpos, self.n_int, self.fir, self.n_fir, self.ap_a,
                       self.ap_k, self.ap_z, self.th_a, self.th_z, self.rho, self.rho_target, self.rho_step,
                       self.exc, self.exc_len, self.exc_pos, self.gain, self.yprev, self.env, self.env_decay,
                       self.silent, self.dry, self.dry_len, self.dry_pos)
        for src in self.body_sources:
            src.render_into(out)
        self.soundboard.process(out)
        if self.master != 1.0:
            out *= self.master             # K1: 全体の音量(ピアノと聞こえの大きさをそろえる)
        self.limiter.process(out)          # K1: 上限を超える瞬間だけ下げる(ピアノと同じ。無効なら何もしない)
        return np.clip(out, -1.0, 1.0).astype(np.float32)


class FourFootRank:
    """4' の弦(1 オクターブ上)の列。8' と同じイベントで鳴る(1 鍵に 4' の弦 1 本。A2 と同じく 2 偏波の導波管 2 本)。

    中身は 1 オクターブ上の音高で作った WaveguideSynth(響板・機構音・4' なし)。T60 と B は A0 の法則
    (spec の decay・inharmonicity)をその音高で使う。弾く位置 β・励振・こすれ音・うなりの作り方は 8' と同じ(assumed)。
    音量は pluck.rms を 10^(four_ft_db/20) 倍にする。出力は 8' と同じバッファに足され、響板を通る。
    損失フィルタは短くする(four_ft_fir_half、8' は 32): C6 の 1 周期は約 46 サンプルで、65 タップの FIR(遅れ 32)と
    分散の全域通過で遅延線がほぼ残らず、損失の設計が破綻した(T60 が 4 s のはずが 0.02 s)。16 なら A#5〜C6 も T60 が合う。
    """

    def __init__(self, fs: float, p8: WaveguideParams):
        p4 = replace(p8, lowest_midi=p8.lowest_midi + 12, rms=p8.rms * 10 ** (p8.four_ft_db / 20),
                     fir_half=min(p8.fir_half, p8.four_ft_fir_half),
                     beta=p8.four_ft_beta if p8.four_ft_beta is not None else p8.beta,
                     T60_1k=p8.T60_1k * p8.four_ft_T60_scale, fast_T60=p8.fast_T60 * p8.four_ft_T60_scale,
                     low_partial_db=0.0,
                     soundboard=SoundboardParams(), mech=MechanismParams(), four_ft_db=None,
                     master_gain_db=0.0, limiter=LimiterParams(),   # 全体の音量・リミッターは 8' の側で 1 回だけ
                     # E1b: 今のままにする範囲も 1 オクターブ上へ(13 鍵の 4' = MIDI 72〜84 が今の値のまま)
                     ref_lo_midi=None if p8.ref_lo_midi is None else p8.ref_lo_midi + 12,
                     ref_hi_midi=None if p8.ref_hi_midi is None else p8.ref_hi_midi + 12)
        self.syn = WaveguideSynth(fs, p4)

    def handle(self, ev: Event) -> None:
        self.syn.handle(ev)

    def render_into(self, buf: np.ndarray) -> None:
        buf += self.syn.render(len(buf))


def render_offline(events: list[Event], fs: float, duration: float, params: WaveguideParams) -> np.ndarray:
    """イベントを t_sim のフレームに正確に置いて合成する(テスト・評価用)。"""
    syn = WaveguideSynth(fs, params)
    total = int(round(duration * fs))
    out = np.zeros(total, np.float32)
    pos = 0
    for ev in sorted(events, key=lambda e: e.t_sim):
        at = min(total, max(pos, int(round(ev.t_sim * fs))))
        while at > pos:
            m = min(4096, at - pos)
            out[pos:pos + m] = syn.render(m)
            pos += m
        syn.handle(ev)
    while total > pos:
        m = min(4096, total - pos)
        out[pos:pos + m] = syn.render(m)
        pos += m
    return out
