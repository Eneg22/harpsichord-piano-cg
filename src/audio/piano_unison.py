"""ピアノの音(13 鍵 C4〜C5、1 音 3 本の弦 + 駒 + 響板 + 打弦の雑音 + 機構音)。仕様: spec/audio/piano.yaml。
段階: PA1(1 音 1 弦のハンマーと弦)→ PA2(1 音 3 本の弦 + 駒)→ PA3(響板)→ PA4(打弦の雑音 src/audio/piano_noise.py と
響板を通る機構音。どちらも board_sources から響板の入口に入る)。演奏の既定の音色は、この上に src/audio/piano_preset.py が
人間の決めた値(piano_human_v1)を当てはめる。
C2: PA1 の音源(src/audio/piano.py)を消し、ここで使う PianoWGParams・NEWTON_ITERS と、1 本の弦のループの説明をここへ移した
(PA1 の音源・PA2〜PA3 の音・P6 の仮の音 src/audio/piano_temp.py は Git の履歴に残る)。

1 本の弦(PA1 から移した説明。ループ・ハンマーの力の入れ方・解き方は PA1 と同じ):
  弦のループ(1 周 = 弦を往復する時間 P = fs/f1 サンプル)。ループの信号は弦の変位の波 [m]:
      書き込み(pos 0)= 打点(アグラフへ向かう波)── M = α·P サンプル(遅延だけ)── pos M = 打点(駒へ向かう波)
        ── 遅延線の残り ── 損失 FIR・分散・Thiran・ダンパー(まとめて駒の側に置く)──> pos 0 に戻る
    アグラフ(pos M/2)と駒での反射(変位の波の符号が −1)は、往復で 2 回なのでループでは省いている。そのため
    pos 0〜M/2 はそのままアグラフへ向かう波、pos M/2〜P は「−1 倍した」駒へ向かう波(と、駒からの戻り)を表す。
    打点での弦の変位 y_H = (打点に入ってくる 2 つの波の和) + C(n)(下の説明)。
    損失と分散を駒の側にまとめるのは導波管の標準の近似(打点からアグラフまでの短い区間は遅延だけ)。そのため M < 遅延線の整数部 が必要。

  ハンマーの力 F を弦に入れる: 打点から両側へ速度の波 F/(2Z) が出る(Z = √(T·μ) は弦の特性インピーダンス)。
    変位の波では、その積分 C(n) = Σ F·dt/(2Z) が両側の波に足される: s[0] += C(n)、駒へ向かう波 += C(n) → ループでは s[M] −= C(n)。
    (サンプルごとに、pos 0 に来た値に +C、pos M に来た値に −C を足す。やり取りが終わると C は一定。一定の C が pos 0〜M に
     残っている間は足し続け、終わってから pos 0〜M−1 の値から C を引いて C = 0 にする = 以後は何も足さない場合と同じ)

  やり取りの解き方(遅れのないループ): 同じサンプルの中で F が y_H を変え、y_H が F を変える。
    ハンマー: v(n) = v(n−1) − dt·F(n)/M_H、η(n) = η(n−1) + dt·v(n)(半陰的オイラー)
    弦:       y_H(n) = y⁻_in + y⁺_in + C(n) = Y0(n) + dt/(2Z)·F(n)
              (入ってくる波: 駒の側から戻った y(pos 0、C を足す前)と、アグラフで反射した −s[M](C を引く前)。
               出ていく波は y_out = y_in + C なので、打点の変位 = 片方の出ていく波 + もう片方の入ってくる波。
               「出ていく波 2 つの和」にすると C を 2 回数え、弦が 2 倍柔らかく見える(最初の試作の誤り。力が約半分になった))
    → 圧縮 δ = η − y_H = a − b·F、a = η(n−1) + dt·v(n−1) − Y0(n)、b = dt²/M_H + dt/(2Z)
    → F = K·δ^p を代入して、δ の 1 変数の式 g(δ) = δ + b·K·δ^p − a = 0(a > 0 のときだけ。a ≤ 0 なら離れていて F = 0)。
    g は δ > 0 で単調増加・下に凸(p > 1)なので根は 1 つ。上の端 min(a, (a/(bK))^(1/p))(どちらも g ≥ 0)から
    ニュートン法を始めると、根へ単調に近づく(行き過ぎない)。数回で 1e-12 の精度。
    なぜこの解き方か: 1 サンプル遅らせる方法(Chaigne & Askenfelt Part I の式 (17)〜(20) と同じ考え方)は、フェルトの硬さ K·δ^(p−1)
    が大きい強打で、1 サンプルの間に力が行き過ぎて振動しうる(陽的なばねの k·dt²/m の条件と同じ種類)。ニュートン法で同じサンプルの中を
    解けば、F と y_H の関係は毎サンプル厳密に満たされ(陰的)、強打でも安定(報告の「安定性」)。計算は 1 サンプルに数回の pow だけ。
  やり取りの終わり: ハンマーが弦から離れ(F = 0)、かつ離れていく向き(v < 0)に動いてから watch_periods 周期たったら終える
    (その間に弦が戻ってきて再び当たれば、続けて扱う = 多重の接触)。打弦から max_contact_s たったら必ず終える(安全網)。
  鳴っている弦を打つとき: 弦はリセットしない。ハンマーは打点の今の変位 y_H の位置から初速 v で始める(動いている弦に当たる)。

  出力: pos M の値(打点から駒へ向かう波。ループは駒の側で遅延と損失だけなので、駒に届く波と同じ形で少し早い)の差分 = 速度の波。
    駒に掛かる力 ∝ Z × 速度の波 なので、出力 = string_out × Z × fs × 差分。強さによる大きさの違いは、そのまま出る(倍率を変えない)。

PA1 からの変更は 3 つ: (1) 1 音 3 本の弦(わずかに調律をずらす)、(2) 3 本が駒(ブリッジ)の共通の端でつながる、
(3) ハンマーが 3 本に同時に当たる。弦 1 本のループ(遅延線・損失 FIR・分散・Thiran・ダンパー・打点)は PA1 と同じ
(上の「1 本の弦」)。損失 FIR は「弦そのものの損失」だけにし、駒を通して失われる分は (2) が受け持つ。

(2) 駒(Weinreich 1977 の考え方。式は spec/audio/piano.yaml の bridge):
  駒の動きやすさ Y(ω) = G + iω/K_b。弦 j の駒へ向かう波 y⁺_j、駒の変位 y_b、戻る波 y⁻_j = y_b − y⁺_j(速度の式を時間で積分した形。
  Y は線形・時不変なので、変位の波にそのまま使える)。駒: y_b = Y ∗ ΣF_j、F_j = Z(2y⁺_j − y_b)(変位の単位の力)
    → y_b = 2ZY/(1 + NZY) ∗ Σy⁺_j(N = 3)
  ループの値との対応: PA1 のループは両端の反射(−1)を省いているので、駒に着く値 u_j = −y⁺_j、駒から戻った値 = y⁻_j = u_j + y_b。
  固い駒(Y = 0)なら u_j のまま = PA1 と同じ。
  駒の場所: 損失・分散のフィルタの後(ループの終わり = 打点に戻る直前)に置く。駒は本当は打点から (P−M)/2 サンプル先だが、
    3 本とも同じだけずれるだけで、弦の振動(倍音の周波数・減衰・つながり)は変わらない(線形な遅れは順番を入れ替えられる)。
  ディジタル化: Y(z) = [G(1+z⁻¹) + c(1−z⁻¹)]/(1+z⁻¹)、c = 2fs/K_b(双一次変換)。代入すると、y_b = H(z)·S、S = Σu_j、
    H(z) = −2Z·[(G+c) + (G−c)z⁻¹] / [D0 + D1 z⁻¹]、D0 = 1 + NZ(G+c)、D1 = 1 + NZ(G−c)
    → y_b[n] = −β0·S[n] − β1·S[n−1] − α1·y_b[n−1](β0 = 2Z(G+c)/D0、β1 = 2Z(G−c)/D0、α1 = D1/D0)
    極は z = −α1(|α1| < 1)で安定。S[n] は遅延線から読んだ値だけで決まるので、同じサンプルの中で解く必要はない(遅れのないループなし)。

(3) ハンマー(3 本に同時に当たる): ハンマーの位置 η(1 つ)、弦 j の打点の変位 y_Hj、弦 j とハンマーのすき間 gap_j(spec の
  string_gap、既定 0)。弦 j のフェルトの圧縮 δ_j = η − y_Hj − gap_j、力 F_j = K·δ_j^p(δ_j > 0 のとき)。
    ハンマー: v(n) = v(n−1) − dt·ΣF_j/M_H、η(n) = η(n−1) + dt·v(n)       (PA1 と同じ半陰的オイラー。M_H = 3 本ぶんの質量)
    弦 j:     y_Hj(n) = Y0_j(n) + dt/(2Z)·F_j(n)                           (PA1 と同じ。Y0_j = 入ってくる 2 つの波 + 今までの C_j)
  同じサンプルの中で解く(PA1 と同じく陰的): η を未知数にすると、
    h(η) = η − η_pred + (dt²/M_H)·Σ F_j(η) = 0、η_pred = η(n−1) + dt·v(n−1)
    F_j(η) は「δ + (dt/2Z)·K·δ^p = η − Y0_j − gap_j」の根 δ から(上の「1 本の弦」と同じ解き方。_solve_delta3)。
    F_j(η) は η について増加・下に凸 → h も増加・下に凸。h'(η) = 1 + (dt²/M_H)·Σ dF_j/dη、dF_j/dη = Kpδ^(p−1) / (1 + (dt/2Z)·Kpδ^(p−1))。
    増加・下に凸の関数のニュートン法は、根の左から始めても 1 歩目で根の右に出て、そのあとは単調に近づく(行き過ぎない)。
    そこで「前のサンプルの力で動いた位置 η_pred − (dt²/M_H)·F(n−1)」から始め、内側の δ_j も前のサンプルの根から始める
    (始めた位置でどの弦にも触れていなければ、PA1 と同じ η_pred から確かめ直す)。PA1 と同じ η_pred の始め方では、13 鍵を同時に
    打ったときのコールバックの最大が実測 44〜46 %(上限 50 %)だった → この始め方で 34 %(解は 1e-12 の桁で同じ)。
    δ^(p−1) は p = 2.5 なら δ·√δ(pow より速い)。
  3 本のすき間・弦の状態がそろっていれば、1 本ずつは PA1(質量 M_H/3)と同じ動きになる。
  やり取りの終わり・多重の接触・鳴っている弦を打つときの扱いは PA1 と同じ(ハンマーは、いちばん近い弦の面から始める)。

出力: 3 本の pos M の値(駒へ向かう波)の和の差分(PA1 と同じ取り出し方)。駒に掛かる力 ΣF_j = Z(2Σy⁺ − N·y_b) のうち、
  y_b の項(Z·NZY 程度、約 −50 dB)と、打点から駒までの遅れ・フィルタ 1 回ぶんを省いた形(PA1 と同じく遅れを増やさないため)。
  3 本そろった振動は 3 倍、反対向きの振動は打ち消し合う(あとの段が小さく聞こえるのはこのため)。

計算を軽くする工夫: 鍵(3 本)の出力の包絡が十分に小さく(silent_rel)、ダンパーが 3 本とも触れていたら、3 本とも計算を止める。
  ダンパーが上がっていても −140 dB(silent_undamped_rel)を下回れば止める。止めた弦の状態は消さない(打ち直したら、そのまま続きから
  計算する → 切れ目・ぷつっという音が出ない)。損失 FIR の次数は PA1 の 32 → 8(spec の decay)。

PA3: 響板と胴(spec/audio/piano.yaml の soundboard)。13 鍵の弦の出力の和(駒の力の和)を 1 本の
  フィルタ(ハプシコード A5 と同じ src/audio/soundboard.py のピーキング形 2 次 IIR の縦続)に通す。弦の側には戻さない
  (駒の動き = PA2 の減衰とうなりはそのまま)。値の決め方は analysis/piano_pa3.py〔C1 で削除。Git の履歴に残る〕。
  入口: board_sources に入れた音源は、弦の出力と同じバッファに足してから響板に通す(PA4 の機構音・打弦の雑音)。
  body_sources は響板を通さずに足す入口(spec の mechanism.through_board が false のときの機構音。既定の spec では使わない)。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from numba import njit

from src.audio.limiter import Limiter, LimiterParams
from src.audio.mechanism import MechanismParams, MechanismSource, mech_params_from_spec
from src.audio.soundboard import Soundboard, SoundboardParams
from src.audio.piano_noise import StrikeNoiseParams, StrikeNoiseSource
from src.audio.waveguide import BUF_LEN, Polarization, StringDesign, WaveguideParams, design_string
from src.events.types import Event, EventKind
from src.physics.key import PROJECT_ROOT
from src.physics.units import load_spec

UNISON_SPEC = PROJECT_ROOT / "spec" / "audio" / "piano.yaml"
NEWTON_ITERS = 30    # ハンマーと弦のやり取りのニュートン法の反復の上限(C2: src/audio/piano.py から移した)


@dataclass(frozen=True)
class PianoWGParams(WaveguideParams):
    """鍵ごとの f0・B を表で持つ導波管の値(design_string は p.f0(key)・p.B(f0) を呼ぶ)。C2: src/audio/piano.py から移した。"""
    f0_table: tuple = ()      # 鍵ごとの f0(第 1 倍音 / √(1+B))[Hz]
    B_table: tuple = ()       # 鍵ごとの B

    def f0(self, key: int) -> float:
        return self.f0_table[key]

    def B(self, f0: float) -> float:
        # f0 は f0_table の値で呼ばれる → 一番近い鍵の B
        i = int(np.argmin(np.abs(np.asarray(self.f0_table) - f0)))
        return self.B_table[i]


@dataclass(frozen=True)
class UnisonParams:
    """音声プロセスへ渡す値(frozen dataclass = pickle できる)。"""
    wg: PianoWGParams
    f1_table: tuple = ()            # 鍵ごとの第 1 倍音の目標(3 本の平均)[Hz]
    n_strings: int = 3
    detune_cents: tuple = (0.0, 0.0, 0.0)   # 平均 0 にずらした値
    G: float = 5.7e-4               # 駒の実部 [s/kg](C4)
    K_b: float = 4.3e6              # 駒のばね [N/m](C4。0 または inf = ばねなし)
    G_exp: float = 0.0              # 鍵ごと: G·(f1/f1_C4)^G_exp(spec の bridge.conductance_pitch_exp)
    K_b_exp: float = 0.0
    T60_exp_pitch: float = 0.0      # 鍵ごと: 弦の T60_1k·(f1/f1_C4)^T60_exp_pitch(spec の decay.T60_pitch_exp)
    hammer_mass: float = 8.91e-3    # [kg](3 本ぶん)
    K: float = 4.5e9                # [N/m^p](1 本ぶん)
    p: float = 2.5
    alpha: float = 0.12
    gap: tuple = (0.0, 0.0, 0.0)    # [m]
    Z: float = 2.06
    watch_periods: float = 4.0
    max_contact: float = 0.03
    trace_s: float = 0.02
    string_out: float = 0.05
    v_ref: float = 2.0
    touch_ramp: float = 0.010
    lift_ramp: float = 0.002
    silent_undamped_rel: float = 1e-7
    master_gain_db: float = 0.0
    mech: MechanismParams = field(default_factory=MechanismParams)
    soundboard: SoundboardParams = field(default_factory=SoundboardParams)   # PA3(既定の無効 = PA2 の音)
    strike_noise: StrikeNoiseParams = field(default_factory=StrikeNoiseParams)   # PA4(既定の無効 = PA3 の音)
    mech_through_board: bool = False   # PA4: 機構音を響板に通す(spec の mechanism.through_board。False = 響板の後に足す)
    limiter: LimiterParams = field(default_factory=LimiterParams)   # PA6: 出力の最後のリミッター(既定の無効 = PA4 まで)

    @property
    def damper_release(self) -> float:
        return self.wg.damper_T60 + self.touch_ramp


def unison_key_tables(si: dict) -> tuple[list[float], list[float], list[float]]:
    """鍵ごとの第 1 倍音 f1(3 本の平均)・B・f0。PA1 の key_tables に、駒による音高のずれの補正(pitch.correction)を足したもの。"""
    pt, ih = si["pitch"], si["inharmonicity"]
    n, low, a4 = int(pt["keys"]), int(pt["lowest_midi"]), pt["a4"]
    mk, mc = list(pt["measured_keys"]), list(pt["measured_cents"])
    corr = list(pt.get("correction", [0.0] * len(mk)))
    cents = np.interp(np.arange(n), mk, np.asarray(mc) + np.asarray(corr))
    f_et = a4 * 2.0 ** ((low + np.arange(n) - 69) / 12.0)
    f1 = f_et * 2.0 ** (cents / 1200.0)
    B = ih["fit_B_C4"] * (f1 / f_et[0]) ** ih["fit_exponent"]
    for k, b in zip(mk, ih["measured_B"]):
        B[k] = b
    f0 = f1 / np.sqrt(1.0 + B)
    return [float(x) for x in f1], [float(x) for x in B], [float(x) for x in f0]


def soundboard_params(sb: dict | None) -> SoundboardParams:
    """spec の soundboard(PA3)→ SoundboardParams。なければ無効(= PA2 の音)。"""
    if not sb or not sb.get("enabled", False):
        return SoundboardParams()
    r = sb["resonances"]
    return SoundboardParams(enabled=True, freqs_hz=tuple(r["freqs"]), q=tuple(r["q"]), gains_db=tuple(r["gains"]),
                            output_gain_db=float(sb.get("output_gain", 0.0)), strength=float(sb.get("strength", 1.0)))


def strike_noise_params(sn: dict | None, v_ref: float) -> StrikeNoiseParams:
    """spec の strike_noise(PA4)→ StrikeNoiseParams。なければ無効(= PA3 の音)。"""
    if not sn or not sn.get("enabled", False):
        return StrikeNoiseParams()
    b = sn["bands"]
    return StrikeNoiseParams(enabled=True, bands_hz=tuple(b["centers"]), gains_db=tuple(b["gains"]), T60_s=tuple(b["T60"]),
                             attack_s=sn["attack"], hf_split_hz=sn["hf_split"], level_db=sn["level"], v_ref=v_ref,
                             speed_exp=sn["speed_exponent"], hf_extra_exp=sn["hf_extra_exponent"], max_gain=sn["max_gain"],
                             seed=int(sn["seed"]), length_s=sn["shape_length"])


def limiter_params(lm: dict | None) -> LimiterParams:
    """spec の output.limiter(PA6)→ LimiterParams(有効)。"""
    lm = lm or {}
    return LimiterParams(enabled=True, ceiling_db=float(lm.get("ceiling", -1.0)), lookahead_s=float(lm.get("lookahead", 0.001)),
                         release_s=float(lm.get("release", 0.2)))


def load_unison_params(path: str | Path = UNISON_SPEC, pa6: bool = False, **override) -> tuple[UnisonParams, list[str]]:
    """spec の値の音(1 音 3 本の弦 + 駒 + 響板 + 打弦の雑音 + 響板を通る機構音)。出力は PA4 の全体の音量 output.master_gain。
    pa6=True で PA6 の出力(全体の音量 output.pa6_master_gain + リミッター output.limiter)。音色は spec の値のまま
    (演奏の既定は、この上に src/audio/piano_preset.py が人間の決めた音色 piano_human_v1 を当てはめる)。
    C2: pa2・pa3(PA2・PA3 の音)を消した。"""
    si, assumed = load_spec(path)
    ih, dc, hm, st, dm, vo = si["inharmonicity"], si["decay"], si["hammer"], si["string"], si["damper"], si["voice"]
    un, br = si["unison"], si["bridge"]
    f1, B, f0 = unison_key_tables(si)
    pt = si["pitch"]
    wg = PianoWGParams(
        a4=pt["a4"], lowest_midi=int(pt["lowest_midi"]), n_keys=int(pt["keys"]), B_ref=B[0], B_f_ref=f0[0], B_exp=0.0,
        dispersion=True, max_sections=int(ih["max_sections"]), disp_fit_hz=ih["fit_up_to"],
        T60_1k=dc["T60_at_1khz"], T60_exp=dc["exponent"], fir_half=int(dc["loss_fir_half_order"]),
        max_loop_gain=dc["max_loop_gain"], beta=hm["contact_pos"], rms=1.0, max_harmonic_hz=20000.0,
        damper_T60=dm["T60"], damper_ramp=dm["touch_ramp"], silent_rel=vo["silent_rel"],
        T60_hf_knee=dc.get("hf_knee", 0.0), T60_hf_exp=dc.get("hf_exp", 0.0),
        f0_table=tuple(f0), B_table=tuple(B))
    ns = int(un["strings"])
    det = np.asarray(un["detune"], float)[:ns]
    det = det - det.mean()                               # 3 本の平均の音高 = 目標
    gap = tuple(float(x) for x in hm["string_gap"][:ns])
    mu = st["mass"] / st["length"]
    # 機構音: spec/audio/piano.yaml の mechanism(PA4。響板を通す)
    mc = si["mechanism"]
    mech = mech_params_from_spec(mc)
    p = UnisonParams(wg=wg, f1_table=tuple(f1), n_strings=ns, detune_cents=tuple(float(x) for x in det),
                     G=br["conductance"], K_b=br["stiffness"], G_exp=br.get("conductance_pitch_exp", 0.0),
                     K_b_exp=br.get("stiffness_pitch_exp", 0.0), T60_exp_pitch=dc.get("T60_pitch_exp", 0.0), hammer_mass=hm["mass"], K=hm["K"], p=hm["p"],
                     alpha=hm["contact_pos"], gap=gap, Z=math.sqrt(st["tension"] * mu), watch_periods=hm["watch_periods"],
                     max_contact=hm["max_contact"], trace_s=hm["trace"], string_out=si["output"]["string_out"],
                     v_ref=vo["ref_velocity"], touch_ramp=dm["touch_ramp"], lift_ramp=dm["lift_ramp"],
                     silent_undamped_rel=vo["silent_undamped_rel"], master_gain_db=float(si["output"]["master_gain"]),
                     mech=mech, soundboard=soundboard_params(si.get("soundboard")),
                     strike_noise=strike_noise_params(si.get("strike_noise"), vo["ref_velocity"]),
                     mech_through_board=bool(mc.get("through_board", False)))
    if pa6:
        p = replace(p, master_gain_db=float(si["output"]["pa6_master_gain"]),
                    limiter=limiter_params(si["output"].get("limiter")))
    return replace(p, **override), assumed


def bridge_coefs(fs: float, Z: float, G: float, K_b: float, N: int) -> tuple[float, float, float]:
    """駒の 1 次の IIR の係数 (β0, β1, α1)(冒頭の式)。K_b が 0 か inf ならばねなし(c = 0)。"""
    c = 0.0 if (K_b <= 0 or not math.isfinite(K_b)) else 2.0 * fs / K_b
    D0 = 1.0 + N * Z * (G + c)
    D1 = 1.0 + N * Z * (G - c)
    return 2 * Z * (G + c) / D0, 2 * Z * (G - c) / D0, D1 / D0


# ====================================================================== 合成(numba)

@njit(cache=True, inline="always")
def _pow_pm1(d, p):
    """δ^(p−1)。p = 2.5(既定)なら δ·√δ(pow より数倍速い。13 鍵を同時に打つと、ハンマーの計算で pow が 1 ブロックに
    数万回になり、コールバックの 70 % を超えた: PA2 で測った)。それ以外は pow。"""
    if p == 2.5:
        return d * math.sqrt(d)
    return d ** (p - 1.0)


@njit(cache=True)
def _solve_delta3(a, bK, p, d0):
    """g(δ) = δ + bK·δ^p − a = 0 の根(a > 0)。PA1 の _solve_delta と同じニュートン法で、pow を _pow_pm1 にしたもの。
    始める値: d0 > 0(前のサンプルの根)ならそこから、なければ PA1 と同じ上の端 min(a, (a/bK)^(1/p))。
    g は δ > 0 で増加・下に凸なので、根の左から始めても 1 歩目で根の右(δ > 0)に出て、そのあとは単調に近づく(行き過ぎない)。
    前のサンプルの根は今の根にごく近いので、多くは 1〜2 回で終わる(13 鍵同時のコールバックの最大を下げるため)。"""
    d = min(d0, a) if d0 > 0.0 else min(a, (a / bK) ** (1.0 / p))
    for _ in range(NEWTON_ITERS):
        dp1 = _pow_pm1(d, p)
        g = d + bK * dp1 * d - a
        dg = 1.0 + p * bK * dp1
        step = g / dg
        d -= step
        if d <= 0.0:
            d = 1e-300
        if abs(step) <= 1e-12 * d:
            break
    return d


@njit(cache=True)
def _render_unison(out, n, NS, active, buf, wpos, n_int, fir, n_fir, ap_a, ap_k, ap_z, th_a, th_z,
                   rho, rho_target, rho_step, rho_d, M, C, c_cnt, gap, be0_k, be1_k, al1_k, Sp, ybp,
                   gain, yprev, env, env_decay, silent, silent_u,
                   h_on, h_eta, h_v, h_t, h_quiet, h_watch, h_tmax, dt2_m_k, dt_m_k, hK_k, hp_k, cs_k, dt,
                   st_contact, st_fmax, st_ncontact, st_incontact, trace, trace_pos, u, yv, Fj, d_prev, F_prev, ns_k, hg_k):
    # E2b: ハンマーの値(硬さ hK・指数 hp・質量 dt2_m / dt_m)、弦の cs = dt/(2Z)、弦の本数 ns は鍵ごとの配列にした。
    #   13 鍵の音源は全鍵に同じ値を入れるので、計算は前と同じ(差 0)。鍵 k の弦は s = k·NS + j(j < ns_k[k])。NS は 1 鍵の枠の数
    mask = buf.shape[1] - 1
    for k in range(active.shape[0]):
        if not active[k]:
            continue
        s0 = k * NS
        ns = ns_k[k]
        hK, hp, cs = hK_k[k], hp_k[k], cs_k[k]
        dt2_m, dt_m = dt2_m_k[k], dt_m_k[k]
        hg = hg_k[k]          # E2b: 弦に入れる波の倍率(打弦ごと。13 鍵はいつも 1.0 = 掛けても同じ値)
        bK = cs * hK
        be0, be1, al1 = be0_k[k], be1_k[k], al1_k[k]
        for i in range(n):
            # ---- 3 本のループ(PA1 と同じ: 損失 FIR → 分散 → Thiran → ダンパー)。駒に着く値 u_j
            S = 0.0
            for j in range(ns):
                s = s0 + j
                base = wpos[s] - n_int[s]
                acc = 0.0
                for q in range(n_fir[s]):
                    acc += fir[s, q] * buf[s, (base - q) & mask]
                a = ap_a[s]
                for q in range(ap_k[s]):
                    v = acc - a * ap_z[s, q]
                    acc = a * v + ap_z[s, q]
                    ap_z[s, q] = v
                v = acc - th_a[s] * th_z[s]
                acc = th_a[s] * v + th_z[s]
                th_z[s] = v
                r = rho[s]
                if r < rho_target[s]:
                    r = min(r + rho_step[s], rho_target[s])
                elif r > rho_target[s]:
                    r = max(r - rho_step[s], rho_target[s])
                rho[s] = r
                u[j] = r * acc
                S += u[j]
            # ---- 駒: y_b = −β0·S − β1·S[n−1] − α1·y_b[n−1]、戻る波 = u_j + y_b
            yb = -be0 * S - be1 * Sp[k] - al1 * ybp[k]
            Sp[k] = S
            ybp[k] = yb
            # ---- ハンマー(冒頭の (3))
            if h_on[k]:
                for j in range(ns):
                    s = s0 + j
                    iM = (wpos[s] - M[s]) & mask
                    yv[j] = u[j] + yb - buf[s, iM] + C[s] + gap[s]     # Y0_j + gap_j
                eta_pred = h_eta[k] + dt * h_v[k]
                # 始める値: 前のサンプルの力で動いた位置(h は増加・下に凸なので、どこから始めても 1 歩目で根の右に出て、
                # そのあとは単調に近づく。PA1 のように η_pred から始めるより反復が少ない)
                eta = eta_pred - dt2_m * F_prev[k]
                Fs = 0.0
                for it in range(NEWTON_ITERS):
                    Fs = 0.0
                    dFs = 0.0
                    dmax = 0.0
                    for j in range(ns):
                        aj = eta - yv[j]
                        if aj > 0.0:
                            d = _solve_delta3(aj, bK, hp, d_prev[s0 + j])
                            d_prev[s0 + j] = d
                            dp = _pow_pm1(d, hp)
                            F = hK * dp * d
                            kp = hK * hp * dp
                            dFs += kp / (1.0 + cs * kp)
                            if d > dmax:
                                dmax = d
                        else:
                            F = 0.0
                            d_prev[s0 + j] = 0.0
                        Fj[j] = F
                        Fs += F
                    hval = eta - eta_pred + dt2_m * Fs
                    if Fs == 0.0:
                        if eta < eta_pred:
                            # 始めた位置ではどの弦にも触れていない → 本当に離れているかを η_pred で確かめる(PA1 と同じ始め方)
                            eta = eta_pred
                            continue
                        break
                    step = hval / (1.0 + dt2_m * dFs)
                    eta -= step
                    if abs(step) <= 1e-12 * dmax:      # 圧縮の 1e-12 倍まで(PA1 の内側の判定と同じ精度)
                        break
                h_v[k] -= dt_m * Fs
                h_eta[k] = eta_pred - dt2_m * Fs
                F_prev[k] = Fs
                for j in range(ns):
                    C[s0 + j] += Fj[j] * cs * hg
                h_t[k] += 1
                if Fs > 0.0:
                    st_contact[k] += 1
                    if Fs > st_fmax[k]:
                        st_fmax[k] = Fs
                    if not st_incontact[k]:
                        st_ncontact[k] += 1
                        st_incontact[k] = True
                    h_quiet[k] = 0
                else:
                    st_incontact[k] = False
                    if h_v[k] < 0.0:
                        h_quiet[k] += 1
                q = trace_pos[k]
                if q >= 0:
                    trace[k, q] = Fs
                    q += 1
                    trace_pos[k] = q if q < trace.shape[1] else -1
                if h_quiet[k] >= h_watch[k] or h_t[k] >= h_tmax[k]:
                    h_on[k] = False
                    h_quiet[k] = 0
            # ---- 書き込み(C を両側の波に足す: pos 0 に +C、pos M に −C)と出力
            o = 0.0
            for j in range(ns):
                s = s0 + j
                w = wpos[s] & mask
                iM = (wpos[s] - M[s]) & mask
                y = u[j] + yb
                c = C[s]
                if c != 0.0:
                    y += c
                    buf[s, iM] -= c
                buf[s, w] = y
                wpos[s] += 1
                o -= buf[s, iM]
                if c != 0.0 and not h_on[k]:
                    c_cnt[s] += 1
                    m = M[s]
                    if c_cnt[s] >= m:
                        # やり取りが終わってから m サンプル: pos 0〜m−1 の値はすべて同じ +C を持っている → 引いて C = 0(PA1 と同じ)
                        for q in range(m):
                            buf[s, (w - q) & mask] -= c
                        C[s] = 0.0
                        c_cnt[s] = 0
            e = (o - yprev[k]) * gain[k]
            yprev[k] = o
            out[i] += e
            ae = abs(e)
            env[k] = ae if ae > env[k] * env_decay else env[k] * env_decay
        # ---- 鳴り終わった鍵は計算しない(冒頭の説明)
        if not h_on[k]:
            quiet = True
            damped = True
            for j in range(ns):
                s = s0 + j
                if C[s] != 0.0:
                    quiet = False
                if rho_target[s] != rho_d[s] or rho[s] != rho_d[s]:
                    damped = False
            if quiet and ((env[k] < silent[k] and damped) or env[k] < silent_u[k]):
                active[k] = False


class UnisonSynth:
    """handle(ev) / render(n) / n_active(ほかの音源と同じ使い方)。key_id k → 鍵 k の 3 本の弦(弦 s = 3k + j)。"""

    def __init__(self, fs: float, params: UnisonParams, _calibrate: bool = True):
        self.fs = float(fs)
        self.p = params
        wg = params.wg
        NS = params.n_strings
        self.NS = NS
        self.n_keys = wg.n_keys
        self.n_per_key = NS
        # E2b: 鍵ごとの値を下の _n_strings・_hammer・_Z・_alpha・_has_damper から読む(13 鍵は params の 1 つの値。
        # 88 鍵の音源 src/audio/piano88.py が上書きする)。弦の本数が NS より少ない鍵の残りの枠は計算しない
        self.ns_k = np.array([self._n_strings(k) for k in range(self.n_keys)], np.int64)
        self.designs: list[StringDesign] = [self._design(k, j) for k in range(self.n_keys) for j in range(NS)]
        S = len(self.designs)
        nf = max(len(d.fir) for d in self.designs)
        kmax = max(1, max(d.ap_k for d in self.designs))
        if max(d.n_int + nf for d in self.designs) >= BUF_LEN:
            raise ValueError("遅延線が BUF_LEN に収まらない")
        self.M = np.array([max(1, int(round(self._alpha(s // NS) * d.loop_len))) for s, d in enumerate(self.designs)],
                          np.int64)
        bad = [(d.name, int(m), d.n_int) for d, m in zip(self.designs, self.M) if m >= d.n_int - 1]
        if bad:
            raise ValueError(f"打点が遅延線の整数部より遠い: {bad}")
        nk = self.n_keys
        self.active = np.zeros(nk, np.bool_)
        self.buf = np.zeros((S, BUF_LEN))
        self.wpos = np.zeros(S, np.int64)
        self.n_int = np.array([d.n_int for d in self.designs], np.int64)
        self.fir = np.zeros((S, nf))
        self.n_fir = np.array([len(d.fir) for d in self.designs], np.int64)
        for s, d in enumerate(self.designs):
            self.fir[s, :len(d.fir)] = d.fir
        self.ap_a = np.array([d.ap_a for d in self.designs])
        self.ap_k = np.array([d.ap_k for d in self.designs], np.int64)
        self.ap_z = np.zeros((S, kmax))
        self.th_a = np.array([d.thiran_a for d in self.designs])
        self.th_z = np.zeros(S)
        self.has_damper = np.array([self._has_damper(k) for k in range(self.n_keys)], np.bool_)
        # ダンパーのない鍵(E2b の高音)は、ダンパーが乗っているときの利得 = 1(いつも上がっているのと同じ)
        self.rho_d = np.array([d.rho_damped if self.has_damper[s // NS] else 1.0 for s, d in enumerate(self.designs)])
        self.rho = self.rho_d.copy()
        self.rho_target = self.rho_d.copy()
        self.touch_step = (1.0 - self.rho_d) / max(1.0, params.touch_ramp * self.fs)
        self.lift_step = (1.0 - self.rho_d) / max(1.0, params.lift_ramp * self.fs)
        self.rho_step = self.touch_step.copy()
        self.C = np.zeros(S)
        self.c_cnt = np.zeros(S, np.int64)
        self.gap = np.tile(np.asarray(params.gap, float), nk)
        # 駒(鍵ごと: G·r^G_exp、K_b·r^K_b_exp、r = f1/f1_C4)
        self.Z_k = np.array([self._Z(k) for k in range(nk)])
        co = [bridge_coefs(self.fs, self.Z_k[k], *self.bridge_of(k), int(self.ns_k[k])) for k in range(nk)]
        self.be0, self.be1, self.al1 = (np.array([c[i] for c in co]) for i in range(3))
        self.Sp = np.zeros(nk)
        self.ybp = np.zeros(nk)
        # 出力
        self.gain = np.array([params.string_out * self.Z_k[k] * self.fs for k in range(nk)])
        self.yprev = np.zeros(nk)
        self.env = np.zeros(nk)
        self.env_decay = math.exp(-1.0 / (0.02 * self.fs))
        # ハンマー(鍵ごとに 1 つ)
        dt = 1.0 / self.fs
        self.dt = dt
        self.h_on = np.zeros(nk, np.bool_)
        self.h_eta = np.zeros(nk)
        self.h_v = np.zeros(nk)
        self.h_t = np.zeros(nk, np.int64)
        self.h_quiet = np.zeros(nk, np.int64)
        self.h_watch = np.array([max(1, int(round(params.watch_periods * self.fs / f))) for f in params.f1_table], np.int64)
        self.h_tmax = np.full(nk, int(round(params.max_contact * self.fs)), np.int64)
        hm = [self._hammer(k) for k in range(nk)]          # (K, p, 質量) 鍵ごと
        self.hK_k = np.array([h[0] for h in hm])
        self.hp_k = np.array([h[1] for h in hm])
        self.dt2_m_k = np.array([dt * dt / h[2] for h in hm])
        self.dt_m_k = np.array([dt / h[2] for h in hm])
        self.cs_k = np.array([dt / (2.0 * z) for z in self.Z_k])
        self.st_contact = np.zeros(nk, np.int64)
        self.st_fmax = np.zeros(nk)
        self.st_ncontact = np.zeros(nk, np.int64)
        self.st_incontact = np.zeros(nk, np.bool_)
        self.trace = np.zeros((nk, max(1, int(round(params.trace_s * self.fs)))))
        self.trace_pos = np.full(nk, -1, np.int64)
        self._u = np.zeros(NS)
        self._yv = np.zeros(NS)
        self._Fj = np.zeros(NS)
        self.d_prev = np.zeros(nk * NS)     # 弦ごとの前のサンプルのフェルトの圧縮(ニュートン法の始める値)
        self.F_prev = np.zeros(nk)          # 鍵ごとの前のサンプルの力の和
        self.hg_k = np.ones(nk)             # E2b: 打弦ごとの、弦に入れる波の倍率(_strike_gain。13 鍵は 1)
        self._out = np.zeros(4096)
        self.silent = np.zeros(nk)
        self.silent_u = np.zeros(nk)
        self.master = 10.0 ** (params.master_gain_db / 20.0)
        self.ref_rms = self._reference_rms() if _calibrate else 1.0
        self.silent = np.full(nk, self.ref_rms * wg.silent_rel)
        self.silent_u = np.full(nk, self.ref_rms * params.silent_undamped_rel)
        # PA3: 響板(無効なら何もしない)。board_sources = 響板に通す音源(PA4: 打弦の雑音・機構音)、
        # body_sources = 響板の後に足す音源(spec の mechanism.through_board が false のときの機構音)
        self.soundboard = Soundboard(self.fs, params.soundboard)
        self.board_sources: list = []
        self.body_sources: list = []
        if params.strike_noise.enabled:
            self.board_sources.append(StrikeNoiseSource(self.fs, params.strike_noise, self.n_keys, wg.lowest_midi,
                                                        self.ref_rms))
        if params.mech.enabled:
            src = MechanismSource(self.fs, params.mech, self.n_keys, wg.lowest_midi, self.ref_rms)
            (self.board_sources if params.mech_through_board else self.body_sources).append(src)
        self.limiter = Limiter(self.fs, params.limiter)
        self.render(16)   # numba のコンパイル(キャッシュ済みならすぐ)
        self.limiter.reset_stats()

    # ---- E2b: 鍵ごとの値(13 鍵は params の 1 つの値。src/audio/piano88.py の Piano88Synth が上書きする)
    def _n_strings(self, k: int) -> int:
        return self.NS

    def _hammer(self, k: int) -> tuple[float, float, float]:
        return self.p.K, self.p.p, self.p.hammer_mass

    def _Z(self, k: int) -> float:
        return self.p.Z

    def _alpha(self, k: int) -> float:
        return self.p.alpha

    def _has_damper(self, k: int) -> bool:
        return True

    def _strike_gain(self, k: int, v: float) -> float:
        """打弦の速さ v で、弦に入れる波(力の積分 C)に掛ける倍率。13 鍵は 1(物理のハンマーと弦のまま)。"""
        return 1.0

    def ratio(self, k: int) -> float:
        return self.p.f1_table[k] / self.p.f1_table[0]

    def bridge_of(self, k: int) -> tuple[float, float]:
        r = self.ratio(k)
        return self.p.G * r ** self.p.G_exp, self.p.K_b * r ** self.p.K_b_exp

    def _design(self, k: int, j: int) -> StringDesign:
        """鍵 k の弦 j: 第 1 倍音を detune_cents[j] だけずらす(A2 の Polarization の shift_hz を使う)。
        打点が遅延線の整数部より短くなるよう、足りなければ分散の段数を減らす(PA1 の _design と同じ)。"""
        wg = replace(self.p.wg, T60_1k=self.p.wg.T60_1k * self.ratio(k) ** self.p.T60_exp_pitch)
        f1 = self.p.f1_table[k]
        shift = f1 * (2.0 ** (self.p.detune_cents[j] / 1200.0) - 1.0)
        pol = Polarization("-", shift, 1.0, None, 1.0, 1.0)
        m = max(1, int(round(self.p.alpha * self.fs / (f1 + shift))))
        for ms in range(wg.max_sections, -1, -1):
            d = design_string(self.fs, k, replace(wg, max_sections=ms), pol)
            if m < d.n_int - 1:
                return d
        raise ValueError(f"鍵 {k}: 分散なしでも打点が遅延線に収まらない")

    def _reference_rms(self) -> float:
        """C4 を v_ref で打ち、打弦から 1 周期の出力の RMS(PA1 と同じ。3 本の和なので PA1 の約 3 倍)。"""
        wg1 = replace(self.p.wg, n_keys=1)        # C4 の 1 鍵だけ設計する(13 鍵ぶんを設計し直すと起動が遅い)
        # 響板なしの弦の大きさを基準にする(止める判定・機構音の大きさを PA2 と同じにするため)
        tmp = UnisonSynth(self.fs, replace(self.p, wg=wg1, mech=MechanismParams(), master_gain_db=0.0,
                                           soundboard=SoundboardParams(), strike_noise=StrikeNoiseParams(),
                                           limiter=LimiterParams()),
                          _calibrate=False)
        tmp.strike(0, self.p.v_ref)
        y = tmp.render(int(round(self.fs / self.p.f1_table[0])))
        return float(np.sqrt(np.mean(y.astype(float) ** 2)))

    # ------------------------------------------------------------------ イベント
    def handle(self, ev: Event) -> None:
        for src in self.board_sources:
            src.handle(ev)
        for src in self.body_sources:
            src.handle(ev)
        k = ev.key_id
        if not 0 <= k < self.n_keys:
            return
        if ev.kind == EventKind.HAMMER_STRIKE:
            self._strike(k, float(ev.data.get("velocity", 0.0)))
            return
        sl = slice(k * self.NS, (k + 1) * self.NS)
        if not self.has_damper[k]:
            return                       # E2b: ダンパーのない鍵(高音)は damper_touch・damper_lift を無視する
        if ev.kind == EventKind.DAMPER_TOUCH:
            self.rho_target[sl] = self.rho_d[sl]
            self.rho_step[sl] = self.touch_step[sl]
        elif ev.kind == EventKind.DAMPER_LIFT:
            self.rho_target[sl] = 1.0
            self.rho_step[sl] = self.lift_step[sl]
            # 止めていた鍵(−100 dB 未満)は、ダンパーが上がっても計算を再開しない(聞こえない。ペダルを踏むたびに全部の鍵を
            # 起こすと重い)。打ったら止めた状態の続きから計算する

    def strike(self, key: int, v: float) -> None:
        """テスト用: 鍵 key を速さ v [m/s] で打つ(イベントなし)。"""
        self._strike(key, v)

    def string_disp_at_hammer(self, s: int) -> float:
        """弦 s の今の打点の変位(PA1 と同じ: 入ってくる波の和 + C)。"""
        mask = BUF_LEN - 1
        w = self.wpos[s] - 1
        return float(self.buf[s, w & mask] - self.buf[s, (w - self.M[s]) & mask] - self.C[s])

    def _strike(self, k: int, v: float) -> None:
        if v <= 0:
            return
        s0 = k * self.NS
        # ハンマーは、いちばん近い弦の面(変位 + すき間の最小)から初速 v で始める(弦はリセットしない)
        self.h_eta[k] = min(self.string_disp_at_hammer(s0 + j) + self.gap[s0 + j] for j in range(int(self.ns_k[k])))
        self.h_v[k] = v
        self.hg_k[k] = self._strike_gain(k, v)
        self.h_on[k] = True
        self.h_t[k] = 0
        self.h_quiet[k] = 0
        self.st_contact[k] = 0
        self.st_fmax[k] = 0.0
        self.st_ncontact[k] = 0
        self.st_incontact[k] = False
        self.trace[k, :] = 0.0
        self.trace_pos[k] = 0
        self.F_prev[k] = 0.0
        self.d_prev[s0:s0 + self.NS] = 0.0
        self.active[k] = True
        self.env[k] = max(self.env[k], self.silent[k] * 10.0)

    def strike_stats(self, key: int) -> dict:
        return dict(contact_ms=self.st_contact[key] / self.fs * 1e3, fmax_N=float(self.st_fmax[key]),
                    n_contacts=int(self.st_ncontact[key]), hammer_v_m_s=float(self.h_v[key]), on=bool(self.h_on[key]),
                    trace=self.trace[key].copy())

    @property
    def n_active(self) -> int:
        return int(self.active.sum())

    def design_report(self) -> list[dict]:
        """弦ごとの設計(第 1 倍音・損失 FIR の T60 の誤差など。報告用)。"""
        out = []
        for s, d in enumerate(self.designs):
            rel = np.abs(d.partial_T60 / d.partial_T60_target - 1.0)
            out.append(dict(key=s // self.NS, string=s % self.NS, f1=float(d.partial_f[0]), n_int=d.n_int, ap_k=d.ap_k,
                            M=int(self.M[s]), T60_err_max=float(rel.max()), T60_err_med=float(np.median(rel))))
        return out

    def render(self, n: int) -> np.ndarray:
        if len(self._out) < n:
            self._out = np.zeros(n)
        out = self._out[:n]
        out[:] = 0.0
        _render_unison(out, n, self.NS, self.active, self.buf, self.wpos, self.n_int, self.fir, self.n_fir, self.ap_a,
                       self.ap_k, self.ap_z, self.th_a, self.th_z, self.rho, self.rho_target, self.rho_step, self.rho_d,
                       self.M, self.C, self.c_cnt, self.gap, self.be0, self.be1, self.al1, self.Sp, self.ybp,
                       self.gain, self.yprev, self.env, self.env_decay, self.silent, self.silent_u,
                       self.h_on, self.h_eta, self.h_v, self.h_t, self.h_quiet, self.h_watch, self.h_tmax,
                       self.dt2_m_k, self.dt_m_k, self.hK_k, self.hp_k, self.cs_k, self.dt,
                       self.st_contact, self.st_fmax, self.st_ncontact, self.st_incontact, self.trace, self.trace_pos,
                       self._u, self._yv, self._Fj, self.d_prev, self.F_prev, self.ns_k, self.hg_k)
        for src in self.board_sources:     # PA4: 響板に通す音源(打弦の雑音・機構音)
            src.render_into(out)
        self.soundboard.process(out)       # PA3: 13 鍵の和を 1 本のフィルタに通す(弦には戻さない)
        for src in self.body_sources:
            src.render_into(out)
        out *= self.master
        self.limiter.process(out)          # PA6: 上限を超える瞬間だけ下げる(無効なら何もしない)
        return np.clip(out, -1.0, 1.0).astype(np.float32)


def render_offline(events: list[Event], fs: float, duration: float, params: UnisonParams, mech: bool = True,
                   synth_out: list | None = None) -> np.ndarray:
    """イベントを t_sim のフレームに正確に置いて合成する(テスト・解析用)。
    mech=False で機構音と打弦の雑音(PA4)を外す(弦の音だけを測るとき)。"""
    if not mech:
        params = replace(params, mech=MechanismParams(), strike_noise=StrikeNoiseParams())
    syn = UnisonSynth(fs, params)
    if synth_out is not None:
        synth_out.append(syn)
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
