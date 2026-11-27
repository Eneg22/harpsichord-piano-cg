"""PA1: ピアノの音(13 鍵 C4〜C5)。弦 = 導波管、励振 = Chaigne & Askenfelt (1994) のフェルトのハンマー。仕様: spec/audio/piano_pa1.yaml
(PA2 で spec/audio/piano.yaml を 1 音 3 本の弦の音 src/audio/piano_unison.py に作り直したので、PA1 の値はその写しを読む)。

仮の音(src/audio/piano_temp.py)との違いは励振だけ: 決まった形の力のパルスの代わりに、ハンマー(質量 M_H、フェルト F = K·δ^p)が
弦に触れている間、音のサンプルごとに弦とやり取りする。基本周波数と B は PA0 で測った音ごとの値。減衰・ダンパー・機構音は仮の音のまま。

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
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from numba import njit

from src.audio.mechanism import MechanismParams, MechanismSource
from src.audio.piano_temp import PIANO_TEMP_SPEC, load_piano_temp_params
from src.audio.waveguide import BUF_LEN, Polarization, StringDesign, WaveguideParams, design_string
from src.events.types import Event, EventKind
from src.physics.key import PROJECT_ROOT
from src.physics.units import load_spec

PIANO_SPEC = PROJECT_ROOT / "spec" / "audio" / "piano_pa1.yaml"   # PA2: PA1 の値の写し(piano.yaml は PA2 の音)
NEWTON_ITERS = 30


@dataclass(frozen=True)
class PianoWGParams(WaveguideParams):
    """鍵ごとの f0・B を表で持つ導波管の値(design_string は p.f0(key)・p.B(f0) を呼ぶ)。"""
    f0_table: tuple = ()      # 鍵ごとの f0(第 1 倍音 / √(1+B))[Hz]
    B_table: tuple = ()       # 鍵ごとの B

    def f0(self, key: int) -> float:
        return self.f0_table[key]

    def B(self, f0: float) -> float:
        # f0 は f0_table の値で呼ばれる → 一番近い鍵の B
        i = int(np.argmin(np.abs(np.asarray(self.f0_table) - f0)))
        return self.B_table[i]


@dataclass(frozen=True)
class PianoParams:
    """音声プロセスへ渡す値(frozen dataclass = pickle できる)。"""
    wg: PianoWGParams
    f1_table: tuple = ()        # 鍵ごとの第 1 倍音の目標 [Hz]
    hammer_mass: float = 2.97e-3   # [kg]
    K: float = 4.5e9               # [N/m^p]
    p: float = 2.5
    alpha: float = 0.12
    Z: float = 2.06                # 弦の特性インピーダンス [kg/s]
    watch_periods: float = 4.0
    max_contact: float = 0.03      # [s]
    trace_s: float = 0.02
    string_out: float = 0.05
    v_ref: float = 2.0             # [m/s]
    touch_ramp: float = 0.010
    lift_ramp: float = 0.002
    master_gain_db: float = 0.0
    mech: MechanismParams = field(default_factory=MechanismParams)

    @property
    def damper_release(self) -> float:
        return self.wg.damper_T60 + self.touch_ramp


def key_tables(si: dict) -> tuple[list[float], list[float], list[float]]:
    """鍵ごとの第 1 倍音 f1・B・f0 = f1/√(1+B)(spec の pitch と inharmonicity の説明)。"""
    pt, ih = si["pitch"], si["inharmonicity"]
    n, low, a4 = int(pt["keys"]), int(pt["lowest_midi"]), pt["a4"]
    mk, mc = list(pt["measured_keys"]), list(pt["measured_cents"])
    cents = np.interp(np.arange(n), mk, mc)                       # 隣の測った音から鍵の番号で線形に補間
    f_et = a4 * 2.0 ** ((low + np.arange(n) - 69) / 12.0)
    f1 = f_et * 2.0 ** (cents / 1200.0)
    B = ih["fit_B_C4"] * (f1 / f_et[0]) ** ih["fit_exponent"]     # 測っていない鍵: log B を log f0 で直線
    for k, b in zip(mk, ih["measured_B"]):
        B[k] = b                                                   # 測った鍵: PA0 の値
    f0 = f1 / np.sqrt(1.0 + B)
    return [float(x) for x in f1], [float(x) for x in B], [float(x) for x in f0]


def load_piano_params(path: str | Path = PIANO_SPEC, **override) -> tuple[PianoParams, list[str]]:
    si, assumed = load_spec(path)
    ih, dc, hm, st, dm, vo = si["inharmonicity"], si["decay"], si["hammer"], si["string"], si["damper"], si["voice"]
    f1, B, f0 = key_tables(si)
    pt = si["pitch"]
    wg = PianoWGParams(
        a4=pt["a4"], lowest_midi=int(pt["lowest_midi"]), n_keys=int(pt["keys"]), B_ref=B[0], B_f_ref=f0[0], B_exp=0.0,
        dispersion=True, max_sections=int(ih["max_sections"]), disp_fit_hz=ih["fit_up_to"],
        T60_1k=dc["T60_at_1khz"], T60_exp=dc["exponent"], fir_half=int(dc["loss_fir_half_order"]),
        max_loop_gain=dc["max_loop_gain"], beta=hm["contact_pos"], rms=1.0, max_harmonic_hz=20000.0,
        damper_T60=dm["T60"], damper_ramp=dm["touch_ramp"], silent_rel=vo["silent_rel"],
        f0_table=tuple(f0), B_table=tuple(B))
    mu = st["mass"] / st["length"]
    # 機構音: 仮の音の spec の mechanism をそのまま使う(spec の mechanism.from_spec)
    mech = load_piano_temp_params(PIANO_TEMP_SPEC)[0].mech
    p = PianoParams(wg=wg, f1_table=tuple(f1), hammer_mass=hm["mass"], K=hm["K"], p=hm["p"], alpha=hm["contact_pos"],
                    Z=math.sqrt(st["tension"] * mu), watch_periods=hm["watch_periods"], max_contact=hm["max_contact"],
                    trace_s=hm["trace"], string_out=si["output"]["string_out"], v_ref=vo["ref_velocity"],
                    touch_ramp=dm["touch_ramp"], lift_ramp=dm["lift_ramp"],
                    master_gain_db=float(si["output"]["master_gain"]), mech=mech)
    return replace(p, **override), assumed


# ====================================================================== 合成(numba)

@njit(cache=True, fastmath=False)
def _solve_delta(a, bK, p):
    """g(δ) = δ + bK·δ^p − a = 0 の根(a > 0)。上の端から始めるニュートン法(冒頭の説明)。"""
    d = min(a, (a / bK) ** (1.0 / p))
    for _ in range(NEWTON_ITERS):
        dp1 = d ** (p - 1.0)
        g = d + bK * dp1 * d - a
        dg = 1.0 + p * bK * dp1
        step = g / dg
        d -= step
        if d <= 0.0:          # 丸めの安全網(理論上は起きない)
            d = 1e-300
        if abs(step) <= 1e-12 * d:
            break
    return d


@njit(cache=True)
def _render_piano(out, n, active, buf, wpos, n_int, fir, n_fir, ap_a, ap_k, ap_z, th_a, th_z,
                  rho, rho_target, rho_step, gain, yprev, env, env_decay, silent,
                  M, C, h_on, h_eta, h_v, h_t, h_quiet, h_watch, h_tmax, h_inv_m, h_bK, h_b, h_K, h_p, h_dt_z,
                  dt, st_contact, st_fmax, st_ncontact, st_incontact, trace, trace_pos):
    mask = buf.shape[1] - 1
    for s in range(active.shape[0]):
        if not active[s]:
            continue
        m = M[s]
        for i in range(n):
            # ---- ループ(仮の音・ハプシコードと同じ: 損失 FIR → 分散 → Thiran → ダンパー)
            base = wpos[s] - n_int[s]
            u = 0.0
            for k in range(n_fir[s]):
                u += fir[s, k] * buf[s, (base - k) & mask]
            a = ap_a[s]
            for j in range(ap_k[s]):
                v = u - a * ap_z[s, j]
                u = a * v + ap_z[s, j]
                ap_z[s, j] = v
            v = u - th_a[s] * th_z[s]
            u = th_a[s] * v + th_z[s]
            th_z[s] = v
            r = rho[s]
            if r < rho_target[s]:
                r = min(r + rho_step[s], rho_target[s])
            elif r > rho_target[s]:
                r = max(r - rho_step[s], rho_target[s])
            rho[s] = r
            y = r * u                          # pos 0 に戻ってきた波(まだ C を足していない)
            w = wpos[s] & mask
            iM = (wpos[s] - m) & mask          # 今 pos M にある値(m サンプル前に書いた値)
            # ---- ハンマー(冒頭の説明。弦に触れている間・離れて見張っている間だけ)
            if h_on[s]:
                Y0 = y - buf[s, iM] + C[s]                # F(n) を足す前の打点の変位(入ってくる 2 つの波 + 今までの C)
                av = h_eta[s] + dt * h_v[s] - Y0
                F = 0.0
                if av > 0.0:
                    d = _solve_delta(av, h_bK[s], h_p[s])
                    F = h_K[s] * d ** h_p[s]
                h_v[s] -= dt * F * h_inv_m[s]
                h_eta[s] += dt * h_v[s]
                C[s] += F * h_dt_z[s]
                h_t[s] += 1
                if F > 0.0:
                    st_contact[s] += 1
                    if F > st_fmax[s]:
                        st_fmax[s] = F
                    if not st_incontact[s]:
                        st_ncontact[s] += 1
                        st_incontact[s] = True
                    h_quiet[s] = 0
                else:
                    st_incontact[s] = False
                    if h_v[s] < 0.0:
                        h_quiet[s] += 1        # 離れていく向きに動いているサンプル数
                q = trace_pos[s]
                if q >= 0:
                    trace[s, q] = F
                    q += 1
                    trace_pos[s] = q if q < trace.shape[1] else -1
                if h_quiet[s] >= h_watch[s] or h_t[s] >= h_tmax[s]:
                    h_on[s] = False            # やり取りを終える(C は以後一定 → 下で m サンプル後に片付ける)
                    h_quiet[s] = 0
            # ---- C を両側の波に足す(pos 0 に +C、pos M に −C)
            c = C[s]
            if c != 0.0:
                y += c
                buf[s, iM] -= c
            buf[s, w] = y
            wpos[s] += 1
            if c != 0.0 and not h_on[s]:
                h_quiet[s] += 1
                if h_quiet[s] >= m:
                    # やり取りが終わってから m サンプル: pos 0〜m−1 の値はすべて同じ +C を持っている → 引いて C = 0
                    for j in range(m):
                        buf[s, (w - j) & mask] -= c
                    C[s] = 0.0
                    h_quiet[s] = 0
            # ---- 出力: pos M の値(駒へ向かう波 × −1)の差分
            ym = -buf[s, iM]
            o = (ym - yprev[s]) * gain[s]
            yprev[s] = ym
            out[i] += o
            e = abs(o)
            env[s] = e if e > env[s] * env_decay else env[s] * env_decay
        if env[s] < silent[s] and not h_on[s] and C[s] == 0.0:
            active[s] = False


class PianoSynth:
    """handle(ev) / render(n) / n_active(仮の音と同じ使い方)。key_id k → 鍵 k の弦(1 音 1 弦。複数の弦は PA2)。"""

    def __init__(self, fs: float, params: PianoParams, _calibrate: bool = True):
        self.fs = float(fs)
        self.p = params
        wg = params.wg
        self.n_keys = wg.n_keys
        self.n_per_key = 1
        self.designs: list[StringDesign] = [self._design(k) for k in range(self.n_keys)]
        S = len(self.designs)
        nf = max(len(d.fir) for d in self.designs)
        kmax = max(1, max(d.ap_k for d in self.designs))
        if max(d.n_int + nf for d in self.designs) >= BUF_LEN:
            raise ValueError("遅延線が BUF_LEN に収まらない")
        # 打点までの遅れ M = α × 第 1 倍音の周期 P = fs/f1(f1 = f0·√(1+B))。整数に丸める(端数は無視: C4 で ±0.5 サンプル = α の ±0.3 %)
        self.M = np.array([max(1, int(round(params.alpha * self.fs / (d.f0 * math.sqrt(1 + d.B))))) for d in self.designs],
                          np.int64)
        bad = [(d.name, int(m), d.n_int) for d, m in zip(self.designs, self.M) if m >= d.n_int - 1]
        if bad:
            raise ValueError(f"打点が遅延線の整数部より遠い(損失・分散のフィルタの中に入る): {bad}")
        self.active = np.zeros(S, np.bool_)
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
        self.rho_d = np.array([d.rho_damped for d in self.designs])
        self.rho = self.rho_d.copy()            # 起動時はダンパーが弦に乗っている
        self.rho_target = self.rho_d.copy()
        self.touch_step = (1.0 - self.rho_d) / max(1.0, params.touch_ramp * self.fs)
        self.lift_step = (1.0 - self.rho_d) / max(1.0, params.lift_ramp * self.fs)
        self.rho_step = self.touch_step.copy()
        # 出力の倍率: string_out × Z × fs(差分 → 速さ [m/s] → 力 [N] に比例)。全鍵で同じ(強さ・音高による差をそのまま出す)
        self.gain = np.full(S, params.string_out * params.Z * self.fs)
        self.yprev = np.zeros(S)
        self.env = np.zeros(S)
        self.env_decay = math.exp(-1.0 / (0.02 * self.fs))
        # ハンマー
        dt = 1.0 / self.fs
        self.dt = dt
        self.C = np.zeros(S)
        self.h_on = np.zeros(S, np.bool_)
        self.h_eta = np.zeros(S)
        self.h_v = np.zeros(S)
        self.h_t = np.zeros(S, np.int64)
        self.h_quiet = np.zeros(S, np.int64)
        self.h_watch = np.array([max(1, int(round(params.watch_periods * self.fs / f))) for f in params.f1_table], np.int64)
        self.h_tmax = np.full(S, int(round(params.max_contact * self.fs)), np.int64)
        self.h_inv_m = np.full(S, 1.0 / params.hammer_mass)
        b = dt * dt / params.hammer_mass + dt / (2.0 * params.Z)
        self.h_b = np.full(S, b)
        self.h_bK = np.full(S, b * params.K)
        self.h_K = np.full(S, params.K)
        self.h_p = np.full(S, params.p)
        self.h_dt_z = np.full(S, dt / (2.0 * params.Z))
        self.st_contact = np.zeros(S, np.int64)
        self.st_fmax = np.zeros(S)
        self.st_ncontact = np.zeros(S, np.int64)
        self.st_incontact = np.zeros(S, np.bool_)
        self.trace = np.zeros((S, max(1, int(round(params.trace_s * self.fs)))))
        self.trace_pos = np.full(S, -1, np.int64)
        self._out = np.zeros(4096)
        self.silent = np.zeros(S)
        self.master = 10.0 ** (params.master_gain_db / 20.0)
        # 基準の大きさ: C4 を v_ref で打ったときの、最初の 1 周期の出力の RMS(無音の判定と機構音の大きさの基準)
        self.ref_rms = self._reference_rms() if _calibrate else 1.0
        self.silent = np.full(S, self.ref_rms * wg.silent_rel)
        self.body_sources: list = []
        if params.mech.enabled:
            self.body_sources.append(MechanismSource(self.fs, params.mech, self.n_keys, wg.lowest_midi, self.ref_rms))
        self.last_strike: tuple | None = None
        self.render(16)   # numba のコンパイル(キャッシュ済みならすぐ)

    def _design(self, k: int) -> StringDesign:
        """鍵 k の弦。打点までの遅れ M が遅延線の整数部 n_int − 1 より短くなければならない(冒頭の説明)。分散の段を増やすと
        n_int が短くなるので、足りないときは段数の上限を 1 つずつ下げて設計し直す(48 kHz では 13 鍵とも 24 段のまま。
        44.1 kHz では C5 など高い鍵で段が減り、B の合い方が少し悪くなる)。"""
        wg = self.p.wg
        pol = Polarization("-", 0.0, 1.0, None, 1.0, 1.0)
        f1 = self.p.f1_table[k]
        m = max(1, int(round(self.p.alpha * self.fs / f1)))
        for ms in range(wg.max_sections, -1, -1):
            d = design_string(self.fs, k, replace(wg, max_sections=ms), pol)
            if m < d.n_int - 1:
                return d
        raise ValueError(f"鍵 {k}: 分散なしでも打点が遅延線に収まらない")

    def _reference_rms(self) -> float:
        """C4 を v_ref で打ち、打弦から 1 周期の出力の RMS(別の音源で計算する。この音源の状態は変えない)。"""
        tmp = PianoSynth(self.fs, replace(self.p, mech=MechanismParams(), master_gain_db=0.0), _calibrate=False)
        tmp.strike(0, self.p.v_ref)
        y = tmp.render(int(round(self.fs / self.p.f1_table[0])))   # 出力は打弦のサンプルから始まる(pos M で取り出すので)
        return float(np.sqrt(np.mean(y.astype(float) ** 2)))

    # ------------------------------------------------------------------ イベント
    def handle(self, ev: Event) -> None:
        for src in self.body_sources:
            src.handle(ev)
        k = ev.key_id
        if not 0 <= k < self.n_keys:
            return
        for s in range(k * self.n_per_key, (k + 1) * self.n_per_key):
            if ev.kind == EventKind.HAMMER_STRIKE:
                self._strike(s, float(ev.data.get("velocity", 0.0)))
            elif ev.kind == EventKind.DAMPER_TOUCH:
                self.rho_target[s] = self.rho_d[s]
                self.rho_step[s] = self.touch_step[s]
            elif ev.kind == EventKind.DAMPER_LIFT:
                self.rho_target[s] = 1.0
                self.rho_step[s] = self.lift_step[s]

    def strike(self, key: int, v: float) -> None:
        """テスト用: 鍵 key を速さ v [m/s] で打つ(イベントなし)。"""
        self._strike(key * self.n_per_key, v)

    def string_disp_at_hammer(self, s: int) -> float:
        """今の打点の弦の変位(最後に書いた値が pos 0)。保存されている値は出ていく波(+C 済み・−C 済み)なので
        y_H = s[0] − s[M] − C(入ってくる波の和 + C)。"""
        mask = BUF_LEN - 1
        w = self.wpos[s] - 1
        return float(self.buf[s, w & mask] - self.buf[s, (w - self.M[s]) & mask] - self.C[s])

    def _strike(self, s: int, v: float) -> None:
        if v <= 0:
            return
        # 弦はリセットしない。ハンマーは打点の今の変位から初速 v で始める(動いている弦に当たる)
        self.h_eta[s] = self.string_disp_at_hammer(s)
        self.h_v[s] = v
        self.h_on[s] = True
        self.h_t[s] = 0
        self.h_quiet[s] = 0
        self.st_contact[s] = 0
        self.st_fmax[s] = 0.0
        self.st_ncontact[s] = 0
        self.st_incontact[s] = False
        self.trace[s, :] = 0.0
        self.trace_pos[s] = 0
        self.active[s] = True
        self.env[s] = max(self.env[s], self.silent[s] * 10.0)
        self.last_strike = (v,)

    def strike_stats(self, key: int) -> dict:
        """最後の打弦の、弦に触れていた時間・最大の力・接触の回数・ハンマーの今の速さ。"""
        s = key * self.n_per_key
        return dict(contact_ms=self.st_contact[s] / self.fs * 1e3, fmax_N=float(self.st_fmax[s]),
                    n_contacts=int(self.st_ncontact[s]), hammer_v_m_s=float(self.h_v[s]), on=bool(self.h_on[s]),
                    trace=self.trace[s].copy())

    @property
    def n_active(self) -> int:
        return int(self.active.reshape(self.n_keys, self.n_per_key).any(axis=1).sum())

    def render(self, n: int) -> np.ndarray:
        if len(self._out) < n:
            self._out = np.zeros(n)
        out = self._out[:n]
        out[:] = 0.0
        _render_piano(out, n, self.active, self.buf, self.wpos, self.n_int, self.fir, self.n_fir, self.ap_a,
                      self.ap_k, self.ap_z, self.th_a, self.th_z, self.rho, self.rho_target, self.rho_step,
                      self.gain, self.yprev, self.env, self.env_decay, self.silent,
                      self.M, self.C, self.h_on, self.h_eta, self.h_v, self.h_t, self.h_quiet, self.h_watch, self.h_tmax,
                      self.h_inv_m, self.h_bK, self.h_b, self.h_K, self.h_p, self.h_dt_z, self.dt,
                      self.st_contact, self.st_fmax, self.st_ncontact, self.st_incontact, self.trace, self.trace_pos)
        for src in self.body_sources:
            src.render_into(out)
        out *= self.master
        return np.clip(out, -1.0, 1.0).astype(np.float32)


def render_offline(events: list[Event], fs: float, duration: float, params: PianoParams, mech: bool = True,
                   synth_out: list | None = None) -> np.ndarray:
    """イベントを t_sim のフレームに正確に置いて合成する(piano_temp.render_offline と同じ形)。
    mech=False で機構音を外す。synth_out にリストを渡すと、使った音源を入れて返す(打弦の記録を読むため)。"""
    if not mech:
        params = replace(params, mech=MechanismParams())
    syn = PianoSynth(fs, params)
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
