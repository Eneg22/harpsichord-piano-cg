"""P6: ピアノの仮の音(P6 は 1鍵 C4、P7 で 13 鍵 C4〜C5。鍵ごとの値の決め方は spec の先頭)。仕様: spec/audio/piano_temp.yaml。音色の作り込みは PA0 以降。

弦: ハプシコードの導波管(src/audio/waveguide.py)の設計関数 design_string と合成のカーネル _render_kernel をそのまま使う
  (分数遅延 = Thiran、損失 = 線形位相 FIR、分散 = 1 次全域通過の縦続)。値だけピアノ用(B を大きく、T60 を長く)。
  ハプシコードのコード・値は変えない。うなり(2 偏波)・響板は通さない(PA2・PA3)。

励振(hammer_strike): ハンマーの力のパルス F(t)(半周期の正弦、幅 τ)を、打点 β のくし形を通して積分し、変位の波として足す。
    x[n] = Σ_{m≤n} (F[m] − F[m − M]),  M = β·fs/f0(打点で分かれた 2 つの波が、端で反射して βT ずれる)
  くし形で直流が消えるので、積分は長さ M + τ·fs で 0 に戻る(漏れのある積分器が要らない)。ループの出力は差分(速度)なので、
  出力のスペクトル ≈ |sin(π f β T)| · |F(f)|。半周期の正弦のスペクトルは 1.5/τ あたりから落ちる → τ が短いほど明るい。
  大きさ(パルスの面積)∝ (v / v_ref)^amp_exp、幅 τ = τ_ref · (v / v_ref)^(−width_exp)(上下限で切る)。式の根拠は spec。
  幅ごとの形(面積 1)は起動時に表にしておき、打鍵のときは一番近い段を読んで倍率を掛ける(コールバックの中では配列の掛け算だけ)。
鳴っている弦への打ち直し: 弦をリセットしない(ループの中身はそのまま)。まだ足し終わっていない前の励振の残りに、新しい励振を足す。
ダンパー: damper_touch で 1 周あたりの利得 ρ を touch_ramp かけて ρ_d に下げる(T60_d で −60 dB)。damper_lift で 1 に戻す
  (lift_ramp。強い打鍵では damper_lift が打弦の 1 ms 前に来るので短くする)。起動時はダンパーが弦に乗っている。
機構音: src/audio/mechanism.py(ハプシコードの A4)をそのまま使い、key_bottom / key_rest を鳴らす(大きさはピアノ用の仮置き)。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from src.audio.mechanism import MechanismParams, MechanismSource, MechSound
from src.audio.waveguide import (BUF_LEN, Polarization, StringDesign, WaveguideParams, _periodize, _render_kernel,
                                 design_string)
from src.events.types import Event, EventKind
from src.physics.key import PROJECT_ROOT
from src.physics.units import load_spec

PIANO_TEMP_SPEC = PROJECT_ROOT / "spec" / "audio" / "piano_temp.yaml"


@dataclass(frozen=True)
class PianoTempParams:
    """音声プロセスへ渡す値(frozen dataclass = pickle できる)。音源は音声プロセスの中で作る。"""
    wg: WaveguideParams                 # 弦の設計に使う値(ハプシコードの型をそのまま使う)
    first_partial_exact: bool = True
    contact_pos: float = 0.12           # イベントに contact_pos がないときの打点
    v_ref: float = 2.0                  # [m/s]
    rms: float = 0.03
    amp_exp: float = 1.0
    width_ref: float = 0.002            # [s]
    width_exp: float = 0.43
    width_min: float = 0.0006
    width_max: float = 0.005
    width_steps: int = 48
    max_amp: float = 4.0
    touch_ramp: float = 0.010
    lift_ramp: float = 0.002
    master_gain_db: float = 0.0         # 全体の音量(弦 + 機構音の和に最後に掛ける。強さによる差は変えない)
    mech: MechanismParams = field(default_factory=MechanismParams)

    @property
    def damper_release(self) -> float:
        return self.wg.damper_T60 + self.touch_ramp

    def width(self, v: float) -> float:
        """打弦の速さ v [m/s] → パルスの幅 τ [s](spec の式)。"""
        v = max(v, 1e-3)
        return min(self.width_max, max(self.width_min, self.width_ref * (v / self.v_ref) ** (-self.width_exp)))

    def amp(self, v: float) -> float:
        """打弦の速さ → 励振の倍率(ref_velocity で 1)。"""
        return min(self.max_amp, (max(v, 0.0) / self.v_ref) ** self.amp_exp)


def mech_params_from_spec(mc: dict) -> MechanismParams:
    """spec の mechanism(SI に変換済み)→ MechanismParams。PA4 の spec/audio/piano.yaml の mechanism も同じ形で読む。"""
    snd = tuple((name, MechSound(level_db=d["level"], speed_dependent=bool(d["speed_dependent"]), contact_s=d["contact"],
                                 modes_hz=tuple(d["modes"]), T60_s=tuple(d["T60"]), amps_db=tuple(d["amps"]),
                                 noise_db=d["noise"], noise_lo_hz=d["noise_low"], noise_hi_hz=d["noise_high"],
                                 noise_decay_s=d["noise_decay"]))
                for name, d in mc["sounds"].items())
    return MechanismParams(enabled=bool(mc["enabled"]), ref_speed=mc["ref_speed"], speed_exp=mc["speed_exponent"],
                           max_gain=mc["max_gain"], key_spread=mc["key_spread"], seed=int(mc["seed"]),
                           ir_len_s=mc["shape_length"], sounds=snd)


def load_piano_temp_params(path: str | Path = PIANO_TEMP_SPEC, **override) -> tuple[PianoTempParams, list[str]]:
    si, assumed = load_spec(path)
    pt, ih, dc, hm, dm, vo = si["pitch"], si["inharmonicity"], si["decay"], si["hammer"], si["damper"], si["voice"]
    a4, low = pt["a4"], int(pt["lowest_midi"])
    f_low = a4 * 2.0 ** ((low - 69) / 12.0)
    # B(f) = B_ref·(f/f_ref)^B_exp(P7。spec の B_exponent、既定 0 = 全部の鍵で C4 の値)
    wg = WaveguideParams(
        a4=a4, lowest_midi=low, n_keys=int(pt["keys"]), B_ref=ih["B"], B_f_ref=f_low, B_exp=float(ih.get("B_exponent", 0.0)),
        dispersion=True,
        max_sections=int(ih["max_sections"]), disp_fit_hz=ih["fit_up_to"], T60_1k=dc["T60_at_1khz"], T60_exp=dc["exponent"],
        fir_half=int(dc["loss_fir_half_order"]), max_loop_gain=dc["max_loop_gain"],
        beta=0.12, rms=hm["rms"], max_harmonic_hz=20000.0,   # beta・max_harmonic は design_string の励振(使わない)のための値
        damper_T60=dm["T60"], damper_ramp=dm["touch_ramp"], silent_rel=vo["silent_rel"])
    mech = mech_params_from_spec(si["mechanism"])
    p = PianoTempParams(wg=wg, first_partial_exact=bool(pt["first_partial_exact"]), v_ref=hm["ref_velocity"],
                        rms=hm["rms"], amp_exp=hm["amp_exponent"], width_ref=hm["width_ref"], width_exp=hm["width_exponent"],
                        width_min=hm["width_min"], width_max=hm["width_max"], width_steps=int(hm["width_steps"]),
                        max_amp=hm["max_amp"], touch_ramp=dm["touch_ramp"], lift_ramp=dm["lift_ramp"], mech=mech,
                        master_gain_db=float(si.get("output", {}).get("master_gain", 0.0)))
    return replace(p, **override), assumed


def hammer_excitation(fs: float, f0: float, beta: float, width: float) -> np.ndarray:
    """面積 1 の力のパルス(幅 width)を、打点 beta のくし形を通して積分した変位の波(上の説明)。"""
    nc = max(2, int(round(width * fs)))
    F = np.sin(math.pi * (np.arange(nc) + 0.5) / nc)
    F /= F.sum()
    M = max(1, int(round(beta * fs / f0)))
    c = np.zeros(M + nc)
    c[:nc] += F
    c[M:M + nc] -= F
    return np.cumsum(c)


class PianoTempSynth:
    """handle(ev) / render(n) / n_active(ハプシコードの音源と同じ使い方)。key_id k → 鍵 k の弦(P6 は 1 鍵 1 本)。"""

    def __init__(self, fs: float, params: PianoTempParams):
        self.fs = float(fs)
        self.p = params
        wg = params.wg
        self.n_keys = wg.n_keys
        self.n_per_key = 1    # 1 音 1 弦(1 音に複数の弦は PA2。鍵 k の弦 = k·n_per_key 〜)
        self.designs: list[StringDesign] = []
        for k in range(self.n_keys):
            f0 = wg.f0(k)
            B = wg.B(f0)
            shift = (f0 - f0 * math.sqrt(1 + B)) if params.first_partial_exact else 0.0
            self.designs.append(design_string(self.fs, k, wg, Polarization("-", shift, 1.0, None, 1.0, 1.0)))
        S = len(self.designs)
        # 幅の表(鍵ごと: 打点のくし形は f0 で決まる)
        self.widths = np.geomspace(params.width_min, params.width_max, params.width_steps)
        self.bank: list[list[np.ndarray]] = []
        g0 = []
        for d in self.designs:
            rows = [hammer_excitation(self.fs, d.f0, params.contact_pos, w) for w in self.widths]
            self.bank.append(rows)
            # 出力の倍率: ref_velocity の幅で、最初の 1 周期の出力の RMS = rms(ハプシコードの design_string と同じ考え方)
            per = _periodize(hammer_excitation(self.fs, d.f0, params.contact_pos, params.width(params.v_ref)), self.fs / d.f0)
            dexc = np.diff(per, prepend=per[-1])
            g0.append(params.rms / float(np.sqrt(np.mean(dexc ** 2))))
        ne = 2 * max(len(r) for rows in self.bank for r in rows)
        nf = max(len(d.fir) for d in self.designs)
        kmax = max(1, max(d.ap_k for d in self.designs))
        if max(d.n_int + nf for d in self.designs) >= BUF_LEN:
            raise ValueError("遅延線が BUF_LEN に収まらない")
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
        self.exc = np.zeros((S, ne))
        self.exc_len = np.zeros(S, np.int64)
        self.exc_pos = np.full(S, -1, np.int64)
        self._scratch = np.zeros(ne)
        self.dry = np.zeros((S, 1))
        self.dry_len = np.zeros(S, np.int64)
        self.dry_pos = np.full(S, -1, np.int64)
        self.gain = np.array(g0)
        self.yprev = np.zeros(S)
        self.env = np.zeros(S)
        self.env_decay = math.exp(-1.0 / (0.02 * self.fs))
        self.silent = np.full(S, params.rms * params.wg.silent_rel)
        self._out = np.zeros(4096)
        # 全体の音量は出力の和に最後に掛ける(弦の内部の値・無音の判定・機構音との比は変えない → 強さによる差も変わらない)
        self.master = 10.0 ** (params.master_gain_db / 20.0)
        self.body_sources: list = []
        if params.mech.enabled:
            self.body_sources.append(MechanismSource(self.fs, params.mech, self.n_keys, params.wg.lowest_midi, params.rms))
        self.last_strike: tuple | None = None   # (速さ, 幅 [s], 倍率)。測定・表示用
        self.render(16)   # numba のコンパイル(キャッシュ済みならすぐ)をここで済ませる

    # ------------------------------------------------------------------ イベント(状態を書き換えるだけ)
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

    def _strike(self, s: int, v: float) -> None:
        p = self.p
        a = p.amp(v)
        if a <= 0:
            return
        w = p.width(v)
        i = int(round(math.log(w / p.width_min) / math.log(p.width_max / p.width_min) * (p.width_steps - 1)))
        row = self.bank[s // self.n_per_key][i]
        n = len(row)
        pos = self.exc_pos[s]
        sc = self._scratch
        if pos >= 0:
            # 前の励振の残りに足す(弦はリセットしない。途中で切ると変位が段になってクリック音になる)
            rem = self.exc_len[s] - pos
            L = max(n, rem)
            sc[:L] = 0.0
            sc[:rem] = self.exc[s, pos:pos + rem]
        else:
            L = n
            sc[:L] = 0.0
        sc[:n] += a * row
        self.exc[s, :L] = sc[:L]
        self.exc_len[s] = L
        self.exc_pos[s] = 0
        self.active[s] = True
        self.env[s] = 1.0
        self.last_strike = (v, w, a)

    @property
    def n_active(self) -> int:
        return int(self.active.reshape(self.n_keys, self.n_per_key).any(axis=1).sum())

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
        out *= self.master
        return np.clip(out, -1.0, 1.0).astype(np.float32)


def render_offline(events: list[Event], fs: float, duration: float, params: PianoTempParams,
                   mech: bool = True) -> np.ndarray:
    """イベントを t_sim のフレームに正確に置いて合成する(テスト用。waveguide.render_offline と同じ形)。
    mech=False で機構音を外す(弦の音だけを測るとき)。"""
    if not mech:
        params = replace(params, mech=MechanismParams())
    syn = PianoTempSynth(fs, params)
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
