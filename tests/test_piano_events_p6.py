"""P6 ヘッドレステスト: ピアノのイベント層と音(1鍵 C4)。
C2: 音は P6 の仮の音(src/audio/piano_temp.py。削除)から、演奏の既定の音(src/audio/piano_preset.py の load_with_preset =
  piano_human_v1。src/audio/piano_unison.py の鍵 0 = C4)に変えた。守る内容(下の自動判定)は同じ。変えたのは次の 3 つ:
  ・基本周波数の目標: 平均律の 261.63 Hz → 既定の音の目標(PA0 で録音から測った第 1 倍音。spec の pitch → f1_table[0])
  ・音の大きさ・明るさは「弦の音」で測る: 機構音に加えて、打弦の雑音(PA4)とリミッター(PA6)も外す(響板は通す)
  ・パルスの幅(仮の音だけの値)の記録をやめた

pytest:    .venv/bin/python -m pytest tests/test_piano_events_p6.py -s
           (test_realtime_latency は音声のデバイスを開いて実際に鳴らす。止めるときは P6_NO_AUDIO=1)
単体実行:  .venv/bin/python tests/test_piano_events_p6.py      (数値の要約・CSV・WAV・グラフ。数分。音も鳴る)
出力:      tests/output/p6/
  p6_summary.txt       要約(イベントの回数・しきい値の根拠・押す力ごとの値・ダンパーとペダル・基本周波数・遅れ・ハプシコードとの比較)
  p6_thresholds.txt    しきい値の根拠のデータ(鍵のフェルトの余分な接触の離れ・速さ、ダンパーの跳ね返り、damper_lift の遅れ)
  p6_forces.csv        押す力ごと(ペダルなし / あり): 打弦の速さ・音の大きさ(最大値 dB)・明るさ(0.1 s 後の重心)・パルスの幅
  p6_latency.csv       押す力ごとの 押す → 音、hammer_strike → 音(実時間。音声のプロセス)
  p6_partial.csv       途中まで戻して押し直す: 戻した量ごとの 物理の打弦 / hammer_strike / 捨てた数
  p6_<力>gf.wav, p6_<力>gf_pedal.wav   押す力ごとの音(押す 1.0 s → 離す。機構音を含む)
  p6_repeat.wav        連打(周期 300 ms、120 gf、ペダルなし)/ p6_repeat_pedal.wav(ペダルあり = 鳴っている弦への打ち直し)
  p6_partial.wav       途中まで戻して押し直す連打(400 gf、6 mm 戻す)
  p6.png               押す力と打弦の速さ・音の大きさ・明るさ(ハプシコードと並べる)、押す力と遅れ

自動判定(P6 の指示):
  ・押す→離すを 100 回(120 gf と 400 gf、ペダルなし): 毎回 hammer_strike・damper_lift・damper_touch・key_bottom・key_rest が 1 回ずつ
  ・ペダルを踏んだまま 10 回: hammer_strike は毎回 1 回、damper_touch は 0 回。ペダルを離すと damper_touch が 1 回
  ・鍵を途中まで戻して打ち直す連打(ジャックが戻る量)と、周期 250 ms の連打で、hammer_strike が打弦ごとに 1 回
  ・音の大きさと明るさが、打弦の速さに対して単調に増える
  ・基本周波数が目標(録音から測った第 1 倍音)の ±2 セント以内
  ・ペダルなしで離すと音が止まる(damper_touch から −40 dB まで 0.5 s 以内)
  ・hammer_strike → 音の遅れ 20 ms 以下(実時間、音声のプロセス)
  ・ハプシコードとの比較: 押す力を変えても、ハプシコードの弦の音量はほぼ変わらず(1 dB 以内)、ピアノは 10 dB 以上変わる
  (ハプシコードと P1〜P5 のテストは、それぞれのファイルで合格のまま)
"""
from __future__ import annotations

import csv
import math
import os
import sys
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pybullet as p
import pytest
from scipy.io import wavfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.audio.limiter import LimiterParams  # noqa: E402
from src.audio.mechanism import MechanismParams  # noqa: E402
from src.audio.piano_noise import StrikeNoiseParams  # noqa: E402
from src.audio.piano_preset import load_with_preset  # noqa: E402
from src.audio.piano_unison import UnisonSynth, render_offline  # noqa: E402
from src.events.piano_events import PianoEventLayer, load_piano_event_params  # noqa: E402
from src.events.types import Event, EventKind as K  # noqa: E402
from src.physics.piano.action import PianoAction, build_action  # noqa: E402
from src.physics.units import GRAVITY_STD  # noqa: E402

OUT = Path(__file__).resolve().parent / "output" / "p6"
GF = GRAVITY_STD * 1e-3
FS = 48000.0

FORCES_GF = (60, 80, 120, 200, 300, 400, 500, 1000)   # 指示の押す力
CYCLE_FORCES_GF = (120, 400)
N_CYCLES = 100
N_PEDAL_CYCLES = 10
F0_TARGET = load_with_preset(None).f1_table[0]   # C4 の第 1 倍音の目標 [Hz](PA0 で録音から測った値。spec の pitch)
F0_TOL_CENTS = 2.0
STOP_DB = 40.0
STOP_MAX_S = 0.5
LATENCY_MAX_S = 0.020
HOLD_SOUND_S, AFTER_SOUND_S = 1.0, 1.5   # 音の測定: 押したまま 1.0 s → 離して 1.5 s
FIVE = (K.HAMMER_STRIKE, K.DAMPER_LIFT, K.DAMPER_TOUCH, K.KEY_BOTTOM, K.KEY_REST)


# ====================================================================== 物理 + イベント層
class Rig:
    """鍵 1 本(P5 の組み立て)+ イベント層。step() で 1 ステップ進めてイベント層に渡す。"""

    def __init__(self):
        self.cid = p.connect(p.DIRECT)
        self.act, _ = build_action(self.cid, stage="p5")
        self.act.settle()
        self.ev = PianoEventLayer(1)
        self.ev.update(0.0, [self.act.event_sample()])
        self.n_phys = 0   # 物理の打弦(生の判定)の数

    @property
    def t(self) -> float:
        return self.act.t

    def step(self, force_gf: float) -> None:
        self.act.set_front_force(force_gf * GF)
        s = self.act.step()
        if s is not None:
            self.n_phys += 1
        self.ev.update(self.act.t, [self.act.event_sample()])

    def run(self, force_gf: float, seconds: float, ramp: float = 0.01) -> None:
        dt = self.act.dt
        for i in range(int(round(seconds / dt))):
            self.step(force_gf * min(1.0, (i + 1) * dt / ramp) if force_gf > 0 else 0.0)

    def pedal(self, down: bool) -> None:
        if self.act.set_pedal(down):
            self.ev.pedal(self.act.t, down)

    def fresh(self, rest_s: float = 0.3) -> None:
        """休止へ戻して落ち着かせ、新しいイベント層にする(押す力ごとの測定の始め)。時刻は 0 に戻さない。"""
        self.act.reset_to_rest()
        for _ in range(int(rest_s / self.act.dt)):
            self.act.set_front_force(0.0)
            self.act.step()
        self.ev = PianoEventLayer(1)
        self.ev.update(self.act.t, [self.act.event_sample()])

    def events(self, t0: float = -math.inf, t1: float = math.inf) -> list[Event]:
        return [e for e in self.ev.events if t0 <= e.t_sim < t1]

    def close(self) -> None:
        p.disconnect(self.cid)


def press_release(rig: Rig, force_gf: float, hold: float, rest: float, ramp: float = 0.01) -> dict:
    """押す → 離す 1 回。その間のイベントの回数(種類ごと)と物理の打弦の数。"""
    t0, n0 = rig.t, rig.n_phys
    rig.run(force_gf, hold, ramp)
    rig.run(0.0, rest)
    evs = rig.events(t0 + 1e-9, rig.t + 1e-9)
    out = {k: sum(1 for e in evs if e.kind == k) for k in K}
    out["phys"] = rig.n_phys - n0
    out["t0"] = t0
    return out


def run_cycles(rig: Rig, force_gf: float, n: int = N_CYCLES) -> list[dict]:
    pk = rig.act.ap.pk
    rig.fresh()
    return [press_release(rig, force_gf, pk.hold, pk.rest, pk.press_ramp) for _ in range(n)]


def run_pedal_cycles(rig: Rig, force_gf: float = 120, n: int = N_PEDAL_CYCLES) -> tuple[list[dict], dict, dict]:
    """ペダルを踏む → n 回 押す→離す → ペダルを離す。戻り: (1 回ごと, 踏んだときのイベント数, 離したときのイベント数)。"""
    pk = rig.act.ap.pk
    rig.fresh()
    t0 = rig.t
    rig.pedal(True)
    rig.run(0.0, 0.3)
    down = {k: sum(1 for e in rig.events(t0, rig.t + 1e-9) if e.kind == k) for k in K}
    res = [press_release(rig, force_gf, pk.hold, pk.rest, pk.press_ramp) for _ in range(n)]
    t1 = rig.t
    rig.pedal(False)
    rig.run(0.0, 0.5)
    up = {k: sum(1 for e in rig.events(t1 - 1e-9, rig.t + 1e-9) if e.kind == k) for k in K}   # pedal_up は t1 ちょうど
    rig.pedal(False)
    return res, down, up


def partial_return(rig: Rig, force_gf: float, back_mm: float, n: int = 3, hold: float = 0.15) -> dict:
    """押して最下点で落ち着かせ、力を 0 にして前端が back_mm だけ上がったら押し直す、を n 回。最後に離す。
    戻り: 押し直しごとの物理の打弦の数と hammer_strike の数、捨てた数、押し直す瞬間のジャックの回転。"""
    rig.fresh()
    act = rig.act
    dt = act.dt
    ev_n0, ph0 = rig.ev.count(K.HAMMER_STRIKE), rig.n_phys
    rig.run(force_gf, hold)
    first = (rig.n_phys - ph0, rig.ev.count(K.HAMMER_STRIKE) - ev_n0)
    rows = []
    for _ in range(n):
        bottom = act.key.front_dip()
        for _ in range(int(0.5 / dt)):
            rig.step(0.0)
            if act.key.front_dip() <= bottom - back_mm * 1e-3 or act.key.front_dip() < 0.2e-3:
                break
        jd = act.jack_rot_deg()
        p0, e0, r0 = rig.n_phys, rig.ev.count(K.HAMMER_STRIKE), rig.ev.n_rejected
        rig.run(force_gf, 0.3)
        rows.append(dict(phys=rig.n_phys - p0, strikes=rig.ev.count(K.HAMMER_STRIKE) - e0,
                         rejected=rig.ev.n_rejected - r0, jack_deg=jd))
    rig.run(0.0, 0.6)
    return dict(force_gf=force_gf, back_mm=back_mm, first=first, rows=rows)


def repeat_period(rig: Rig, force_gf: float, period: float, n: int = 10) -> list[tuple[int, int]]:
    """周期 period(半分押す・半分離す)で n 回。1 回ごとの (物理の打弦, hammer_strike)。"""
    rig.fresh()
    out = []
    for _ in range(n):
        p0, e0 = rig.n_phys, rig.ev.count(K.HAMMER_STRIKE)
        rig.run(force_gf, period / 2, 0.005)
        rig.run(0.0, period / 2)
        out.append((rig.n_phys - p0, rig.ev.count(K.HAMMER_STRIKE) - e0))
    return out


# ====================================================================== 音の測定
def default_params():
    """演奏の既定の音(GUI と同じ)。"""
    return load_with_preset(None)


def string_params():
    """弦の音だけ(機構音・打弦の雑音・リミッターなし。響板は通す)のパラメータ。音の大きさ・明るさ・減衰の測定用。"""
    return replace(default_params(), mech=MechanismParams(), strike_noise=StrikeNoiseParams(), limiter=LimiterParams())


def shift_events(evs: list[Event], t0: float) -> list[Event]:
    return [Event(e.kind, e.t_sim - t0, e.t_wall, e.key_id, e.string_id, e.data) for e in evs]


def centroid(y: np.ndarray, t: float, n: int = 4096) -> float:
    a = int(t * FS)
    seg = y[a:a + n].astype(float)
    X = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))) ** 2
    f = np.fft.rfftfreq(len(seg), 1 / FS)
    return float((X * f).sum() / max(X.sum(), 1e-30))


def db(x: float) -> float:
    return 20 * math.log10(max(x, 1e-12))


def env_db(y: np.ndarray, win_s: float = 0.010) -> tuple[np.ndarray, np.ndarray]:
    """10 ms ごとの RMS [dB] と、その窓の中心の時刻。"""
    n = int(win_s * FS)
    m = len(y) // n
    r = np.sqrt(np.mean(y[:m * n].astype(float).reshape(m, n) ** 2, axis=1))
    return 20 * np.log10(np.maximum(r, 1e-12)), (np.arange(m) + 0.5) * win_s


def first_partial_hz(y: np.ndarray, t0: float, t1: float, f_guess: float = F0_TARGET) -> float:
    """第 1 倍音の周波数: Hann 窓 + 16 倍のゼロ詰め + 対数振幅の放物線補間。"""
    seg = y[int(t0 * FS):int(t1 * FS)].astype(float)
    nfft = 16 * len(seg)
    X = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), nfft))
    f = np.fft.rfftfreq(nfft, 1 / FS)
    band = (f > f_guess * 0.95) & (f < f_guess * 1.05)
    i = int(np.argmax(np.where(band, X, 0)))
    a, b, c = np.log(X[i - 1:i + 2])
    d = 0.5 * (a - c) / (a - 2 * b + c)
    return float(f[i] + d * (f[1] - f[0]))


@dataclass
class Sound:
    force_gf: float
    pedal: bool
    velocity: float = float("nan")
    t_strike: float = float("nan")     # 押し始めから [s]
    peak_db: float = float("nan")      # 弦の音(機構音なし)の最大値 [dBFS]
    centroid_hz: float = float("nan")  # 打弦の 0.1 s 後のスペクトルの重心 [Hz](弦の音)
    t_touch: float | None = None       # 押し始めから [s]
    t40_s: float | None = None         # damper_touch から −40 dB まで [s]
    drop_db: float = float("nan")      # 離してから(ペダルなしの t40 と同じ時間で)何 dB 下がったか
    events: list = field(default_factory=list)
    y_mech: np.ndarray | None = None


def measure_sound(rig: Rig, force_gf: float, pedal: bool, pt, ps) -> Sound:
    rig.fresh()
    if pedal:
        rig.pedal(True)
        rig.run(0.0, 0.3)
    t0 = rig.t
    rig.run(force_gf, HOLD_SOUND_S)
    rig.run(0.0, AFTER_SOUND_S)
    evs = shift_events(rig.events(t0 - 1.0, rig.t + 1e-9), t0)
    if pedal:
        rig.pedal(False)
        rig.run(0.0, 0.5)
    r = Sound(force_gf, pedal, events=evs)
    # 押す前にダンパーが上がっていた(ペダル)なら、その状態から合成を始める
    pre = [e for e in evs if e.t_sim < 0]
    evs_r = [Event(e.kind, 0.0, e.t_wall, e.key_id, e.string_id, e.data) for e in pre] + [e for e in evs if e.t_sim >= 0]
    dur = HOLD_SOUND_S + AFTER_SOUND_S
    y = render_offline(evs_r, FS, dur, ps)
    r.y_mech = render_offline(evs_r, FS, dur, pt)
    st = [e for e in evs if e.kind == K.HAMMER_STRIKE]
    if st:
        r.velocity, r.t_strike = st[0].data["velocity"], st[0].t_sim
        r.peak_db = db(float(np.abs(y[int(r.t_strike * FS):int((r.t_strike + 0.5) * FS)]).max()))
        r.centroid_hz = centroid(y, r.t_strike + 0.1)
    touch = [e for e in evs if e.kind == K.DAMPER_TOUCH and e.t_sim > HOLD_SOUND_S]
    e_db, tt = env_db(y)
    if touch:
        r.t_touch = touch[0].t_sim
        ref = e_db[(tt > r.t_touch - 0.03) & (tt < r.t_touch)].max()
        after = (tt > r.t_touch) & (e_db < ref - STOP_DB)
        if after.any():
            r.t40_s = float(tt[after][0] - r.t_touch)
    r._env = (e_db, tt)
    return r


def pedal_drop(snd_pedal: Sound, t_touch: float, t40: float) -> float:
    """ペダルありの音が、ペダルなしで damper_touch が出た時刻から t40 の間に何 dB 下がったか。"""
    e_db, tt = snd_pedal._env
    ref = e_db[(tt > t_touch - 0.03) & (tt < t_touch)].max()
    later = e_db[(tt > t_touch + t40 - 0.005) & (tt < t_touch + t40 + 0.005)]
    return float(ref - later.max())


def measure_f0(pt) -> tuple[float, float]:
    """400 gf 相当(2.2 m/s)の打弦をダンパーなしで 4 s 鳴らし、0.5〜4.0 s の第 1 倍音。戻り (Hz, 目標の第 1 倍音 Hz)。"""
    evs = [Event(K.DAMPER_LIFT, 0.0, 0.0, 0, 0, {}), Event(K.HAMMER_STRIKE, 0.01, 0.0, 0, 0, dict(velocity=2.2))]
    y = render_offline(evs, FS, 4.0, pt)
    return first_partial_hz(y, 0.5, 4.0), float(pt.f1_table[0])


# ====================================================================== ハプシコードとの比較
def harpsichord_levels(forces=(50, 80, 120, 200)) -> list[tuple[float, float, float]]:
    """ハプシコード(H6 の鍵盤の鍵 0、既定の音 human_v1 から機構音を外す)を押す力ごとに弾き、
    弦の音の最大値 [dBFS] と 0.1 s 後の重心 [Hz]。戻り [(力 gf, dB, 重心)]。"""
    from src.audio.synths import load_synth_params
    from src.audio.waveguide import render_offline as wg_render
    from src.events.keyboard_events import KeyboardEventLayer
    from src.physics.keyboard import build_keyboard
    hp = replace(load_synth_params(), mech=MechanismParams())
    cid = p.connect(p.DIRECT)
    kbd, _, _ = build_keyboard(cid)
    kbd.settle(0.3)
    dt = kbd.sim.time_step
    out = []
    try:
        for f in forces:
            kbd.reset_to_rest()
            for _ in range(int(0.3 / dt)):
                kbd.set_force(0, 0.0)
                kbd.step()
            ev = KeyboardEventLayer(kbd.n)
            ev.update(0.0, kbd.event_samples())
            n = 0
            for i in range(int(1.2 / dt)):
                kbd.set_force(0, f * GF * min(1.0, (i + 1) * dt / 0.01) if i * dt < 0.6 else 0.0)
                kbd.step()
                n += 1
                ev.update(n * dt, kbd.event_samples())
            evs = ev.events
            pl = [e for e in evs if e.kind == K.PLUCK]
            if not pl:
                out.append((f, float("nan"), float("nan")))
                continue
            y = wg_render(evs, FS, 1.2, hp)
            t = pl[0].t_sim
            out.append((f, db(float(np.abs(y[int(t * FS):int((t + 0.5) * FS)]).max())), centroid(y, t + 0.1)))
    finally:
        p.disconnect(cid)
    return out


# ====================================================================== 実時間の遅れ(音声のプロセス)
def realtime_latency(forces=FORCES_GF, hold: float = 0.5, rest: float = 0.6) -> tuple[list[dict], dict]:
    """物理(DIRECT)を実時間で進め、イベントを音声のプロセスへ送る(GUI の物理のプロセスと同じ流れ。描画なし)。
    押す力ごとに、押す(物理が力を加え始めた時刻)→ 音(DAC から出る推定時刻)と hammer_strike → 音。"""
    from src.audio.process import AudioProcess
    from src.audio.stream import DEFAULT_BLOCKSIZE, DEFAULT_LATENCY
    from src.physics.realtime import wait_until
    audio = AudioProcess(default_params(), blocksize=DEFAULT_BLOCKSIZE, latency=DEFAULT_LATENCY)
    cid = p.connect(p.DIRECT)
    act, _ = build_action(cid, stage="p5")
    act.settle()
    ev = PianoEventLayer(1, sink=audio.post)
    ev.update(0.0, [act.event_sample()])
    dt = act.dt
    plan = []   # (押し始めのステップ, 力)
    n_per = int(round((hold + rest) / dt))
    for j, f in enumerate(forces):
        plan.append((int(0.5 / dt) + j * n_per, f))
    n_total = plan[-1][0] + n_per + int(0.3 / dt)
    press_wall = {}
    step_us = []
    t_start = time.perf_counter()
    for n in range(n_total):
        f = 0.0
        for n0, ff in plan:
            if n0 <= n < n0 + int(hold / dt):
                f = ff * GF * min(1.0, (n - n0 + 1) * dt / 0.01)
                if n == n0:
                    press_wall[ff] = time.perf_counter()
        t0 = time.perf_counter()
        act.set_front_force(f)
        act.step()
        ev.update(act.t, [act.event_sample()])
        step_us.append((time.perf_counter() - t0) * 1e6)
        wait_until(t_start + (n + 1) * dt)
    p.disconnect(cid)
    final = audio.close()
    recs = {r.t_event: r for r in final.get("records", []) if r.kind == "hammer_strike"}
    rows = []
    strikes = [e for e in ev.events if e.kind == K.HAMMER_STRIKE]
    for n0, f in plan:
        t_on = n0 * dt
        s = [e for e in strikes if t_on <= e.t_sim < t_on + hold + rest]
        row = dict(force_gf=f, velocity=float("nan"), press_strike_ms=float("nan"), strike_sound_ms=float("nan"),
                   press_sound_ms=float("nan"))
        if s:
            e = s[0]
            row["velocity"] = e.data["velocity"]
            row["press_strike_ms"] = (e.t_wall - press_wall[f]) * 1e3
            r = recs.get(e.t_wall)
            if r is not None:
                row["strike_sound_ms"] = (r.t_dac - e.t_wall) * 1e3
                row["press_sound_ms"] = (r.t_dac - press_wall[f]) * 1e3
        rows.append(row)
    st = final.get("stats", {})
    info = dict(underflow=st.get("n_underflow"), dac_jump=st.get("n_dac_jump"), late=st.get("n_late"),
                step_us_median=float(np.median(step_us)), step_us_p99=float(np.percentile(step_us, 99)),
                device=audio.describe())
    return rows, info


def audio_available() -> bool:
    if os.environ.get("P6_NO_AUDIO"):
        return False
    try:
        import sounddevice as sd
        sd.query_devices(kind="output")
        return True
    except Exception:
        return False


# ====================================================================== pytest
@pytest.fixture(scope="module")
def rig():
    r = Rig()
    yield r
    r.close()


@pytest.fixture(scope="module")
def cycles(rig):
    return {f: run_cycles(rig, f) for f in CYCLE_FORCES_GF}


@pytest.mark.slow
@pytest.mark.parametrize("force_gf", CYCLE_FORCES_GF)
def test_100_cycles_each_event_once(cycles, force_gf):
    res = cycles[force_gf]
    bad = [i for i, c in enumerate(res) if any(c[k] != 1 for k in FIVE)]
    print(f"{force_gf} gf: " + ", ".join(f"{k.value} once {sum(c[k] == 1 for c in res)}/{len(res)}" for k in FIVE)
          + f"; rejected strikes {sum(c['phys'] for c in res) - sum(c[K.HAMMER_STRIKE] for c in res)}; bad {bad[:10]}")
    assert not bad


def test_pedal_held(rig):
    res, down, up = run_pedal_cycles(rig)
    print(f"pedal down: lift {down[K.DAMPER_LIFT]}, pedal_down {down[K.PEDAL_DOWN]}; per press strikes "
          f"{[c[K.HAMMER_STRIKE] for c in res]}, touches {[c[K.DAMPER_TOUCH] for c in res]}; "
          f"pedal up: touch {up[K.DAMPER_TOUCH]}, pedal_up {up[K.PEDAL_UP]}")
    assert all(c[K.HAMMER_STRIKE] == 1 for c in res)
    assert all(c[K.DAMPER_TOUCH] == 0 for c in res)
    assert up[K.DAMPER_TOUCH] == 1 and up[K.PEDAL_UP] == 1


@pytest.mark.slow
@pytest.mark.parametrize("force_gf", CYCLE_FORCES_GF)
@pytest.mark.parametrize("back_mm", (6.0, 8.0))
def test_partial_return_restrike(rig, force_gf, back_mm):
    """途中まで(ジャックがナックルの下に戻る量)戻して押し直すと、押し直しごとに物理の打弦 1 回・hammer_strike 1 回。"""
    r = partial_return(rig, force_gf, back_mm)
    print(f"{force_gf} gf back {back_mm} mm: first {r['first']}, re-press " +
          ", ".join(f"(phys {x['phys']} strike {x['strikes']} rej {x['rejected']} jack {x['jack_deg']:.2f}°)" for x in r["rows"]))
    assert r["first"] == (1, 1)
    assert all(x["phys"] == 1 and x["strikes"] == 1 for x in r["rows"])


@pytest.mark.slow
@pytest.mark.parametrize("force_gf", CYCLE_FORCES_GF)
def test_fast_repeat(rig, force_gf):
    """周期 300 ms の連打(P4b: 10 回とも打弦 1 回になる最短の周期は 120 gf 200 ms、400 gf 300 ms)。"""
    rr = repeat_period(rig, force_gf, 0.3)
    print(f"{force_gf} gf period 300 ms: (phys, strike) {rr}")
    assert all(x == (1, 1) for x in rr)


@pytest.fixture(scope="module")
def sounds(rig):
    pt = default_params()
    ps = string_params()
    return {(f, ped): measure_sound(rig, f, ped, pt, ps) for f in FORCES_GF for ped in (False, True)}


@pytest.mark.slow
def test_loudness_and_brightness_increase(sounds):
    rr = sorted((s for (f, ped), s in sounds.items() if not ped), key=lambda s: s.velocity)
    for s in rr:
        print(f"{s.force_gf:5.0f} gf: v {s.velocity:.3f} m/s, peak {s.peak_db:6.1f} dB, centroid {s.centroid_hz:5.0f} Hz")
    assert all(not math.isnan(s.velocity) for s in rr)
    assert all(b.peak_db > a.peak_db for a, b in zip(rr, rr[1:]))
    assert all(b.centroid_hz > a.centroid_hz for a, b in zip(rr, rr[1:]))
    assert [s.force_gf for s in rr] == sorted(s.force_gf for s in rr)   # 速さは押す力の順(P4b と同じ)


@pytest.mark.slow
def test_damper_stops_sound(sounds):
    for f in FORCES_GF:
        s, sp = sounds[(f, False)], sounds[(f, True)]
        print(f"{f:5.0f} gf: damper_touch {s.t_touch} s, -40 dB after {s.t40_s} s; pedal: drop in the same time "
              f"{pedal_drop(sp, s.t_touch, s.t40_s):.1f} dB")
        assert s.t_touch is not None and s.t40_s is not None and s.t40_s <= STOP_MAX_S
        assert not any(e.kind == K.DAMPER_TOUCH and 0 <= e.t_sim < HOLD_SOUND_S + AFTER_SOUND_S for e in sp.events)
        assert pedal_drop(sp, s.t_touch, s.t40_s) < 10.0   # ペダル中は止まらない(同じ時間で 10 dB も下がらない)


@pytest.mark.slow
def test_fundamental_frequency():
    f, f_target = measure_f0(string_params())
    c = 1200 * math.log2(f / F0_TARGET)
    print(f"first partial: measured {f:.3f} Hz ({c:+.2f} cents vs target {f_target:.3f} Hz)")
    assert abs(c) <= F0_TOL_CENTS


@pytest.mark.slow
def test_harpsichord_level_constant_piano_level_varies(sounds):
    hl = [x for x in harpsichord_levels() if not math.isnan(x[1])]
    pl = [s.peak_db for (f, ped), s in sounds.items() if not ped]
    print(f"harpsichord string peak by force: {[(f, round(d, 2)) for f, d, _ in hl]}; piano range {max(pl) - min(pl):.1f} dB")
    assert len(hl) >= 3
    assert max(d for _, d, _ in hl) - min(d for _, d, _ in hl) <= 1.0
    assert max(pl) - min(pl) >= 10.0


@pytest.mark.realtime
@pytest.mark.skipif(not audio_available(), reason="音声の出力デバイスがない(または P6_NO_AUDIO)")
def test_realtime_latency():
    rows, info = realtime_latency()
    for r in rows:
        print(f"{r['force_gf']:5.0f} gf: press->strike {r['press_strike_ms']:6.1f} ms, strike->sound {r['strike_sound_ms']:5.1f} ms, "
              f"press->sound {r['press_sound_ms']:6.1f} ms")
    print(info)
    v = [r["strike_sound_ms"] for r in rows]
    assert all(not math.isnan(x) for x in v)
    assert max(v) <= LATENCY_MAX_S * 1e3
    assert info["underflow"] == 0


# ====================================================================== 単体実行: 出力
def threshold_data() -> list[str]:
    """しきい値の根拠: 鍵のフェルトの生の接触(余分な接触の前の離れ・速さ)と、ダンパーの跳ね返り・damper_lift の遅れ。"""
    L = ["== key felt contacts (raw: comp 0 -> +). primary = first in a cycle, extra = the rest", ""]
    for stage in ("p4b", "p5"):
        cid = p.connect(p.DIRECT)
        act, _ = build_action(cid, stage=stage)
        act.settle()
        pk, dt = act.ap.pk, act.dt
        for force in CYCLE_FORCES_GF:
            act.reset_to_rest()
            for _ in range(300):
                act.set_front_force(0.0)
                act.step()
            st = {nm: dict(on=None, minc=0.0, t_off=None) for nm in ("key_felt", "back_felt")}
            prim = {nm: [] for nm in st}
            extra = {nm: [] for nm in st}
            nh, nr = int(round(pk.hold / dt)), int(round(pk.rest / dt))
            for c in range(N_CYCLES):
                seen = {nm: False for nm in st}
                for i in range(nh + nr):
                    act.set_front_force(force * GF * min(1.0, (i + 1) * dt / pk.press_ramp) if i < nh else 0.0)
                    act.step()
                    ff = act.key.felt_fields()
                    for nm, s in st.items():
                        comp, rate = ff[nm + "_comp"], ff[nm + "_rate"]
                        if s["on"] is None:
                            s["on"] = comp > 0
                            continue
                        if not s["on"] and comp > 0:
                            row = (1e3 * max(0.0, rate), -s["minc"] * 1e3,
                                   (act.t - s["t_off"]) * 1e3 if s["t_off"] is not None else float("nan"))
                            (extra if seen[nm] else prim)[nm].append(row)
                            seen[nm] = True
                            s["on"] = True
                        elif s["on"] and comp <= 0:
                            s.update(on=False, minc=0.0, t_off=act.t)
                        if not s["on"]:
                            s["minc"] = min(s["minc"], comp)
            for nm in st:
                fmt = lambda rows, j: (f"{min(r[j] for r in rows):.3f}..{max(r[j] for r in rows):.3f}" if rows else "-")
                L.append(f"{stage} {force:4d} gf {nm:9s}: primary n {len(prim[nm]):3d} sep {fmt(prim[nm], 1)} mm speed "
                         f"{fmt(prim[nm], 0)} mm/s | extra n {len(extra[nm]):3d} sep {fmt(extra[nm], 1)} mm speed "
                         f"{fmt(extra[nm], 0)} mm/s, {fmt(extra[nm], 2)} ms after leaving")
        p.disconnect(cid)
    L += ["", "== damper (p5): raw lift vs lift at separation h, strike, bounce after the return on release", ""]
    cid = p.connect(p.DIRECT)
    act, _ = build_action(cid, stage="p5")
    act.settle()
    d, dt = act.damper, act.dt
    H = (0.1e-3, 0.2e-3, 0.3e-3, 0.5e-3)
    L.append("force_gf | strike_ms | raw_lift_ms | lift_ms at h = 0.1 / 0.2 / 0.3 / 0.5 mm | touch_after_release_ms | "
             "bounce_max_mm")
    for f in (60, 80, 120, 200, 300, 400, 500, 1000, 2000, 3000):
        act.reset_to_rest()
        for _ in range(300):
            act.set_front_force(0.0)
            act.step()
        t0 = act.t
        strike = lift = touch = None
        th = {h: None for h in H}
        bsep = 0.0
        for i in range(int(1.2 / dt)):
            act.set_front_force(f * GF * min(1.0, (i + 1) * dt / 0.01) if i * dt < 0.4 else 0.0)
            s = act.step()
            t = act.t - t0
            strike = t if s is not None and strike is None else strike
            pen = d.head_pen
            if t < 0.4:
                lift = t if lift is None and pen <= 0 else lift
                for h in H:
                    th[h] = t if th[h] is None and pen < -h else th[h]
            else:
                touch = t - 0.4 if touch is None and pen > 0 else touch
                if touch is not None and pen <= 0:
                    bsep = max(bsep, -pen)
        fm = lambda x: "-" if x is None else f"{x * 1e3:.0f}"
        L.append(f"{f:5d} | {fm(strike):>4} | {fm(lift):>4} | " + " / ".join(fm(th[h]) for h in H)
                 + f" | {fm(touch)} | {bsep * 1e3:.3f}")
    p.disconnect(cid)
    return L


def write_outputs() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    OUT.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    rig = Rig()
    L = ["P6: piano event layer and the default sound (C4, 1 key)", ""]
    ep = load_piano_event_params()
    L.append(f"event params: {ep}")
    # --- 100 回・ペダル・連打
    L.append("\n== 100 cycles (no pedal)")
    for f in CYCLE_FORCES_GF:
        res = run_cycles(rig, f)
        L.append(f"{f} gf: " + ", ".join(f"{k.value} once {sum(c[k] == 1 for c in res)}" for k in FIVE)
                 + f"; physics strikes {sum(c['phys'] for c in res)}, hammer_strike {sum(c[K.HAMMER_STRIKE] for c in res)}")
    res, down, up = run_pedal_cycles(rig)
    L.append(f"\n== pedal held, 10 presses at 120 gf: strikes {[c[K.HAMMER_STRIKE] for c in res]}, damper_touch "
             f"{sum(c[K.DAMPER_TOUCH] for c in res)}, damper_lift during presses {sum(c[K.DAMPER_LIFT] for c in res)}; "
             f"pedal down -> damper_lift {down[K.DAMPER_LIFT]}; pedal up -> damper_touch {up[K.DAMPER_TOUCH]}")
    L.append("\n== partial return and re-press (3 re-presses each): physics strikes / hammer_strike / rejected, jack rot at re-press")
    prow = []
    for f in CYCLE_FORCES_GF:
        for b in (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0):
            r = partial_return(rig, f, b)
            for i, x in enumerate(r["rows"]):
                prow.append((f, b, i, x["phys"], x["strikes"], x["rejected"], f"{x['jack_deg']:.2f}"))
            L.append(f"{f:4d} gf back {b:3.1f} mm: " + "  ".join(f"{x['phys']}/{x['strikes']}/{x['rejected']} ({x['jack_deg']:.1f}°)"
                                                         for x in r["rows"]))
    with open(OUT / "p6_partial.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["force_gf", "back_mm", "repress", "physics_strikes", "hammer_strike", "rejected", "jack_rot_deg"])
        w.writerows(prow)
    for f in CYCLE_FORCES_GF:
        for T in (0.3, 0.25, 0.2):
            L.append(f"repeat {f} gf period {T * 1e3:.0f} ms: (phys, strike) {repeat_period(rig, f, T)}")
    # --- 音
    pt = default_params()
    ps = string_params()
    snd = {(f, ped): measure_sound(rig, f, ped, pt, ps) for f in FORCES_GF for ped in (False, True)}
    for (f, ped), s in snd.items():
        wavfile.write(OUT / f"p6_{f}gf{'_pedal' if ped else ''}.wav", int(FS), (np.clip(s.y_mech, -1, 1) * 32767).astype(np.int16))
    L.append("\n== per force (string only for level/centroid; WAVs are the default sound)")
    L.append("force_gf | v_m/s | t_strike_ms | peak_dB | centroid_Hz | t_touch_s | -40dB_after_touch_s | pedal: drop_dB")
    with open(OUT / "p6_forces.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["force_gf", "pedal", "velocity_m_s", "t_strike_ms", "peak_db", "centroid_hz", "t_touch_s",
                    "t_minus40db_after_touch_s", "pedal_drop_db_same_time"])
        for f in FORCES_GF:
            s, sp = snd[(f, False)], snd[(f, True)]
            drop = pedal_drop(sp, s.t_touch, s.t40_s) if s.t_touch and s.t40_s else float("nan")
            L.append(f"{f:5d} | {s.velocity:.3f} | {s.t_strike * 1e3:5.0f} | {s.peak_db:6.1f} | "
                     f"{s.centroid_hz:5.0f} | {s.t_touch} | {s.t40_s} | {drop:.1f}  (pedal: v {sp.velocity:.3f}, "
                     f"peak {sp.peak_db:.1f}, centroid {sp.centroid_hz:.0f})")
            for x, dd in ((s, ""), (sp, f"{drop:.2f}")):
                w.writerow([f, int(x.pedal), f"{x.velocity:.4f}", f"{x.t_strike * 1e3:.1f}",
                            f"{x.peak_db:.2f}", f"{x.centroid_hz:.0f}", x.t_touch or "", x.t40_s or "", dd])
    f0, f0d = measure_f0(ps)
    L.append(f"\n== first partial: measured {f0:.3f} Hz ({1200 * math.log2(f0 / F0_TARGET):+.2f} cents), "
             f"target {f0d:.3f} Hz")
    syn = UnisonSynth(FS, ps)
    dsg = syn.designs[0]
    cents = 1200 * np.log2(dsg.partial_f / dsg.partial_f_target)
    L.append(f"string design: B {dsg.B:.2e}, dispersion {dsg.ap_k} sections (a {dsg.ap_a:.3f}), delay {dsg.n_int} + "
             f"{dsg.d_frac:.3f} samples; partial error vs f_n = n f0 sqrt(1 + B n^2) [cents]: "
             + ", ".join(f"n{n} {cents[n - 1]:+.1f}" for n in (2, 5, 10, 15, 20, 23, 30, 40) if n <= len(cents)))
    L.append("T60 [s] design/target: " + ", ".join(f"n{n} {dsg.partial_T60[n - 1]:.2f}/{dsg.partial_T60_target[n - 1]:.2f}"
                                                   for n in (1, 2, 5, 10, 20) if n <= len(cents)))
    # --- 連打の音
    def record(fn, name: str, pedal: bool = False) -> None:
        rig.fresh()
        if pedal:
            rig.pedal(True)
            rig.run(0.0, 0.3)
        t0 = rig.t
        fn()
        evs = shift_events(rig.events(t0 - 1.0, rig.t + 1e-9), t0)
        if pedal:
            rig.pedal(False)
            rig.run(0.0, 0.5)
        evs = [Event(e.kind, max(0.0, e.t_sim), e.t_wall, e.key_id, e.string_id, e.data) for e in evs]
        y = render_offline(evs, FS, max(e.t_sim for e in evs) + 1.5, pt)
        wavfile.write(OUT / f"{name}.wav", int(FS), (np.clip(y, -1, 1) * 32767).astype(np.int16))
        L.append(f"{name}.wav: strikes {sum(e.kind == K.HAMMER_STRIKE for e in evs)}, peak {db(float(np.abs(y).max())):.1f} dBFS")

    def rep():
        for _ in range(8):
            rig.run(120, 0.15, 0.005)
            rig.run(0.0, 0.15)

    def partial():
        act = rig.act
        rig.run(400, 0.15)
        for _ in range(4):
            bottom = act.key.front_dip()
            for _ in range(500):
                rig.step(0.0)
                if act.key.front_dip() <= bottom - 6e-3:
                    break
            rig.run(400, 0.3)
        rig.run(0.0, 0.5)

    L.append("\n== repeated strikes (WAV)")
    record(rep, "p6_repeat")
    record(rep, "p6_repeat_pedal", pedal=True)
    record(partial, "p6_partial")
    rig.close()
    # --- ハプシコードとの比較
    hl = harpsichord_levels()
    L.append("\n== harpsichord (H6 key 0, human_v1 without mechanism sounds): force_gf, string peak dB, centroid Hz")
    L += [f"  {f:5.0f} gf: {d:6.2f} dB, {c:5.0f} Hz" for f, d, c in hl]
    # --- 実時間
    lat = None
    if audio_available():
        lat, info = realtime_latency()
        with open(OUT / "p6_latency.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["force_gf", "velocity_m_s", "press_to_strike_ms", "strike_to_sound_ms", "press_to_sound_ms"])
            for r in lat:
                w.writerow([r["force_gf"], f"{r['velocity']:.3f}", f"{r['press_strike_ms']:.1f}", f"{r['strike_sound_ms']:.1f}",
                            f"{r['press_sound_ms']:.1f}"])
        L.append(f"\n== real time (physics DIRECT in this process + audio process; no GUI): {info}")
        L.append("force_gf | press->strike ms | strike->sound ms | press->sound ms")
        L += [f"{r['force_gf']:5d} | {r['press_strike_ms']:6.1f} | {r['strike_sound_ms']:5.1f} | {r['press_sound_ms']:6.1f}"
              for r in lat]
    L += ["", *threshold_data()]
    L.append(f"\n(total {time.perf_counter() - t_start:.0f} s)")
    (OUT / "p6_thresholds.txt").write_text("\n".join(L[L.index("== key felt contacts (raw: comp 0 -> +). primary = first in a cycle, extra = the rest"):]) + "\n")
    (OUT / "p6_summary.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    # --- グラフ
    fig, ax = plt.subplots(2, 2, figsize=(12, 8.5))
    rr = [snd[(f, False)] for f in FORCES_GF]
    rp = [snd[(f, True)] for f in FORCES_GF]
    a = ax[0, 0]
    a.plot(FORCES_GF, [s.velocity for s in rr], "o-", label="no pedal")
    a.plot(FORCES_GF, [s.velocity for s in rp], "x--", label="pedal")
    a.set_xscale("log"), a.set_xlabel("press force [gf]"), a.set_ylabel("hammer speed at strike [m/s]"), a.grid(alpha=.3), a.legend()
    a = ax[0, 1]
    a.plot(FORCES_GF, [s.peak_db for s in rr], "o-", label="piano (default, string)")
    a.plot([x[0] for x in hl], [x[1] for x in hl], "s-", label="harpsichord (human_v1, string)")
    a.set_xscale("log"), a.set_xlabel("press force [gf]"), a.set_ylabel("string peak [dBFS]"), a.grid(alpha=.3), a.legend()
    a = ax[1, 0]
    a.plot(FORCES_GF, [s.centroid_hz for s in rr], "o-", label="piano")
    a.plot([x[0] for x in hl], [x[2] for x in hl], "s-", label="harpsichord")
    a.set_xscale("log"), a.set_xlabel("press force [gf]"), a.set_ylabel("spectral centroid 0.1 s after onset [Hz]")
    a.grid(alpha=.3), a.legend()
    a = ax[1, 1]
    if lat:
        a.plot([r["force_gf"] for r in lat], [r["press_sound_ms"] for r in lat], "o-", label="press -> sound")
        a.plot([r["force_gf"] for r in lat], [r["press_strike_ms"] for r in lat], "x--", label="press -> hammer_strike")
        a.plot([r["force_gf"] for r in lat], [r["strike_sound_ms"] for r in lat], "^-", label="hammer_strike -> sound")
        a.axhline(40, color="gray", ls=":", lw=1)
    a.set_xscale("log"), a.set_yscale("log"), a.set_xlabel("press force [gf]"), a.set_ylabel("latency [ms]"), a.grid(alpha=.3)
    a.legend()
    fig.tight_layout()
    fig.savefig(OUT / "p6.png", dpi=110)
    print(f"-> {OUT}")


if __name__ == "__main__":
    write_outputs()
