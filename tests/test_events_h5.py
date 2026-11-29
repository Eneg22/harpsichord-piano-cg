"""H5 ヘッドレステスト: 物理 → イベント層 → 音(オフライン)。

押す→保持→離す を 100 回、リセットなしで連続して繰り返し、KeyEventDetector でイベントを作る。
音はデバイスを使わずに、演奏の既定の音(src/audio/synths.py の load_synth_params、human_v1)でイベントの t_sim の位置に
置いて合成し、WAV に書き出す。音が始まる・止まるの判定は弦の音だけ(機構音を外す。鍵の戻りの音 key_rest は
damper_touch の後に鳴るため)。WAV は機構音を含む。
C2: 前は H5 の仮の音(src/audio/toy_synth.py、spec/audio/toy_voice.yaml)で合成していた。仮の音を消したので、既定の音にした。
  守る内容(100 回の打鍵で毎回、pluck で音が始まり damper_touch で止まる)は同じ。しきい値は既定の音に合わせて決め直した(下)。

pytest:      .venv/bin/python -m pytest tests/test_events_h5.py -s
単体実行:    .venv/bin/python tests/test_events_h5.py
出力(tests/output/):
  h5_events.wav  … 100 回分の音(16 bit、OFFLINE_FS)
  h5_events.csv  … イベントの一覧
"""
from __future__ import annotations

import csv
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pybullet as p
import pytest
from scipy.io import wavfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dataclasses import replace  # noqa: E402

from src.audio.mechanism import MechanismParams  # noqa: E402
from src.audio.synths import load_synth_params  # noqa: E402
from src.audio.waveguide import WaveguideSynth, render_offline  # noqa: E402
from src.events.detector import (REJECT_DUPLICATE, REJECT_NOT_LIFTED, REJECT_NOT_RISING,  # noqa: E402
                                 KeyEventDetector)
from src.events.types import Event, EventKind  # noqa: E402
from src.physics.jack import build  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "output"
N_CYCLES = 100
SETTLE_S = 0.3
OFFLINE_FS = 48000.0   # オフライン合成のレート(デバイスを使わないので固定でよい。合成側はレートに依存しない)

# 音の判定のしきい値(テスト側の仮置き。C2 で既定の音に合わせて決め直した)
ON_WINDOW_S = 0.020    # pluck のあとこの時間のうちに…
ON_PEAK_RATIO = 0.25   # …ピークが「1 回だけ弾いた音の同じ窓のピーク」(ref_on_peak、C4 で 約 0.18)のこの割合以上なら「音が始まった」
OFF_RELEASES = 2.0     # damper_touch + damper_release × これ 以降を「止まっているはず」の区間とする。
                       #   damper_release = damper_T60 + ramp = 85 ms。8' はこの時間で −66 dB だが、4' の弦(human_v1 で既定)は
                       #   ゆっくり止まり 85 ms で −30 dB、150 ms で −83 dB(C2 の測定)。そこで 2 倍(170 ms)待つ
OFF_PEAK = 1e-4        # その区間のピークがこれ未満なら「十分小さい」(−80 dBFS。止める前の 約 0.09 から −59 dB)
EXC_MARGIN_S = 0.005   # 区間の終わり: 次の pluck、または「その pluck の励振を足し終わる時刻 − これ」の早い方(下の注意)
# 注意(C2 の 1 回目で見つけ、2 回目で直した): 弾き始めの励振は 8' が 0.511 s、4' が 0.461 s の長さで、4' は終わりで約 0.5 の値
#   (こすれ音を弦の中に入れる形の、雑音の積分の残り)が残ったまま切れていた。その段差が、発音の約 0.46 s 後に小さな音
#   (C4 で 約 0.029、弾いた直後のピークの −17 dB)になっていた。2 回目で、残りの値から 0 へ 0.1 s でなめらかに下げる部分を
#   後ろに足した(src/audio/waveguide.py の _fade_tail。8'・4' とも。励振の長さは 4' 0.561 s、8' 0.611 s になる)。
#   「止まる」の判定は励振を足し終わる前まで、励振を足し終わったあとは test_no_click_at_end_of_excitation で分けて確かめる。


def run_cycles(n_cycles: int = N_CYCLES, period_s: float | None = None):
    """period_s を渡すと連打: 保持と休止を等分して周期を短くする(H4 の連打のテストと同じ決め方)。"""
    cid = p.connect(p.DIRECT)
    try:
        asm, inp, _ = build(cid, plectrum=True, tongue=True)
        asm.settle(SETTLE_S)
        dt = asm.sim.time_step
        hold, rest = (inp.hold, inp.rest) if period_s is None else ((period_s - inp.press_ramp) / 2,) * 2
        spc = int(round((inp.press_ramp + hold + rest) / dt))
        t_rel = inp.press_ramp + hold
        det = KeyEventDetector(key_id=0, string_id=0)
        press_t = []
        for c in range(n_cycles):
            press_t.append(c * spc * dt)
            for s in range(spc):
                tc = s * dt
                asm.set_front_force(inp.press_force * min(1.0, tc / inp.press_ramp) if tc < t_rel else 0.0)
                asm.step()
                det.update((c * spc + s + 1) * dt, asm.event_sample())
        return det, np.array(press_t), spc * dt, t_rel
    finally:
        p.disconnect(cid)


H5_KINDS = (EventKind.DAMPER_LIFT, EventKind.PLUCK, EventKind.DAMPER_TOUCH)
A4_KINDS = (EventKind.KEY_BOTTOM, EventKind.KEY_REST)


def string_params():
    """既定の音から機構音を外したもの(弦の音だけ。音の始まり・止まりの判定用)。"""
    return replace(load_synth_params(), mech=MechanismParams())


def ref_on_peak(vp, fs: float) -> float:
    """C4 を 1 回だけ弾いたときの、pluck から ON_WINDOW_S のピーク(ダンパーは上げておく)。"""
    y = render_offline([Event(EventKind.DAMPER_LIFT, 0.0, 0, 0, 0), Event(EventKind.PLUCK, 0.01, 0, 0, 0)], fs, 0.1, vp)
    a = int(round(0.01 * fs))
    return float(np.abs(y[a:a + int(ON_WINDOW_S * fs)]).max())


def exc_end_s(vp, fs: float) -> float:
    """C4 の励振を足し終わるまでの時間 [s](8' と 4' の短い方)。"""
    syn = WaveguideSynth(fs, vp)
    lens = [syn.exc_len[0]] + [src.syn.exc_len[0] for src in syn.body_sources if hasattr(src, "syn")]
    return float(min(lens)) / fs


def analyze(det: KeyEventDetector, press_t: np.ndarray, period: float, y: np.ndarray, fs: float, vp) -> dict:
    n = len(press_t)
    cyc = lambda e: int(e.t_sim // period)  # noqa: E731
    order_ok, on_ok, off_ok, mech_ok = [], [], [], []
    on_peak, off_peak, phys_delay, tail_peak = [], [], [], []
    plucks = [e for e in det.events if e.kind == EventKind.PLUCK]
    on_ref = ref_on_peak(vp, fs)
    off_after = vp.damper_release * OFF_RELEASES
    exc_end = exc_end_s(vp, fs)
    for i in range(n):
        evs = [e for e in det.events if cyc(e) == i and e.kind in H5_KINDS]
        kinds = [e.kind for e in sorted(evs, key=lambda e: e.t_sim)]
        order_ok.append(kinds == [EventKind.DAMPER_LIFT, EventKind.PLUCK, EventKind.DAMPER_TOUCH])
        # A4: 機構の接触は 1 打鍵に key_bottom 1 回(pluck の後)と key_rest 1 回(離した後)
        mk = [e.kind for e in sorted(det.events, key=lambda e: e.t_sim) if cyc(e) == i and e.kind in A4_KINDS + H5_KINDS]
        mech_ok.append(mk.count(EventKind.KEY_BOTTOM) == 1 and mk.count(EventKind.KEY_REST) == 1
                       and mk.index(EventKind.PLUCK) < mk.index(EventKind.KEY_BOTTOM) < mk.index(EventKind.KEY_REST)
                       if EventKind.PLUCK in mk and EventKind.KEY_BOTTOM in mk and EventKind.KEY_REST in mk else False)
        pl = [e for e in evs if e.kind == EventKind.PLUCK]
        tc = [e for e in evs if e.kind == EventKind.DAMPER_TOUCH]
        if pl:
            a = int(round(pl[0].t_sim * fs))
            pk = float(np.abs(y[a:a + int(ON_WINDOW_S * fs)]).max())
            on_peak.append(pk)
            on_ok.append(pk >= ON_PEAK_RATIO * on_ref)
            phys_delay.append(pl[0].t_sim - press_t[i])
        if tc:
            a = int(round((tc[0].t_sim + off_after) * fs))
            nxt = [e.t_sim for e in plucks if e.t_sim > tc[0].t_sim]
            b_next = int(round(nxt[0] * fs)) if nxt else len(y)
            b = min(b_next, int(round((pl[0].t_sim + exc_end - EXC_MARGIN_S) * fs))) if pl else b_next
            pk = float(np.abs(y[a:b]).max()) if b > a else 0.0
            off_peak.append(pk)
            off_ok.append(pk < OFF_PEAK)
            tail_peak.append(float(np.abs(y[max(a, b):b_next]).max()) if b_next > max(a, b) else 0.0)
    return dict(order_ok=np.array(order_ok), mech_ok=np.array(mech_ok), on_ok=np.array(on_ok), off_ok=np.array(off_ok),
                on_peak=np.array(on_peak), off_peak=np.array(off_peak), phys_delay=np.array(phys_delay),
                tail_peak=np.array(tail_peak), exc_end=exc_end,
                n_pluck=det.count(EventKind.PLUCK), n_lift=det.count(EventKind.DAMPER_LIFT),
                n_touch=det.count(EventKind.DAMPER_TOUCH), n_pass=det.count(EventKind.PASS_DOWN),
                rejected=dict(det.rejected), n_rejected=det.n_rejected, on_ref=on_ref, off_after=off_after,
                max_step=float(np.abs(np.diff(y)).max()), peak=float(np.abs(y).max()))


def save(det: KeyEventDetector, y: np.ndarray, fs: float) -> list[Path]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    wav = OUT_DIR / "h5_events.wav"
    wavfile.write(wav, int(fs), (np.clip(y, -1, 1) * 32767).astype(np.int16))
    path = OUT_DIR / "h5_events.csv"
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["kind", "t_sim_s", "key_id", "string_id", "t_detect_sim_s", "release_speed_mm_s", "front_dip_mm"])
        for e in det.events:
            d = e.data
            w.writerow([e.kind.value, f"{e.t_sim:.4f}", e.key_id, e.string_id,
                        f"{d['t_detect_sim']:.4f}" if "t_detect_sim" in d else "",
                        f"{d['release_speed'] * 1e3:.1f}" if "release_speed" in d else "",
                        f"{d['front_dip'] * 1e3:.3f}" if "front_dip" in d else ""])
    return [wav, path]


def run_all():
    det, press_t, period, t_rel = run_cycles()
    vp = string_params()
    y = render_offline(det.events, OFFLINE_FS, len(press_t) * period, vp)
    a = analyze(det, press_t, period, y, OFFLINE_FS, vp)
    y_wav = render_offline(det.events, OFFLINE_FS, len(press_t) * period, load_synth_params())   # 聞く用(機構音あり)
    paths = save(det, y_wav, OFFLINE_FS)
    L = [
        f"events: damper_lift {a['n_lift']}, pluck {a['n_pluck']}, damper_touch {a['n_touch']}, pass_down {a['n_pass']} "
        f"({len(press_t)} presses)",
        f"order lift<pluck<touch: {int(a['order_ok'].sum())}/{len(press_t)}",
        f"rejected plucks (safety net): {a['n_rejected']} {a['rejected']}",
        f"sound on : {int(a['on_ok'].sum())}/{len(a['on_ok'])} (peak in {ON_WINDOW_S*1e3:.0f} ms after pluck "
        f">= {ON_PEAK_RATIO * a['on_ref']:.3f}; min {a['on_peak'].min():.4f})",
        f"sound off: {int(a['off_ok'].sum())}/{len(a['off_ok'])} (peak from touch+{a['off_after']*1e3:.0f} ms "
        f"to min(next pluck, pluck+{(a['exc_end'] - EXC_MARGIN_S)*1e3:.0f} ms) < {OFF_PEAK:g}; max {a['off_peak'].max():.2e})",
        f"after the excitation ends (to next pluck): max {a['tail_peak'].max():.2e} (C2: was the click at the end of the 4' excitation)",
        f"physics delay press->pluck (sim): {a['phys_delay'].mean()*1e3:.1f} ms "
        f"({a['phys_delay'].min()*1e3:.0f}..{a['phys_delay'].max()*1e3:.0f})",
        f"wav peak {a['peak']:.3f}, max sample step {a['max_step']:.4f}",
    ]
    return det, a, "\n".join(L), paths


# ---------------------------------------------------------------- pytest(物理 100 回)
@pytest.fixture(scope="module")
def result():
    det, a, text, _ = run_all()
    print("\n" + text)
    return det, a


@pytest.mark.smoke
def test_pluck_count_equals_presses(result):
    _, a = result
    assert a["n_pluck"] == N_CYCLES and a["n_lift"] == N_CYCLES and a["n_touch"] == N_CYCLES


def test_order_every_cycle(result):
    _, a = result
    assert a["order_ok"].all(), np.nonzero(~a["order_ok"])


def test_mechanism_contacts_every_cycle(result):
    """A4: 100 回の打鍵すべてで key_bottom 1 回(pluck の後)と key_rest 1 回。"""
    _, a = result
    assert a["mech_ok"].all(), np.nonzero(~a["mech_ok"])


def test_no_rejected_plucks(result):
    _, a = result
    assert a["n_rejected"] == 0, a["rejected"]


def test_sound_starts_on_each_pluck(result):
    _, a = result
    assert len(a["on_ok"]) == N_CYCLES and a["on_ok"].all()


def test_sound_stops_after_damper_touch(result):
    _, a = result
    assert len(a["off_ok"]) == N_CYCLES and a["off_ok"].all(), a["off_peak"].max()


def test_no_click_at_end_of_excitation(result):
    """C2(2 回目)で直した: 4' の励振の終わりの段差を、なめらかに 0 へ下げる(waveguide.py の _fade_tail)。"""
    _, a = result
    assert a["tail_peak"].max() < OFF_PEAK, a["tail_peak"].max()


# ---------------------------------------------------------------- 安全網(合成した状態の並びで)
def _smp(ds, force, tip_dz, vel):
    return SimpleNamespace(ds_contact=ds, pl_force=force, pl_normal_z=1.0, pl_tip_dz=tip_dz, pl_angle=0.0, pl_fz=0.0,
                           front_dip=0.0, jack_rise=0.0, jack_vel=vel)


def _pluck_seq(det, t0, ds, vel):
    """爪が下から弦に触れ(力 > 0)、次のステップで弦の上へ抜ける = PlectrumMonitor の pluck。"""
    det.update(t0, _smp(ds, 0.1, +1e-4, vel))
    return det.update(t0 + 1e-3, _smp(ds, 0.0, -1e-4, vel))


def test_safety_net_rejects():
    det = KeyEventDetector()
    det.update(0.0, _smp(True, 0, 1e-3, 0))           # 初期状態: ダンパーが触れている
    _pluck_seq(det, 0.01, ds=True, vel=0.1)           # ダンパーが離れる前 → 捨てる
    det.update(0.02, _smp(False, 0, 1e-3, 0.1))       # damper_lift
    _pluck_seq(det, 0.03, ds=False, vel=-0.1)         # 下降中 → 捨てる
    assert [e.kind for e in _pluck_seq(det, 0.04, ds=False, vel=0.1)] == [EventKind.PLUCK]
    _pluck_seq(det, 0.05, ds=False, vel=0.1)          # 同じ打鍵で 2 回目 → 捨てる
    det.update(0.06, _smp(True, 0, 1e-3, -0.1))       # damper_touch
    det.update(0.07, _smp(True, 0, 1e-3, -0.1))       # 触れたまま → 何も出ない(重複しない)
    assert [e.kind for e in det.events] == [EventKind.DAMPER_LIFT, EventKind.PLUCK, EventKind.DAMPER_TOUCH]
    assert det.rejected == {REJECT_NOT_LIFTED: 1, REJECT_NOT_RISING: 1, REJECT_DUPLICATE: 1}


# ---------------------------------------------------------------- 音源(既定の音)
def test_retrigger_same_key():
    """鳴っている鍵を同じ鍵でもう一度弾く: 音源の数は鍵ごとに 1 つのまま(n_active = 1)、出力は有限で、
    2 回目のあとも音が続く。
    C2: 前は仮の音で「前の音が retrigger_release で消え、同時に鳴るのは 2 音まで」(仮の音は 1 回ごとに声を割り当てた)。
      既定の音は鍵ごとに 1 本の弦(導波管)で、2 回目の励振は鳴っている振動に重ねる(waveguide.py の pluck)ので、
      「音源が増えない・壊れない」を守る形にした。"""
    vp = string_params()
    fs = OFFLINE_FS
    syn = WaveguideSynth(fs, vp)
    syn.handle(Event(EventKind.DAMPER_LIFT, 0, 0, 0, 0))
    syn.handle(Event(EventKind.PLUCK, 0, 0, 0, 0))
    syn.render(int(0.1 * fs))
    syn.handle(Event(EventKind.PLUCK, 0.1, 0, 0, 0))
    assert syn.n_active == 1
    y = syn.render(int(0.05 * fs)).astype(float)
    assert np.isfinite(y).all() and np.abs(y).max() < 1.0
    assert np.abs(y).max() >= ON_PEAK_RATIO * ref_on_peak(vp, fs)
    assert syn.n_active == 1


def test_frequency_independent_of_rate():
    """合成はレートに依存しない: 44.1 kHz と 48 kHz で、C4 の第 1 倍音が設計の値(平均律 A=440)の ±1% 以内。
    C2: 前は仮の音で同じことを確かめていた(既定の音に変えた。基本周波数の ±2 セントは test_waveguide_a1 が確かめる)。"""
    vp = string_params()
    for fs in (44100.0, 48000.0):
        evs = [Event(EventKind.DAMPER_LIFT, 0, 0, 0, 0), Event(EventKind.PLUCK, 0, 0, 0, 0)]
        y = render_offline(evs, fs, 1.0, vp).astype(float)
        spec = np.abs(np.fft.rfft(y * np.hanning(len(y)), 8 * len(y)))
        f = np.fft.rfftfreq(8 * len(y), 1 / fs)
        f_ref = vp.f0(0)
        band = (f > f_ref * 0.5) & (f < f_ref * 1.5)
        f0 = f[band][np.argmax(spec[band])]
        assert abs(f0 / f_ref - 1) < 0.01, (fs, f0)


if __name__ == "__main__":
    *_, text, paths = run_all()
    print(text)
    print("\n".join(str(x) for x in paths))
