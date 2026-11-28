"""H5 ヘッドレステスト: 物理 → イベント層 → 仮の音(オフライン)。

押す→保持→離す を 100 回、リセットなしで連続して繰り返し、KeyEventDetector でイベントを作る。
音はデバイスを使わずに、同じ ToySynth でイベントの t_sim の位置に置いて合成し、WAV に書き出す。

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
from src.audio.toy_synth import ToySynth, load_voice_params, render_offline  # noqa: E402
from src.events.detector import (REJECT_DUPLICATE, REJECT_NOT_LIFTED, REJECT_NOT_RISING,  # noqa: E402
                                 KeyEventDetector)
from src.events.types import Event, EventKind  # noqa: E402
from src.physics.jack import build  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "output"
N_CYCLES = 100
SETTLE_S = 0.3
OFFLINE_FS = 48000.0   # オフライン合成のレート(デバイスを使わないので固定でよい。合成側はレートに依存しない)

# 音の判定のしきい値(テスト側の仮置き)
ON_WINDOW_S = 0.020    # pluck のあとこの時間のうちに…
ON_PEAK_RATIO = 0.25   # …ピークが 1 音の振幅(toy_voice.yaml の amplitude)のこの割合以上なら「音が始まった」
OFF_MARGIN_S = 0.001   # damper_touch + damper_release + これ 以降を「止まっているはず」の区間とする(丸めの余裕)
OFF_PEAK = 1e-4        # その区間(次の pluck まで)のピークがこれ未満なら「十分小さい」(−80 dBFS。振幅 0.08 から −58 dB)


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


def analyze(det: KeyEventDetector, press_t: np.ndarray, period: float, y: np.ndarray, fs: float, vp) -> dict:
    n = len(press_t)
    cyc = lambda e: int(e.t_sim // period)  # noqa: E731
    order_ok, on_ok, off_ok, mech_ok = [], [], [], []
    on_peak, off_peak, phys_delay = [], [], []
    plucks = [e for e in det.events if e.kind == EventKind.PLUCK]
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
            on_ok.append(pk >= ON_PEAK_RATIO * vp.amplitude)
            phys_delay.append(pl[0].t_sim - press_t[i])
        if tc:
            a = int(round((tc[0].t_sim + vp.damper_release + OFF_MARGIN_S) * fs))
            nxt = [e.t_sim for e in plucks if e.t_sim > tc[0].t_sim]
            b = int(round(nxt[0] * fs)) if nxt else len(y)
            pk = float(np.abs(y[a:b]).max()) if b > a else 0.0
            off_peak.append(pk)
            off_ok.append(pk < OFF_PEAK)
    return dict(order_ok=np.array(order_ok), mech_ok=np.array(mech_ok), on_ok=np.array(on_ok), off_ok=np.array(off_ok),
                on_peak=np.array(on_peak), off_peak=np.array(off_peak), phys_delay=np.array(phys_delay),
                n_pluck=det.count(EventKind.PLUCK), n_lift=det.count(EventKind.DAMPER_LIFT),
                n_touch=det.count(EventKind.DAMPER_TOUCH), n_pass=det.count(EventKind.PASS_DOWN),
                rejected=dict(det.rejected), n_rejected=det.n_rejected,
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
    vp, _ = load_voice_params()
    y = render_offline(det.events, OFFLINE_FS, len(press_t) * period, vp)
    a = analyze(det, press_t, period, y, OFFLINE_FS, vp)
    paths = save(det, y, OFFLINE_FS)
    L = [
        f"events: damper_lift {a['n_lift']}, pluck {a['n_pluck']}, damper_touch {a['n_touch']}, pass_down {a['n_pass']} "
        f"({len(press_t)} presses)",
        f"order lift<pluck<touch: {int(a['order_ok'].sum())}/{len(press_t)}",
        f"rejected plucks (safety net): {a['n_rejected']} {a['rejected']}",
        f"sound on : {int(a['on_ok'].sum())}/{len(a['on_ok'])} (peak in {ON_WINDOW_S*1e3:.0f} ms after pluck "
        f">= {ON_PEAK_RATIO * vp.amplitude:.3f}; min {a['on_peak'].min():.4f})",
        f"sound off: {int(a['off_ok'].sum())}/{len(a['off_ok'])} (peak from touch+{(vp.damper_release + OFF_MARGIN_S)*1e3:.0f} ms "
        f"to next pluck < {OFF_PEAK:g}; max {a['off_peak'].max():.2e})",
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


# ---------------------------------------------------------------- 仮の音
def test_retrigger_same_key():
    """前の音が鳴っている間に同じ鍵で pluck: 前の音は retrigger_release で消え、同時に鳴るのは 2 音まで。"""
    vp, _ = load_voice_params()
    fs = OFFLINE_FS
    syn = ToySynth(fs, vp)
    syn.handle(Event(EventKind.PLUCK, 0, 0, 0, 0))
    syn.render(int(0.1 * fs))
    syn.handle(Event(EventKind.PLUCK, 0.1, 0, 0, 0))
    assert syn.n_active == 2
    syn.render(int((vp.retrigger_release + 0.001) * fs))
    assert syn.n_active == 1


def test_frequency_independent_of_rate():
    """合成はレートに依存しない: 44.1 kHz と 48 kHz で基本周波数が設定値の ±1% 以内。"""
    vp, _ = load_voice_params()
    for fs in (44100.0, 48000.0):
        y = render_offline([Event(EventKind.PLUCK, 0, 0, 0, 0)], fs, 1.0, vp).astype(float)
        spec = np.abs(np.fft.rfft(y * np.hanning(len(y)), 8 * len(y)))
        f = np.fft.rfftfreq(8 * len(y), 1 / fs)
        band = (f > vp.frequency * 0.5) & (f < vp.frequency * 1.5)
        f0 = f[band][np.argmax(spec[band])]
        assert abs(f0 / vp.frequency - 1) < 0.01, (fs, f0)


if __name__ == "__main__":
    *_, text, paths = run_all()
    print(text)
    print("\n".join(str(x) for x in paths))
