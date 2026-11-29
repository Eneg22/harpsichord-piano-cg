"""音色調整ツール: スライダーで音色のパラメータを動かし、その場で 1 音を合成して参照音と聞き比べる。

実行:  .venv/bin/python tools/tone_tuner.py [--note C4|E4|G4|C5] [--preset 名前]
       ピアノ(PA5): .venv/bin/python tools/tone_tuner.py --instrument piano [--note C4|D#4|F#4|A4|C5] [--force 200]
                    [--preset 名前](tools/tone_tuner_piano.py。使い方は docs/tone_tuner.md)
操作:  スライダーを動かす → 「合成 ▶」(またはスペースキー)で合成して鳴らす。「参照 ▶」(または r キー)で参照音。
       音の切り替え(左下)、4' のあり/なし(チェック)、プリセットの保存・読み込み(名前の欄 + ボタン)。
       画面右下に、鳴らした音と参照音の数値(明るさ・偶数倍音と奇数倍音の差・帯域ごとのエネルギー)を出す。
       右上のグラフは発音後 0.03〜0.33 s の倍音の強さ(● 偶数、○ 奇数。灰色 = 参照音)。

何を合成するか: 既定の音(spec。A4 の標準 = 弦 + うなり + 弾き始め + 響板 + 機構音)の 1 鍵だけを、スライダーの値で
  差し替えて合成する(src/audio/waveguide.py をそのまま使う。spec は書き換えない)。
  イベントは物理(押す力 ×1)と同じ順番と時刻: damper_lift −19 ms → pluck 0 → key_bottom +8 ms(408 mm/s)→
  jack_rail +9 ms(321 mm/s)→ 2.56 s 押したまま → damper_touch → key_rest +1 ms(82 mm/s)。
  (時刻と速さは tests/a4_physics.py〔C1 で削除。Git の履歴に残る〕 で測った値。物理をここで動かすと 1 回 1 秒以上かかるので、値で持つ)
  合成はオフライン(1 音 0.1〜0.2 s)で作り、sounddevice で鳴らすだけ(反応の速さを優先)。
  合成と参照音は、どちらも発音後 1 s の RMS を −20 dBFS にそろえて鳴らす(音色だけを比べるため)。

スライダーと spec の対応(人間が決めたあと spec に反映するときの目安。プリセットの YAML にも同じ名前で書く):
  four_ft_db      4' の音量(8' に対する dB)          → four_foot.level_db(チェック「4' あり」→ enabled)
  four_ft_beta    4' の弾く位置 β4(弦長に対する比)   → four_foot.beta_coef
  four_ft_T60     4' の T60 の倍率                    → four_foot.T60_scale_coef
  beta8           8' の弾く位置 β8                    → pluck.beta_coef
  low_db          8' の第 1〜3 倍音の強さ dB          → pluck.low_partials_db(励振に低い倍音だけの倍率。waveguide._low_shelf)
  sb527, sb1117   響板の低い共鳴(527 Hz・1117 Hz)の高さ dB → soundboard.resonances.gains_db の該当する番号
  hi6k, hi85      響板の山(6041 Hz・8543 Hz、Q 4)の高さ dB → soundboard.resonances の 7・8 番目(human_v1 で足した)
                  (参照音 11 音に共通の山の位置。tests/diag_a5.py〔C1 で削除。Git の履歴に残る〕。spec にない場合は足す。0 dB なら何もしない)
「spec の値に戻す」は、起動時に読んだ spec(load_waveguide_params)から上の値を作る(defaults)。
  scrape          こすれ音の強さ                      → attack.scrape.in.level_coef
  mech_db         機構音の大きさ dB(全部の種類に)  → mechanism.sounds.*.level_db に足す
"""
from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import sounddevice as sd
import yaml
from matplotlib.widgets import Button, CheckButtons, RadioButtons, Slider, TextBox

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_BACKEND = matplotlib.get_backend()      # 画面ありのバックエンド(macOS では macosx)
from analysis import harpsichord_a0 as a0  # noqa: E402
# A0 の解析モジュールは読み込むと matplotlib を Agg(画面なし)に切り替えるので、元に戻す
if matplotlib.get_backend() != _BACKEND:
    plt.switch_backend(_BACKEND)
from src.audio.soundboard import SoundboardParams  # noqa: E402
from src.audio.waveguide import load_waveguide_params, render_offline  # noqa: E402
from src.events.types import Event, EventKind  # noqa: E402

PRESET_DIR = ROOT / "tools" / "tone_presets"
NOTES = {"C4": 60, "E4": 64, "G4": 67, "C5": 72}
PRE = 0.2              # 合成の pluck の時刻 [s]
DUR = 3.2              # 合成の長さ [s]
PLAY_S = 3.0           # 鳴らす長さ(発音の 0.1 s 前から)[s]
PLAY_RMS_DB = -20.0
HI_PEAKS = ((6041.0, 4.0), (8543.0, 4.0))   # 響板に足す山(周波数 Hz, Q)。tests/diag_a5.py〔C1 で削除。Git の履歴に残る〕 の参照音に共通の山
BANDS = (0, 500, 1000, 2000, 4000, 8000, 16000)
WIN = (0.03, 0.33)     # 倍音の強さ・帯域を測る窓(発音から)[s]。A5 の包絡と同じ

# (名前, 表示, 最小, 最大, 刻み)。既定値は spec(下の defaults())
SLIDERS = [
    ("four_ft_db", "4' の音量 dB", -12.0, 6.0, 0.5),
    ("four_ft_beta", "4' の弾く位置 β4", 0.03, 0.5, 0.005),
    ("four_ft_T60", "4' の T60 倍率", 0.25, 2.0, 0.05),
    ("beta8", "8' の弾く位置 β8", 0.03, 0.5, 0.005),
    ("low_db", "8' 第1〜3倍音 dB", -9.0, 3.0, 0.5),
    ("sb527", "響板 527 Hz の山 dB", -3.0, 6.0, 0.1),
    ("sb1117", "響板 1117 Hz の山 dB", -3.0, 6.0, 0.1),
    ("hi6k", "響板 6.0 kHz に足す山 dB", -6.0, 9.0, 0.5),
    ("hi85", "響板 8.5 kHz に足す山 dB", -6.0, 9.0, 0.5),
    ("scrape", "こすれ音の強さ", 0.0, 1.0, 0.02),
    ("mech_db", "機構音 dB", -18.0, 6.0, 0.5),
]


SB_SLIDERS = (("sb527", 527.0, 4.78), ("sb1117", 1117.0, 5.39)) + tuple(
    (k, f, q) for k, (f, q) in zip(("hi6k", "hi85"), HI_PEAKS))


def _sb_index(sb, f: float) -> int | None:
    """spec の響板で、周波数 f(±2%)の共鳴の番号。なければ None。"""
    for i, fi in enumerate(sb.freqs_hz):
        if abs(fi / f - 1) < 0.02:
            return i
    return None


def defaults(base) -> dict:
    """spec の値(= 今の既定の音)を読む。spec の響板にない山(6 kHz・8.5 kHz)は 0 dB(足さない)。
    4' が spec で無効なら、チェックを外し、音量は −12 dB から始める。"""
    sb = base.soundboard
    out = dict(four_ft_on=base.four_ft_db is not None,
               four_ft_db=base.four_ft_db if base.four_ft_db is not None else -12.0,
               four_ft_beta=base.four_ft_beta if base.four_ft_beta is not None else base.beta,
               four_ft_T60=base.four_ft_T60_scale, beta8=base.beta, low_db=base.low_partial_db,
               scrape=base.noise_level, mech_db=base.mech.strength_db)
    for k, f, _ in SB_SLIDERS:
        i = _sb_index(sb, f)
        out[k] = sb.gains_db[i] if i is not None else 0.0
    return out


def make_params(base, midi: int, v: dict):
    # 響板: スライダーの 4 つの山は、spec にあればその高さを置き換え、なければ足す(Q は SB_SLIDERS)
    sb = base.soundboard
    freqs, qs, gains = list(sb.freqs_hz), list(sb.q), list(sb.gains_db)
    for k, f, q in SB_SLIDERS:
        i = _sb_index(sb, f)
        if i is None:
            freqs.append(f)
            qs.append(q)
            gains.append(v[k])
        else:
            gains[i] = v[k]
    sb2 = SoundboardParams(enabled=sb.enabled, freqs_hz=tuple(freqs), q=tuple(qs), gains_db=tuple(gains),
                           output_gain_db=sb.output_gain_db)
    # 1 鍵だけ作る(lowest_midi をその音に、鍵の数 1)。うなり・こすれ音の種は MIDI 番号で決まるので鍵盤のときと同じ音
    return replace(base, lowest_midi=midi, n_keys=1, beta=v["beta8"], low_partial_db=v["low_db"], soundboard=sb2,
                   noise_level=v["scrape"], mech=replace(base.mech, strength_db=v["mech_db"]),
                   four_ft_db=v["four_ft_db"] if v["four_ft_on"] else None, four_ft_beta=v["four_ft_beta"],
                   four_ft_T60_scale=v["four_ft_T60"])


def events() -> list[Event]:
    def e(kind, t, **d):
        return Event(kind, PRE + t, 0.0, 0, 0, d)
    return [e(EventKind.DAMPER_LIFT, -0.019), e(EventKind.PLUCK, 0.0),
            e(EventKind.KEY_BOTTOM, 0.008, speed_mm_s=408.0), e(EventKind.JACK_RAIL, 0.009, speed_mm_s=321.0),
            e(EventKind.DAMPER_TOUCH, 2.562), e(EventKind.KEY_REST, 2.563, speed_mm_s=82.0)]


# ------------------------------------------------------------------ 測る(合成と参照音で同じ手順)

def power_spec(x: np.ndarray, sr: int, onset: float, t0: float, t1: float):
    """窓 [t0, t1] のパワースペクトル(ステレオは L/R のパワー平均。A5 と同じ)。"""
    x = x if x.ndim == 2 else x[:, None]
    i0, i1 = int((onset + t0) * sr), int((onset + t1) * sr)
    n_fft = 1 << int(np.ceil(np.log2((i1 - i0) * 2)))
    w = np.hanning(i1 - i0)
    P = sum(np.abs(np.fft.rfft(x[i0:i1, c] * w, n=n_fft)) ** 2 for c in range(x.shape[1])) / x.shape[1]
    return np.fft.rfftfreq(n_fft, 1 / sr), P


def centroids(m: np.ndarray, sr: int, onset: float, t: float = 0.1):
    """0.1 s の明るさ。A0 と同じ(4096 点のハン窓、振幅で重みづけ、前後 5 フレームの中央値)と、パワーで重みづけした値。"""
    hop, n = int(0.010 * sr), 4096
    k0 = int(onset * sr)
    cs, cp = [], []
    fr = np.fft.rfftfreq(n, 1 / sr)
    for j in range(-2, 3):
        i = k0 + int(round(t * sr)) - n // 2 + j * hop
        S = np.abs(np.fft.rfft(m[i:i + n] * np.hanning(n)))
        cs.append((S * fr).sum() / S.sum())
        cp.append((S ** 2 * fr).sum() / (S ** 2).sum())
    return float(np.median(cs)), float(np.median(cp))


def measure(x: np.ndarray, sr: int, f0: float, B: float) -> dict:
    m = x.mean(axis=1) if x.ndim == 2 else x
    onset, _ = a0.detect_onset(m, sr)
    fr, P = power_spec(x, sr, onset, *WIN)
    n = np.arange(1, int(min(30, 15000 / f0)) + 1)
    fn = n * f0 * np.sqrt(1 + B * n * n)
    E = np.array([P[(fr >= f - 0.25 * f0) & (fr < f + 0.25 * f0)].sum() for f in fn])
    L = 10 * np.log10(E / E.sum() + 1e-30)
    ex = np.full(len(L), np.nan)
    ex[1:-1] = L[1:-1] - 0.5 * (L[:-2] + L[2:])
    ev, od = ex[1::2], ex[2::2]          # n = 2, 4, … / n = 3, 5, …
    eo = float((np.nanmedian(ev) - np.nanmedian(od)) / 2)
    tot = P[fr < 16000].sum()
    bands = [10 * np.log10(P[(fr >= lo) & (fr < hi)].sum() / tot) for lo, hi in zip(BANDS[:-1], BANDS[1:])]
    c_amp, c_pow = centroids(m, sr, onset)
    return dict(onset=onset, n=n, L=L, eo=eo, bands=bands, cent=c_amp, cent_pow=c_pow,
                low3=float(10 * np.log10(E[:3].sum() / E.sum())))


def loudness_fit(m: np.ndarray, sr: int, onset: float) -> np.ndarray:
    i0 = max(0, int((onset - 0.1) * sr))
    seg = m[i0:i0 + int(PLAY_S * sr)].astype(float)
    a = int((onset * sr) - i0)
    rms = np.sqrt(np.mean(seg[a:a + sr] ** 2))
    seg = seg * 10 ** (PLAY_RMS_DB / 20) / max(rms, 1e-9)
    f = int(0.05 * sr)
    seg[-f:] *= np.linspace(1, 0, f)
    return np.clip(seg, -1, 1).astype(np.float32)


# ------------------------------------------------------------------ 画面

class Tuner:
    def __init__(self, note: str, preset: str | None):
        self.base, _ = load_waveguide_params()
        self.sr = int(sd.query_devices(kind="output")["default_samplerate"])   # デバイスの既定のレート(CLAUDE.md)
        self.note = note
        self.vals = defaults(self.base)
        self.ref_cache: dict[str, tuple] = {}
        self.syn_audio = None
        self.syn_m = None
        self.dirty = True
        self.pmap = {e["sounding_note"]: (fn, e) for fn, e in a0.load_pitch_map().items()}
        self._build()
        if preset:
            self.load_preset(preset)
        self.show_ref()

    # ---- 画面の組み立て
    def _build(self):
        fonts = {f.name for f in matplotlib.font_manager.fontManager.ttflist}
        if "Hiragino Sans" in fonts:
            plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]
        for k in ("keymap.home", "keymap.save", "keymap.fullscreen"):
            plt.rcParams[k] = [x for x in plt.rcParams[k] if x not in ("r", "s", "f", " ")]
        self.fig = plt.figure("音色調整ツール", figsize=(14, 8.5))
        self.sl = {}
        y = 0.93
        for key, label, lo, hi, st in SLIDERS:
            ax = self.fig.add_axes([0.16, y, 0.25, 0.028])
            s = Slider(ax, label, lo, hi, valinit=self.vals[key], valstep=st)
            s.label.set_fontsize(9)
            s.on_changed(lambda v, k=key: self._set(k, v))
            self.sl[key] = s
            y -= 0.052
        self.chk = CheckButtons(self.fig.add_axes([0.16, y - 0.005, 0.08, 0.035]), ["4' あり"], [self.vals["four_ft_on"]])
        self.chk.on_clicked(lambda _: self._set("four_ft_on", self.chk.get_status()[0]))
        self.rad = RadioButtons(self.fig.add_axes([0.02, 0.06, 0.08, 0.17]), list(NOTES), active=list(NOTES).index(self.note))
        self.rad.on_clicked(self._note)
        self.b_syn = Button(self.fig.add_axes([0.12, 0.17, 0.09, 0.05]), "合成 ▶ (space)")
        self.b_syn.on_clicked(lambda _: self.play_synth())
        self.b_ref = Button(self.fig.add_axes([0.22, 0.17, 0.09, 0.05]), "参照 ▶ (r)")
        self.b_ref.on_clicked(lambda _: self.play_ref())
        self.b_stop = Button(self.fig.add_axes([0.32, 0.17, 0.07, 0.05]), "止める")
        self.b_stop.on_clicked(lambda _: sd.stop())
        self.tb = TextBox(self.fig.add_axes([0.16, 0.10, 0.15, 0.04]), "プリセット名 ", initial="my_preset")
        self.b_save = Button(self.fig.add_axes([0.32, 0.10, 0.07, 0.04]), "保存")
        self.b_save.on_clicked(lambda _: self.save_preset(self.tb.text.strip()))
        self.b_load = Button(self.fig.add_axes([0.32, 0.055, 0.07, 0.04]), "読み込み")
        self.b_load.on_clicked(lambda _: self.load_preset(self.tb.text.strip()))
        self.b_reset = Button(self.fig.add_axes([0.16, 0.055, 0.15, 0.04]), "spec の値に戻す")
        self.b_reset.on_clicked(lambda _: self.apply(defaults(self.base)))
        self.ax = self.fig.add_axes([0.48, 0.47, 0.5, 0.47])
        self.tax = self.fig.add_axes([0.48, 0.02, 0.5, 0.36])     # 数値の表(等幅の日本語フォントがないので表で揃える)
        self.tax.axis("off")
        self.status = self.fig.text(0.02, 0.01, "", fontsize=9)
        self.fig.canvas.mpl_connect("key_press_event", self._key)

    def _key(self, ev):
        if ev.key == " ":
            self.play_synth()
        elif ev.key == "r":
            self.play_ref()

    def _set(self, k, v):
        self.vals[k] = bool(v) if k == "four_ft_on" else float(v)
        self.dirty = True

    def _note(self, label):
        self.note = label
        self.dirty = True
        self.syn_m = None
        self.show_ref()

    def apply(self, vals: dict):
        for k, v in vals.items():
            if k in self.sl:
                self.sl[k].set_val(v)
            elif k == "four_ft_on" and self.chk.get_status()[0] != bool(v):
                self.chk.set_active(0)
        self.vals.update(vals)
        self.dirty = True

    # ---- 参照音
    def ref(self):
        if self.note not in self.ref_cache:
            fn, e = self.pmap[self.note]
            x, sr, _ = a0.load(a0.REF_DIR / fn)
            m = x.mean(axis=1)
            onset, _ = a0.detect_onset(m, sr)
            f0p, _, _ = a0.f0_pyin(m, sr, onset, e["nominal_hz_A440"])
            rows, _ = a0.partial_peaks(m, sr, onset, f0p)
            f0, B, _ = a0.fit_B([r for r in rows if r["ok"]])
            meas = measure(x, sr, f0, B)
            audio = loudness_fit(m, sr, onset)
            if sr != self.sr:     # 参照音のレートがデバイスと違えば、線形補間で合わせる(聞くためだけ)
                t = np.arange(int(len(audio) * self.sr / sr)) / self.sr
                audio = np.interp(t, np.arange(len(audio)) / sr, audio).astype(np.float32)
            self.ref_cache[self.note] = (meas, audio)
        return self.ref_cache[self.note]

    def show_ref(self):
        self.status.set_text(f"{self.note}: 参照音を読んでいます…")
        self.fig.canvas.draw_idle()
        self.ref()
        self.redraw()

    def play_ref(self):
        sd.stop()
        sd.play(self.ref()[1], self.sr)

    # ---- 合成
    def render(self):
        t = time.perf_counter()
        midi = NOTES[self.note]
        p = make_params(self.base, midi, self.vals)
        y = render_offline(events(), self.sr, DUR, p).astype(float)
        self.syn_m = measure(y, self.sr, p.f0(0), p.B(p.f0(0)))
        self.syn_audio = loudness_fit(y, self.sr, self.syn_m["onset"])
        self.dirty = False
        self.status.set_text(f"{self.note}: 合成 {time.perf_counter() - t:.2f} s(ピーク {np.abs(y).max():.3f})")
        self.redraw()

    def play_synth(self):
        if self.dirty or self.syn_audio is None:
            self.render()
        sd.stop()
        sd.play(self.syn_audio, self.sr)

    # ---- 表示
    def redraw(self):
        rm = self.ref()[0]
        ax = self.ax
        ax.clear()
        for m, col, lab in ((rm, "0.55", "参照音"), (self.syn_m, "C3", "合成")):
            if m is None:
                continue
            n, L = m["n"], m["L"]
            ax.plot(n, L, "-", color=col, lw=1, label=lab)
            ax.plot(n[1::2], L[1::2], "o", color=col, ms=5)                  # 偶数
            ax.plot(n[::2], L[::2], "o", color=col, ms=5, mfc="none")       # 奇数
        ax.set_xlabel("倍音の番号 n(● 偶数、○ 奇数)")
        ax.set_ylabel("dB(倍音の合計 = 0)")
        ax.set_title(f"{self.note}: 発音後 {WIN[0]}〜{WIN[1]} s の倍音の強さ")
        ax.grid(alpha=.3)
        ax.legend(loc="upper right")
        ax.set_ylim(-50, 0)

        def f(m, k, fmt):
            return "—" if m is None else format(m[k], fmt)
        sm = self.syn_m
        rows = [["明るさ 0.1 s [Hz]", f(sm, "cent", ".0f"), f(rm, "cent", ".0f"), "A0 と同じ(振幅で重み)。目安 4800 ±20%"],
                ["パワーの重心 [Hz]", f(sm, "cent_pow", ".0f"), f(rm, "cent_pow", ".0f"), "パワーで重み。強い低い倍音に引かれる"],
                ["偶数 − 奇数 [dB]", f(sm, "eo", "+.1f"), f(rm, "eo", "+.1f"), "偶数倍音が両隣より強い量(4' が効く)"],
                ["第1〜3倍音 [dB]", f(sm, "low3", "+.1f"), f(rm, "low3", "+.1f"), "倍音全体に対する割合(太さの目安)"]]
        bands = ["<0.5k", "0.5–1k", "1–2k", "2–4k", "4–8k", "8–16k"]
        brows = [["参照音"] + [f"{b:.1f}" for b in rm["bands"]]]
        if sm is not None:
            brows = [["合成"] + [f"{b:.1f}" for b in sm["bands"]]] + brows + \
                    [["差"] + [f"{a - b:+.1f}" for a, b in zip(sm["bands"], rm["bands"])]]
        ax = self.tax
        ax.clear()
        ax.axis("off")
        t1 = ax.table(cellText=rows, colLabels=["", "合成", "参照音", ""], cellLoc="left", loc="upper left",
                      colWidths=[0.22, 0.1, 0.1, 0.58], bbox=[0, 0.45, 1, 0.55])
        t2 = ax.table(cellText=brows, colLabels=["帯域 [dB]"] + bands, cellLoc="center", loc="lower left",
                      colWidths=[0.16] + [0.14] * 6, bbox=[0, 0, 1, 0.38])
        for t in (t1, t2):
            t.auto_set_font_size(False)
            t.set_fontsize(9)
            for c in t.get_celld().values():
                c.set_edgecolor("0.85")
        ax.text(0, 0.40, f"帯域ごとのエネルギー(16 kHz 未満の全体に対して、発音後 {WIN[0]}〜{WIN[1]} s)",
                fontsize=9, transform=ax.transAxes)
        self.fig.canvas.draw_idle()

    # ---- プリセット
    def save_preset(self, name: str):
        if not name:
            return
        PRESET_DIR.mkdir(parents=True, exist_ok=True)
        out = dict(name=name, saved=time.strftime("%Y-%m-%d %H:%M"), note=self.note,
                   params={k: (bool(v) if k == "four_ft_on" else round(float(v), 4)) for k, v in self.vals.items()})
        if self.syn_m is not None and not self.dirty:
            # 保存したときの数値(合成のみ。参考)。numpy の数は YAML に書けないので float にする
            out["measured"] = dict(centroid_0_1s_hz=int(round(float(self.syn_m["cent"]))),
                                   even_minus_odd_db=round(float(self.syn_m["eo"]), 2),
                                   bands_db=[round(float(b), 1) for b in self.syn_m["bands"]])
        path = PRESET_DIR / f"{name}.yaml"
        path.write_text("# 音色調整ツール(tools/tone_tuner.py)のプリセット。spec ではない(人間が決めてから spec に反映する)\n"
                        + yaml.safe_dump(out, allow_unicode=True, sort_keys=False), encoding="utf-8")
        self.status.set_text(f"保存しました: {path.relative_to(ROOT)}")
        self.fig.canvas.draw_idle()

    def load_preset(self, name: str):
        path = PRESET_DIR / f"{name}.yaml"
        if not path.exists():
            names = sorted(p.stem for p in PRESET_DIR.glob("*.yaml"))
            self.status.set_text(f"見つかりません: {name}(あるもの: {', '.join(names)})")
            self.fig.canvas.draw_idle()
            return
        d = yaml.safe_load(path.read_text(encoding="utf-8"))
        vals = defaults(self.base)
        vals.update(d.get("params", {}))
        self.apply(vals)
        self.tb.set_val(name)
        self.status.set_text(f"読み込みました: {name}")
        self.fig.canvas.draw_idle()


def main():
    ap = argparse.ArgumentParser()
    # PA5: 楽器の選択。既定はハプシコード(今までの動作のまま)。piano は tools/tone_tuner_piano.py
    ap.add_argument("--instrument", choices=["harpsichord", "piano"], default="harpsichord")
    ap.add_argument("--note", default=None, help="ハプシコード: C4 E4 G4 C5 / ピアノ: C4 D#4 F#4 A4 C5(既定 C4)")
    ap.add_argument("--force", type=int, default=200, help="ピアノだけ: 押す力 gf(tools/piano_strike_table.yaml の値)")
    ap.add_argument("--preset", default=None, help="tools/tone_presets/<名前>.yaml を読んで始める")
    args = ap.parse_args()
    if args.instrument == "piano":
        from tone_tuner_piano import NOTES as PIANO_NOTES, main_piano
        if args.note is not None and args.note not in PIANO_NOTES:
            ap.error(f"--note は {list(PIANO_NOTES)} のどれか")
        main_piano(args.note, args.force, args.preset)
        return
    if args.note is None:
        args.note = "C4"
    elif args.note not in NOTES:
        ap.error(f"--note は {list(NOTES)} のどれか")
    Tuner(args.note, args.preset)
    plt.show()


if __name__ == "__main__":
    main()
