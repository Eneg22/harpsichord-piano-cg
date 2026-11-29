"""PA5: 音色調整ツールのピアノ版。tools/tone_tuner.py --instrument piano から呼ぶ(ハプシコードの画面・操作と同じ使い方)。

実行:  .venv/bin/python tools/tone_tuner.py --instrument piano [--note C4|D#4|F#4|A4|C5] [--force 200] [--preset 名前]
操作:  つまみを動かす → 「合成 ▶」(またはスペースキー)で合成して鳴らす。「PA4 ▶」(または b キー)で、同じ音・同じ強さの
       PA4 の既定の音(つまみがすべて既定値)を鳴らす(聞き比べ)。左下で音と押す力を選ぶ。
       プリセットの保存・読み込み(名前の欄 + ボタン)、「既定値に戻す」(PA4 の値)。
       右上のグラフは発音後 0.03〜0.33 s の倍音の強さ(赤 = つまみの音、灰 = PA4)。右下は大きさと明るさの数値。
       録音は鳴らさない(録音は測定専用。CLAUDE.md)。

何を合成するか: PA4 の音(src/audio/piano_unison.py、spec/audio/piano.yaml)の 13 鍵の音源をそのまま作り、選んだ 1 鍵だけ打つ
  (13 鍵のまま作るのは、雑音・機構音の種と鍵ごとの値が GUI と同じになるようにするため)。つまみの当てはめ方は
  src/audio/piano_preset.py(GUI の --preset と同じ関数)。値を変えたら、次に「合成 ▶」を押したときに作り直す。
  イベント: tools/piano_strike_table.yaml(物理で C4 を押す力ごとに測った damper_lift / hammer_strike / key_bottom の
  時刻と速さ。ほかの音にも同じ表を使う)→ HOLD 秒押したまま → damper_touch / key_rest。
  鳴らす大きさ: ハプシコードのツールと違い、大きさをそろえない(強さによる音量の違いを聞くため)。GUI と同じ出力の大きさで鳴らす。
  PA6: 出力は GUI と同じ(全体の音量 spec の output.pa6_master_gain + リミッター)。「全体の音量」のつまみはその上からの差。
"""
from __future__ import annotations

import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import sounddevice as sd
import yaml
from matplotlib.widgets import Button, RadioButtons, Slider, TextBox

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.audio import piano_preset as PP  # noqa: E402
from src.audio.limiter import LimiterParams  # noqa: E402
from src.audio.mechanism import MechanismParams  # noqa: E402
from src.audio.piano_noise import StrikeNoiseParams  # noqa: E402
from src.audio.piano_unison import UnisonParams, UnisonSynth, load_unison_params  # noqa: E402
from src.audio.soundboard import SoundboardParams  # noqa: E402
from src.events.types import Event, EventKind  # noqa: E402

TABLE = ROOT / "tools" / "piano_strike_table.yaml"
NOTES = {"C4": 0, "D#4": 3, "F#4": 6, "A4": 9, "C5": 12}   # 鍵の番号(PA2〜PA4 で測った 5 音)
PRE = 0.2              # hammer_strike の時刻 [s]
HOLD = 2.5             # 押したままの長さ(hammer_strike から damper_touch まで)[s]
DUR = 3.3              # 合成の長さ [s]
WIN = (0.03, 0.33)     # 倍音の強さを測る窓(発音から)[s]。ハプシコードのツールと同じ


def load_table(path: Path = TABLE) -> dict[int, dict]:
    """押す力 gf → 表の 1 行。"""
    d = yaml.safe_load(path.read_text(encoding="utf-8"))
    return {int(r["force_gf"]): r for r in d["forces"]}


def strike_events(row: dict, key: int, hold: float = HOLD) -> list[Event]:
    """表の 1 行 → 鍵 key のイベント(hammer_strike が PRE、damper_touch が PRE + hold)。"""
    def ev(e, t0):
        data = {k: e[k] for k in ("velocity", "speed_mm_s") if k in e}
        return Event(EventKind(e["kind"]), t0 + e["t_s"], 0.0, key, key, data)
    return [ev(e, PRE) for e in row["press"]] + [ev(e, PRE + hold) for e in row["release"]]


_DESIGNS: dict = {}
_REF_RMS: dict = {}


class CachedSynth(UnisonSynth):
    """UnisonSynth と同じ音。弦の設計(分散のあてはめ。13 鍵 × 3 本で 約 2.4 s)と基準の大きさを、値が同じならキャッシュから使う。
    なぜ: つまみの多く(K・p・質量・響板・雑音・音量)は弦の設計を変えないので、毎回設計し直すと反応が遅い。
    設計が変わるのは T60・調律のずれ・打点のつまみだけ(キーにその値を含める)。src/audio/piano_unison.py は変えない。"""

    def _design(self, k, j):
        key = (self.fs, k, j, self.p.wg, self.p.detune_cents[j], self.p.alpha, self.p.T60_exp_pitch, self.p.f1_table)
        if key not in _DESIGNS:
            _DESIGNS[key] = super()._design(k, j)
        return _DESIGNS[key]

    def _reference_rms(self):
        # UnisonSynth._reference_rms と同じ(C4 を v_ref で打った 1 周期の RMS。響板・雑音・機構音なし)。CachedSynth で作る
        p = replace(self.p, wg=replace(self.p.wg, n_keys=1), mech=MechanismParams(), master_gain_db=0.0,
                    soundboard=SoundboardParams(), strike_noise=StrikeNoiseParams(), limiter=LimiterParams())
        if (self.fs, p) not in _REF_RMS:
            tmp = CachedSynth(self.fs, p, _calibrate=False)
            tmp.strike(0, self.p.v_ref)
            y = tmp.render(int(round(self.fs / self.p.f1_table[0])))
            _REF_RMS[(self.fs, p)] = float(np.sqrt(np.mean(y.astype(float) ** 2)))
        return _REF_RMS[(self.fs, p)]


def render(params: UnisonParams, key: int, row: dict, fs: float) -> np.ndarray:
    """src/audio/piano_unison.py の render_offline と同じ手順(イベントをそのサンプルに置く)を CachedSynth で。"""
    syn = CachedSynth(fs, params)
    total = int(round(DUR * fs))
    out = np.zeros(total)
    pos = 0
    for ev in sorted(strike_events(row, key), key=lambda e: e.t_sim):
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


def measure(y: np.ndarray, fs: float, params: UnisonParams, key: int) -> dict:
    """倍音の強さ(dBFS、窓 WIN)・明るさ(0.1 s、振幅で重み)・大きさ(ピーク、はじめの 1 s の RMS)。"""
    f0, B = params.wg.f0_table[key], params.wg.B_table[key]
    i0, i1 = int((PRE + WIN[0]) * fs), int((PRE + WIN[1]) * fs)
    n_fft = 1 << int(np.ceil(np.log2((i1 - i0) * 2)))
    w = np.hanning(i1 - i0)
    P = np.abs(np.fft.rfft(y[i0:i1] * w, n=n_fft)) ** 2 / (w ** 2).sum() * 2 / (i1 - i0)
    fr = np.fft.rfftfreq(n_fft, 1 / fs)
    n = np.arange(1, int(min(30, 15000 / f0)) + 1)
    fn = n * f0 * np.sqrt(1 + B * n * n)
    E = np.array([P[(fr >= f - 0.25 * f0) & (fr < f + 0.25 * f0)].sum() for f in fn])
    L = 10 * np.log10(E + 1e-30)
    # 明るさ: 0.1 s のスペクトルの重心(4096 点、振幅で重み。ハプシコードのツール・PA0 と同じ)
    m = 4096
    c = int((PRE + 0.1) * fs)
    S = np.abs(np.fft.rfft(y[c - m // 2:c + m // 2] * np.hanning(m)))
    cent = float((S * np.fft.rfftfreq(m, 1 / fs)).sum() / max(S.sum(), 1e-30))
    seg = y[int(PRE * fs):int((PRE + 1.0) * fs)]
    return dict(n=n, L=L, cent=cent, peak_db=float(20 * np.log10(max(np.abs(y).max(), 1e-12))),
                rms_db=float(20 * np.log10(max(np.sqrt(np.mean(seg ** 2)), 1e-12))))


def playable(y: np.ndarray, fs: float) -> np.ndarray:
    """鳴らす部分(発音の 0.1 s 前から終わりまで。終わりは 50 ms でフェード)。大きさはそろえない。"""
    seg = y[int((PRE - 0.1) * fs):].copy()
    f = int(0.05 * fs)
    seg[-f:] *= np.linspace(1, 0, f)
    return np.clip(seg, -1, 1).astype(np.float32)


def _work(params: UnisonParams, key: int, row: dict, sr: int) -> tuple[np.ndarray, dict]:
    """計算のプロセスで動く: 合成して、鳴らす部分と測った値を返す。"""
    y = render(params, key, row, sr)
    return playable(y, sr), measure(y, sr, params, key)


class PianoTuner:
    def __init__(self, note: str, force: int, preset: str | None):
        # PA4 の音色 + PA6 の出力(全体の音量 + リミッター。GUI と同じ)。書き換えない。「全体の音量」のつまみはこの上からの差
        self.base = load_unison_params(pa6=True)[0]
        self.sr = int(sd.query_devices(kind="output")["default_samplerate"])   # デバイスの既定のレート(CLAUDE.md)
        self.table = load_table()
        if force not in self.table:
            raise SystemExit(f"--force は {sorted(self.table)} のどれか")
        self.note, self.force = note, force
        self.vals = PP.defaults(self.base)
        self.cur = None          # (音, 強さ, 値) → (鳴らす音, 測った値)
        self.ref_cache: dict[tuple, tuple] = {}
        self.job = None          # 計算のプロセスで動いている計算(1 つだけ)
        # 計算のプロセス(spawn: macOS の既定。画面のプロセスの状態を引き継がない)
        self.pool = ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn"))
        self.pending = None      # 計算中に押された次の計算
        self._build()
        if preset:
            self.load_preset(preset)
        self.timer = self.fig.canvas.new_timer(interval=50)     # 計算が終わったかを画面のスレッドで見る
        self.timer.add_callback(self._poll)
        self.timer.start()
        self.fig.canvas.mpl_connect("close_event", lambda _: self.close())
        self.redraw()            # PA4 の音は別のスレッドで作る(窓はすぐ出る)

    # ---- 画面の組み立て(ハプシコードのツールと同じ並び)
    def _build(self):
        fonts = {f.name for f in matplotlib.font_manager.fontManager.ttflist}
        if "Hiragino Sans" in fonts:
            plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]
        for k in ("keymap.home", "keymap.save", "keymap.fullscreen", "keymap.back"):
            plt.rcParams[k] = [x for x in plt.rcParams[k] if x not in ("r", "s", "f", "b", " ")]
        self.fig = plt.figure("音色調整ツール(ピアノ)", figsize=(14, 8.5))
        self.sl = {}
        y = 0.93
        for key, label, lo, hi, st, _ in PP.KNOBS:
            ax = self.fig.add_axes([0.16, y, 0.25, 0.028])
            s = Slider(ax, label, lo, hi, valinit=self.vals[key], valstep=st)
            s.label.set_fontsize(9)
            s.on_changed(lambda v, k=key: self._set(k, v))
            self.sl[key] = s
            y -= 0.052
        self.rad = RadioButtons(self.fig.add_axes([0.02, 0.04, 0.06, 0.19]), list(NOTES),
                                active=list(NOTES).index(self.note))
        self.rad.on_clicked(self._note)
        forces = sorted(self.table)
        self.rad_f = RadioButtons(self.fig.add_axes([0.02, 0.27, 0.07, 0.28]), [f"{f} gf" for f in forces],
                                  active=forces.index(self.force))
        self.rad_f.on_clicked(self._force)
        self.fig.text(0.02, 0.56, "押す力", fontsize=9)
        self.b_syn = Button(self.fig.add_axes([0.12, 0.30, 0.09, 0.05]), "合成 ▶ (space)")
        self.b_syn.on_clicked(lambda _: self.play_synth())
        self.b_ref = Button(self.fig.add_axes([0.22, 0.30, 0.09, 0.05]), "PA4 ▶ (b)")
        self.b_ref.on_clicked(lambda _: self.play_pa4())
        self.b_stop = Button(self.fig.add_axes([0.32, 0.30, 0.07, 0.05]), "止める")
        self.b_stop.on_clicked(lambda _: sd.stop())
        self.tb = TextBox(self.fig.add_axes([0.16, 0.10, 0.15, 0.04]), "プリセット名 ", initial="my_piano")
        self.b_save = Button(self.fig.add_axes([0.32, 0.10, 0.07, 0.04]), "保存")
        self.b_save.on_clicked(lambda _: self.save_preset(self.tb.text.strip()))
        self.b_load = Button(self.fig.add_axes([0.32, 0.055, 0.07, 0.04]), "読み込み")
        self.b_load.on_clicked(lambda _: self.load_preset(self.tb.text.strip()))
        self.b_reset = Button(self.fig.add_axes([0.16, 0.055, 0.15, 0.04]), "既定値に戻す(PA4)")
        self.b_reset.on_clicked(lambda _: self.apply(PP.defaults(self.base)))
        self.ax = self.fig.add_axes([0.48, 0.47, 0.5, 0.47])
        self.tax = self.fig.add_axes([0.48, 0.02, 0.5, 0.36])
        self.tax.axis("off")
        self.status = self.fig.text(0.12, 0.01, "", fontsize=9)
        self.fig.canvas.mpl_connect("key_press_event", self._key)

    def _key(self, ev):
        if ev.key == " ":
            self.play_synth()
        elif ev.key == "b":
            self.play_pa4()

    def _set(self, k, v):
        self.vals[k] = float(v)

    def _note(self, label):
        self.note = label
        self.redraw()

    def _force(self, label):
        self.force = int(label.split()[0])
        self.redraw()

    def apply(self, vals: dict):
        for k, v in vals.items():
            if k in self.sl:
                self.sl[k].set_val(v)
        self.vals.update(vals)

    # ---- 合成(値・音・強さが同じなら作り直さない)
    # なぜ別のプロセスか: T60・調律のずれ・打点を変えると弦の設計に 約 2.4 s、起動時の PA4 にも 約 3 s かかる。
    #   画面のスレッドで計算すると、その間は窓が反応しない(固まって見える)。別のスレッドでも、GIL の取り合いで
    #   画面の描き直し(0.06 s)が 約 2.5 s に延びた(試した)。そこで計算は別のプロセス(1 つ、起動したまま使い続ける。
    #   弦の設計のキャッシュはそのプロセスの中に残る)で行い、画面の更新と音を鳴らすのは画面のプロセスのタイマーで行う。
    #   同時に動かす計算は 1 つだけ。
    def _sig(self):
        return (self.note, self.force, tuple(sorted(self.vals.items())))

    def _start(self, what: str, sig: tuple, params: UnisonParams | None, then=None) -> None:
        """what = "syn"(つまみの音)/ "pa4"。終わったら then()(音を鳴らす)を画面のプロセスで呼ぶ。"""
        if self.job is not None:
            if self.job["what"] == what and self.job["sig"] == sig:
                self.job["then"] = then or self.job["then"]     # 同じ計算: 終わったら鳴らす
            elif then is not None:
                self.pending = (what, sig, params, then)        # 計算中に押された: 終わったあとに始める(最後の 1 つ)
            return
        p = params if params is not None else PP.apply(self.base, dict(sig[2]))
        job = dict(what=what, sig=sig, then=then, t=time.perf_counter(),
                   future=self.pool.submit(_work, p, NOTES[sig[0]], self.table[sig[1]], self.sr))
        self.job = job
        self.status.set_text(f"{sig[0]} {sig[1]} gf: {'PA4 の音' if what == 'pa4' else '合成'}を作っています…")
        self.fig.canvas.draw_idle()

    def _poll(self):
        """画面のプロセスのタイマー(50 ms ごと): 終わった計算を受け取り、表示し、必要なら鳴らす。"""
        job = self.job
        if job is None or not job["future"].done():
            return
        self.job = None
        try:
            job["result"] = job["future"].result()
        except Exception as e:           # 打点が遠すぎて遅延線に収まらない、など
            job["result"] = None
            self.status.set_text(f"合成できません: {e}")
            self.fig.canvas.draw_idle()
            self._start_pending()
            return
        if job["what"] == "pa4":
            self.ref_cache[job["sig"][:2]] = job["result"]
        else:
            self.cur = (job["sig"], *job["result"])
        self.status.set_text(f"{job['sig'][0]} {job['sig'][1]} gf: "
                             f"{'PA4' if job['what'] == 'pa4' else '合成'} {time.perf_counter() - job['t']:.2f} s")
        self.redraw()                 # まだ PA4 がない音・強さなら、ここで次の計算を始める
        if job["then"] is not None:
            job["then"](job["result"][0])
        self._start_pending()

    def _start_pending(self):
        if self.pending is not None and self.job is None:
            args, self.pending = self.pending, None
            self._start(*args)

    def close(self):
        """窓を閉じたら、計算のプロセスも止める(残った計算は捨てる)。"""
        self.timer.stop()
        self.pool.shutdown(wait=False, cancel_futures=True)

    def _play(self, audio):
        sd.stop()
        sd.play(audio, self.sr)

    def play_synth(self):
        sig = self._sig()
        if self.cur is not None and self.cur[0] == sig:
            self._play(self.cur[1])
        else:
            self._start("syn", sig, None, then=self._play)

    def play_pa4(self):
        sig = (self.note, self.force)
        if sig in self.ref_cache:
            self._play(self.ref_cache[sig][0])
        else:
            self._start("pa4", self._sig(), self.base, then=self._play)

    # ---- 表示
    def redraw(self):
        pa4 = self.ref_cache.get((self.note, self.force))
        if pa4 is None and self.job is None:
            self._start("pa4", self._sig(), self.base)       # 比べる PA4 の音を先に作っておく
        rm = pa4[1] if pa4 is not None else None
        sig = self._sig()
        sm = self.cur[2] if self.cur is not None and self.cur[0][:2] == sig[:2] else None
        ax = self.ax
        ax.clear()
        for m, col, lab in ((rm, "0.55", "PA4"), (sm, "C3", "つまみの音")):
            if m is not None:
                ax.plot(m["n"], m["L"], "o-", color=col, lw=1, ms=4, label=lab)
        ax.set_xlabel("倍音の番号 n")
        ax.set_ylabel("dBFS(倍音ごとのパワー)")
        ax.set_title(f"{self.note} {self.force} gf(打弦 {self.table[self.force]['velocity_m_s']:.2f} m/s): "
                     f"発音後 {WIN[0]}〜{WIN[1]} s の倍音の強さ")
        ax.grid(alpha=.3)
        if rm is not None or sm is not None:
            ax.legend(loc="upper right")
            top = max(m["L"].max() for m in (rm, sm) if m is not None)
            ax.set_ylim(top - 70, top + 5)

        def f(m, k, fmt):
            return "—" if m is None else format(m[k], fmt)
        rows = [["明るさ 0.1 s [Hz]", f(sm, "cent", ".0f"), f(rm, "cent", ".0f"), "スペクトルの重心(振幅で重み。PA0 と同じ)"],
                ["はじめの 1 s の RMS [dBFS]", f(sm, "rms_db", ".1f"), f(rm, "rms_db", ".1f"), "大きさ(大きさはそろえずに鳴らす)"],
                ["ピーク [dBFS]", f(sm, "peak_db", ".1f"), f(rm, "peak_db", ".1f"), "0 dBFS を超えると切れる"]]
        ax = self.tax
        ax.clear()
        ax.axis("off")
        t1 = ax.table(cellText=rows, colLabels=["", "つまみ", "PA4", ""], cellLoc="left", loc="upper left",
                      colWidths=[0.26, 0.1, 0.1, 0.54], bbox=[0, 0.55, 1, 0.45])
        t1.auto_set_font_size(False)
        t1.set_fontsize(9)
        for c in t1.get_celld().values():
            c.set_edgecolor("0.85")
        ax.text(0, 0.40, "値を変えたら「合成 ▶」で作り直す(鳴っている音は変わらない)。録音は鳴らさない(測定専用)。",
                fontsize=9, transform=ax.transAxes)
        self.fig.canvas.draw_idle()

    # ---- プリセット(src/audio/piano_preset.py。GUI の --preset と同じ形)
    def save_preset(self, name: str):
        if not name:
            return
        meas = None
        c = self.cur
        if c is not None and c[0] == (self.note, self.force, tuple(sorted(self.vals.items()))):
            meas = dict(centroid_0_1s_hz=int(round(c[2]["cent"])), rms_1s_dbfs=round(c[2]["rms_db"], 1),
                        peak_dbfs=round(c[2]["peak_db"], 1))
        path = PP.save_preset(name, self.vals, self.note, self.force, meas)
        self.status.set_text(f"保存しました: {path.relative_to(ROOT)}")
        self.fig.canvas.draw_idle()

    def load_preset(self, name: str):
        path = PP.preset_path(name)
        if not path.exists():
            names = sorted(p.stem for p in PP.PRESET_DIR.glob("*.yaml"))
            self.status.set_text(f"見つかりません: {name}(あるもの: {', '.join(names)})")
            self.fig.canvas.draw_idle()
            return
        try:
            v = PP.load_preset(name)
        except ValueError as e:
            self.status.set_text(str(e))
            self.fig.canvas.draw_idle()
            return
        vals = PP.defaults(self.base)
        vals.update(v)
        self.apply(vals)
        self.tb.set_val(path.stem)
        self.status.set_text(f"読み込みました: {path.stem}")
        self.fig.canvas.draw_idle()


def main_piano(note: str | None, force: int, preset: str | None):
    PianoTuner(note or "C4", force, preset)
    plt.show()
