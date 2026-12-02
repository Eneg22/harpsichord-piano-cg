"""M1: MIDI の曲(smf.Song)→ ピアノ 88 鍵の楽譜(src/render/score.Score: 鍵 n を押す力 gf で押す / 離す、ペダル)。

強さ: ベロシティ 1〜127 → 録音の段 v1〜v16 に直線(v = 1 + 15·(vel − 1)/126)
      → 段 → ハンマーの速さ(spec/audio/piano88_fit.yaml の velocity_m_s: v4・v8・v12・v16。E2b で決めた今の C4 の対応)。
         v4 より弱い段(v1〜v3)は v4〜v8 の傾きで直線に延ばす(assumed。録音の v1〜v3 に合わせた値ではない)
      → 速さ → 押す力(tools/piano_strike_table.yaml の押す力 ↔ 速さを逆に引く)。MIN_GF〜1000 gf に収める。
早めに押す: 押す時刻 = ノートオンの時刻 − lead(gf)(tools/piano_press_timing.yaml。88 鍵の物理で測った値)。
      いちばん早い押す時刻が 0 s より前になったら、曲全体(音・ペダル)を後ろへずらす(頭に無音を足す)。
短すぎる音: 離す時刻 ≥ ノートオンの時刻 + HOLD_AFTER_STRIKE(打弦の前に離さない)。
同じ音の連打: 次に押す時刻の gap_timing 前までに離す(時刻どおりに鳴る)。それができないほど速いときは
      gap_strike + 余裕 の前までに離す(打弦は出るが、時刻が少しずれる。数を tight に数える)。
      それでも足りないときは、次の音を押す時刻を遅らせる(数を late に数える)。
ペダル: CC64 の時刻のまま(早める補正はしない。ずらしだけ合わせる)。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import yaml

from src.physics.key import PROJECT_ROOT
from src.render.score import Note, Score

from .smf import Song

STRIKE_TABLE = PROJECT_ROOT / "tools" / "piano_strike_table.yaml"
TIMING_TABLE = PROJECT_ROOT / "tools" / "piano_press_timing.yaml"
FIT88 = PROJECT_ROOT / "spec" / "audio" / "piano88_fit.yaml"
PIANO_LOW, PIANO_HIGH = 21, 108      # A0〜C8
MIN_GF, MAX_GF = 80.0, 1000.0        # 60 gf はやっと弦に届く強さなので使わない(CLAUDE.md の PA0)。上は ↑↓ の範囲の上限
HOLD_AFTER_STRIKE = 0.015            # [s] 打弦の予定時刻からこれだけは押しておく(tools の測定の hold の最短と同じ)
GAP_MARGIN = 0.010                   # [s] gap_strike に足す余裕(測定は 10 ms 刻み)
TAIL_S = 3.0                         # [s] 最後の離す・ペダルの後の余白(響きが消えるまで)
LAYER_ANCHORS = (4, 8, 12, 16)       # piano88_fit.yaml の velocity_m_s の段


@dataclass
class Tables:
    layer_speed: tuple       # LAYER_ANCHORS の速さ [m/s]
    strike_gf: np.ndarray    # 押す力 [gf](速さ → 力)
    strike_v: np.ndarray     # その速さ [m/s]
    lead_gf: np.ndarray
    lead_s: np.ndarray
    gap_gf: np.ndarray
    gap_strike_s: np.ndarray
    gap_timing_s: np.ndarray


def load_tables() -> Tables:
    with open(FIT88, encoding="utf-8") as f:
        vs = tuple(float(x) for x in yaml.safe_load(f)["velocity_m_s"])
    with open(STRIKE_TABLE, encoding="utf-8") as f:
        st = yaml.safe_load(f)["forces"]
    with open(TIMING_TABLE, encoding="utf-8") as f:
        tt = yaml.safe_load(f)
    return Tables(vs, np.array([r["force_gf"] for r in st], float), np.array([r["velocity_m_s"] for r in st], float),
                  np.array([r["force_gf"] for r in tt["lead"]], float), np.array([r["lead_s"] for r in tt["lead"]], float),
                  np.array([r["force_gf"] for r in tt["gap"]], float),
                  np.array([r["gap_strike_s"] for r in tt["gap"]], float),
                  np.array([r["gap_timing_s"] for r in tt["gap"]], float))


def velocity_to_layer(vel: int) -> float:
    return 1.0 + 15.0 * (min(127, max(1, int(vel))) - 1) / 126.0


def layer_to_speed(layer: float, tb: Tables) -> float:
    a, v = LAYER_ANCHORS, tb.layer_speed
    if layer < a[0]:        # v4〜v8 の傾きで延ばす(assumed)
        return v[0] + (layer - a[0]) * (v[1] - v[0]) / (a[1] - a[0])
    return float(np.interp(layer, a, v))


def speed_to_gf(speed: float, tb: Tables) -> float:
    return float(np.clip(np.interp(speed, tb.strike_v, tb.strike_gf), MIN_GF, MAX_GF))


def velocity_to_gf(vel: int, tb: Tables) -> float:
    return speed_to_gf(layer_to_speed(velocity_to_layer(vel), tb), tb)


def lead_s(gf: float, tb: Tables) -> float:
    return float(np.interp(gf, tb.lead_gf, tb.lead_s))


def gaps_s(gf: float, tb: Tables) -> tuple[float, float]:
    """(gap_strike + 余裕, gap_timing)。測った押す力の間は、両隣の大きい方(安全側)。"""
    i = int(np.searchsorted(tb.gap_gf, gf))
    lo, hi = max(0, i - 1), min(len(tb.gap_gf) - 1, i)
    gs = max(tb.gap_strike_s[lo], tb.gap_strike_s[hi]) + GAP_MARGIN
    gt = max(tb.gap_timing_s[lo], tb.gap_timing_s[hi], gs)
    return float(gs), float(gt)


@dataclass
class PlannedNote:
    midi: int
    velocity: int
    gf: float
    t_note: float        # MIDI のノートオンの時刻(ずらした後)= 打弦の予定 [s]
    t_press: float
    t_release: float
    t_note_off: float    # MIDI のノートオフの時刻(ずらした後)
    lead: float
    t_strike: float = 0.0  # 打弦の予定 [s](ふつうは t_note。late のときは遅れた時刻)
    flags: list = field(default_factory=list)   # "short"(短い音を延ばした)/ "repeat"(連打で早く離した)/ "tight" / "late"


@dataclass
class Converted:
    score: Score
    planned: list[PlannedNote]
    offset: float                   # 頭に足した無音 [s]
    out_of_range: int               # A0〜C8 の外で鳴らさなかった音の数
    counts: dict

    def to_json(self) -> dict:
        return dict(offset=self.offset, out_of_range=self.out_of_range, counts=self.counts, length=self.score.length,
                    pedal=self.score.pedal, planned=[asdict(p) for p in self.planned])


def convert(song: Song, name: str = "midi", tb: Tables | None = None) -> Converted:
    tb = tb or load_tables()
    inr = [n for n in song.notes if PIANO_LOW <= n.midi <= PIANO_HIGH]
    out_of_range = len(song.notes) - len(inr)
    plan = []
    for n in inr:
        gf = velocity_to_gf(n.velocity, tb)
        L = lead_s(gf, tb)
        plan.append(PlannedNote(n.midi, n.velocity, gf, n.t_on, n.t_on - L, n.t_off, n.t_off, L, n.t_on))
    # 短い音
    for p in plan:
        if p.t_release < p.t_strike + HOLD_AFTER_STRIKE:
            p.t_release = p.t_strike + HOLD_AFTER_STRIKE
            p.flags.append("short")
    # 同じ音の連打(鍵ごとに時刻順)
    by_key: dict = {}
    for p in plan:
        by_key.setdefault(p.midi, []).append(p)
    for ps in by_key.values():
        ps.sort(key=lambda p: p.t_note)
        for a, b in zip(ps, ps[1:]):
            gs, gt = gaps_s(b.gf, tb)
            earliest = a.t_strike + HOLD_AFTER_STRIKE
            if a.t_release > b.t_press - gt:
                a.flags.append("repeat")
                if b.t_press - gt >= earliest:
                    a.t_release = b.t_press - gt
                elif b.t_press - gs >= earliest:
                    a.t_release = max(earliest, b.t_press - gt)
                    a.flags.append("tight")
                else:
                    a.t_release = earliest
                    b.t_press = earliest + gs          # 次の音を遅らせる(打弦を落とさない)
                    b.t_strike = b.t_press + b.lead
                    b.t_release = max(b.t_release, b.t_strike + HOLD_AFTER_STRIKE)
                    b.flags.append("late")
    # 頭のずらし
    first = min([p.t_press for p in plan] + [0.0])
    off = -first if first < 0 else 0.0
    for p in plan:
        p.t_note += off
        p.t_press += off
        p.t_release += off
        p.t_note_off += off
        p.t_strike += off
    pedal = [(t + off, d) for t, d in song.pedal]
    end = max([p.t_release for p in plan] + [t for t, _ in pedal] + [song.length + off])
    notes = [Note(p.t_press, p.t_release, p.midi, p.gf) for p in plan]
    score = Score(notes, pedal, length=end + TAIL_S, name=name)
    counts = dict(notes=len(plan), short=sum("short" in p.flags for p in plan),
                  repeat=sum("repeat" in p.flags for p in plan), tight=sum("tight" in p.flags for p in plan),
                  late=sum("late" in p.flags for p in plan))
    return Converted(score, plan, off, out_of_range, counts)


def convert_file(path, tb: Tables | None = None) -> tuple[Song, Converted]:
    from .smf import read_song
    song = read_song(path)
    return song, convert(song, Path(path).stem, tb)
