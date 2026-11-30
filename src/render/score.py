"""E1a: 自動演奏の楽譜と、それを入力の共通層の形(KeyCommand・PedalCommand)にする入力元。

楽譜は「押す時刻・離す時刻・MIDI のノート番号・押す力 [gf]」の並びと、ペダルの踏む・離す時刻。
  M1 では MIDI ファイルからこの形を作る(ベロシティ → 押す力の対応、早めに押す補正はそこで決める)。
ScoreSource.commands() が時刻順の (時刻, コマンド) を返す。鍵の番号は MIDI のノート番号(A0 = 21〜C8 = 108)。
"""
from __future__ import annotations

from dataclasses import dataclass, field

from src.input.commands import Action, KeyCommand, PedalAction, PedalCommand


@dataclass(frozen=True)
class Note:
    t_on: float      # 押す時刻 [s]
    t_off: float     # 離す時刻 [s]
    midi: int        # MIDI のノート番号
    gf: float        # 押す力 [gf]


@dataclass
class Score:
    notes: list[Note]
    pedal: list[tuple[float, bool]] = field(default_factory=list)   # (時刻, True = 踏む)
    length: float = 0.0     # 長さ [s](最後の音が消えるまでの余白を含む)
    name: str = ""

    def commands(self) -> list[tuple[float, object]]:
        """時刻順の (時刻, KeyCommand | PedalCommand)。同じ時刻なら 離す → ペダル → 押す の順
        (同じ鍵を同じ時刻に離して押す・ペダルの踏み替えと同時の和音で、取りこぼさないように)。"""
        out = []
        for n in self.notes:
            out.append((n.t_on, 2, KeyCommand(Action.PRESS, n.midi, n.gf, n.t_on, "score")))
            out.append((n.t_off, 0, KeyCommand(Action.RELEASE, n.midi, None, n.t_off, "score")))
        for t, down in self.pedal:
            out.append((t, 1, PedalCommand(PedalAction.DOWN if down else PedalAction.UP, t=t, source="score")))
        out.sort(key=lambda x: (x[0], x[1]))
        return [(t, c) for t, _, c in out]


# ====================================================================== 組み込みの試し弾き(約 30 秒)
WHITE = (0, 2, 4, 5, 7, 9, 11)


def demo_score() -> Score:
    """試し弾き。音が鳴るのは C4〜C5(MIDI 60〜72)だけ(E1a)。ほかの鍵は動きだけ。
      ① 0.3 s〜   A0〜C8 の半音階(88 鍵すべて。0.075 s おき、各 0.15 s、300 gf)
      ② 7.5 s〜   C4〜C5 の和音 4 つ(1.2 s 押す、0.3 s 休む)。押す力 120 → 250 → 500 → 1000 gf(だんだん強く)
      ③ 13.9 s〜  ペダルを踏んで、C4〜C5 の白鍵の速い音階(16 分音符 ♩=120 = 0.125 s、各 0.11 s、200 gf)を 2 往復。
                  最後の C4 を 18.2 s まで押し、ペダルは 19.2 s で離す(響きが残ってから止まる)
      ④ 19.8 s〜  ペダルの踏み替え: 和音 5 つ(2 s ごと、各 1.8 s)。和音を押すと同時にペダルを離し、0.15 s 後に踏む
    押す時刻と押す力は直接書いた値(仮置き。MIDI の対応は M1)。"""
    notes: list[Note] = []
    pedal: list[tuple[float, bool]] = []
    # ①
    for i, m in enumerate(range(21, 109)):
        t = 0.3 + 0.075 * i
        notes.append(Note(t, t + 0.15, m, 300.0))
    # ②
    chords = ((60, 64, 67, 72), (60, 65, 69, 72), (62, 67, 71), (60, 64, 67, 72))
    for i, (ch, gf) in enumerate(zip(chords, (120.0, 250.0, 500.0, 1000.0))):
        t = 7.5 + 1.5 * i
        notes += [Note(t, t + 1.2, m, gf) for m in ch]
    # ③
    up = [60 + s for s in WHITE] + [72]
    down = up[-2::-1]
    seq = up + down + up[1:] + down
    pedal.append((13.9, True))
    for i, m in enumerate(seq):
        t = 14.0 + 0.125 * i
        off = 18.2 if i == len(seq) - 1 else t + 0.11
        notes.append(Note(t, off, m, 200.0))
    pedal.append((19.2, False))
    # ④
    prog = ((60, 64, 67), (60, 64, 69), (60, 65, 69), (62, 67, 71), (60, 64, 67, 72))
    for i, ch in enumerate(prog):
        t = 19.8 + 2.0 * i
        notes += [Note(t, t + 1.8, m, 250.0) for m in ch]
        if i > 0:
            pedal.append((t, False))
        pedal.append((t + 0.15, True))
    pedal.append((29.9, False))
    return Score(notes, pedal, length=31.5, name="demo")


HARP_GF = 50.0    # E1b: ハプシコードの既定の押す力(spec/harpsichord/key.yaml の input.press_force。弦の音量は押す力で変わらない)


def harpsichord_demo_score() -> Score:
    """E1b: ハプシコード 61 鍵(F1〜F6、MIDI 29〜89)の試し弾き(約 30 秒、ペダルなし、押す力はすべて 50 gf)。
      ① 0.3 s〜   F1〜F6 の半音階(61 鍵すべて。0.1 s おき、各 0.15 s)
      ② 7.0 s〜   音域ごとの和音 8 つ(各 1.2 s 押す、0.4 s 休む。低音 → 高音、最後は F1〜F6 にまたがる和音)
      ③ 20.0 s〜  速いパッセージ(16 分音符 ♩=150 = 0.1 s、各 0.09 s。あいだ 0.3 s): F3〜F5 の上りの音階、F1〜F4 の上りの
                  分散和音、F6〜F4 の下りの音階、F2〜F4 の上りの音階、A4〜F6 の上りの分散和音。同じ鍵を 0.4 s より短い間隔で弾かない(ジャックが弦の下に戻る時間を残す)
      ④ 28.0 s〜  終わりの和音(F1 F2 C3 F3 A3 C4 F4)を 2 s
    押す時刻は直接書いた値(仮置き。MIDI の対応は M1)。"""
    notes: list[Note] = []
    # ①
    for i, m in enumerate(range(29, 90)):
        t = 0.3 + 0.1 * i
        notes.append(Note(t, t + 0.15, m, HARP_GF))
    # ②
    chords = ((29, 41, 48, 53),            # F1 F2 C3 F3
              (36, 43, 48, 52, 55),        # C2 G2 C3 E3 G3
              (41, 48, 53, 57, 60),        # F2 C3 F3 A3 C4
              (53, 57, 60, 65),            # F3 A3 C4 F4
              (60, 64, 67, 72),            # C4 E4 G4 C5
              (65, 69, 72, 77),            # F4 A4 C5 F5
              (72, 76, 79, 84, 89),        # C5 E5 G5 C6 F6
              (29, 41, 53, 57, 60, 65, 69, 72, 77, 81, 84, 89))   # F1〜F6 にまたがる F の和音(12 音)
    for i, ch in enumerate(chords):
        t = 7.0 + 1.6 * i
        notes += [Note(t, t + 1.2, m, HARP_GF) for m in ch]
    # ③
    major = (0, 2, 4, 5, 7, 9, 11)
    up = [53 + 12 * o + s for o in range(2) for s in major] + [77]          # F3〜F5(15 音)
    arp = [29 + 12 * o + s for o in range(3) for s in (0, 4, 7)] + [65]     # F1 A1 C2 F2 … C4 F4(10 音)
    arp = [m for m in arp if m <= 65]
    down = [89 - 12 * o - s for o in range(2) for s in (0, 1, 3, 5, 7, 8, 10)] + [65]   # F6〜F4 の下りの音階(15 音)
    up2 = [41 + 12 * o + s for o in range(2) for s in major] + [65]          # F2〜F4(15 音)
    arp2 = [69, 72, 77, 81, 84, 89]                                          # A4 C5 F5 A5 C6 F6(上りの分散和音)
    t = 20.0
    for seq in (up, arp, down, up2, arp2):
        for m in seq:
            notes.append(Note(t, t + 0.09, m, HARP_GF))
            t += 0.1
        t += 0.3
    # ④
    notes += [Note(28.0, 30.0, m, HARP_GF) for m in (29, 41, 48, 53, 57, 60, 65)]
    return Score(notes, [], length=31.5, name="harpsichord_demo")


def chromatic_score(lo: int, hi: int, step: float = 0.5, gf: float = HARP_GF, tail: float = 2.0) -> Score:
    """E1b: lo〜hi(MIDI)の半音階(1 音 step 秒、押したまま step 秒 → 次の鍵。K1 の音量の測り方と同じ)。"""
    notes = [Note(0.05 + step * i, 0.05 + step * (i + 1), m, gf) for i, m in enumerate(range(lo, hi + 1))]
    return Score(notes, [], length=0.05 + step * (hi - lo + 1) + tail, name=f"chromatic_{lo}_{hi}")


def truncate(score: Score, seconds: float) -> Score:
    """先頭の seconds 秒だけ(試し用)。その時刻より後に押す音は捨て、押したままの音とペダルは seconds で離す。"""
    notes = [Note(n.t_on, min(n.t_off, seconds), n.midi, n.gf) for n in score.notes if n.t_on < seconds]
    pedal = [(t, d) for t, d in score.pedal if t < seconds]
    if pedal and pedal[-1][1]:
        pedal.append((seconds, False))
    return Score(notes, pedal, length=min(score.length, seconds), name=score.name)
