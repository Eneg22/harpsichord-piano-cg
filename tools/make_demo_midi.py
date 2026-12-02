"""M1: 試し用の MIDI ファイル(assets/midi/demo.mid)を、自前の書き出し関数(src/midi/smf.write_smf)で作る。

曲: オリジナルの短い曲(イ短調、約 31 秒)。読み込みと演奏の確かめを兼ねて、次のものを入れる:
  フォーマット 1、2 トラック(0 = 右手、チャンネル 1 / 1 = 左手とペダル、チャンネル 2)、四分音符 = 480 刻み
  1〜5 小節 ♩=90: 静かな旋律(vel 28〜48)+ 左手の分散和音(vel 20〜34)。1 小節目の頭と最後に A0
                  4 小節目の後半: D5 の 16 分音符 8 回の連打(vel 100〜112。強い音ほど戻りが速く、時刻どおりに鳴る)
                  5 小節目: C4 → C8 の 16 分音符の上り(クレッシェンド vel 35 → 118)
  6〜12 小節 ♩=120(6 小節目の頭でテンポの変更): 5〜8 音の和音(ff vel 100〜118)をペダルの踏み替えで 4 回、
                  そのあと旋律、最後は A0 を含む 8 音の和音(vel 60)をペダルで伸ばして終わる
  ペダル(CC64): 小節ごと・和音ごとの踏み替え(和音の時刻に離し、1/8 拍後に踏む)
実行: .venv/bin/python tools/make_demo_midi.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.midi.smf import W, write_smf  # noqa: E402

OUT = ROOT / "assets" / "midi" / "demo.mid"
TPB = 480
BAR = 4 * TPB
RH_CH, LH_CH = 0, 1

NOTE = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def m(name: str) -> int:
    """'C4' → 60, 'F#2' → 42, 'Bb3' → 58"""
    acc = name[1] if name[1] in "#b" else ""
    octv = int(name[1 + len(acc):])
    return 12 * (octv + 1) + NOTE[name[0]] + (1 if acc == "#" else -1 if acc == "b" else 0)


def build() -> list[list[W]]:
    rh: list[W] = [W(0, "name", text="right hand"), W(0, "tempo", a=round(60e6 / 90)), W(0, "program", RH_CH, 0)]
    lh: list[W] = [W(0, "name", text="left hand"), W(0, "program", LH_CH, 0)]

    def n(trk, ch, beat, dur, note, vel, legato=0.95):
        t0 = round(beat * TPB)
        trk.append(W(t0, "on", ch, m(note) if isinstance(note, str) else note, vel))
        trk.append(W(t0 + max(1, round(dur * legato * TPB)), "off", ch, m(note) if isinstance(note, str) else note))

    def pedal_change(beat, first=False):
        t = round(beat * TPB)
        if not first:
            lh.append(W(t, "cc", LH_CH, 64, 0))
        lh.append(W(t + TPB // 8, "cc", LH_CH, 64, 127))

    # ---------------------------------------------------------------- 1〜5 小節(♩=90)
    prog_a = [("A2", "minor"), ("F2", "major"), ("C3", "major"), ("G2", "major")]
    for bar, (root, q) in enumerate(prog_a):
        b0 = 4 * bar
        pedal_change(b0, first=(bar == 0))
        r = m(root)
        third = 3 if q == "minor" else 4
        pat = [0, 7, 12, 12 + third, 19, 12 + third, 12, 7]
        for i, iv in enumerate(pat):
            n(lh, LH_CH, b0 + 0.5 * i, 0.5, r + iv, 26 - 2 * (i % 4) if i else 24, legato=1.4 if i < 7 else 0.95)
    n(lh, LH_CH, 0, 4, "A0", 50)          # 最低音
    # 右手の旋律(拍, 長さ, 音, 強さ)
    mel = [(0, 1, "E5", 36), (1, .5, "D5", 32), (1.5, .5, "C5", 32), (2, 1, "B4", 34), (3, 1, "C5", 38),
           (4, 3, "A4", 40), (7, 1, "C5", 36),
           (8, 1, "G4", 34), (9, 1, "E5", 44), (10, .5, "D5", 40), (10.5, .5, "C5", 38), (11, 1, "D5", 42),
           (12, 2, "B4", 46)]
    for beat, dur, note, vel in mel:
        n(rh, RH_CH, beat, dur, note, vel)
    for i in range(8):                     # 4 小節目の後半: D5 の 16 分音符 × 8(連打)
        n(rh, RH_CH, 14 + 0.25 * i, 0.25, "D5", 100 + (12 if i % 4 == 0 else 2 * (i % 4)), legato=0.7)
    # 5 小節目: C4 → C8 の上り(16 分音符、クレッシェンド)。左手は F → E の和音
    pedal_change(16)
    run = []
    for o in range(4, 8):
        run += [f"C{o}", f"E{o}", f"A{o}"]
    run = (run + ["B7", "C8"])[:14]
    for i, note in enumerate(run):
        vel = round(35 + (118 - 35) * i / (len(run) - 1))
        n(rh, RH_CH, 16 + 0.25 * i, 0.25 if i < len(run) - 1 else 0.5, note, vel)
    n(lh, LH_CH, 16, 2, "F2", 40)
    n(lh, LH_CH, 16, 2, "C3", 38)
    n(lh, LH_CH, 18, 2, "E2", 70)
    n(lh, LH_CH, 18, 2, "B2", 66)
    n(lh, LH_CH, 18, 2, "G#3", 66)

    # ---------------------------------------------------------------- 6〜12 小節(♩=120)
    b6 = 20
    rh.append(W(b6 * TPB, "tempo", a=round(60e6 / 120)))
    chords = [  # (左手, 右手, 強さ)
        (["A1", "E2", "A2"], ["C5", "E5", "A5", "C6"], 112),          # 7 音
        (["F1", "C2", "F2"], ["A4", "C5", "F5"], 104),                # 6 音
        (["E2", "C3", "G3"], ["C5", "E5", "G5", "C6"], 108),          # 7 音
        (["G1", "D2", "G2", "D3"], ["B4", "D5", "G5", "B5"], 118),    # 8 音
    ]
    for i, (l, r, vel) in enumerate(chords):
        b = b6 + 4 * i
        pedal_change(b)
        for note in l:
            n(lh, LH_CH, b, 2, note, vel - 6)
        for note in r:
            n(rh, RH_CH, b, 2, note, vel)
        # 後半の 2 拍: 8 分音符で下りる旋律(強さを少し落とす)
        top = m(r[-1])
        steps = [-2, -4, -6, -9] if i == 3 else [-1, -3, -5, -8]    # イ短調の音階で下りる
        for j, s in enumerate(steps):
            n(rh, RH_CH, b + 2 + 0.5 * j, 0.5, top + s, 70 - 4 * j)
        n(lh, LH_CH, b + 2, 2, m(l[0]) + 12, 60)
    # 10〜11 小節: 落ち着いた旋律(mf → p)
    b10 = b6 + 16
    pedal_change(b10)
    mel2 = [(0, 1, "E5", 64), (1, 1, "C5", 58), (2, 1.5, "D5", 60), (3.5, .5, "B4", 52),
            (4, 2, "C5", 50), (6, 2, "B4", 44)]
    for beat, dur, note, vel in mel2:
        n(rh, RH_CH, b10 + beat, dur, note, vel)
    for i, note in enumerate(["D2", "A2", "D3", "F3", "E2", "B2", "E3", "G#3"]):
        n(lh, LH_CH, b10 + i, 1, note, 42 - 2 * i, legato=1.6)
    pedal_change(b10 + 4)
    # 12 小節〜: 終わりの和音(A0 を含む 8 音、pp に近い強さ)。ペダルで伸ばし、最後に離す
    b12 = b10 + 8
    pedal_change(b12)
    for note in ["A0", "A1", "E2", "A2"]:
        n(lh, LH_CH, b12, 6, note, 60)
    for note in ["C4", "E4", "A4", "C5"]:
        n(rh, RH_CH, b12, 6, note, 56)
    lh.append(W((b12 + 7) * TPB, "cc", LH_CH, 64, 0))
    return [rh, lh]


def main() -> None:
    data = write_smf(OUT, build(), TPB, fmt=1)
    from src.midi.smf import read_song
    s = read_song(data)
    print(f"wrote {OUT.relative_to(ROOT)} ({len(data)} bytes): format {s.format}, {s.n_tracks} tracks, "
          f"{len(s.notes)} notes (note on {s.n_note_on}, merged {s.merged}), pedal changes {len(s.pedal)}, "
          f"range {min(x.midi for x in s.notes)}..{max(x.midi for x in s.notes)}, "
          f"velocity {min(x.velocity for x in s.notes)}..{max(x.velocity for x in s.notes)}, {s.length:.1f} s")


if __name__ == "__main__":
    main()
