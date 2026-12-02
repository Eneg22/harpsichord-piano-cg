"""M1: 標準 MIDI ファイル(SMF)の読み込みと書き出し(標準ライブラリだけ。依存を足さない)。

読み込み(read_song):
  ・フォーマット 0・1(2 は「対応していない」)。全トラックをまとめ、刻み → 秒はまとめたテンポの表で直す。
  ・時間の単位は四分音符あたりの刻みだけ。SMPTE の形式(division の最上位ビット = 1)は「対応していない」で止める。
  ・読むもの: ノートオン / オフ(ベロシティ 0 のノートオンはオフ)、テンポの変更(FF 51)、CC64(64 以上で踏む)。
    ランニングステータスに対応。ほかのメッセージ(ほかの CC、プログラムチェンジ、SysEx、ほかのメタ)は読み飛ばす。
  ・10 チャンネル(ドラム、0 から数えて 9)はノートもペダルも落とす。
  ・同じ音が別のトラック・チャンネルで重なったら、どれか 1 つでも押している間は押しておく(押している数を数え、
    0 → 1 で押す、→ 0 で離す。重なった後のノートオンでは打ち直さない)。強さは 0 → 1 にしたノートのベロシティ。
  ・同じ刻みでは、オフ → ペダル → オン の順に処理する(同じ刻みで離して押す連打を取りこぼさない)。
  ・最後まで離されなかった音は、その曲の最後の刻みで離す。
書き出し(write_smf): テスト用の小さなファイルと demo.mid を作るため。ランニングステータスを使うかどうかを選べる。
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path

DRUM_CHANNEL = 9            # 10 チャンネル(0 から数えて 9)
DEFAULT_TEMPO_US = 500000   # テンポの変更がないとき(♩=120)
PEDAL_CC = 64
PEDAL_ON_MIN = 64           # CC64 の値がこれ以上で踏む(General MIDI の慣例)


class MidiError(ValueError):
    pass


# ====================================================================== 生のイベント
@dataclass(frozen=True)
class RawEvent:
    tick: int
    track: int
    kind: str           # "on" / "off" / "cc" / "tempo"
    channel: int = 0
    a: int = 0          # ノート番号 / CC の番号 / テンポ [µs/四分音符]
    b: int = 0          # ベロシティ / CC の値


@dataclass
class RawFile:
    format: int
    ticks_per_beat: int
    n_tracks: int
    events: list[RawEvent]
    skipped: int = 0     # 読み飛ばしたメッセージの数


def _varlen(buf: bytes, i: int) -> tuple[int, int]:
    v = 0
    for _ in range(4):
        if i >= len(buf):
            raise MidiError("可変長の数が途中で切れている")
        c = buf[i]
        i += 1
        v = (v << 7) | (c & 0x7F)
        if not c & 0x80:
            return v, i
    raise MidiError("可変長の数が 4 バイトを超える")


def read_raw(data: bytes) -> RawFile:
    if data[:4] != b"MThd":
        raise MidiError("標準 MIDI ファイルではない(MThd がない)")
    hlen, fmt, ntrk, div = struct.unpack(">IHHH", data[4:14])
    if fmt not in (0, 1):
        raise MidiError(f"フォーマット {fmt} は対応していない(0・1 だけ)")
    if div & 0x8000:
        raise MidiError("SMPTE の時間の単位は対応していない(四分音符あたりの刻みだけ)")
    if div == 0:
        raise MidiError("四分音符あたりの刻みが 0")
    pos = 8 + hlen
    events: list[RawEvent] = []
    skipped = 0
    for tr in range(ntrk):
        while True:     # MTrk 以外のチャンクは読み飛ばす(規格どおり)
            if pos + 8 > len(data):
                raise MidiError(f"トラック {tr} が見つからない")
            cid, clen = data[pos:pos + 4], struct.unpack(">I", data[pos + 4:pos + 8])[0]
            pos += 8
            if cid == b"MTrk":
                break
            pos += clen
        buf = data[pos:pos + clen]
        pos += clen
        i, tick, status = 0, 0, None
        while i < len(buf):
            dt, i = _varlen(buf, i)
            tick += dt
            if i >= len(buf):
                raise MidiError(f"トラック {tr}: イベントが途中で切れている")
            c = buf[i]
            if c == 0xFF:                       # メタ(ランニングステータスを壊さない)
                mtype = buf[i + 1]
                ln, i = _varlen(buf, i + 2)
                body = buf[i:i + ln]
                i += ln
                if mtype == 0x51 and ln == 3:
                    events.append(RawEvent(tick, tr, "tempo", 0, int.from_bytes(body, "big")))
                elif mtype == 0x2F:
                    break                       # トラックの終わり
                else:
                    skipped += 1
                continue
            if c in (0xF0, 0xF7):               # SysEx(ランニングステータスを取り消す)
                ln, i = _varlen(buf, i + 1)
                i += ln
                status = None
                skipped += 1
                continue
            if c & 0x80:
                status = c
                i += 1
            elif status is None:
                raise MidiError(f"トラック {tr}: ランニングステータスの前にステータスがない")
            hi, ch = status & 0xF0, status & 0x0F
            n = 1 if hi in (0xC0, 0xD0) else 2
            d = buf[i:i + n]
            i += n
            if len(d) < n:
                raise MidiError(f"トラック {tr}: メッセージが途中で切れている")
            if hi == 0x90 and d[1] > 0:
                events.append(RawEvent(tick, tr, "on", ch, d[0], d[1]))
            elif hi == 0x80 or hi == 0x90:      # ベロシティ 0 のノートオンはオフ
                events.append(RawEvent(tick, tr, "off", ch, d[0], 0))
            elif hi == 0xB0 and d[0] == PEDAL_CC:
                events.append(RawEvent(tick, tr, "cc", ch, d[0], d[1]))
            else:
                skipped += 1
    return RawFile(fmt, div, ntrk, events, skipped)


# ====================================================================== 秒に直した曲
@dataclass(frozen=True)
class SongNote:
    t_on: float     # [s]
    t_off: float
    midi: int
    velocity: int   # 1〜127


@dataclass
class Song:
    notes: list[SongNote]               # 時刻順
    pedal: list[tuple[float, bool]]     # (時刻 [s], True = 踏む)。変わったときだけ
    format: int
    ticks_per_beat: int
    n_tracks: int
    tempos: list[tuple[float, float]]   # (時刻 [s], ♩ の BPM)
    length: float                       # 最後のイベントの時刻 [s]
    n_note_on: int = 0                  # ノートオンの数(ドラムを除く)
    dropped_drum: int = 0               # 10 チャンネルのノートオンの数
    merged: int = 0                     # 押している間に来たノートオン(打ち直さない)の数
    skipped: int = 0
    notes_by_track: dict = field(default_factory=dict)   # トラック → ノートオンの数(ドラムを除く)


def tick_to_seconds(raw: RawFile):
    """刻み → 秒の関数(まとめたテンポの表)と、(時刻, BPM) の一覧。"""
    tempos = sorted((e.tick, e.a) for e in raw.events if e.kind == "tempo")
    pts = [(0, 0.0, DEFAULT_TEMPO_US)]     # (刻み, 秒, その刻みから後のテンポ)
    for tk, us in tempos:
        t0, s0, u0 = pts[-1]
        s = s0 + (tk - t0) * u0 / 1e6 / raw.ticks_per_beat
        if tk == t0:
            pts[-1] = (tk, s0, us)
        else:
            pts.append((tk, s, us))

    def f(tick: int) -> float:
        lo = 0
        for j in range(len(pts)):
            if pts[j][0] <= tick:
                lo = j
            else:
                break
        t0, s0, u0 = pts[lo]
        return s0 + (tick - t0) * u0 / 1e6 / raw.ticks_per_beat
    return f, [(s, 60e6 / u) for _, s, u in pts]


_ORDER = {"off": 0, "cc": 1, "on": 2, "tempo": 3}


def song_from_raw(raw: RawFile) -> Song:
    sec, tempos = tick_to_seconds(raw)
    evs = sorted((e for e in raw.events if e.kind != "tempo"), key=lambda e: (e.tick, _ORDER[e.kind]))
    count = [0] * 128           # 鍵ごとに押している数(全トラック・チャンネル)
    src_on: dict = {}           # (トラック, チャンネル, 音) → 押している数(対のないオフを無視するため)
    start: dict = {}            # 音 → (押した時刻, ベロシティ)
    notes: list[SongNote] = []
    ped_ch: dict = {}           # (トラック, チャンネル) → 踏んでいるか
    pedal: list[tuple[float, bool]] = []
    n_on = drum = merged = 0
    by_track: dict = {}
    last_tick = max((e.tick for e in raw.events), default=0)
    for e in evs:
        if e.channel == DRUM_CHANNEL and e.kind in ("on", "off", "cc"):
            drum += e.kind == "on"
            continue
        t = sec(e.tick)
        if e.kind == "on":
            n_on += 1
            by_track[e.track] = by_track.get(e.track, 0) + 1
            k = (e.track, e.channel, e.a)
            src_on[k] = src_on.get(k, 0) + 1
            if count[e.a] == 0:
                start[e.a] = (t, e.b)
            else:
                merged += 1
            count[e.a] += 1
        elif e.kind == "off":
            k = (e.track, e.channel, e.a)
            if src_on.get(k, 0) == 0:
                continue                    # 対のないオフ
            src_on[k] -= 1
            count[e.a] -= 1
            if count[e.a] == 0:
                t0, v = start.pop(e.a)
                notes.append(SongNote(t0, t, e.a, v))
        elif e.kind == "cc":
            before = any(ped_ch.values())
            ped_ch[(e.track, e.channel)] = e.b >= PEDAL_ON_MIN
            after = any(ped_ch.values())
            if after != before:
                pedal.append((t, after))
    t_end = sec(last_tick)
    for m, (t0, v) in start.items():        # 離されなかった音
        notes.append(SongNote(t0, max(t_end, t0), m, v))
    if pedal and pedal[-1][1]:
        pedal.append((t_end, False))
    notes.sort(key=lambda n: (n.t_on, n.midi))
    return Song(notes, pedal, raw.format, raw.ticks_per_beat, raw.n_tracks, tempos, t_end,
                n_note_on=n_on, dropped_drum=drum, merged=merged, skipped=raw.skipped, notes_by_track=by_track)


def read_song(path_or_bytes) -> Song:
    data = path_or_bytes if isinstance(path_or_bytes, (bytes, bytearray)) else Path(path_or_bytes).read_bytes()
    return song_from_raw(read_raw(bytes(data)))


# ====================================================================== 書き出し
@dataclass(frozen=True)
class W:
    """書き出す 1 つのイベント(刻みは曲の頭から)。kind: on / off / on0(ベロシティ 0 のオン)/ cc / tempo / program / name"""
    tick: int
    kind: str
    channel: int = 0
    a: int = 0
    b: int = 0
    text: str = ""


def _vl(v: int) -> bytes:
    out = [v & 0x7F]
    v >>= 7
    while v:
        out.append(0x80 | (v & 0x7F))
        v >>= 7
    return bytes(reversed(out))


_W_ORDER = {"name": 0, "tempo": 1, "program": 2, "off": 3, "on0": 3, "cc": 4, "on": 5}


def track_bytes(events: list[W], running_status: bool = True) -> bytes:
    body = bytearray()
    last, status = 0, None
    for e in sorted(events, key=lambda e: (e.tick, _W_ORDER[e.kind])):
        body += _vl(e.tick - last)
        last = e.tick
        if e.kind == "tempo":
            body += b"\xff\x51\x03" + e.a.to_bytes(3, "big")
            continue
        if e.kind == "name":
            t = e.text.encode("utf-8")
            body += b"\xff\x03" + _vl(len(t)) + t
            continue
        st, data = {"on": (0x90, (e.a, e.b)), "on0": (0x90, (e.a, 0)), "off": (0x80, (e.a, 64)),
                    "cc": (0xB0, (e.a, e.b)), "program": (0xC0, (e.a,))}[e.kind]
        st |= e.channel & 0x0F
        if not (running_status and st == status):
            body.append(st)
        status = st
        body += bytes(data)
    body += _vl(0) + b"\xff\x2f\x00"
    return b"MTrk" + struct.pack(">I", len(body)) + bytes(body)


def write_smf(path, tracks: list[list[W]], ticks_per_beat: int = 480, fmt: int | None = None,
              running_status: bool = True) -> bytes:
    """tracks をフォーマット 0(1 トラック)/ 1 で書く。path が None なら bytes を返すだけ。"""
    fmt = (0 if len(tracks) == 1 else 1) if fmt is None else fmt
    if fmt == 0 and len(tracks) != 1:
        raise MidiError("フォーマット 0 は 1 トラック")
    data = b"MThd" + struct.pack(">IHHH", 6, fmt, len(tracks), ticks_per_beat)
    data += b"".join(track_bytes(t, running_status) for t in tracks)
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_bytes(data)
    return data
