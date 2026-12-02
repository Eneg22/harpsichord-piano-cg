"""M1: MIDI ファイルの自動演奏(src/midi/、src/render/midi_cache.py、src/render/midi_player.py)。

  1) 読み込み(smoke): 書き出し関数で作った小さなファイル(フォーマット 0・1、テンポの変更、ランニングステータス、
     ベロシティ 0 のオフ、CC64、10 チャンネル、トラックをまたぐ重なり)の音・時刻・強さ・ペダルが一致する。
     SMPTE・フォーマット 2 は「対応していない」。demo.mid が読め、入れるものがそろっている。
  2) 時刻(slow): ベロシティを変えた単音の列で、hammer_strike の時刻が MIDI のノートオンの時刻の ±5 ms 以内。
  3) 連打・短い音(slow): 同じ音の速い連打と短い音で、MIDI の音の数だけ hammer_strike が出る。
  4) 保存(smoke): 2 回目は計算を飛ばす。MIDI ファイルを変える・値のファイルを変えると計算し直す
     (計算そのものは差し替えて速くする。本物の計算は demo.mid で tests/m1_outputs.py が行う)。
  5) 再生の窓の状態(smoke): Space・R・曲の終わりで、再生中 / 一時停止 / 最初 が正しく変わる。
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from src.events.types import EventKind as K
from src.midi import smf
from src.midi.convert import convert, load_tables, velocity_to_gf
from src.midi.smf import W, read_song, write_smf
from src.physics.key import PROJECT_ROOT

DEMO = PROJECT_ROOT / "assets" / "midi" / "demo.mid"
TPB = 480


# ====================================================================== 1) 読み込み
def _small_tracks():
    """♩=120 で 1 拍 = 0.5 s。2 拍目から ♩=60(1 拍 = 1 s)。"""
    t0 = [W(0, "tempo", a=500000), W(2 * TPB, "tempo", a=1000000),
          W(0, "on", 0, 60, 100), W(TPB, "off", 0, 60),                  # C4: 0〜0.5 s
          W(TPB, "on", 0, 64, 50), W(TPB, "on", 0, 67, 51),              # 同じステータスが続く(ランニングステータス)
          W(3 * TPB, "on0", 0, 64), W(3 * TPB, "on0", 0, 67),            # ベロシティ 0 のオン = オフ(0.5〜2.0 s)
          W(TPB // 2, "cc", 0, 64, 127), W(3 * TPB, "cc", 0, 64, 10),    # ペダル 0.25 s 踏む、2.0 s 離す
          W(0, "on", 9, 36, 120), W(TPB, "off", 9, 36),                  # 10 チャンネル(落とす)
          W(TPB, "cc", 9, 64, 127)]                                      # 10 チャンネルのペダルも落とす
    t1 = [W(4 * TPB, "on", 1, 60, 80), W(5 * TPB, "off", 1, 60),         # C4: 3.0〜4.0 s(別のトラック)
          W(4 * TPB + TPB // 2, "on", 2, 60, 30), W(6 * TPB, "off", 2, 60),   # 重なり → 3.0〜5.0 s の 1 音
          W(6 * TPB, "on", 1, 20, 90), W(7 * TPB, "off", 1, 20)]         # A0 より下(音域の外)
    return t0, t1


@pytest.mark.smoke
@pytest.mark.parametrize("fmt", [0, 1])
@pytest.mark.parametrize("running", [True, False])
def test_read_small_file(fmt, running):
    t0, t1 = _small_tracks()
    tracks = [t0 + t1] if fmt == 0 else [t0, t1]
    data = write_smf(None, tracks, TPB, fmt=fmt, running_status=running)
    s = read_song(data)
    assert s.format == fmt and s.ticks_per_beat == TPB
    got = [(n.midi, round(n.t_on, 6), round(n.t_off, 6), n.velocity) for n in s.notes]
    assert got == [(60, 0.0, 0.5, 100), (64, 0.5, 2.0, 50), (67, 0.5, 2.0, 51), (60, 3.0, 5.0, 80), (20, 5.0, 6.0, 90)]
    assert s.pedal == [(0.25, True), (2.0, False)]
    assert s.dropped_drum == 1 and s.merged == 1
    assert [round(b) for _, b in s.tempos] == [120, 60]
    # 音域の外は変換で鳴らさず、数を数える
    c = convert(s)
    assert c.out_of_range == 1 and sorted(p.midi for p in c.planned) == [60, 60, 64, 67]
    if running:     # ランニングステータスで実際に短くなっている
        assert len(data) < len(write_smf(None, tracks, TPB, fmt=fmt, running_status=False))


@pytest.mark.smoke
def test_unsupported():
    data = bytearray(write_smf(None, [[W(0, "on", 0, 60, 64), W(TPB, "off", 0, 60)]], TPB))
    smpte = bytearray(data)
    smpte[12:14] = (0xE7, 0x28)            # −25 fps、40 刻み
    with pytest.raises(smf.MidiError, match="SMPTE"):
        read_song(bytes(smpte))
    f2 = bytearray(data)
    f2[8:10] = (0, 2)
    with pytest.raises(smf.MidiError, match="フォーマット 2"):
        read_song(bytes(f2))


@pytest.mark.smoke
def test_demo_mid_contents():
    s = read_song(DEMO)
    assert s.format == 1 and s.n_tracks == 2 and all(s.notes_by_track.get(i, 0) > 0 for i in (0, 1))
    ms = [n.midi for n in s.notes]
    vs = [n.velocity for n in s.notes]
    assert min(ms) == 21 and max(ms) == 108                    # A0 と C8
    assert min(vs) <= 25 and max(vs) >= 115                     # pp〜ff
    assert 27 <= s.length <= 33                                 # 約 30 秒
    assert [round(b) for _, b in s.tempos] == [90, 120]         # テンポの変更 1 回
    assert sum(d for _, d in s.pedal) >= 4                       # 踏み替え数回
    onsets: dict = {}
    for n in s.notes:
        onsets.setdefault(round(n.t_on, 4), []).append(n.midi)
    assert sum(5 <= len(v) <= 8 for v in onsets.values()) >= 3  # 5〜8 音の和音
    d5 = sorted(n.t_on for n in s.notes if n.midi == 74)
    gaps = np.diff(d5)
    run = max(len(list(g)) for k, g in __import__("itertools").groupby(np.round(gaps, 3)) if abs(k - 60 / 90 / 4) < 1e-3)
    assert run + 1 >= 8                                          # D5 の 16 分音符 × 8
    vels = [n.velocity for n in s.notes if 16 * 60 / 90 - 1e-6 <= n.t_on < 20 * 60 / 90 and n.midi >= 60]
    assert vels == sorted(vels) and vels[-1] - vels[0] > 60     # クレッシェンド


# ====================================================================== 2) 3) 物理での時刻と数
def _run(notes, pedal=(), tempo_us=500000):
    """notes: (拍, 長さ [拍], 音, 強さ) → MIDI → 変換 → 物理。(変換の結果, 記録)。"""
    from src.render.record import run_physics
    tr = [W(0, "tempo", a=tempo_us)]
    for b, d, m, v in notes:
        tr += [W(round(b * TPB), "on", 0, m, v), W(round((b + d) * TPB), "off", 0, m)]
    c = convert(read_song(write_smf(None, [tr], TPB)), "t")
    return c, run_physics(c.score)


def _strikes(rec, m):
    return sorted(e.t_sim for e in rec.events if e.kind == K.HAMMER_STRIKE and e.key_id == m)


@pytest.mark.slow
def test_strike_timing_vs_velocity():
    vels = list(range(1, 128, 6)) + [127]
    keys = [21, 40, 60, 84, 108]
    notes = [(0.2 + 1.2 * i, 0.8, keys[i % len(keys)], v) for i, v in enumerate(vels)]   # ♩=120: 0.6 s おき
    c, rec = _run(notes)
    errs = []
    for p in c.planned:
        s = [t for t in _strikes(rec, p.midi) if abs(t - p.t_note) < 0.1]
        assert len(s) == 1, (p.velocity, p.midi, s)
        errs.append(s[0] - p.t_note)
    assert max(abs(e) for e in errs) <= 0.005, [round(e * 1e3, 1) for e in errs]
    assert rec.count(K.HAMMER_STRIKE) == len(notes)


@pytest.mark.slow
@pytest.mark.parametrize("vel", [40, 64, 100, 127])
def test_fast_repeats_and_short_notes(vel):
    """速い連打は、物理が時刻どおりに弾ける速さで確かめる(♩=90 の 16 分音符 = 167 ms は vel 40 以上、
    ♩=120 の 16 分音符 = 125 ms は強い音だけ)。これより速いと、次の音を遅らせる(late)うえ、打弦が落ちることがある
    (M1 の報告と tools/piano_press_timing.yaml)。"""
    third = 1 / 3      # ♩=120 の 1/3 拍 = 167 ms
    notes = []
    # 同じ音(C4)の 167 ms おき × 8、押したまま次が来る長さ(レガート)
    notes += [(0.5 + third * i, third, 60, vel) for i in range(8)]
    # 同じ音(E4)の 167 ms おき × 8、短い音(30 ms)
    notes += [(4.0 + third * i, 0.06, 64, vel) for i in range(8)]
    # 短い音(5 ms・20 ms)をいろいろな鍵で
    notes += [(7.5 + 0.5 * i, d, m, vel) for i, (d, m) in enumerate([(0.01, 48), (0.04, 72), (0.01, 96), (0.04, 30)])]
    want = [(60, 8), (64, 8), (48, 1), (72, 1), (96, 1), (30, 1)]
    if vel >= 115:     # 125 ms おき × 8(G4)
        notes += [(10.5 + 0.25 * i, 0.25, 67, vel) for i in range(8)]
        want.append((67, 8))
    c, rec = _run(notes)
    for m, n in want:
        assert len(_strikes(rec, m)) == n, (m, vel, c.counts)
    assert rec.count(K.HAMMER_STRIKE) == len(notes)
    assert c.counts["late"] == 0
    assert c.counts["short"] >= 2 and c.counts["repeat"] >= 7    # 5 ms の 2 音は延ばす(20 ms は打弦の 15 ms 後より長い)


# ====================================================================== 4) 保存
@pytest.mark.smoke
def test_cache_skips_and_recomputes(tmp_path, monkeypatch):
    from src.render import midi_cache as MC
    calls = []

    def fake_compute(midi_path, out_dir, fps=MC.FPS):
        calls.append(midi_path.read_bytes())
        for f in ("poses.npz", "audio.wav", "score.json"):
            (out_dir / f).write_bytes(b"x")
        meta = dict(notes=1)
        (out_dir / "meta.json").write_text(json.dumps(meta))
        return meta
    monkeypatch.setattr(MC, "compute", fake_compute)
    spec = tmp_path / "spec.yaml"
    spec.write_text("a: 1\n")
    monkeypatch.setattr(MC, "input_files", lambda: [spec])
    monkeypatch.setattr(MC, "PROJECT_ROOT", tmp_path)
    root = tmp_path / "cache"
    mid = tmp_path / "song.mid"
    write_smf(mid, [[W(0, "on", 0, 60, 64), W(TPB, "off", 0, 60)]], TPB)
    a = MC.prepare(mid, root=root)
    b = MC.prepare(mid, root=root)
    assert a.computed and not b.computed and a.dir == b.dir and len(calls) == 1
    assert a.dir.name.startswith("song_")
    write_smf(mid, [[W(0, "on", 0, 62, 64), W(TPB, "off", 0, 62)]], TPB)      # MIDI を変える
    c = MC.prepare(mid, root=root)
    assert c.computed and c.dir != a.dir and len(calls) == 2
    spec.write_text("a: 2\n")                                                  # 値のファイルを変える
    d = MC.prepare(mid, root=root)
    assert d.computed and d.dir != c.dir and len(calls) == 3
    e = MC.prepare(mid, root=root, recompute=True)                             # --recompute
    assert e.computed and e.dir == d.dir and len(calls) == 4


@pytest.mark.smoke
def test_cache_inputs_cover_values():
    from src.render.midi_cache import input_files
    names = {str(f.relative_to(PROJECT_ROOT)) for f in input_files()}
    for need in ("spec/piano/action.yaml", "spec/piano/events.yaml", "spec/audio/piano88.yaml",
                 "spec/audio/piano88_fit.yaml", "tools/piano_strike_table.yaml", "tools/piano_press_timing.yaml"):
        assert need in names


# ====================================================================== 5) 再生の窓の状態
@pytest.mark.smoke
def test_player_state():
    from src.render.midi_player import PAUSED, PLAYING, START, PlayerState
    y = np.arange(1000, dtype=np.float32)
    st = PlayerState(len(y))
    assert st.state == START and not st.pull(100, y).any() and st.pos == 0     # 止まっている間は進まない
    assert st.toggle() == PLAYING                                               # Space
    out = st.pull(300, y)
    assert st.pos == 300 and out[0] == 0 and out[-1] == 299
    assert st.toggle() == PAUSED and st.pos == 300                              # Space(一時停止)
    st.pull(100, y)
    assert st.pos == 300
    assert st.toggle() == PLAYING
    assert st.reset() == START and st.pos == 0                                  # R(最初から、止まった状態)
    st.toggle()
    st.pull(900, y)
    out = st.pull(256, y)                                                       # 曲の終わり
    assert out[:100].tolist() == list(range(900, 1000)) and not out[100:].any()
    assert st.state == START and st.pos == 0 and st.ended == 1                  # 自動で最初に戻って止まる


@pytest.mark.smoke
def test_player_pose_interp_and_changed_keys():
    from src.render.midi_player import PoseTrack, changed_keys
    P = np.zeros((3, 4, 7))
    P[1, 2, 0] = 0.1
    tr = PoseTrack(P, 10.0)
    a = tr.at(0.05)
    assert a[2, 0] == pytest.approx(0.05) and changed_keys(a, P[0]).tolist() == [2]
    assert tr.at(99.0)[2, 0] == 0.0 and tr.at(-1.0)[2, 0] == 0.0


@pytest.mark.smoke
def test_velocity_map_monotonic():
    tb = load_tables()
    gfs = [velocity_to_gf(v, tb) for v in range(1, 128)]
    assert all(b >= a for a, b in zip(gfs, gfs[1:])) and gfs[0] >= 80 and gfs[-1] == pytest.approx(1000, abs=10)
