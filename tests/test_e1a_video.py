"""E1a(残り): 88 鍵の表示と、自動演奏の動画の書き出し(src/render/)。

  1) 表示の場面の組み立て(DIRECT で同じ関数 scene.build_full_scene): 88 鍵、カメラ 1・2・3 と視野角が spec から読める。
     tiny で小さい 1 枚が描ける(smoke)
  2) 物理の記録(試し弾き): 楽譜の音の数だけ hammer_strike(鍵ごとにも同じ数。取りこぼし・二度出しなし)。
     姿勢の記録のフレーム数 = 長さ × fps
  3) 音: a) 同じイベントで、書き出し(audio_export.render、ブロック 128・イベントの位置で切る)と、実時間の音声のコールバックと
        同じ回し方(128 サンプルのブロック、ブロックの頭で handle。src/audio/stream.py)の出力が一致する。
        実時間ではイベントがブロックの頭にずれる(最大 128 サンプル = 2.7 ms)ので、比べるときはイベントの時刻をブロックの頭に
        そろえる(そろえないときの差は、この時刻のずれだけによる)。
        ブロック 512 で書き出すと 最大 3.8e-6(−108 dBFS)違った: 音源が鳴り終わった鍵を止める判定を render の呼び出しごとに
        行うため(piano_unison.py)。書き出しも 128 にそろえた
     b) E2b: 88 鍵(A0〜C8)のどの鍵のイベントでも音が出る。範囲の外(MIDI 20・109)のイベントは落とされ、音が出ない
        (E1a では C4〜C5 以外を落としていた)
  4) 揃い: 最初の C4 の hammer_strike の時刻、WAV の立ち上がり、ハンマーが弦にいちばん近づくフレームが 1 フレーム以内
"""
from __future__ import annotations

import math
from collections import Counter

import numpy as np
import pybullet as p
import pytest

from src.events.types import Event, EventKind as K
from src.render import audio_export as A
from src.render import scene
from src.render.score import demo_score

FPS = 60.0
RT_BLOCK = 128      # 実時間の音声のブロック(src/audio/stream.py の DEFAULT_BLOCKSIZE)
C4_INDEX = 39


# ====================================================================== 1) 表示の場面
@pytest.mark.smoke
def test_full_scene_builds_and_cameras():
    cid = p.connect(p.DIRECT)
    try:
        kbd = scene.build_full_scene(cid)
        assert kbd.n == 88 and kbd.note_name(0) == "A0" and kbd.note_name(87) == "C8"
        v = scene.load_full_view()
        assert v["fov_deg"] > 0
        for n in (1, 2, 3):
            assert set(v[n]) == {"target", "distance", "yaw", "pitch"}
            assert len(scene.view_matrix(v, n)) == 16
    finally:
        p.disconnect(cid)
    from src.render.frames import Renderer
    r = Renderer("tiny", 64, 36, 1, 1)
    img = r.frame()
    r.close()
    assert img.shape == (36, 64, 3) and img.std() > 1     # 何か映っている(真っ白ではない)


# ====================================================================== 2) 物理の記録
@pytest.fixture(scope="module")
def rec():
    from src.render.record import run_physics
    return run_physics(demo_score(), fps=FPS)


@pytest.mark.slow
def test_recording_strikes_and_frames(rec):
    sc = demo_score()
    want = Counter(n.midi for n in sc.notes)
    got = Counter(e.key_id for e in rec.events if e.kind == K.HAMMER_STRIKE)
    print(f"hammer_strike {sum(got.values())} / notes {len(sc.notes)}; frames {len(rec.t_frames)}; "
          f"physics {rec.wall_s:.1f} s")
    assert got == want
    assert len(rec.t_frames) == rec.poses.shape[0] == int(round(sc.length * FPS))
    assert rec.poses.shape[1:] == (88, 7)


# ====================================================================== 3) 音
def callback_render(events: list[Event], duration: float, fs: float = A.FS) -> np.ndarray:
    """実時間の音声のコールバック(AudioOutput._callback)と同じ回し方: ブロックの頭で届いたイベントを handle → render(128)。"""
    from src.audio.synths import make_synth
    syn = make_synth(fs, A.synth_params())
    total = int(round(duration * fs))
    out = np.zeros(total, np.float32)
    evs = sorted(events, key=lambda e: e.t_sim)
    ei, pos = 0, 0
    while pos < total:
        while ei < len(evs) and int(round(evs[ei].t_sim * fs)) <= pos:
            syn.handle(evs[ei])
            ei += 1
        m = min(RT_BLOCK, total - pos)
        out[pos:pos + m] = syn.render(m)
        pos += m
    return out


def snap(events: list[Event], fs: float = A.FS) -> list[Event]:
    """イベントの時刻を、実時間で handle されるブロックの頭にそろえる。"""
    from dataclasses import replace
    return [replace(e, t_sim=math.ceil(round(e.t_sim * fs) / RT_BLOCK) * RT_BLOCK / fs) for e in events]


@pytest.mark.slow
def test_wav_matches_realtime_parts(rec):
    evs, dropped = A.to_keys88([e for e in rec.events if e.t_sim < 14.0])   # ①②(ペダルの前まで)
    dur = 15.0
    q = snap(evs)
    y_exp = A.render(q, dur)
    y_cb = callback_render(q, dur)
    diff = float(np.abs(y_exp - y_cb).max())
    y_raw = A.render(evs, dur)
    print(f"events {len(evs)} (dropped {dropped}); export vs callback (snapped): max diff {diff:.3g}; "
          f"peak {np.abs(y_exp).max():.3f}; unsnapped vs snapped max diff {np.abs(y_raw - y_exp).max():.3g}")
    assert diff == 0.0


def test_all_88_keys_sound_and_out_of_range_dropped():
    """E2b: A0〜C8 の端と C4〜C5 の外側(MIDI 21・59・73・108)のイベントは鳴る。範囲の外(MIDI 20・109)は落とされ、音が出ない。"""
    def key_events(m, t):
        return [Event(K.DAMPER_LIFT, t, 0.0, m, m, {}), Event(K.HAMMER_STRIKE, t + 0.01, 0.0, m, m, dict(velocity=3.0)),
                Event(K.KEY_BOTTOM, t + 0.03, 0.0, m, m, dict(speed_mm_s=200.0)),
                Event(K.DAMPER_TOUCH, t + 0.3, 0.0, m, m, {}), Event(K.KEY_REST, t + 0.35, 0.0, m, m, dict(speed_mm_s=200.0))]
    out = [e for m in (20, 109) for e in key_events(m, 0.05)]
    kept, dropped = A.to_keys88(out)
    assert kept == [] and dropped == len(out)
    evs, t = [], 0.05
    for m in (21, 59, 73, 108):
        evs += key_events(m, t)
        t += 0.5
    kept, dropped = A.to_keys88(evs)
    assert dropped == 0 and {e.key_id for e in kept} == {0, 38, 52, 87}
    y = A.render(kept, 2.5)
    for i, m in enumerate((21, 59, 73, 108)):
        seg = y[int((0.05 + 0.5 * i) * A.FS): int((0.05 + 0.5 * i + 0.25) * A.FS)]
        print(f"MIDI {m}: peak {float(np.abs(seg).max()):.3g}")
        assert float(np.abs(seg).max()) > 1e-3


# ====================================================================== 4) 揃い
@pytest.mark.slow
def test_alignment_strike_wav_frame(rec):
    strikes = [e for e in rec.events if e.kind == K.HAMMER_STRIKE and e.key_id == 60]
    t_s = strikes[0].t_sim
    # E2b: 88 鍵が鳴るので、C4(MIDI 60)のイベントだけで鳴らす(その前に音がない → 0 でない最初のサンプル = C4 の立ち上がり)
    evs, _ = A.to_keys88([e for e in rec.events if e.t_sim < t_s + 0.5 and e.key_id == 60])
    y = A.render(evs, t_s + 0.5)
    nz = np.flatnonzero(np.abs(y) > 0)
    t_wav = nz[0] / A.FS
    h = rec.poses[:, C4_INDEX, 3].astype(float)  # ハンマーの角度
    win = np.flatnonzero(np.abs(rec.t_frames - t_s) < 0.1)
    dev = np.abs(h[win] - h[0])
    f_hit = win[int(np.argmax(dev))]             # 休止からいちばん離れた(弦にいちばん近い)フレーム
    t_frame = rec.t_frames[f_hit]
    print(f"C4 strike {t_s:.4f} s, wav onset {t_wav:.4f} s, hammer peak frame {f_hit} ({t_frame:.4f} s), 1 frame {1 / FPS:.4f} s")
    assert abs(t_wav - t_s) <= 1 / FPS
    assert abs(t_frame - t_s) <= 1 / FPS
