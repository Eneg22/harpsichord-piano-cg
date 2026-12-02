"""M1b: 再生の窓の音を別のプロセスにした(src/render/midi_audio.py)。GUI も音の装置も使わない。

  1) 音の経路(smoke): コールバック(make_callback、窓と同じ関数)が出す音を 128 サンプルずつ配列に書き出すと、
     保存した WAV(24 bit を読んだ値)と一致する。差は float32 への変換だけ(< 6e-8)。demo の保存した結果があればそれでも確かめる。
  2) 状態(smoke): 音のプロセス(driver="null" = スレッドが実時間でコールバックを呼ぶ)で、Space・R・曲の終わりのとき、
     共有メモリの再生位置と状態が正しく変わる。
  3) 後片付け(smoke): close のあと子のプロセスが残らない。親の Pipe が切れた(親が落ちた)ときも子は自分で終わる。
"""
from __future__ import annotations

import multiprocessing as mp
import time

import numpy as np
import pytest

from src.physics.key import PROJECT_ROOT
from src.render import audio_export as A
from src.render.midi_audio import BLOCK, AudioProcess, make_callback
from src.render.midi_player import PAUSED, PLAYING, START, PlayerState


def _wav(tmp_path, seconds=0.3, fs=48000):
    t = np.arange(int(seconds * fs)) / fs
    y = 0.8 * np.sin(2 * np.pi * 440 * t) * np.exp(-3 * t) + 0.05 * np.random.default_rng(0).standard_normal(len(t))
    p = tmp_path / "a.wav"
    A.write_wav24(p, np.clip(y, -1, 1))
    return p


def _through_callback(y32: np.ndarray) -> np.ndarray:
    st = PlayerState(len(y32))
    shared = [0] * 5
    cb = make_callback(st, y32, shared)
    st.toggle()
    out, buf = [], np.zeros((BLOCK, 1), np.float32)
    while st.playing:
        cb(buf, BLOCK, None, None)
        out.append(buf[:, 0].copy())
    return np.concatenate(out)[:len(y32)], shared


def _check_path(path):
    y, fs = A.read_wav24(path)
    got, shared = _through_callback(y.astype(np.float32))
    err = float(np.abs(got.astype(np.float64) - y).max())
    assert len(got) == len(y) and err < 6e-8, err
    assert shared[3] == 1 and shared[0] == 0      # 曲の終わりで 1 回、位置は最初に戻る
    return err


@pytest.mark.smoke
def test_audio_path_matches_wav(tmp_path):
    _check_path(_wav(tmp_path))


@pytest.mark.smoke
def test_audio_path_matches_demo_cache():
    dirs = sorted((PROJECT_ROOT / "renders" / "midi_cache").glob("demo_*/audio.wav"))
    if not dirs:
        pytest.skip("demo の保存した結果がない(midi_player か tests/m1_outputs.py で作る)")
    err = _check_path(dirs[-1])
    print(f"demo: max |callback - wav| = {err:.2e}")


def _wait(pred, timeout=3.0):
    t = time.perf_counter() + timeout
    while time.perf_counter() < t:
        if pred():
            return True
        time.sleep(0.005)
    return False


@pytest.mark.smoke
def test_state_in_audio_process(tmp_path):
    a = AudioProcess(_wav(tmp_path, 0.3), driver="null")
    try:
        info = a.start()
        assert info["fs"] == 48000 and not info["resampled"] and info["n"] == 14400
        assert a.state == START and a.pos == 0
        time.sleep(0.05)
        assert a.pos == 0                                         # 止まっている間は進まない
        a.toggle()                                                # Space
        assert _wait(lambda: a.state == PLAYING and a.pos > 0)
        a.toggle()                                                # Space(一時停止)
        assert _wait(lambda: a.state == PAUSED)
        p0 = a.pos
        time.sleep(0.05)
        assert a.pos == p0 > 0
        a.reset()                                                 # R
        assert _wait(lambda: a.state == START and a.pos == 0)
        a.toggle()
        assert _wait(lambda: a.ended == 1, 2.0)                   # 曲の終わり(0.3 s)
        assert a.state == START and a.pos == 0                    # 最初に戻って止まる
    finally:
        a.close()
    assert a.final.get("underflow") == 0


@pytest.mark.smoke
def test_cleanup(tmp_path):
    w = _wav(tmp_path, 0.2)
    a = AudioProcess(w, driver="null")
    a.start()
    a.close()
    assert not a.proc.is_alive() and a.proc.exitcode == 0
    # 親が落ちた(Pipe が切れた)とき: "stop" を送らずに Pipe を閉じる → 子は EOFError で自分で終わる
    b = AudioProcess(w, driver="null")
    b.start()
    b.conn.close()
    b.proc.join(3.0)
    assert not b.proc.is_alive() and b.proc.exitcode == 0
    assert not [c for c in mp.active_children() if c.name == "midi_audio"]
