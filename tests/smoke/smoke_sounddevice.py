"""H0 smoke test: 既定出力デバイスを表示し、262Hz の正弦波を 0.5 秒鳴らす。"""
import numpy as np
import sounddevice as sd

FREQ_HZ = 262.0
DUR_S = 0.5
AMP = 0.1  # 小さめの音量
FADE_S = 0.01  # クリックノイズ防止のフェード


def main() -> None:
    dev = sd.query_devices(kind="output")
    fs = float(dev["default_samplerate"])  # レートは決め打ちせずデバイス既定値を使う
    print(f"output device: {dev['name']}")
    print(f"default samplerate: {fs:.0f} Hz")

    t = np.arange(int(DUR_S * fs)) / fs
    y = AMP * np.sin(2 * np.pi * FREQ_HZ * t)
    n_fade = int(FADE_S * fs)
    env = np.ones_like(y)
    env[:n_fade] = np.linspace(0, 1, n_fade)
    env[-n_fade:] = np.linspace(1, 0, n_fade)
    y = (y * env).astype(np.float32)

    print("これから短い音を鳴らします(262Hz, 0.5秒, 小音量)")
    sd.play(y, fs)
    sd.wait()
    print("done")


if __name__ == "__main__":
    main()
