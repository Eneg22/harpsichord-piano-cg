"""H0 smoke test: numba の @njit コンパイルと librosa の pyin。"""
import numpy as np
from numba import njit


@njit(cache=False)
def sum_sq(x):
    s = 0.0
    for v in x:
        s += v * v
    return s


def check_numba() -> bool:
    x = np.arange(10, dtype=np.float64)
    r = sum_sq(x)
    print(f"numba sum_sq = {r} (expected 285.0)")
    return r == 285.0


def check_librosa() -> bool:
    import librosa

    sr = 22050
    f0_true = 262.0
    t = np.arange(int(1.0 * sr)) / sr
    y = 0.5 * np.sin(2 * np.pi * f0_true * t)
    f0, voiced, _ = librosa.pyin(y, fmin=100, fmax=1000, sr=sr)
    est = float(np.nanmedian(f0[voiced])) if voiced.any() else float("nan")
    err = abs(est - f0_true) / f0_true
    print(f"librosa pyin f0 = {est:.2f} Hz (true {f0_true}, err {err*100:.2f}%)")
    return err < 0.01


if __name__ == "__main__":
    a = check_numba()
    b = check_librosa()
    print(f"numba: {'OK' if a else 'NG'}, librosa: {'OK' if b else 'NG'}")
