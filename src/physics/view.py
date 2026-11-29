"""K2: 描画の見え方(カメラ 1・2・3、13 鍵 ⇔ 1 鍵)。物理と音には触らない。

  ViewKeys  … キーの処理(1・2・3 = カメラ、Tab = 楽器、Shift + Tab = 13 鍵 ⇔ 1 鍵)。描画のループから毎回呼ぶ。
              GUI なしでテストできるように、getKeyboardEvents() の結果(辞書)だけを受け取る。
  Stage     … どの物体を見せるか。見せない物体は、切り替えのときに 1 回だけ遠く(HIDE_OFFSET_M)へ動かす。
  camera()  … spec/view.yaml の値を resetDebugVisualizerCamera の引数にする。

見せない方法を「遠くへ動かす」にした理由:
  ・changeVisualShape(透明にする)はリンクごとに 1 回ずつ要り(ピアノ 1 鍵で約 30 リンク)、透明でも影が残ることがある。
    土台の位置を動かすのは物体ごとに 1 回で済む(ハプシコード 1 鍵 7 個、ピアノ 1 鍵 15 個)。
  ・関節の角度は resetJointState で写しているので、土台を動かしても動きの表示はそのまま(戻せば元の場所で動く)。
  ・ループの中では呼ばない(切り替えのときだけ。docs/pybullet_notes.md)。
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import pybullet as p
import yaml

from .key import PROJECT_ROOT

VIEW_SPEC = PROJECT_ROOT / "spec" / "view.yaml"
TAB_KEY = 9                          # Tab(文字コード 9。K1 で確かめた)
SHIFT_KEY = p.B3G_SHIFT              # 65306。Shift + Tab では Tab と同じ通知に入る(K2 で確かめた)
CAMERA_KEYS = {ord("1"): 1, ord("2"): 2, ord("3"): 3}   # 49・50・51(テンキーではなく数字の段)
SINGLE_KEY_INDEX = 0                 # 1 鍵のときの鍵 = C4(A)
HIDE_OFFSET_M = (0.0, 0.0, -100.0)   # 見せない物体を動かす量 [m]。真下 100 m(カメラは見下ろしても視野の外)
MODES = ("keys13", "keys1")


def mode_name(single: bool) -> str:
    return "keys1" if single else "keys13"


# ====================================================================== カメラの値
def load_view_spec(path=VIEW_SPEC) -> dict:
    """{楽器: {"keys13"|"keys1": {1|2|3: {target, distance, yaw, pitch}}}}。足りない組み合わせがあれば止める。"""
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    out: dict = {}
    for inst, modes in raw.items():
        out[inst] = {}
        for mode in MODES:
            cams = modes[mode]
            out[inst][mode] = {}
            for n in (1, 2, 3):
                c = cams[n]
                out[inst][mode][n] = dict(target=[float(x) for x in c["target"]], distance=float(c["distance"]),
                                          yaw=float(c["yaw"]), pitch=float(c["pitch"]))
    return out


def camera(spec: dict, instrument: str, single: bool, n: int, offset=(0.0, 0.0, 0.0)) -> dict:
    """resetDebugVisualizerCamera の引数(楽器を描画の世界でずらした分 offset を足す)。"""
    c = spec[instrument][mode_name(single)][n]
    t = c["target"]
    return dict(cameraDistance=c["distance"], cameraYaw=c["yaw"], cameraPitch=c["pitch"],
                cameraTargetPosition=[t[0] + offset[0], t[1] + offset[1], t[2] + offset[2]])


def camera_line(instrument: str, single: bool, n: int, offset=(0.0, 0.0, 0.0)) -> str:
    """今の GUI のカメラを spec/view.yaml の 1 行の形にする(人間がマウスで合わせた値を写すため)。"""
    cam = p.getDebugVisualizerCamera()
    yaw, pitch, dist, tgt = cam[8], cam[9], cam[10], cam[11]
    t = [tgt[i] - offset[i] for i in range(3)]
    return (f"{instrument} {mode_name(single)} camera {n}:  "
            f"{n}: {{target: [{t[0]:.3f}, {t[1]:.4f}, {t[2]:.3f}], distance: {dist:.3f}, yaw: {yaw:.0f}, pitch: {pitch:.0f}}}")


# ====================================================================== キー
@dataclass
class ViewKeys:
    """見え方の状態と、キーの処理。handle() は変わったものの名前を返す("switch" / "camera" / "single")。

    ・1・2・3: カメラの番号(同じ番号をもう一度押しても "camera" を返す = マウスで動かしたあとに決まった位置へ戻す)
    ・Tab: 楽器を切り替える(カメラの番号と 13 鍵 / 1 鍵はそのまま)
    ・Shift + Tab: 13 鍵 ⇔ 1 鍵(2 つの楽器で共通)。楽器は変えない
    Shift は押した・離したの通知で状態を持つ(押し続けている間の通知は、毎回の取得には入らないことがあるため。K2 で確かめた)。
    """
    instruments: tuple[str, str]
    instrument: str
    cam: int = 1
    single: bool = False
    shift_down: bool = field(default=False, repr=False)

    def handle(self, keys: dict[int, int]) -> list[str]:
        out: list[str] = []
        st = keys.get(SHIFT_KEY, 0)
        # 同じ取得の中で Shift を押して離した場合(ごく短い Shift + Tab)も Shift ありとみなす
        shift = self.shift_down or bool(st & (p.KEY_IS_DOWN | p.KEY_WAS_TRIGGERED))
        if st & p.KEY_WAS_RELEASED:
            self.shift_down = False
        elif st & (p.KEY_WAS_TRIGGERED | p.KEY_IS_DOWN):
            self.shift_down = True
        if keys.get(TAB_KEY, 0) & p.KEY_WAS_TRIGGERED:
            if shift:
                self.single = not self.single
                out.append("single")
            else:
                a, b = self.instruments
                self.instrument = b if self.instrument == a else a
                out.append("switch")
        for code, n in CAMERA_KEYS.items():
            if keys.get(code, 0) & p.KEY_WAS_TRIGGERED:
                self.cam = n
                out.append("camera")
        return out

    def label(self) -> str:
        return f"cam {self.cam} | {'1 key (C4)' if self.single else '13 keys'}"


# ====================================================================== 見せる物体
def assign_keys(cid: int, bodies: list[int], key_y: list[float], shared: set[int], offset=(0.0, 0.0, 0.0)) -> dict:
    """物体ごとに、どの鍵の部品か(土台の y が最も近い鍵)。shared(13 鍵で 1 本のレールなど)は None。
    鍵の間隔の半分より離れた物体があれば止める(組み立ての順番がずれたときに気づくため)。"""
    half = min(abs(key_y[i + 1] - key_y[i]) for i in range(len(key_y) - 1)) / 2
    out: dict[int, int | None] = {}
    for b in bodies:
        if b in shared:
            out[b] = None
            continue
        y = p.getBasePositionAndOrientation(b, physicsClientId=cid)[0][1] - offset[1]
        k = min(range(len(key_y)), key=lambda i: abs(key_y[i] - y))
        if abs(key_y[k] - y) > half:
            raise RuntimeError(f"物体 {b} (y = {y:.4f}) がどの鍵にも近くない")
        out[b] = k
    return out


class Stage:
    """どの物体を見せるか。show(楽器, 1 鍵か) で、見え方が変わる物体だけ土台の位置を動かす(切り替えのときだけ呼ぶ)。

    groups: {楽器: {物体: 鍵の番号 または None(共有の部品)}}。
    共有の部品(ピアノのペダルのレール。13 鍵の幅の 1 本)は 13 鍵のときだけ見せる(1 鍵では横へはみ出して見えるため)。"""

    def __init__(self, cid: int, groups: dict[str, dict[int, int | None]]):
        self.cid = cid
        self.groups = groups
        self.home = {b: p.getBasePositionAndOrientation(b, physicsClientId=cid)
                     for g in groups.values() for b in g}
        self.shown = {b: True for b in self.home}
        self.n_calls: list[int] = []
        self.cost_s: list[float] = []

    def wanted(self, instrument: str, single: bool) -> dict[int, bool]:
        w = {}
        for inst, g in self.groups.items():
            for b, k in g.items():
                w[b] = inst == instrument and (not single or k == SINGLE_KEY_INDEX)
        return w

    def show(self, instrument: str, single: bool) -> tuple[int, float]:
        t0 = time.perf_counter()
        n = 0
        cid, off = self.cid, HIDE_OFFSET_M
        for b, want in self.wanted(instrument, single).items():
            if want == self.shown[b]:
                continue
            pos, orn = self.home[b]
            if not want:
                pos = (pos[0] + off[0], pos[1] + off[1], pos[2] + off[2])
            p.resetBasePositionAndOrientation(b, pos, orn, physicsClientId=cid)
            self.shown[b] = want
            n += 1
        dt = time.perf_counter() - t0
        self.n_calls.append(n)
        self.cost_s.append(dt)
        return n, dt

    def visible(self) -> list[int]:
        return [b for b, s in self.shown.items() if s]
