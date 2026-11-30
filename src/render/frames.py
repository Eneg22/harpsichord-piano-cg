"""E1a: 動画のフレームを描く(PyBullet の getCameraImage)。

  Renderer("gui")   GUI 接続 + ER_BULLET_HARDWARE_OPENGL(Mac の GPU。窓が 1 つ開く)
  Renderer("tiny")  DIRECT 接続 + ER_TINY_RENDERER(ソフトウェア。窓なし)
どちらも同じ組み立て(scene.build_full_scene)で 88 鍵を作り、frame(姿勢) で 1 枚を描く。
  supersample = s: 幅 × s・高さ × s で描き、s × s の画素の平均で縮める(ギザギザを減らす)。
  色は GUI と同じ(見た目の形の rgba)。光・影・質感は既定のまま(作り込まない)。
"""
from __future__ import annotations

import numpy as np
import pybullet as p

from . import scene

GUI_WINDOW = (1280, 720)   # 書き出しのときに開く窓の大きさ(16:9。描く大きさとは別。getCameraImage は窓の外の大きさでも描ける)


class Renderer:
    def __init__(self, mode: str, width: int, height: int, supersample: int = 1, camera: int = 1,
                 view: dict | None = None, instrument: str = "piano"):
        if mode not in ("gui", "tiny"):
            raise ValueError(mode)
        self.mode, self.w, self.h, self.ss = mode, width, height, max(1, int(supersample))
        if mode == "gui":
            self.cid = p.connect(p.GUI, options=f"--width={GUI_WINDOW[0]} --height={GUI_WINDOW[1]}")
            for flag in (p.COV_ENABLE_GUI, p.COV_ENABLE_RGB_BUFFER_PREVIEW, p.COV_ENABLE_DEPTH_BUFFER_PREVIEW,
                         p.COV_ENABLE_SEGMENTATION_MARK_PREVIEW, p.COV_ENABLE_KEYBOARD_SHORTCUTS):
                p.configureDebugVisualizer(flag, 0, physicsClientId=self.cid)
            p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 0, physicsClientId=self.cid)   # 組み立ての間は描かない(速い)
            self.renderer = p.ER_BULLET_HARDWARE_OPENGL
        else:
            self.cid = p.connect(p.DIRECT)
            self.renderer = p.ER_TINY_RENDERER
        self.kbd = scene.build_full_scene(self.cid, instrument)   # E1b: ハプシコードは 61 鍵
        if mode == "gui":
            p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 1, physicsClientId=self.cid)
        self.view = view or scene.load_full_view(instrument=instrument)
        self.set_camera(camera)
        self.last: list | None = None

    def set_camera(self, n: int) -> None:
        self.camera = n
        self.vm = scene.view_matrix(self.view, n)
        self.pm = scene.projection_matrix(self.view, self.w / self.h)
        if self.mode == "gui":   # 窓の中も同じカメラにする(進み具合を目で見られるように)
            p.resetDebugVisualizerCamera(**scene.gui_camera(self.view, n), physicsClientId=self.cid)

    def frame(self, vals=None) -> np.ndarray:
        """姿勢 vals(88 鍵 × 7 個、ハプシコードは 61 鍵 × 5 個。None なら今のまま)を写して 1 枚描く。戻り値: (高さ, 幅, 3) の uint8。"""
        if vals is not None:
            self.last = scene.set_angles(self.kbd, vals, self.last)
        W, H, s = self.w * self.ss, self.h * self.ss, self.ss
        _, _, rgba, _, _ = p.getCameraImage(W, H, viewMatrix=self.vm, projectionMatrix=self.pm, renderer=self.renderer,
                                            flags=p.ER_NO_SEGMENTATION_MASK, physicsClientId=self.cid)
        # この pybullet は numpy なしのビルド(isNumpyEnabled() = 0)なので、画素は int の tuple で返る。
        # np.asarray(tuple) より bytes(tuple) の方が 約 4 倍速い(3840×2160 で 0.47 → 0.11 s)
        img = np.frombuffer(bytes(rgba), dtype=np.uint8).reshape(H, W, 4)[:, :, :3]
        if s > 1:   # s × s の平均で縮める(整数の箱フィルタ。四捨五入)。float より uint16 の和の方が速い
            acc = img.reshape(self.h, s, self.w, s, 3).astype(np.uint16).sum(axis=(1, 3))
            img = ((acc + (s * s) // 2) // (s * s)).astype(np.uint8)
        return np.ascontiguousarray(img)

    def close(self) -> None:
        if p.isConnected(self.cid):
            p.disconnect(self.cid)
