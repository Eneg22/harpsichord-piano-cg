"""P7: ピアノの鍵盤(13 鍵 C4〜C5)。仕様: spec/piano/keyboard.yaml。

1 鍵の組み立て(PianoAction、P6 と同じ stage "p5")を鍵ごとに作り、ハプシコードの鍵盤(H6)と同じ考え方で並べる:
  ・アクション(鍵の胴〜ハンマー・ダンパー・弦)は半音ごとに等間隔(ハプシコードの KeyboardParams.key_y。高い音ほど −y)
  ・鍵の頭(見た目だけ、質量 0)はピアノの並び(ハプシコードの KeyboardParams.head_boxes をそのまま使う)。色は普通のピアノ
  ・13 鍵とも C4 の値(key / action / damper.yaml)。黒鍵も頭の形だけが違う(押す点・てこの比・質量は白鍵と同じ)
  ・リフトレール: 13 鍵で 1 本。見た目は 1 本の板(描画のプロセスだけ)。各鍵のダンパーは同じ規則で同じ高さを計算する
  ・衝突の組み合わせ: PianoAction の key_index = k(鍵ごとに 2 ビット)。隣の鍵とは当たらない
  ・物理のプロセス(見た目なし)では、鍵を横に 100 mm 間隔で離して置く(spread。計算時間のため。keyboard.yaml の physics)。
    描画は鍵盤の並びで組み、関節の角度だけを受け取るので、見た目も動きも同じ
1 ステップの進め方・休止・イベント層・姿勢の共有は P0 の PianoRack をそのまま使う(このクラスは並べ方だけを変える)。
ハプシコードのコードは import して使うだけ(変えない)。
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pybullet as p

from ..key import KeyAddon, PROJECT_ROOT
from ..keyboard import KeyboardParams, load_keyboard_params
from ..units import load_spec
from .action import PianoAction
from .damper import RAIL_LINK
from .rack import PianoRack

PIANO_KEYBOARD_SPEC = PROJECT_ROOT / "spec" / "piano" / "keyboard.yaml"


def load_piano_keyboard(path: str | Path = PIANO_KEYBOARD_SPEC) -> tuple[dict, KeyboardParams, list[str]]:
    """(ピアノの鍵盤の値(SI), 頭の並べ方 = ハプシコードの KeyboardParams, assumed の一覧)。"""
    si, assumed = load_spec(path)
    kb, a_kb = load_keyboard_params(PROJECT_ROOT / si["layout_spec"])
    return si, kb, ["piano_keyboard." + x for x in assumed] + a_kb


def head_addons(si: dict, kb: KeyboardParams, k: int, front_x: float, front_top: float) -> tuple[KeyAddon, ...]:
    """鍵 k の頭の板(質量 0 = 見た目だけ)。ハプシコードの head_boxes の横の配置に、ピアノの色と厚みを付ける。
    front_x / front_top: 鍵のリンク座標での前端の x と上面の高さ。y は鍵 k の胴の中心からのずれ。"""
    sharp = kb.is_sharp(k)
    h = si["sharp"]["head_height"] if sharp else si["natural"]["head_thickness"]
    rgba = tuple(si["sharp"]["rgba"] if sharp else si["natural"]["rgba"])
    out = []
    for x0, x1, y, width in kb.head_boxes(k):
        out.append(KeyAddon(0.0, (front_x + (x0 + x1) / 2, y - kb.key_y(k), front_top + h / 2),
                            ((x1 - x0) / 2, width / 2, h / 2), rgba))
    return tuple(out)


def key_action_params(ap, si: dict, kb: KeyboardParams, k: int):
    """鍵 k の ActionParams: C4 の値のまま、鍵の頭(見た目)と胴の幅(見た目と衝突の箱。力学に効かない)だけを替える。
    1 鍵の頭(key.yaml の head_*。質量 0・色あり)を外し、質量のある部品(鉛など)はそのまま残す。"""
    g = ap.pk.key
    keep = tuple(a for a in g.addons if a.rgba is None or a.mass > 0)
    g2 = replace(g, width=si["key_body"]["width"],
                 addons=keep + head_addons(si, kb, k, g.front_x, g.front_top))
    return replace(ap, pk=replace(ap.pk, key=g2))


class PianoKeyboard(PianoRack):
    """13 鍵(C4〜C5)。使い方は PianoRack と同じ(set_force(k, f) → step())+ set_pedal / reset_to_rest。"""

    def __init__(self, cid: int | None = None, time_step: float | None = None, share_pose: bool = True,
                 visuals: bool = False, sink=None, settle: bool = True, n_keys: int | None = None,
                 spread: bool | None = None):
        """spread: True = 鍵を物理用の間隔(keyboard.yaml の physics.spacing)で並べる。既定は見た目なしのとき True
        (物理のプロセス)、見た目ありのとき False(描画・1 プロセスの GUI は鍵盤の並び)。"""
        self.si, self.kb, self.assumed = load_piano_keyboard()
        self.spread = (not visuals) if spread is None else spread
        n = self.kb.n_keys if n_keys is None else n_keys
        super().__init__(n, cid=cid, time_step=time_step, share_pose=share_pose, visuals=visuals, sink=sink,
                         settle=settle)
        self.pedal = False
        self.rail = self._build_shared_rail() if visuals else None

    def _make_acts(self, ap, n: int, spacing: float, visuals: bool) -> list[PianoAction]:
        return [PianoAction(key_action_params(ap, self.si, self.kb, k), self.cid, pivot_xy=(0.0, self.key_y(k)),
                            visuals=visuals, key_index=k) for k in range(n)]

    def key_y(self, k: int) -> float:
        """鍵 k の支点の y。鍵盤の並び(ハプシコードと同じ key_y)、spread のときは物理用の間隔(並ぶ向きは同じ)。"""
        if self.spread:
            return -k * self.si["physics"]["spacing"]
        return self.kb.key_y(k)

    # ------------------------------------------------------------------ 見た目: リフトレール 1 本
    def _build_shared_rail(self) -> int:
        """各鍵のダンパーが作った短いレール(見た目だけ)を消し、鍵盤の幅の 1 本にする。
        作り方は Damper._build_rail と同じ(直動ジョイントの子リンク。描画は resetJointState で高さを写す)。"""
        cid = self.cid
        d0 = self.acts[0].damper
        for a in self.acts:
            if a.damper.rail is not None:
                p.removeBody(a.damper.rail, physicsClientId=cid)
                a.damper.rail = None   # 鍵ごとの show_rail は何もしない(高さの計算 rail_y はそのまま)
        dp, lr = d0.dp, d0.dp.spec["lift_rail"]
        sx, sy = lr["size"]
        y0, y1 = self.key_y(0), self.key_y(self.n - 1)
        width = abs(y1 - y0) + 2 * self.si["lift_rail"]["margin"]
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[sx / 2, width / 2, sy / 2], rgbaColor=list(lr["rgba"]),
                                  visualFramePosition=[0, 0, -sy / 2], physicsClientId=cid)
        x, _, z = d0._world((dp.pivot[0] + dp.rail_p[0], dp.rail_rest_y))
        body = p.createMultiBody(
            baseMass=0, baseCollisionShapeIndex=-1, baseVisualShapeIndex=-1, basePosition=[x, (y0 + y1) / 2, z],
            linkMasses=[1e-3], linkCollisionShapeIndices=[-1], linkVisualShapeIndices=[vis],
            linkPositions=[[0, 0, 0]], linkOrientations=[[0, 0, 0, 1]], linkInertialFramePositions=[[0, 0, 0]],
            linkInertialFrameOrientations=[[0, 0, 0, 1]], linkParentIndices=[0], linkJointTypes=[p.JOINT_PRISMATIC],
            linkJointAxis=[[0, 0, 1]], physicsClientId=cid)
        p.setJointMotorControl2(body, RAIL_LINK, p.VELOCITY_CONTROL, targetVelocity=0.0, force=1.0, physicsClientId=cid)
        p.setCollisionFilterGroupMask(body, RAIL_LINK, 0, 0, physicsClientId=cid)
        return body

    def show_rail(self, offset: float) -> None:
        """描画のプロセス: レールの高さ(休止から [m])を写す。"""
        if self.rail is not None:
            p.resetJointState(self.rail, RAIL_LINK, offset, 0.0, physicsClientId=self.cid)

    # ------------------------------------------------------------------ 入力
    def set_pedal(self, on: bool) -> bool:
        """サステインペダル。13 鍵のダンパーに同じステップで伝える(レールは 1 本)。イベントは 1 回(鍵 0 の検出器から)。"""
        if on == self.pedal:
            return False
        self.pedal = on
        for a in self.acts:
            a.set_pedal(on)
        self.ev.pedal(self.t, on)
        return True

    def reset_to_rest(self) -> None:
        """R: 全鍵を休止位置へ(ペダルの状態はそのまま)。"""
        for a in self.acts:
            a.reset_to_rest()
        self.ev.reset()

    def rail_heights(self) -> list[float]:
        """13 本のダンパーが見ているレールの高さ(テスト用。共有なので全部同じはず)。"""
        return [a.damper.rail_y for a in self.acts]

    def note_name(self, k: int) -> str:
        return self.kb.note_name(k)
