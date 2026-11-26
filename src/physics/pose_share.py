"""H6 対策案1: 物理のプロセス → 描画のプロセスへ、関節の姿勢を「最新の値だけ」渡す共有メモリ。

なぜキューではないか: 描画(約 60 Hz)は物理(1 kHz)より遅い。キューだと読まれない古い姿勢が溜まり、
  描画が遅れるほど画面が過去を見せることになる。共有メモリなら、読むたびに必ず最新の 1 つだけが手に入る。

形: multiprocessing.Array('d')(標準ライブラリ。依存追加なし)。
  [0] 書いた回数(新しい値が来たかを描画側で判定する)
  [1] その姿勢のシミュレーション時刻 t_sim [s]
  [2] 書いた時刻 perf_counter [s](描画側で「姿勢の古さ」を測る。macOS の perf_counter はプロセス間で共通)
  [3:] 鍵ごとに JOINTS_PER_KEY 個の関節の位置(鍵の角度, ジャック, ダンパー, タング, 爪)
読み書きは Array に付いているロックで囲む(書き途中の値を描画が読まないように)。ロックを持つのは 70 個ほどの
  float のコピーの間だけ(数 µs)なので、物理が待たされることはほとんどない。
"""
from __future__ import annotations

import multiprocessing as mp

import pybullet as p

from .jack import DAMPER_LINK, JACK_LINK, TONGUE_LINK

HEADER = 3
JOINTS_PER_KEY = 5   # 鍵の回転、ジャックの直動、ダンパーの布の縮み、タングの回転、爪の回転


def joint_map(kbd) -> list[tuple[int, list[int], int, list[int]]]:
    """鍵ごとの (鍵の body, [関節], ジャックの body, [関節])。どちらのプロセスも自分の Keyboard から作る
    (body の番号は接続ごとに付くので、番号そのものは受け渡さない。並び順だけをそろえる)。"""
    out = []
    for a in kbd.keys:
        if a.tp is None or a.pp is None:
            raise ValueError("姿勢の共有は爪・タングありの鍵盤(H6)だけを想定")
        out.append((a.key.body, [0], a.jack, [JACK_LINK, DAMPER_LINK, TONGUE_LINK, a.pl_link]))
    return out


def make_shared(n_keys: int, ctx=None):
    """共有の配列を作る(起動側で 1 回。子プロセスへは引数で渡す)。"""
    ctx = ctx or mp.get_context("spawn")
    return ctx.Array("d", HEADER + n_keys * JOINTS_PER_KEY, lock=True)


class PoseWriter:
    """物理のプロセス側。publish() で今の関節の位置を書く(26 回の API 呼び出し、DIRECT で約 30 µs)。"""

    def __init__(self, shared, kbd):
        self.shared, self.cid = shared, kbd.cid
        self.jmap = joint_map(kbd)
        self.buf = [0.0] * (len(shared) - HEADER)
        self.count = 0

    def publish(self, t_sim: float, t_wall: float) -> None:
        buf, i, cid = self.buf, 0, self.cid
        for kb, kj, jb, jj in self.jmap:
            buf[i] = p.getJointState(kb, kj[0], physicsClientId=cid)[0]
            for st in p.getJointStates(jb, jj, physicsClientId=cid):
                i += 1
                buf[i] = st[0]
            i += 1
        self.count += 1
        with self.shared.get_lock():
            self.shared[HEADER:] = buf
            self.shared[0], self.shared[1], self.shared[2] = float(self.count), t_sim, t_wall


class PoseReader:
    """描画のプロセス側。read() で新しい姿勢があれば (t_sim, t_wall, 位置の列) を返す(なければ None)。apply() で模型に反映。"""

    def __init__(self, shared, kbd):
        self.shared, self.cid = shared, kbd.cid
        self.jmap = joint_map(kbd)
        self.last_count = 0.0

    def read(self):
        with self.shared.get_lock():
            vals = self.shared[:]
        if vals[0] == self.last_count:
            return None
        self.last_count = vals[0]
        return vals[1], vals[2], vals[HEADER:]

    def apply(self, q) -> None:
        """関節の位置を模型に写す(resetJointState。stepSimulation は呼ばないので、力学は何も解かない)。
        ジャックの 4 関節は resetJointStatesMultiDof で 1 回にまとめる(GUI の API 呼び出しの回数を減らすため)。"""
        cid, i = self.cid, 0
        for kb, kj, jb, jj in self.jmap:
            p.resetJointState(kb, kj[0], q[i], physicsClientId=cid)
            p.resetJointStatesMultiDof(jb, jj, [[x] for x in q[i + 1:i + 5]], physicsClientId=cid)
            i += JOINTS_PER_KEY
