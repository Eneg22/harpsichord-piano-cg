"""H6: 13 鍵(C4〜C5)の鍵盤。1 鍵の組み立て(jack.KeyJackAssembly)を鍵ごとに呼んで並べる。

仕様: spec/harpsichord/keyboard.yaml(並べ方・白鍵と黒鍵の形・弦の長さ)。機構の寸法は key / jack / plectrum / tongue.yaml のまま。

鍵ごとに変えるもの:
  白鍵: 横の位置(y)、見た目の弦の長さ(と、ジャックが弾く位置に来るような弦の前後の位置)
  黒鍵: 横の位置、前端を奥に下げた鍵の木の長さと支点の位置、上物と釣り合いの鉛(質量あり・見た目なし)、見た目の弦の長さ
        (黒鍵の釣り合いの決め方は sharp_key_params と keyboard.yaml の sharp)
  頭(全鍵): 見た目だけの板(衝突なし、質量 0)。ピアノと同じ幅・黒鍵の寄り方で並べる(head_boxes)。
        機構は半音ごとの等間隔なので、頭と機構の横位置はずれる。そのずれは鍵の胴でつながっているものとして扱う。
        色は反転: 白鍵の位置 = 濃い色(黒檀)、黒鍵の位置 = 明るい色(骨・象牙)。

衝突の組み合わせ: 鍵 k の部品(鍵・ジャック・ダンパー・タング・爪・弦・レール)に、衝突のグループと相手のマスクを
  どちらも「ビット k」だけにする(setCollisionFilterGroupMask)。Bullet は (グループA & マスクB) かつ (グループB & マスクA)
  のときだけ当たりを調べるので、同じ鍵の部品どうしだけが当たり、隣の鍵・他の弦とは当たらない。
  なぜこの方法か:
    - 部品の数だけの呼び出し(13 鍵 × 7 個 程度)で済む。setCollisionFilterPair で「当てない組」を並べると、
      鍵の組 78 × 部品の組 数十 で数千回になる。
    - 衝突判定の最初の段階(broadphase。外接箱の重なりを調べる段階)で組が捨てられるので、計算も減る。
      隣の鍵の木はすき間 0.33 mm で並ぶので、絞らないと毎ステップ近い組として調べられる。
    - 13 鍵は 16 ビットに収まる(鍵を増やすときは注意: 32 鍵を超えたら別の方法が要る)。
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from pathlib import Path

import pybullet as p

from .jack import KeyJackAssembly, load_mechanism, settle_together
from .key import PROJECT_ROOT, InputParams, KeyAddon, KeyParams
from .units import load_spec

KEYBOARD_SPEC = PROJECT_ROOT / "spec" / "harpsichord" / "keyboard.yaml"
NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
NATURAL_HEAD_RGBA = (0.10, 0.08, 0.07, 1)  # 白鍵の位置の頭(色の反転: 黒檀のような濃い色)
SHARP_HEAD_RGBA = (0.93, 0.90, 0.82, 1)    # 黒鍵の位置の頭(色の反転: 骨・象牙のような明るい色)
WHITE_SEMITONES = (0, 2, 4, 5, 7, 9, 11)   # オクターブの中の白鍵(C D E F G A B)
SHARP_WOOD_RGBA = (0.70, 0.58, 0.40, 1)  # 黒鍵の鍵の木(白鍵の木より少し濃く。上から見て区別しやすいように)
# 鍵の並ぶ向き: 高い音ほど −y。座標は右手系で x = 奥、z = 上なので、手前(−x)に座る奏者から見て +y が左・−y が右。
# 「左が C4、右が C5」にするため −1。鍵の組み立ては鏡写しにせず、横に平行移動するだけ(爪・タング・ダンパーの向きは全鍵同じ)。
LATERAL_SIGN = -1.0
LEAD_DENSITY = 11340.0  # [kg/m^3] 鉛(見た目なしの箱の大きさを決めるだけ。慣性への影響は小さい)


@dataclass(frozen=True)
class KeyboardParams:
    lowest_midi: int
    n_keys: int
    pc_keys: tuple[str, ...]
    sharp_semitones: tuple[int, ...]
    octave_span: float
    head_gap: float
    head_length: float
    head_thickness: float
    sharp_head_width: float
    sharp_head_length: float
    sharp_head_height: float
    setback: float
    cap_width: float
    cap_length: float
    cap_height: float
    cap_density: float
    lead_x: float
    string_exp: float
    pluck_fraction: float
    rail_per_key: bool

    @property
    def pitch(self) -> float:
        """隣の鍵の中心の間隔(半音ごとに等間隔)[m]。"""
        return self.octave_span / 12

    def midi(self, k: int) -> int:
        return self.lowest_midi + k

    def is_sharp(self, k: int) -> bool:
        return self.midi(k) % 12 in self.sharp_semitones

    def note_name(self, k: int) -> str:
        m = self.midi(k)
        return f"{NOTE_NAMES[m % 12]}{m // 12 - 1}"

    def key_y(self, k: int) -> float:
        """鍵 k の鍵の木の中心の y(C4 = 0。高い音ほど −y = 奏者から見て右)。"""
        return LATERAL_SIGN * k * self.pitch

    # ---- 頭の配置(ピアノと同じ。keyboard.yaml の octave_span と sharp の group_layout) ----
    @property
    def white_width(self) -> float:
        return self.octave_span / 7

    def _lane_center(self, semitone: int) -> float:
        """オクターブの C の左端から測った、半音 semitone の「奥の区間」の中心 [m](右 = 高い音が正)。
        2 本組の区間(C〜E、白鍵 3 本)を 5 等分、3 本組の区間(F〜B、白鍵 4 本)を 7 等分した、その順番の区間の中央。"""
        w = self.white_width
        if semitone <= 4:
            return (semitone + 0.5) * 3 * w / 5
        return 3 * w + (semitone - 5 + 0.5) * 4 * w / 7

    def _octave(self, k: int) -> tuple[int, float]:
        """(オクターブの中の半音の番号, そのオクターブの C の左端の u)。u = ピアノの横の座標(右 = 高い音が正)。"""
        m = self.midi(k)
        return m % 12, (m // 12) * 7 * self.white_width

    def head_boxes(self, k: int) -> list[tuple[float, float, float, float]]:
        """鍵 k の頭の板(見た目)の横の配置: [(手前からの x の始め, x の終わり, 中心の y, 幅)] [m]。
        x は白鍵の前端から奥へ。y は鍵盤の座標(key_y と同じ)。白鍵は手前の全幅の部分と奥の細い部分の 2 枚、黒鍵は 1 枚。"""
        s, u0 = self._octave(k)
        w, gap = self.white_width, self.head_gap
        front_len = self.head_length - self.sharp_head_length   # 白鍵の手前の全幅の部分(黒鍵より手前)
        bw = self.sharp_head_width
        if s in self.sharp_semitones:
            return [(front_len, self.head_length, self._y_of_u(u0 + self._lane_center(s)), bw)]
        i = WHITE_SEMITONES.index(s)
        left, right = u0 + i * w, u0 + (i + 1) * w
        # 奥の部分: 隣が黒鍵なら、その黒鍵の端まで(黒鍵が無い側は白鍵の境目まで)。鍵盤の端(C5 の右など)でも同じ形にする
        back_l = u0 + self._lane_center(s - 1) + bw / 2 if (s - 1) % 12 in self.sharp_semitones else left
        back_r = u0 + self._lane_center(s + 1) - bw / 2 if (s + 1) % 12 in self.sharp_semitones else right
        return [(0.0, front_len, self._y_of_u((left + right) / 2), w - gap),
                (front_len, self.head_length, self._y_of_u((back_l + back_r) / 2), back_r - back_l - gap)]

    def _y_of_u(self, u: float) -> float:
        """ピアノの横の座標 u(右が正)を鍵盤の y に。鍵 0(白鍵とする)の頭の中心を鍵 0 の胴の中心(y = 0)に合わせる。
        オクターブの幅 = 白鍵 7 本 = 半音 12 個なので、すると C5 の頭の中心も C5 の胴の中心に一致する。"""
        s0, u00 = self._octave(0)
        u_ref = u00 + (WHITE_SEMITONES.index(s0) + 0.5) * self.white_width
        return self.key_y(0) + LATERAL_SIGN * (u - u_ref)


def load_keyboard_params(path: str | Path = KEYBOARD_SPEC) -> tuple[KeyboardParams, list[str]]:
    si, assumed = load_spec(path)
    kb, nat, sh, st, rl = si["keyboard"], si["natural"], si["sharp"], si["strings"], si["rail"]
    params = KeyboardParams(
        lowest_midi=int(kb["lowest_midi"]), n_keys=int(kb["keys"]), pc_keys=tuple(str(c) for c in kb["pc_keys"]),
        sharp_semitones=tuple(int(x) for x in kb["sharp_semitones"]), octave_span=kb["octave_span"],
        head_gap=nat["head_gap"], head_length=nat["head_length"], head_thickness=nat["head_thickness"],
        sharp_head_width=sh["head_width"], sharp_head_length=sh["head_length"], sharp_head_height=sh["head_height"],
        setback=sh["front_setback"], cap_width=sh["cap_width"], cap_length=sh["cap_length"],
        cap_height=sh["cap_height"], cap_density=sh["cap_density"], lead_x=sh["lead_from_pivot"],
        string_exp=st["scaling_exponent"], pluck_fraction=st["pluck_fraction"], rail_per_key=bool(rl["per_key_length"]),
    )
    if len(params.pc_keys) != params.n_keys:
        raise ValueError("keyboard.yaml の pc_keys の数が keys_count と違う")
    if params.is_sharp(0):
        raise ValueError("鍵 0 は白鍵にする(頭の配置の基準)")
    return params, ["keyboard." + x for x in assumed]


# ---------------------------------------------------------------------- 鍵ごとのパラメータ
def head_addons(kb: KeyboardParams, k: int, front_x_white: float, thickness: float) -> tuple[KeyAddon, ...]:
    """鍵 k の頭の板(質量 0 = 見た目だけ。KeyAddon は衝突形状を持たない)。

    front_x_white: 鍵 k のリンク座標(支点が原点)での「白鍵の前端」の x。黒鍵は胴の前端が奥にあるので、白鍵の前端に合わせ直す。
    y は鍵 k の胴の中心からのずれ(頭はピアノの配置、胴は等間隔なので、鍵によって違う)。
    """
    sharp = kb.is_sharp(k)
    h = kb.sharp_head_height if sharp else kb.head_thickness
    rgba = SHARP_HEAD_RGBA if sharp else NATURAL_HEAD_RGBA
    out = []
    for x0, x1, y, width in kb.head_boxes(k):
        half = ((x1 - x0) / 2, width / 2, h / 2)
        center = (front_x_white + (x0 + x1) / 2, y - kb.key_y(k), thickness / 2 + h / 2)
        out.append(KeyAddon(0.0, center, half, rgba))
    return tuple(out)


def natural_key_params(kp: KeyParams, kb: KeyboardParams, k: int) -> KeyParams:
    """白鍵: H1〜H5 の鍵そのまま + 見た目だけの頭の板(質量 0 なので力学は変わらない)。"""
    return dataclasses.replace(kp, addons=head_addons(kb, k, kp.front_x, kp.thickness))


@dataclass(frozen=True)
class SharpBalance:
    """黒鍵の釣り合いの調整の結果(報告用。SI)。"""
    length: float              # 鍵の木の長さ
    pivot_from_front: float    # 支点〜前端
    pivot_dx: float            # 白鍵の支点からの支点のずれ(+x = 奥)
    jack_arm: float            # 支点〜ジャックの中心
    lever_ratio: float         # jack_arm / pivot_from_front(白鍵と同じにする)
    lever_ratio_white: float
    cap_mass: float
    lead_mass: float
    front_weight_white: float  # 休止時に前端で測った鍵の重さ [N](ジャックの重さを含む)
    front_weight_sharp: float
    moment_white: float        # 戻りのモーメント [N·m](ジャックの重さを含む)
    moment_sharp: float
    inertia_white: float       # 支点まわりの慣性 [kg·m^2](鍵だけ。ジャックは別の物体)
    inertia_sharp: float


def sharp_key_params(kp: KeyParams, jack_mass: float, jack_from_tail: float, kb: KeyboardParams,
                     g: float) -> tuple[KeyParams, SharpBalance]:
    """黒鍵の形と釣り合いを決める。

    1. 前端を setback だけ奥に下げる。後端(= ジャックの位置)は白鍵と同じ。鍵の木の長さ = 白鍵 − setback。
    2. 支点の位置: てこの比(支点〜ジャック / 支点〜前端)を白鍵と同じにする。
         a_f + a_j = 長さ − (ジャックの中心〜後端)、a_j / a_f = 白鍵の比 → a_f = (長さ − from_tail) / (1 + 比)
       → 前端の沈み 6 mm でジャックが白鍵と同じだけ上がる(爪・ダンパー・レールのタイミングが白鍵と同じ)。
    3. 上物を前端から載せる(質量あり。見た目は出さない。見た目は head_addons の頭)。
    4. 鉛: 休止時の前端での「鍵の重さ」(ジャックの重さを含む戻りのモーメント / 支点〜前端)が白鍵と同じになる質量を、
       支点から lead_x の位置に入れる。前端の重さと比が同じなので、ジャックの位置で見た戻る力も白鍵と同じになる。
    """
    a_f_w = kp.pivot_from_front
    a_j_w = kp.tail_x - jack_from_tail
    ratio = a_j_w / a_f_w
    length = kp.length - kb.setback
    a_f = (length - jack_from_tail) / (1 + ratio)
    a_j = length - a_f - jack_from_tail
    pivot_dx = kb.setback + a_f - a_f_w     # 白鍵の支点からのずれ(黒鍵の前端 = 白鍵の前端 + setback)
    base = dataclasses.replace(kp, length=length, pivot_from_front=a_f, addons=())

    cap_half = (kb.cap_length / 2, kb.cap_width / 2, kb.cap_height / 2)
    cap_mass = kb.cap_density * kb.cap_length * kb.cap_width * kb.cap_height
    cap = KeyAddon(cap_mass, (base.front_x + kb.cap_length / 2, 0.0, kp.thickness / 2 + kb.cap_height / 2),
                   cap_half, None)
    with_cap = dataclasses.replace(base, addons=(cap,))

    m_white = kp.return_moment(g) + jack_mass * g * a_j_w
    w_front = m_white / a_f_w
    m_target = w_front * a_f
    m_no_lead = with_cap.return_moment(g) + jack_mass * g * a_j
    lead_mass = (m_target - m_no_lead) / (g * kb.lead_x)
    if lead_mass <= 0:
        raise ValueError(f"黒鍵の鉛の質量が負({lead_mass * 1e3:.2f} g)。lead_from_pivot を前側(負)にするか、上物を重くする")
    side = (lead_mass / LEAD_DENSITY) ** (1 / 3)
    lead = KeyAddon(lead_mass, (kb.lead_x, 0.0, 0.0), (side / 2,) * 3, None)
    sharp = dataclasses.replace(base, addons=(cap, lead))
    m_sharp = sharp.return_moment(g) + jack_mass * g * a_j
    bal = SharpBalance(length=length, pivot_from_front=a_f, pivot_dx=pivot_dx, jack_arm=a_j, lever_ratio=a_j / a_f,
                       lever_ratio_white=ratio, cap_mass=cap_mass, lead_mass=lead_mass,
                       front_weight_white=w_front, front_weight_sharp=m_sharp / a_f,
                       moment_white=m_white, moment_sharp=m_sharp,
                       inertia_white=kp.inertia_about_pivot(), inertia_sharp=sharp.inertia_about_pivot())
    return sharp, bal


def string_length(l_c4: float, k: int, exponent: float) -> float:
    """見た目の弦の長さ L_k = L_C4 · 2^(−exponent·k/12)(keyboard.yaml の strings)。"""
    return l_c4 * 2.0 ** (-exponent * k / 12)


# ---------------------------------------------------------------------- 鍵盤
class Keyboard:
    """13 鍵。毎ステップ set_force(k, f) → step()。イベントは event_samples() の値を鍵ごとの検出器に渡す。"""

    def __init__(self, client: int, kb: KeyboardParams, kp: KeyParams, sim, jp, pp, tp):
        self.cid, self.kb, self.sim = client, kb, sim
        self.kp_white, self.jp = kp, jp
        g = abs(sim.gravity)
        self.sharp_kp, self.balance = sharp_key_params(kp, jp.mass, jp.from_key_tail, kb, g)
        self.keys: list[KeyJackAssembly] = [self._build_key(k, kp, jp, pp, tp) for k in range(kb.n_keys)]
        self._set_collision_groups()

    def _build_key(self, k: int, kp: KeyParams, jp, pp, tp) -> KeyJackAssembly:
        """1 鍵分(鍵・ジャック・ダンパー・タング・爪・弦・レール)を組み立てる。鍵ごとに変えるのは位置と見た目の弦の長さ。"""
        kb = self.kb
        y = kb.key_y(k)
        length, center_x = self.string_geometry(k, jp)
        jp_k = dataclasses.replace(
            jp, string_length=length, string_center_x=center_x,
            rail_length=kb.pitch if kb.rail_per_key else jp.rail_length)
        if kb.is_sharp(k):
            # 頭は鍵ごとに横の位置が違うので、共通の黒鍵(上物・鉛)に鍵 k の頭を足す。質量 0 なので釣り合いは変わらない
            front_x_white = self.sharp_kp.front_x - kb.setback
            kp_k = dataclasses.replace(self.sharp_kp, addons=self.sharp_kp.addons
                                       + head_addons(kb, k, front_x_white, self.sharp_kp.thickness))
            return KeyJackAssembly(kp_k, self.sim, jp_k, self.cid, pp, tp,
                                   pivot_xy=(self.balance.pivot_dx, y), wood_rgba=SHARP_WOOD_RGBA)
        return KeyJackAssembly(natural_key_params(kp, kb, k), self.sim, jp_k, self.cid, pp, tp, pivot_xy=(0.0, y))

    def string_geometry(self, k: int, jp) -> tuple[float, float]:
        """鍵 k の見た目の弦の (長さ, ジャックから弦の中心までの x) [m]。E1b の 61 鍵が低音の長さを替える。
        弦の中心をジャックから (0.5 − 弾く位置の割合)·L だけ奥へ: ジャックがナットから L·pluck_fraction の位置に来る(見た目)。"""
        length = string_length(jp.string_length, k, self.kb.string_exp)
        return length, (0.5 - self.kb.pluck_fraction) * length

    def _set_collision_groups(self) -> None:
        """鍵 k の部品どうしだけが当たるようにする(上の説明)。ビット k をグループとマスクの両方に入れる。"""
        for k, a in enumerate(self.keys):
            bit = 1 << k
            for body in self.bodies_of(k):
                for link in range(-1, p.getNumJoints(body, physicsClientId=self.cid)):
                    p.setCollisionFilterGroupMask(body, link, bit, bit, physicsClientId=self.cid)

    def bodies_of(self, k: int) -> tuple[int, ...]:
        a = self.keys[k]
        return (a.key.body, a.jack, a.string, a.rail)

    # ------------------------------------------------------------------ 進める
    @property
    def n(self) -> int:
        return len(self.keys)

    def set_force(self, k: int, force_n: float) -> None:
        self.keys[k].set_front_force(force_n)

    def step(self) -> None:
        """全部の鍵の力を与えてから、stepSimulation を 1 回だけ呼ぶ(全部の鍵が同じ時刻で進む)。"""
        for a in self.keys:
            a.apply_inputs()
        p.stepSimulation(physicsClientId=self.cid)

    def settle(self, seconds: float = 0.3) -> None:
        settle_together(self.keys, seconds)

    def reset_to_rest(self) -> None:
        for a in self.keys:
            a.reset_to_rest()

    # ------------------------------------------------------------------ 測る
    def event_samples(self) -> list:
        return [a.event_sample() for a in self.keys]

    def motion(self, k: int) -> tuple[float, float]:
        """(前端の沈み [m], ジャックの上昇 [m])。独立性のテスト用。"""
        a = self.keys[k]
        return a.key.front_dip(), a.jack_bottom_z() - a.jack_rest_z

    def describe(self) -> list[str]:
        """鍵ごとの配置(報告用)。"""
        rows = []
        for k, a in enumerate(self.keys):
            rows.append(f"{k:2d} {self.kb.note_name(k):4s} {'sharp' if self.kb.is_sharp(k) else 'natural':7s} "
                        f"pc '{self.kb.pc_keys[k]}'  y {self.kb.key_y(k) * 1e3:6.2f} mm  "
                        f"string {a.jp.string_length * 1e3:5.1f} mm  rail felt z {a.rail_felt_z * 1e3:8.3f} mm")
        return rows


def build_keyboard(client: int, time_step: float | None = None) -> tuple[Keyboard, InputParams, list[str]]:
    """仕様書を読んで 13 鍵を組み立てる(テストと GUI の共通入口)。爪・タング・バックタッチは仕様書の既定(H5 と同じ)。"""
    kp, sim, inp, jp, pp, tp, assumed = load_mechanism(time_step)
    if pp is None or tp is None:
        raise ValueError("H6 の鍵盤は爪とタングありの構成(plectrum.yaml / tongue.yaml の enabled: true)で作る")
    kb, a_kb = load_keyboard_params()
    return Keyboard(client, kb, kp, sim, jp, pp, tp), inp, assumed + a_kb
