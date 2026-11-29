"""B1: ペダルを Option に変えたことと、離した通知の取りこぼしの安全網(入力の共通層)。

pybullet の GUI は使わない。getKeyboardEvents が返す形の dict(キー → フラグ)を、時刻と一緒に流す。
フラグは B1 で確かめた実際の値: 押した瞬間 3(TRIG|DOWN)、押している間 1(DOWN)、離した瞬間 4(REL)。
"""
import pybullet as p

from src.input.commands import Action, KeyboardInput, PedalAction, PedalInput
from src.input.pc_keyboard import MISSING_RELEASE_S, PEDAL_KEY, PcKeyboardSource, PcPedalSource

TRIG = p.KEY_WAS_TRIGGERED | p.KEY_IS_DOWN
DOWN = p.KEY_IS_DOWN
REL = p.KEY_WAS_RELEASED
SPACE = ord(" ")
OPTION = p.B3G_ALT
PC_KEYS = tuple("AWSEDFTGYHUJK")
DT = 0.002          # 描画のプロセスがキーを読む間隔(KEY_POLL_S)


def run(frames, keys=PC_KEYS):
    """frames = [(t, {code: flags}), ...] を鍵とペダルの入力元に流し、共通層の状態に反映する。"""
    src, pedal_src = PcKeyboardSource(keys), PcPedalSource()
    kbd, pedal = KeyboardInput(len(keys)), PedalInput()
    cmds = []
    for t, k in frames:
        for c in src.poll(k, t, 200.0):
            kbd.apply(c)
            cmds.append(c)
        for c in pedal_src.poll(k, t):
            pedal.apply(c)
            cmds.append(c)
    return src, kbd, pedal, cmds


def test_option_is_pedal_and_space_does_nothing():
    assert PEDAL_KEY == OPTION == 65308
    # Option: 押す → 押している間 → 離す
    frames = [(0.0, {OPTION: TRIG})] + [(i * DT, {OPTION: DOWN}) for i in range(1, 50)] + [(0.1, {OPTION: REL})]
    _, kbd, pedal, cmds = run(frames[:-1])
    assert pedal.down
    _, kbd, pedal, cmds = run(frames)
    assert not pedal.down
    assert [c.action for c in cmds] == [PedalAction.DOWN, PedalAction.UP]
    assert all(c.source == "pc" for c in cmds)
    # スペース: 何も起きない(ペダルも鍵も)
    frames = [(0.0, {SPACE: TRIG})] + [(i * DT, {SPACE: DOWN}) for i in range(1, 50)] + [(0.1, {SPACE: REL})]
    _, kbd, pedal, cmds = run(frames)
    assert cmds == [] and not pedal.down and kbd.pressed_keys() == []


def test_lost_release_is_released_by_safety_net():
    a = ord("a")
    # 押した → 押している間 → (離した通知が落ちた)→ 以後 a は返らない
    frames = [(0.0, {a: TRIG})] + [(i * DT, {a: DOWN}) for i in range(1, 100)]
    t_last = 99 * DT
    gap = [(t_last + i * DT, {}) for i in range(1, int(MISSING_RELEASE_S / DT) + 5)]
    src, kbd, _, cmds = run(frames)
    assert kbd.pressed_keys() == [0]
    # 待ち時間より短い間が空いても離さない(K2 で見た約 90 ms おきの通知でも誤って離さない)
    short = [(t_last + i * DT, {}) for i in range(1, int(0.09 / DT))] + [(t_last + 0.09, {a: DOWN})]
    src, kbd, _, cmds = run(frames + short)
    assert kbd.pressed_keys() == [0] and src.n_forced() == 0
    # 待ち時間を超えたら、次の照らし合わせで離したことにする
    src, kbd, _, cmds = run(frames + gap)
    assert kbd.pressed_keys() == []
    rel = [c for c in cmds if c.action == Action.RELEASE]
    assert len(rel) == 1 and rel[0].source == "pc-safety"
    assert MISSING_RELEASE_S <= rel[0].t - t_last < MISSING_RELEASE_S + 2 * DT
    assert src.n_forced() == 1
    # 離したあとに、もう一度押せる
    t2 = gap[-1][0] + DT
    src, kbd, _, cmds = run(frames + gap + [(t2, {a: TRIG})])
    assert kbd.pressed_keys() == [0]


def test_lost_release_of_pedal_is_released_too():
    frames = [(0.0, {OPTION: TRIG})] + [(i * DT, {}) for i in range(1, int(MISSING_RELEASE_S / DT) + 5)]
    _, _, pedal, cmds = run(frames)
    assert not pedal.down and [c.source for c in cmds] == ["pc", "pc-safety"]


def test_option_held_four_key_chord_press_and_release():
    chord = [ord(c) for c in "aedg"]   # C4・D#4・E4・G4(E は Option のデッドキーだが、小文字のコードで届く。B1 で確かめた)
    fr = [(0.0, {OPTION: TRIG})]
    t = DT
    fr.append((t, {OPTION: DOWN, **{c: TRIG for c in chord}}))
    for _ in range(200):                     # 0.4 秒押したまま(安全網の待ち時間より長い)
        t += DT
        fr.append((t, {OPTION: DOWN, **{c: DOWN for c in chord}}))
    t += DT
    fr.append((t, {OPTION: DOWN, **{c: REL for c in chord}}))
    src, kbd, pedal, cmds = run(fr[:-1])
    assert pedal.down and kbd.pressed_keys() == [0, 3, 4, 7]
    assert src.n_forced() == 0                     # 押している間に安全網が誤って離さない
    src, kbd, pedal, cmds = run(fr)
    assert pedal.down and kbd.pressed_keys() == []
    keys_cmds = [c for c in cmds if hasattr(c, "key")]
    assert sorted(c.key for c in keys_cmds if c.action == Action.PRESS) == [0, 3, 4, 7]
    assert sorted(c.key for c in keys_cmds if c.action == Action.RELEASE) == [0, 3, 4, 7]
    assert all(c.source == "pc" for c in cmds)


def test_short_tap_still_presses_for_one_poll():
    """H1 の短い打鍵(1 回の取得で押して離した = 6)は、今までどおり 1 回だけ押して次で離す。"""
    a = ord("a")
    _, kbd, _, cmds = run([(0.0, {a: p.KEY_WAS_TRIGGERED | REL}), (DT, {})])
    assert [(c.action, c.source) for c in cmds] == [(Action.PRESS, "pc"), (Action.RELEASE, "pc")]
