# イベントの仕様(H5)

型: `src/events/types.py` の `Event`。検出: `src/events/detector.py` の `KeyEventDetector`(鍵ごとに 1 つ)。

## 共通の項目

| 項目 | 意味 |
|---|---|
| `kind` | `damper_lift` / `pluck` / `damper_touch` / `pass_down` |
| `t_sim` | 出来事が起きたシミュレーション時刻 [s] |
| `t_wall` | イベントを作った実時間 `time.perf_counter()` [s](遅れの測定用) |
| `key_id` | 鍵の番号(H5 は 0 のみ) |
| `string_id` | 弦の番号(H5 は 0 のみ。1 鍵に複数の弦が付いたときに区別する) |
| `data` | 種類ごとの付加情報(下の表) |

## 種類

| 種類 | 意味 | 発生条件(物理) | 付加情報 `data` | 音 |
|---|---|---|---|---|
| `damper_lift` | ダンパーが弦から離れた | ダンパーと弦の法線力が「> 1e-7 N」から「0」に変わったステップ | `jack_rise`, `jack_vel` [m, m/s] | なし(状態だけ) |
| `pluck` | 爪が弦を外れた瞬間 | 爪が弦の**下から**触れていて、接触が切れ、爪の先端が弦の中心より上に出た(`PlectrumMonitor`)。さらに下の「安全網」を通ったもの | `t_detect_sim`(上に出たと分かった時刻。ふつう `t_sim` と同じ)、`release_speed`(接触が切れたときのジャックの速度 [m/s])、`max_force` [N]、`max_plectrum_angle` [rad]、`front_dip` [m]、`pluck_pos`(未定義。今は `None`。弦の中心の位置は見た目だけの仮置きのため) | 音を始める |
| `damper_touch` | ダンパーが弦に再び触れた | 法線力が「0」から「> 1e-7 N」に変わったステップ | `jack_rise`, `jack_vel` | 音を止める(`damper_release_s` で 0 へ) |
| `pass_down` | 下りで爪が弦を通過した | 爪が弦の**上から**触れていて、接触が切れ、先端が弦より下に出た | `t_detect_sim`, `max_force` | なし(記録用) |

`t_sim` は「接触が切れたステップ」の時刻。H4 の下りではタングが逃げるので、先端が弦の反対側に出るのが数 ms 後になることがあり、そのときイベントは `t_detect_sim` のステップで出る(`t_sim` は切れた時刻のまま)。

## 状態機械(鍵ごと)と重複の防止

- ダンパーの状態は「接触している / 離れている」の 2 つ。**変わったときだけ** `damper_lift` / `damper_touch` を出す(同じものが続けて出ない)。起動直後の 1 回目は状態を読むだけで出さない。
- `pluck` の**安全網**(主たる抑制は物理のタング。これは物理が不安定なときの保険):次の 3 つがそろったときだけ出す。
  1. `damper_lift` のあと(ダンパーが弦から離れている)
  2. ジャックが上昇中(接触が切れたときのジャックの速度 > 0。仮置き)
  3. その `damper_lift` のあと、まだ `pluck` を出していない(次の `damper_lift` で再び許可)
- そろわなかった `pluck` は捨て、理由ごとに数える(`damper_not_lifted` / `jack_not_rising` / `duplicate`)。ふつうは 0。

## 受け渡し

物理ループ(メインプロセス)→ `multiprocessing` の Pipe → 音声プロセスの受け取りスレッド → `queue.SimpleQueue` → 音声コールバック(`src/audio/process.py`, `src/audio/stream.py`)。
音声を別プロセスにする理由: macOS の pybullet GUI は API 呼び出しの中で GIL を持ったまま画面を描き、同じプロセスの音声コールバックを待たせて音が途切れたため(H5 の測定)。
コールバックはブロックの先頭で `get_nowait()` を空になるまで呼び、`ToySynth.handle()`(状態を書き換えるだけ)に渡す。
したがって音の反映はブロック単位(最大 1 ブロック + 出力バッファの遅れ)。オフライン(テスト)では `t_sim` のフレームに正確に置く。
`--audio thread` で同じプロセスのスレッドにも切り替えられる(比較用)。

## 打鍵ごとの切り分け(GUI の終了時、`src/events/press_log.py`)

| 結果 | 意味 | どちら側 |
|---|---|---|
| `sounded` | pluck が出て音が始まった。鳴っている間に途切れなし | – |
| `sounded_with_dropout` | 音は始まったが、鳴っている間に出力が途切れた(プツッの候補) | 音声 |
| `pluck_but_no_sound` | pluck は出たが音声側に届いた記録がない | 音声 |
| `rejected` | 安全網で捨てた(理由つき) | 物理 |
| `no_pluck_plectrum_above` | 押したとき爪がまだ弦の上(前の打鍵の下りで通過する前に押した = 連打の限界) | 物理 |
| `no_pluck_no_damper_lift` | ダンパーが上がらなかった(ジャックが戻りきらず、離れたまま等) | 物理 |
| `no_pluck_after_lift` | ダンパーは上がったが爪が弦を外れなかった(押しが短い・浅い) | 物理 |

## 仮の音(H5)の決めごと

- `pluck`: 同じ鍵の音が鳴っていれば、その音を `retrigger_release_s`(5 ms)で消し、新しい音をすぐ始める(重ねない)。
- `damper_touch`: その鍵の音を `damper_release_s`(50 ms)で直線的に 0 にする(瞬時に切るとクリック音が出る)。
- 値は `spec/audio/toy_voice.yaml`(すべて assumed)。

## 導波管の弦(A1)の決めごと(既定の音。`--synth toy` で上の仮の音に戻せる)

- 鍵 k → 弦 k(C4 + k 半音、13 本)。各弦は `src/audio/waveguide.py`、値は `spec/audio/waveguide_string.yaml`。
- `pluck`: その弦に、弾く位置 β の三角形の初期形を 1 周期ぶん足し込む。鳴っている振動とは重ね合わせ(消さない)。
- `damper_touch`: 1 周あたりの損失を `damper.ramp_s`(5 ms)かけて増やし、`damper.T60_s`(80 ms)で −60 dB にする。
- `damper_lift`: 損失を同じ時間で元に戻す。起動時はダンパーが弦に乗っている状態から始める。
- 出力の包絡が −100 dB を下回った弦は計算を止める(次の `pluck` で再開)。

## うなり(A2)の決めごと(既定。`--synth a1` で A1 の導波管 1 本に戻せる)

- 鍵 k → 導波管 2 本(V と H。内部では弦 2k, 2k+1)。イベントは 1 鍵の 2 本に同じように効く(pluck・ダンパーとも)。
- 2 本の差(うなりの周波数・混ぜる割合・B・低い倍音の損失)は音ごとに `beating.seed_count` と MIDI 番号で決まる。毎回同じ。
- `n_active`(音声の統計の voices)は鳴っている「鍵」の数(導波管の本数ではない)。

## ピアノ

`pluck` の代わりに `hammer_strike`(`data`: `velocity`, `contact_pos`)を `EventKind` に足して、同じ形で差し込む予定。
