# イベントの仕様(H5。ピアノは P6 の節)

型: `src/events/types.py` の `Event`。検出: `src/events/detector.py` の `KeyEventDetector`(鍵ごとに 1 つ)。

## 共通の項目

| 項目 | 意味 |
|---|---|
| `kind` | `damper_lift` / `pluck` / `damper_touch` / `pass_down` / `key_bottom` / `jack_rail` / `key_rest`(A4) |
| `t_sim` | 出来事が起きたシミュレーション時刻 [s] |
| `t_wall` | イベントを作った実時間 `time.perf_counter()` [s](遅れの測定用) |
| `key_id` | 鍵の番号。H6: 0 = C4 … 12 = C5(半音ごと)。鍵 k の検出器(`src/events/keyboard_events.py`)が出すので、必ずその鍵の番号になる |
| `string_id` | 弦の番号。H6: 物理の弦は 1 鍵 1 本(8')なので 鍵 k の弦 = k。音の 4' は同じイベントで音側が鳴らす(物理の弦はない) |
| `data` | 種類ごとの付加情報(下の表) |

## 種類

| 種類 | 意味 | 発生条件(物理) | 付加情報 `data` | 音 |
|---|---|---|---|---|
| `damper_lift` | ダンパーが弦から離れた | ダンパーと弦の法線力が「> 1e-7 N」から「0」に変わったステップ | `jack_rise`, `jack_vel` [m, m/s] | なし(状態だけ) |
| `pluck` | 爪が弦を外れた瞬間 | 爪が弦の**下から**触れていて、接触が切れ、爪の先端が弦の中心より上に出た(`PlectrumMonitor`)。さらに下の「安全網」を通ったもの | `t_detect_sim`(上に出たと分かった時刻。ふつう `t_sim` と同じ)、`release_speed`(接触が切れたときのジャックの速度 [m/s])、`max_force` [N]、`max_plectrum_angle` [rad]、`front_dip` [m]、`pluck_pos`(未定義。今は `None`。弦の中心の位置は見た目だけの仮置きのため) | 音を始める |
| `damper_touch` | ダンパーが弦に再び触れた | 法線力が「0」から「> 1e-7 N」に変わったステップ | `jack_rise`, `jack_vel` | 音を止める(`damper_release_s` で 0 へ) |
| `pass_down` | 下りで爪が弦を通過した | 爪が弦の**上から**触れていて、接触が切れ、先端が弦より下に出た | `t_detect_sim`, `max_force` | なし(記録用) |
| `key_bottom` | 鍵の前端が最下点のフェルトに当たった(押したとき) | 前のフェルトの縮みが「0 以下 → 正」に変わったステップ | `speed_mm_s` | 機構音「ゴトッ」 |
| `jack_rail` | ジャックの頭がジャックレールのフェルトに当たった | レールのフェルトの縮みが「0 以下 → 正」 | `speed_mm_s` | 機構音(軽い) |
| `key_rest` | 鍵の後端がバックタッチのフェルトに当たった(離したとき) | バックタッチの縮みが「0 以下 → 正」(バックタッチなしの構成では出ない) | `speed_mm_s` | 機構音 |

### 機構の接触(A4)

- `speed_mm_s`: 当たったステップの、フェルトが縮む向きの速さ [mm/s](負なら 0)。フェルトの力は自分で計算している
  (PyBullet の接触ではない)ので、縮みと速さはその式から求める(`KeyJackAssembly.felt_fields`)。接触の問い合わせは増えない。
- 一度当たったら、0.02 mm 以上離れるまで同じ接触のイベントを出さない(境目で縮みが 0 の前後を行き来しても 1 回)。
- 起動直後(と GUI の R)の 1 回目は状態を読むだけ。休止時に当たっているバックタッチはイベントにならない。
- 安全網はない(遅い接触は小さく鳴るだけ)。
- 例(押す力 ×1 = 50 gf):`damper_lift` −19 ms → `pluck` 0 → `key_bottom` +8 ms(408 mm/s)→ `jack_rail` +9 ms(321 mm/s)、
  離すと `damper_touch` → `key_rest` +1 ms(82 mm/s)。×4 = 200 gf では `key_bottom` が `pluck` の 3 ms 後で 857 mm/s、`key_rest` 100 mm/s。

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

(C2 で H5 の仮の音 `src/audio/toy_synth.py` と、古い版に戻す選択肢 `--synth 8ft・a1〜a5・toy` を消した。Git の履歴に残る。
下の A1〜A5 の決めごとは、すべて今の既定の音に入っている。)

## 導波管の弦(A1)の決めごと

- 鍵 k → 弦 k(C4 + k 半音、13 本)。各弦は `src/audio/waveguide.py`、値は `spec/audio/waveguide_string.yaml`。
- `pluck`: その弦に、弾く位置 β の三角形の初期形を 1 周期ぶん足し込む。鳴っている振動とは重ね合わせ(消さない)。
- `damper_touch`: 1 周あたりの損失を `damper.ramp_s`(5 ms)かけて増やし、`damper.T60_s`(80 ms)で −60 dB にする。
- `damper_lift`: 損失を同じ時間で元に戻す。起動時はダンパーが弦に乗っている状態から始める。
- 出力の包絡が −100 dB を下回った弦は計算を止める(次の `pluck` で再開)。

## うなり(A2)の決めごと

- 鍵 k → 導波管 2 本(V と H。内部では弦 2k, 2k+1)。イベントは 1 鍵の 2 本に同じように効く(pluck・ダンパーとも)。
- 2 本の差(うなりの周波数・混ぜる割合・B・低い倍音の損失)は音ごとに `beating.seed_count` と MIDI 番号で決まる。毎回同じ。
- `n_active`(音声の統計の voices)は鳴っている「鍵」の数(導波管の本数ではない)。

## 弾き始め(A3)の決めごと

- `pluck`: 励振(くし形 × 積分器のフィルタで作る三角形 + 鋭いパルス。数十 ms)を 1 鍵の 2 本に足し込む。
  こすれ音は既定で (b) 弦の中: 帯域通過の雑音(1〜7 kHz、時定数 50 ms)を積分して励振に足す。
  (a) 弦の外(出力に直接足す。1 鍵で 1 回)は `attack.scrape.mode: out` で選べる。
- こすれ音の雑音は鍵ごとに固定(`attack.scrape.seed_count` と MIDI 番号)。毎回同じ音になる。
- 奇数番目の鍵(C#4, D#4, …)は出力の極性が逆(`attack.alternate_polarity`)。同じ音声ブロックに届いた
  複数の `pluck` は同じサンプルから鳴るので、立ち上がりの山が重なってクリップするのを防ぐため。

## 響板(A5)の決めごと

- すべての音源の和(13 鍵の弦の出力)を、響板フィルタ(共鳴 6 個の縦続、`soundboard`)に 1 回だけ通す。
- 入口は 1 本のバッファ。弦以外の音源(A4 の機構音)は `WaveguideSynth.body_sources` に
  `render_into(buf)` を持つ物を足すと、弦と同じバッファに足されてから響板を通る。
- 響板はイベントを受けない(ダンパーで止まるのは弦。響板の共鳴の鳴り残りは数 ms)。

## 機構音(A4)の決めごと

- `key_bottom` / `jack_rail` / `key_rest`: その鍵の機構音を鳴らす。音量 ∝ 当たる速さ(`mechanism.ref_speed_mm_per_s` で基準の大きさ、
  上限 `max_gain_coef` 倍)。弦の音と違い、強く押すほど大きい。
- `pluck`: 弦を鳴らすのと同時に「カチッ」(一定の音量)。
- 機構音はダンパーで止まらない(数百 ms で自然に消える)。弦と同じ入口(`body_sources`)から響板を通る。
- 音の形は起動時に鍵 × 種類ごとに作っておく(イベントでは読み出して足すだけ)。

## 4' の弦の決めごと

- 1 鍵に 4' の弦を足す(1 オクターブ上。2 偏波)。8' と同じイベント(`pluck`・ダンパー)で同じように鳴る・止まる。
  ダンパーで止まるのは 8' よりゆっくり(damper_touch から 85 ms で −30 dB、150 ms で −83 dB。C2 の測定)。
- 音量・弾く位置・T60 の倍率は人間の聴感調整(human_v1、`tools/tone_presets/human_v1.yaml`)。
- 既知の不具合(C2 で見つけた。音は変えていない): 4' の弾き始めの励振(0.461 s)は、終わりで値が残ったまま打ち切られる。
  その段差が発音の約 0.46 s 後に小さな音(弾いた直後のピークの約 −17 dB)になり、短く弾いて止めたあとに聞こえる
  (tests/test_events_h5.py の test_no_click_at_end_of_excitation、xfail)。

## ピアノ(P6)

型は同じ `Event`。検出は `src/events/piano_events.py` の `PianoKeyEventDetector`(鍵ごと)/ `PianoEventLayer`。
物理の値は `PianoAction.event_sample()`(`PianoSample`)でまとめて渡す(イベント層は物理を import しない)。
しきい値は `spec/piano/events.yaml`(根拠のデータは `tests/output/p6/p6_thresholds.txt`)。

| 種類 | 意味 | 発生条件(物理) | 付加情報 `data` | 音(既定の音) |
|---|---|---|---|---|
| `hammer_strike` | ハンマーが弦に当たった | 頭の弦への食い込みが「0 以下 → 正」(P2 の打弦の検出のまま)。さらに下の安全網を通ったもの | `velocity`(当たる直前のステップの打点の速さ [m/s])、`contact_pos`(弦の上の打点。弦長に対する比。spec の値 0.12、assumed) | 弦に励振を足す(速さで大きさと明るさが変わる) |
| `damper_lift` | ダンパーが弦から離れた | 触れていた頭が **0.3 mm 以上** 弦から離れた | なし | 弦の損失を元に戻す(2 ms) |
| `damper_touch` | ダンパーが弦に触れた | 離れていた頭の食い込みが正になった | なし | 損失を増やして止める(spec/audio/piano.yaml の damper) |
| `pedal_down` / `pedal_up` | サステインペダルを踏んだ / 離した | 入力(Option キー。B1 でスペースから変えた)。物理のリフトレールが動き始めたステップ | なし | なし(ダンパーのイベントで鳴り方が決まる) |
| `key_bottom` | 鍵の前のフェルトに当たった | 縮みが「0 以下 → 正」。いったん当たったら **0.5 mm** 離れるまで出さない | `speed_mm_s` | 機構音 |
| `key_rest` | 鍵の後端のフェルトに戻った | 同上 | `speed_mm_s` | 機構音 |
| `backcheck` | 落ちてきたハンマーがバックチェックに捕まった | P4a の「捕まった」判定 | `gap_mm`(弦との距離)、`ms_after_strike` | ログだけ(音声に送らない) |
| `damper_stop` | アンダーレバーがストップレールに当たった | ストップレールの力が 0 → 正 | なし | ログだけ(音声に送らない) |

- `string_id`: 物理の弦は 1 鍵 1 本なので、鍵 k の弦 = k。音側は 1 音に 3 本の弦(PA2)を持ち、同じイベントで鍵の弦すべてを鳴らす。
- 起動直後(と GUI の R)の 1 回目は状態を読むだけ。R のあとはダンパーを「離れている」とみなすので、戻した直後に `damper_touch` が出て音が止まる(ハプシコードと同じ)。

### 状態機械(鍵ごと)

- `hammer_strike` の安全網: 出したあと、**ジャックがナックルの下に戻る**(ジャック → ナックルの接触があり、ジャックの回転が休止から 0.5° 未満)まで、次を出さない。
  戻る前の物理の打弦は捨てて数える(`rejected`、理由 `jack_not_home`)。主たる抑制は物理(P4a・P4b で二度打ち 0)。
  途中まで戻して押し直す連打は、ジャックが戻る量(120 gf で 3 mm、400 gf で 5 mm 以上。tests/output/p6/p6_partial.csv)なら通る。それより浅い戻りでレバーがハンマーを押し上げて
  弦に当たる弱い打弦(P4b の「1 mm で打弦」)は、ここで捨てられる(`tests/output/p6/p6_partial.csv`)。
- ダンパー: 「触れている / 離れている」の 2 状態。触れるのは食い込み > 0、離れるのは 0.3 mm 以上離れたとき(戻ったときの跳ね返り 最大 0.163 mm を無視する)。
- 鍵のフェルト: ハプシコードと同じ規則で、再び出せる離れの量だけ 0.02 mm → 0.5 mm(余分な接触の前の離れは最大 0.196 mm、本来の接触の前は 8.9 mm 以上)。
  P1 の `PianoKeyContacts`(P1・P4b のテスト用)も同じ値にした。

### ピアノの音の決めごと(`src/audio/piano_unison.py`、値は `spec/audio/piano.yaml` + 音色 `tools/tone_presets/piano_human_v1.yaml`)

- `hammer_strike`: ハンマー(質量・フェルト F = K·δ^p)が 1 音 3 本の弦とサンプルごとにやり取りする。打弦の速さで大きさと明るさが変わる。
  鳴っている弦への打ち直しは弦をリセットしない。打弦の雑音(PA4)も鳴らす。
- `key_bottom` / `key_rest`: 機構音(響板を通す)。
- 遅れの記録(`LatencyRecord`)は `hammer_strike` も対象(`src/audio/stream.py` の `RECORD_KINDS`)。
- C2 で P6 の仮の音(`src/audio/piano_temp.py`、`spec/audio/piano_temp.yaml`)を消した(Git の履歴に残る)。

