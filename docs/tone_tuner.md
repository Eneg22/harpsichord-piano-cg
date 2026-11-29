# 音色調整ツール(tools/tone_tuner.py)

人間が聞きながらつまみで音色を決め、プリセット(tools/tone_presets/<名前>.yaml)に保存するツール。
音色の値は人間が決める(Claude Code は決めない)。プリセットは spec ではない(決めたあとで spec に反映するかを相談する)。

## ハプシコード

```
.venv/bin/python tools/tone_tuner.py [--note C4|E4|G4|C5] [--preset 名前]
```

- 使い方・スライダーと spec の対応は tools/tone_tuner.py の冒頭に書いてある(PA5 で変えていない)。
- 「参照 ▶」(r キー)は参照音(録音)を、大きさをそろえて鳴らす(ハプシコードの A 段階からの動作のまま)。

## ピアノ(PA5)

```
.venv/bin/python tools/tone_tuner.py --instrument piano [--note C4|D#4|F#4|A4|C5] [--force 200] [--preset 名前]
```

- `--force` は押す力 gf: 60 / 80 / 120 / 200 / 300 / 400 / 600 / 800 / 1000(画面の左でも選べる。既定 200 gf = GUI の既定)。
- 録音は鳴らさない(録音は測定専用)。聞き比べの相手は PA4 の既定の音。

### 操作

| 操作 | 何が起きるか |
|---|---|
| つまみを動かす | 値だけ変わる。次に「合成 ▶」を押したときに作り直す(鳴っている音は変わらない) |
| 合成 ▶ / スペースキー | つまみの値で、選んだ音・押す力の 1 打鍵を合成して鳴らす |
| PA4 ▶ / b キー | 同じ音・同じ押す力の PA4 の既定の音(つまみがすべて既定値)を鳴らす |
| 止める | 鳴っている音を止める |
| 左下の音・押す力 | C4 / D#4 / F#4 / A4 / C5、60〜1000 gf |
| プリセット名 + 保存 | tools/tone_presets/<名前>.yaml に書く(同じ名前は上書き) |
| プリセット名 + 読み込み | そのプリセットの値につまみを合わせる(ハプシコードのプリセットは読まない) |
| 既定値に戻す(PA4) | つまみをすべて PA4 の値に戻す |

- 1 打鍵: hammer_strike から 2.5 s 押したまま → 離す(ダンパーが下りる)。合成は 3.3 s。
- 大きさはそろえずに鳴らす(GUI と同じ出力の大きさ)。強さによる音量の違いがそのまま聞こえる。
- 合成の時間: 約 0.1 s。T60・調律のずれ・打点のつまみを新しい値にしたときだけ、弦を設計し直すので 約 2.5 s(同じ値に戻せばすぐ)。
- 合成は別のプロセスで行う(計算中も窓は動く。左下に「…を作っています」と出て、できたら鳴る)。起動直後の 約 3 s は PA4 の音を作っている。
  計算中に別の音を頼むと、今の計算が終わってから最後に頼んだものを作る。
- 右上のグラフ: 発音後 0.03〜0.33 s の倍音ごとの強さ(dBFS。赤 = つまみの音、灰 = PA4)。右下: 明るさ(0.1 s の重心)・
  はじめの 1 s の RMS・ピーク。

### つまみ

値はすべて PA4 の spec(spec/audio/piano.yaml)からの倍率か差、または spec の値そのもの。当てはめ方は src/audio/piano_preset.py
(GUI の --preset と同じ関数)。

| 名前(YAML) | 表示 | 範囲 | 既定値 | 何が変わるか |
|---|---|---|---|---|
| felt_K_scale | フェルトの硬さ K × | 0.25〜4 | 1 | hammer.K に掛ける。硬いほど明るい |
| felt_p | フェルトの指数 p | 2.0〜3.5 | 2.5 | hammer.p。強さによる明るさの変わり方。基準の圧縮(C4・2 m/s の見積もり 0.58 mm)での力が同じになるよう K を直す |
| hammer_mass_scale | ハンマーの質量 × | 0.5〜2 | 1 | hammer.mass に掛ける。重いほど接触が長く、暗く太い |
| contact_pos | 打点 α | 0.06〜0.20 | 0.12 | hammer.contact_pos(弦長に対する比)。抜ける倍音が変わる |
| soundboard_strength | 響板の効き | 0〜1 | 0.4 | soundboard.strength(0 = 響板なし = PA2 の色) |
| detune_scale | 3 本の調律のずれ × | 0〜3 | 1 | unison.detune_cents に掛ける。うなりの速さ・2 段の減衰(0 = ずれなし) |
| T60_scale | 弦の減衰 T60 × | 0.25〜3 | 1 | decay.T60_at_1khz に掛ける(弦そのものの損失。駒を通して減る はじめの段 は変わらない) |
| strike_noise_db | 打弦の雑音 dB | −18〜+12 | 0 | strike_noise.level に足す |
| key_bottom_db | 鍵の底の音 dB | −18〜+12 | 0 | mechanism.sounds.key_bottom.level に足す(鍵の戻り key_rest は変えない) |
| master_db | 全体の音量 dB | −12〜+12 | 0 | output.master_gain に足す |

### プリセット

- 形はハプシコードと同じ(name / saved / note / params)。ピアノは `instrument: piano` と、保存したときの `force_gf` を足す。
  合成したあとで値を変えずに保存すると、そのときの数値(明るさ・RMS・ピーク)を `measured` に書く(参考)。
- 人間が決めた値は tools/tone_presets/piano_human_v1.yaml に保存する(人間が作る)。

### プリセットで GUI を起動する

```
.venv/bin/python -m src.physics.keyboard_gui --instrument piano                       # 既定 = piano_human_v1(PA6)
.venv/bin/python -m src.physics.keyboard_gui --instrument piano --preset pa4          # PA4 の音色
.venv/bin/python -m src.physics.keyboard_gui --instrument piano --preset 名前          # ほかのプリセット
```

- PA6 から、`--preset` を指定しないと piano_human_v1 の音色で鳴る(spec には写さず、プリセットのファイルを読む。
  src/audio/piano_preset.py の DEFAULT_PRESET)。`--preset pa4` は PA4 の音色(ファイルは要らない)。
- 出力はどのプリセットでも PA6 の全体の音量(spec の output.pa6_master_gain_db)+ リミッター(上限 −1 dBFS)。
  プリセットの「全体の音量」はその上からの差。
- `--preset` には名前(tools/tone_presets/<名前>.yaml)かファイルのパスを渡す。
- `--synth pa3` などの比較用の音とは一緒に使えない(PA3 までの音量のまま、リミッターなし)。ハプシコードでは使えない(エラー)。
- ツールの出力も GUI と同じ(PA6 の全体の音量 + リミッター)。「PA4 ▶」は PA4 の音色を同じ出力で鳴らす。

### イベントの表

- tools/piano_strike_table.yaml: 押す力ごとの damper_lift / hammer_strike(打弦の速さ)/ key_bottom / damper_touch / key_rest の
  時刻と速さ。C4 を物理(13 鍵のヘッドレス、ペダルなし)で押して測った値で、ほかの音にも使う。
- 物理を変えたら作り直す: `.venv/bin/python tools/make_piano_strike_table.py`(約 5 秒)。

| 押す力 gf | 60 | 80 | 120 | 200 | 300 | 400 | 600 | 800 | 1000 |
|---|---|---|---|---|---|---|---|---|---|
| 打弦の速さ m/s | 0.09 | 0.53 | 0.90 | 1.36 | 1.79 | 2.15 | 2.64 | 3.10 | 3.53 |
