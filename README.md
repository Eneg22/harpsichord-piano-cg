# harpsichord-piano-cg


<img width="1276" height="841" alt="Screenshot 2026-11-30 at 15 31 41" src="https://github.com/user-attachments/assets/66635ce9-693f-4538-8bea-e22b474de330" />

## 概要
ハープシコードとピアノの鍵盤・アクションを PyBullet で物理シミュレーションし、その動きから音を合成して演奏できるようにするプロジェクトです。

- **物理**: PyBullet(1 ms 刻み)で鍵・ジャック・ハンマー・ダンパーなどの機構を動かし、打弦などの「イベント」を取り出す
- **音**: イベントから、弦の 1 次元モデル(導波管)・ハンマー・響板で合成する(録音は再生に使わず、測定にだけ使う)

## モード

| モード | 内容 |
|---|---|
| 演奏モード | 13 鍵(C4〜C5)を PC キーボードで実時間に弾く。Tab でハープシコード ⇔ ピアノ |
| 88 鍵の表示 | ピアノ 88 鍵・ハープシコード 61 鍵の模型を見る(弾けない) |
| 動画の書き出し | 曲を先に最後まで計算し、音付きの MP4 を書き出す |

## 必要なもの

- macOS(Apple Silicon)。Intel Mac・Windows・Linux では確かめていません
- Python 3.12、ffmpeg(動画の書き出し用)

## インストール

ターミナルで、上から順に実行します。

**1. リポジトリを取得する**
```
git clone https://github.com/Eneg22/harpsichord-piano-cg.git
cd harpsichord-piano-cg
```

**2. Python 3.12 と ffmpeg があるか確かめる**
```
python3.12 --version
ffmpeg -version
```
`command not found` と出たら、[Homebrew](https://brew.sh/) で入れます。
```
brew install python@3.12 ffmpeg
```

**3. 仮想環境を作り、必要なパッケージを入れる**
```
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```
macOS では `pip install pybullet` のビルドが失敗するため、requirements.txt では pybullet-arm64 を使っています(`import pybullet` のまま使えます)。

初めて起動するときは numba のコンパイルで少し待ちます。全鍵の演奏は、起動に約 40 秒かかります。

## 使い方

```
# 演奏モード 13 鍵
.venv/bin/python -m src.physics.keyboard_gui --instrument harpsichord
.venv/bin/python -m src.physics.keyboard_gui --instrument piano

# 演奏モードをスローで動かす(例: 1/10 の速さ)
.venv/bin/python -m src.physics.keyboard_gui --speed 0.1

# 演奏モード 全鍵
.venv/bin/python -m src.physics.keyboard_gui --mode full --instrument harpsichord
.venv/bin/python -m src.physics.keyboard_gui --mode full --instrument piano

# MIDI ファイルの自動演奏
.venv/bin/python -m src.render.midi_player --midi assets/midi/demo.mid
.venv/bin/python -m src.render.midi_player --midi reference/midi/<ファイル名>.mid
```

自分の MIDI ファイルは `reference/midi/` に置いてください。`assets/midi/demo.mid` は試し用のオリジナルの曲です。


### 演奏モードのキー

| キー | 動き |
|---|---|
| A W S E D F T G Y H U J K | C4〜C5 |
| Option(⌥) | サステインペダル(ピアノ) |
| ↑ / ↓ | 押す力 |
| Tab | 楽器の切り替え |
| Shift + Tab | 13 鍵 ⇔ 1 鍵 |
| 1 / 2 / 3 | カメラ |
| R | 休止位置へ戻す |

## フォルダ

| 場所 | 中身 |
|---|---|
| `spec/` | 機構と音の値(YAML)。コードはここから模型を組み立てる |
| `src/physics/` | PyBullet の模型・イベント・GUI |
| `src/audio/` | 音の合成 |
| `src/render/` | 88 鍵の表示と動画の書き出し |
| `src/input/` | 入力の共通層 |
| `src/events/` | イベント層(鍵ごとの状態機械) |
| `src/midi/` | MIDI ファイルを押す・離すの動きに変換する |
| `analysis/` | 参照音の解析と目標値 |
| `tools/` | 音色調整ツール |
| `docs/` | 設計メモ・PyBullet の注意点・後回しの項目 |
| `tests/` | テスト(`tests/data/` は比べるための基準の値) |
| `assets/midi/` | 試し用の MIDI(`demo.mid`、オリジナルの曲) |
| `reference/` | 参照音の出典(`SOURCES.md`)と音高の対応表。自分の MIDI は `reference/midi/` に置く(録音と MIDI はリポジトリに含めない) |
| `renders/` | 書き出した動画と MIDI の計算結果の保存先(実行すると作られる。リポジトリに含めない) |

## テスト

```
.venv/bin/python -m pytest -q -m smoke           # 最小の確認(約 30 秒)
.venv/bin/python -m pytest -q -m "not realtime"  # 全体(約 10 分)
```

## 状況

- 演奏モード(13 鍵)のハープシコードとピアノ: 完成
- 動画の書き出し: ピアノ 88 鍵(全音域の音)とハープシコード 61 鍵(F1〜F6)が完成
- MIDI の自動演奏(ピアノ 88 鍵、再生の窓と動画): 完成
- 88 鍵のリアルタイム演奏(ピアノ): 完成

## 参照音
- ピアノの参照音: Salamander Grand Piano V3(Alexander Holm、CC BY 3.0)。測定にだけ使い、このリポジトリには含めない
- ハープシコードの参照音: Freesound pjcohen パック 21464。測定にだけ使い、このリポジトリには含めない

## デモ動画
| ハープシコード 1鍵 | ピアノ 1鍵 | 
| :---: | :---: |
|https://github.com/user-attachments/assets/87124698-8b2a-4afa-98cf-065025e0441e|https://github.com/user-attachments/assets/374dd4f8-18b2-47fa-a6d9-14c94e520dae|


| ハープシコード演奏 | ピアノ演奏 | 
| :---: | :---: |
|https://github.com/user-attachments/assets/857802f0-5acf-4322-b44f-1e46d61d9028  |  https://github.com/user-attachments/assets/d040fa59-fe19-4d53-baa5-e9fc84a732dc|

## AIの利用
著者は方針, 実験の設計, 最終判断を担い, 実験計画の補助と参考文献の調査, コードの執筆はAI（Claude Code, Opus 5.5）が担った. 
