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

- macOS(Apple Silicon)、Python 3.12
- ffmpeg(動画の書き出し用)

```
python3.12 -m venv .venv
.venv/bin/pip install pybullet-arm64==3.2.8 numpy sounddevice numba librosa scipy matplotlib pyyaml
```

macOS では `pip install pybullet` のビルドが失敗するため、pybullet-arm64 を使います(`import pybullet` のまま使えます)。

## 使い方

```
# 演奏モード(既定はハープシコード)
.venv/bin/python -m src.physics.keyboard_gui
.venv/bin/python -m src.physics.keyboard_gui --instrument piano

# 演奏モードをスローで動かす(例: 1/10 の速さ)
.venv/bin/python -m src.physics.keyboard_gui --speed 0.1

# 88 鍵(61 鍵)の表示
.venv/bin/python -m src.physics.keyboard_gui --mode full --instrument piano
.venv/bin/python -m src.physics.keyboard_gui --mode full --instrument harpsichord

# 動画の書き出し(試し弾きの楽譜。renders/ はコミットしない)
.venv/bin/python -m src.render.auto_video --instrument piano --demo --out renders/demo_piano.mp4
.venv/bin/python -m src.render.auto_video --instrument harpsichord --demo --out renders/demo_harpsichord.mp4

# 動画の書き出し（1鍵(C4)の拡大スロー動画）
.venv/bin/python -m src.render.single_key_clip                            # ピアノ(真横、ペダルあり)
.venv/bin/python -m src.render.single_key_clip --instrument harpsichord   # ハープシコード(爪の拡大)

```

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
| `analysis/` | 参照音の解析と目標値 |
| `tools/` | 音色調整ツール |
| `docs/` | 設計メモ・PyBullet の注意点・後回しの項目 |

## テスト

```
.venv/bin/python -m pytest -q -m smoke           # 最小の確認(約 30 秒)
.venv/bin/python -m pytest -q -m "not realtime"  # 全体(約 10 分)
```

## 状況

- 演奏モード(13 鍵)のハープシコードとピアノ: 完成
- 動画の書き出し: ピアノ 88 鍵(全音域の音)とハープシコード 61 鍵(F1〜F6)が完成。MIDI ファイルの読み込みはこれから

## 資料と参照音

- A. Chaigne, A. Askenfelt (1994), Numerical simulations of piano strings(ハンマーと弦)
- B. Hirschkorn (2004), Dynamic Model of a Piano Action Mechanism, University of Waterloo(アクションの寸法・質量)
- ピアノの参照音: Salamander Grand Piano V3(Alexander Holm、CC BY 3.0)。測定にだけ使い、このリポジトリには含めない
- ハープシコードの参照音: Freesound pjcohen パック 21464。測定にだけ使い、このリポジトリには含めない

## デモ動画
| ハープシコード 1鍵 | ピアノ 1鍵 | 
| :---: | :---: |
|https://github.com/user-attachments/assets/87124698-8b2a-4afa-98cf-065025e0441e|https://github.com/user-attachments/assets/374dd4f8-18b2-47fa-a6d9-14c94e520dae|


| ハープシコード演奏 | ピアノ演奏 | 
| :---: | :---: |
|https://github.com/user-attachments/assets/857802f0-5acf-4322-b44f-1e46d61d9028  |  https://github.com/user-attachments/assets/d040fa59-fe19-4d53-baa5-e9fc84a732dc|
