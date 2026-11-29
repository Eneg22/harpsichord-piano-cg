# 参照音の出典

| ファイル | 出典 URL | ライセンス | 用途 |
|---|---|---|---|
| Harpsichord_C3.wav | https://freesound.org/people/pjcohen/sounds/381476/ | CC0(各ページで確認) | 参照音の作成 |
| Harpsichord_C4.wav | https://freesound.org/people/pjcohen/sounds/381477/ | CC0(各ページで確認) | 参照音の作成 |
| Harpsichord_C1.wav | https://freesound.org/people/pjcohen/sounds/381478/ | CC0(各ページで確認) | 参照音の作成 |
| Harpsichord_C2.wav | https://freesound.org/people/pjcohen/sounds/381479/ | CC0(各ページで確認) | 参照音の作成 |
| Harpsichord_C5.wav | https://freesound.org/people/pjcohen/sounds/381482/ | CC0(各ページで確認) | 参照音の作成 |
| Harpsichord_E4.wav | https://freesound.org/people/pjcohen/sounds/381504/ | CC0(各ページで確認) | 参照音の作成 |
| Harpsichord_G4.wav | https://freesound.org/people/pjcohen/sounds/381506/ | CC0(各ページで確認) | 参照音の作成 |
| Harpsichord_G3.wav | https://freesound.org/people/pjcohen/sounds/381507/ | CC0(各ページで確認) | 参照音の作成 |
| Harpsichord_D4.wav | https://freesound.org/people/pjcohen/sounds/381510/ | CC0(各ページで確認) | 参照音の作成 |
| Harpsichord_D3.wav | https://freesound.org/people/pjcohen/sounds/381511/ | CC0(各ページで確認) | 参照音の作成 |
| Harpsichord_E3.wav | https://freesound.org/people/pjcohen/sounds/381514/ | CC0(各ページで確認) | 参照音の作成 |





パック: https://freesound.org/people/pjcohen/packs/21464/ (pjcohen, 2017, オーバーヘッドマイク録音)
用途: 測定専用(再生用の音源には使わない)

## ピアノ(PA0)

| ファイル | 出典 URL | ライセンス | 用途 |
|---|---|---|---|
| reference/piano/salamander/{C4,D#4,F#4,A4,C5}v{1..16}.wav(80 ファイル、48 kHz・24 bit・ステレオ) | https://archive.org/details/SalamanderGrandPianoV3 | CC BY 3.0(作者: Alexander Holm) | 測定専用(再生に使わない) |
| reference/piano/salamander/SalamanderGrandPianoV3.sfz、SalamanderGrandPianoV3Retuned.sfz | 同上 | CC BY 3.0 | ファイルと強さの範囲の対応(pitch_map.yaml)、tune の比較 |
| reference/piano/salamander/{A0,C1,D#1,F#1,A1,C2,D#2,F#2,A2,C3,D#3,F#3,A3,D#5,F#5,A5,C6,D#6,F#6,A6,C7,D#7,F#7,A7,C8}v{4,8,12,16}.wav(E2a で追加、100 ファイル、48 kHz・24 bit・ステレオ) | 同上 | CC BY 3.0 | 全音域の目標値の測定専用(再生に使わない)。analysis/piano_e2a.py |

- 使ったアーカイブ: SalamanderGrandPianoV3_48khz24bit.tar.bz2(全体はリポジトリの外に置き、使うファイルだけをコピー)
- 楽器と録音: Yamaha C5。AKG C414 の 2 本を弦の約 12 cm 上に AB 配置
- クレジット表記(CC BY 3.0): "Salamander Grand Piano V3" by Alexander Holm
- 音声ファイルはコミットしない(.gitignore)
