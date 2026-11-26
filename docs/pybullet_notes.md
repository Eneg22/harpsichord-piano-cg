# PyBullet メモ(macOS / pybullet-arm64 3.2.8)

H1 の GUI で「スペースを押してから鍵が動くまで 0.2〜0.3 秒遅れる」問題を調べてわかったこと。
数値はこの Mac での実測(2026-11-25)。

## 1. GUI の描画中は、物理側の API 呼び出しが待たされる
- `p.GUI` では描画は別スレッドで行われ、描画している間は `stepSimulation` を含むすべての API 呼び出しが
  終わるのを待つ。ループはこの間止まり、キーも読まれない。
- 1 画面にかかる時間は右側のパネル(スライダーとカメラのプレビュー)でほぼ決まる:
  | 設定 | 1 画面 |
  |---|---|
  | 既定 | 約 100 ms |
  | プレビュー(RGB・深度・セグメンテーション)をオフ | 約 60 ms |
  | パネルごとオフ(`COV_ENABLE_GUI=0`) | 約 5 ms |
  | 窓を小さくする(640×480) | ほぼ変わらない |
- 対策: パネルを消す(既定)。パネルを残すかぎり、約 10 回/秒、1 回約 100 ms 止まる。

## 2. 画面表示の命令は、次の画面が描き終わるまで戻らない
- `addUserDebugText` / `addUserDebugLine` / `changeVisualShape` は 1 回で 1 画面分(パネルありで 60〜100 ms)待たされる。
  物理ループの中で呼ぶと、そのたびにループが止まる(修正前は 33 ms ごとに 3 回呼んでいて、1 回 約 0.4 秒止まっていた)。
- 止まっている間に押して離した短い打鍵は、`KEY_WAS_TRIGGERED|KEY_WAS_RELEASED` という 1 つの通知にまとまって届く
  (`KEY_IS_DOWN` が立たない)。
- 対策:
  - ループの中では表示の命令を出さない。動く目印は「見た目だけのボディ」を `resetBasePositionAndOrientation` で動かす
    (描画を待たない。0.1 ms 未満)。数値はターミナルに出す。
  - キーは `KEY_IS_DOWN` を毎回見るのではなく、TRIGGERED で押した、RELEASED で離したとして状態を自分で持つ。
    TRIGGERED と RELEASED が同時に来たら、そのループだけ押したことにして取りこぼさない。
  - 押し続けてもキーリピートの通知は来なかった(最長 1.9 秒押した場合)。

## 3. 短い sleep が引き延ばされうる(この件の原因ではなかった)
- macOS では短い `time.sleep` がタイマーをまとめる省電力機能などで引き延ばされることがある、と考えて対策した。
  **ただし実測では、待ち時間は最大 1.0 ms で、引き延ばしは起きていなかった。** 100 ms の停止の原因は 1. の描画だった。
- 対策は念のため残している: 先に進みすぎたのが 2 ms 以上のときだけ `time.sleep` し、それ未満は時刻を見ながら待つ。
  待つループでは `time.sleep(0)` を呼び、GIL を手放して他のスレッド(後の段階の sounddevice の音声コールバック)に
  実行を譲る。
- 代わりに CPU を使う: GUI 実行中のプロセス全体で約 1.5〜1.7 コア(描画スレッドを含む)。

## 計測の道具
- `src/physics/key_gui.py --log` … 毎ループの入力・力・角度・時刻を `tests/output/key_gui_input_log_*.csv` に記録する。
- `tests/key_gui_latency.py <csv>` … 押下ごとの遅れ、ループが止まった回数と長さ、実時間とのずれを集計する。

## 4. GUI の標準キーボードショートカットを無効にする
- `p.configureDebugVisualizer(p.COV_ENABLE_KEYBOARD_SHORTCUTS, 0)` で、w(ワイヤーフレーム)・g(グリッド)・s(影)などを無効にする。
  後の鍵盤化で A W S E D F T G Y H U J K を鍵に使うため。
- 呼び出しがエラーなく通ることは確認済み。実際に w / g / s を押しても表示が変わらないかは、人間の確認待ち(自動ではキーを送れない)。
- パネルは既定で消し(`COV_ENABLE_GUI=0`)、押す力は ↑↓ キーで 10 gf ずつ(10〜200 gf)変える。`--panel` で従来の表示に戻せる。

## 5. 固定ジョイントの子リンクは接触が解かれない(H2 で発見)
- `createMultiBody` で `JOINT_FIXED` でつないだ子リンクに衝突形状を付けると、`getContactPoints` に接触点は出る
  (めり込み量も正しい)が、法線力が 0 のままで、相手をすり抜ける。最小例: `tests/smoke/repro_fixed_link_contact.py`。
- 同じ子リンクを `JOINT_PRISMATIC` にすると正しく止まる。H2 のダンパーはこの形(直動ジョイント + 布のばね)にした。
- 切り分け(`tests/smoke/repro_fixed_link_contact.py`。条件を 1 つずつ変えて床に落とす):
  | 条件 | 結果 |
  |---|---|
  | 子リンクの質量 1 g / 100 g / 1 kg | すべてすり抜け |
  | 慣性(localInertiaDiagonal 1e-4 / 1e-10) | すべてすり抜け |
  | 衝突フィルタ(setCollisionFilterPair で有効化、GroupMask を全部 1) | すべてすり抜け |
  | loadURDF で同じ形(fixed joint) | すり抜け |
  | loadURDF + `URDF_MERGE_FIXED_LINKS`(fixed の子を親にまとめる) | 止まる |
  | base に質量を持たせる(浮いた base) | 止まる |
  | 子を prismatic にする(対照) | 止まる |
- 結論: 質量・慣性・衝突フィルタは関係ない。**「固定 base(質量 0)の multibody の中で、動く関節の先に fixed でつないだリンク」**
  という作り方のときに起きる(createMultiBody でも loadURDF でも同じ)。Bullet の内部の原因までは調べていない。
- 回避策: 子リンクを fixed にしない(H2 のダンパーは直動ジョイント + ばね)。または 1 つのリンクに形状をまとめる
  (`createCollisionShapeArray`、URDF なら `URDF_MERGE_FIXED_LINKS`)。ただし接触の硬さなどはリンク単位になる。

## 6. 接触まわりで分かったこと(H2)
- 剛体どうしの接触(鍵とジャック)は、休止時に約 0.01 mm めり込んで釣り合う。ジャックの高さの基準は settle 後に測る。
- `getClosestPoints` の距離は、接触力が出ている状態でも約 +0.016 mm を返すことがある(傾いた箱の角どうし)。
  H2 の修正から、ジャックと鍵のすき間は幾何(ジャックの位置 − 鍵の後端の角の高さ)で計算している。
- 1 ms のステップで 1 m/s で動く物体は、1 ステップに 1 mm 進む。ジャックレールに約 0.9 mm めり込んでから押し戻された(強く押した場合)。

## 7. 柔らかい接触(contactStiffness / contactDamping)は、指定した硬さどおりにならない(H2 の修正)
- 静止した箱に `contactStiffness=k` を設定し、上に物体を載せて静的なめり込みを測った(dt = 1 ms):
  - k = 1000 N/m: 力 ÷ めり込み ≈ 3.9·k
  - k = 60000 N/m: 荷重を 3 N 増やしたときの (力の増分 ÷ めり込みの増分) ≈ 4·k。ただし、力 ÷ めり込み そのものは 0.56·k で、線形ばねになっていない
  - 減衰の効き方も、式どおりかは確かめていない
- そのため、フェルト(鍵の前端・ジャックレール・ダンパー)は PyBullet の接触ではなく、毎ステップ自分で
  「縮み → ばね + 減衰の力」を計算してジョイントに与えている。仕様書の値がそのまま効く。
- 代わりに、この計算は陽的(前のステップの状態で力を決める)なので、硬さ・減衰に上限がある
  (目安: k·dt²/m < 1、c·dt/m < 2。m はその力を受ける物体の等価質量)。
- また、1 ステップに進む距離がフェルトの範囲より大きいと、力が効く前に通り過ぎる。
  dt = 1 ms で ×8(400 gf)のとき、鍵の前端は 1 ステップに約 1.2 mm 進み、フェルトの範囲(0.5 mm)を 1 ステップで越えて
  予備の硬いストッパー(ジョイントの可動範囲)で止まる。

## 8. 爪(H3)で分かったこと
- 動く関節(ジャックの直動)の子を **回転ジョイント** にしたリンク(爪)は、弦との接触が正しく解かれる(すり抜けない)。
  5 節の問題は固定ジョイントのときだけ。
- `getContactPoints` の摩擦の向き: 法線力は B を `−contactNormalOnB` の向きに押すが、摩擦は B に `+lateralFrictionDir × lateralFriction`
  がかかる(向きの規則が法線と逆)。ゆっくり押したときのジャックの力の釣り合い(鍵 → ジャックの力 − 重さ)と比べて確認した。
  逆に足すと、外れる直前の鉛直の力を 0.1 N 程度まちがえる。
- 実物の爪(約 1.5 mg)の慣性では、ねじりばねを陽的に与えると κ·dt²/I ≈ 425 で発散する。慣性モーメントだけ
  `changeDynamics(localInertiaDiagonal=...)` で大きくした(κ·dt²/I = 0.25、固有振動 約 80 Hz)。質量は実物のまま。
  代償: 触れた瞬間に衝撃の山(接触力 約 0.15 N)が出る、外れた後の戻りが実物より遅い。
- 同じ multibody の兄弟リンク(ダンパーと爪)は衝突する。`setCollisionFilterPair(body, body, linkA, linkB, 0)` で外せる。

## 9. タング(H4)で分かったこと
- `createMultiBody` の linkMasses / linkCollisionShapeIndices / linkVisualShapeIndices / linkPositions … は **すべて同じリンクの順** に
  並べる。形状だけ先に足すと、1 つずれたリンクに付く(H4 で、爪のカプセルがタングに付き、爪は衝突形状なしになって弦をすり抜けた。
  エラーは出ない)。確かめるには `getCollisionShapeData(body, link)` で各リンクの形状の種類を見る。
- 衝突形状のないリンク(`-1`。タング)の子のリンク(爪)も、普通に衝突する(上の取り違えを直したあとで確認)。
- 孫のリンク(ジャック → タング → 爪)は親子ではないので、ジャック本体と爪は衝突する。`setCollisionFilterPair` で外した。
- `ER_TINY_RENDERER`(DIRECT で使う画像出力)は半透明(rgba の α)を描かない。GUI(OpenGL)での見え方は別に確かめる。

## 10. 13 鍵(H6)で分かったこと
- 衝突の組み合わせは `setCollisionFilterGroupMask(body, link, group, mask)` で絞った。鍵 k の部品はすべて group = mask = `1 << k`。
  Bullet は (group_A & mask_B) かつ (group_B & mask_A) のときだけ組を調べる。部品の数だけの呼び出しで済み、
  broadphase(外接箱の重なりを調べる段階)で組が捨てられる。質量 0 の物体(弦・レール)にも効く。
  衝突形状のないリンク(鍵の base、タング)に呼んでもエラーにならない。
- 13 鍵の 1 ステップ(DIRECT)は約 540 µs(stepSimulation 約 510 µs)。鍵の数にほぼ比例(1 鍵 34 µs、4 鍵 149 µs)。
  絞り込みを外しても stepSimulation はほとんど変わらない(484 µs)= 時間の大半は衝突判定ではなく、拘束の解法と積分。
  tests/h6_step_time.py で内訳と対策の候補を測る。
- 1 回の stepSimulation で全部の鍵を進める(鍵ごとに呼ぶと 13 倍の時間が進む)。そのため KeyJackAssembly の
  力の与え方を `apply_inputs()` に分け、`step()` は 1 鍵用の「apply_inputs + stepSimulation」にした。
- `createVisualShapeArray` で 1 つのリンクに見た目の箱を複数付けられる(白鍵の頭の板、黒鍵の上物)。衝突形状は別。
  **ただし GUI(OpenGL)では、配列の全部の箱が最初の箱の色で描かれる**(`rgbaColors` の 2 つ目以降が効かない)。DIRECT の
  `getCameraImage`(TinyRenderer)では箱ごとの色が出るので、画像で確認すると気づかない。`changeVisualShape(shapeIndex=...)` でも
  箱ごとには変わらなかった。色の違う箱は別のリンク(固定ジョイント、質量 0、衝突なし)に分けた(力学は変わらないことを確認: 差 5e-20)。
- 質量のある部品(黒鍵の上物と鉛)を 1 つのリンクにまとめるとき、慣性は PyBullet が衝突形状(鍵の箱)から計算してしまうので、
  合成した値を `changeDynamics(localInertiaDiagonal=...)` で与える。質量と重心は `createMultiBody` の linkMasses /
  linkInertialFramePositions に合成した値を渡す。

## 11. 描画と物理を別プロセスに分ける(H6 対策案1)
- 構成: 描画(起動したプロセス、GUI 接続、stepSimulation なし)/ 物理(spawn の子、DIRECT 接続、1 ms ごと)/ 音声(物理の子)。
  実装は `src/physics/keyboard_split.py`、姿勢の受け渡しは `src/physics/pose_share.py`。
- macOS の GUI(Cocoa)はプロセスのメインスレッドでしか動かないので、起動したプロセスを描画にした。
- 描画の模型は同じ `build_keyboard` で作り、関節の位置だけを `resetJointState` / `resetJointStatesMultiDof` で写す。
  body の番号は接続ごとに付くので、番号ではなく「鍵の順 × 関節の順」で対応させる。
- 姿勢は共有メモリ(`multiprocessing.Array`)に最新の 1 つだけ。13 鍵 × 5 関節の読み出しは DIRECT で約 20〜30 µs。
- 入力は Pipe(`multiprocessing.Queue` は送るのを別スレッドに任せ、そのスレッドが GUI の握る GIL を待つため)。
- GUI 接続の `getKeyboardEvents` は描画の待ちを含み、平均 1.1〜1.4 ms、最大 20 ms 超(描画のプロセスの中だけの話で、物理は待たない)。
- Ctrl+C はプロセスグループ全体に届く。物理のプロセスで最初に `SIGINT` を無視にすると、spawn で起動した音声のプロセスにも
  引き継がれ(Python は親が無視にした SIGINT を無視のままにする)、後片付けが途中で止まらない。止めるのは描画からの合図だけにした。
- daemon のプロセスは子を持てないので、音声を起動する物理のプロセスは daemon=False。終了は描画が待つ(最後は terminate)。
