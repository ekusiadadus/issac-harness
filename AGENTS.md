# Isaac 環境・物理シミュレーション・デモ制作ハーネス規約（Codex / Claude / Antigravity 共通）

本リポジトリ（`issac-harness`）は、**Codex・Claude Code・Antigravity** でシーンを制作する際に、実寸の形状と PBR 材質、物理シミュレーション、撮影の再現性を検証するための共通ハーネスである。曖昧な妥協や見せかけのアニメーション（座標ワープ・物理無効化・ハリボテ造形）は自動検査（終了コード `1`）で遮断する。

共通コード・サンプル・カタログ・デモには、個別企業や現場を特定する名称、製品固有の表示、案件専用パスを含めず、設備や工程を一般名で記述する。個別案件のシーンと専用スクリプトは公開リポジトリの追跡対象から外す。公開技術資料や配布アセットは、出典・配布元・ライセンスを明記する。

---

## 1. 全可視物体の物理エンジン搭載義務（100% Full-Scene Physics Mandate）

**デモ動画・検証カメラの画角（フラスタム）に映るすべての物体を物理エンジン（PhysX / MuJoCo `>= 120 Hz`）に載せること。**

1. **物理無効化・座標ワープの絶対禁止（`exit 1`）**:
   - `UsdPhysics.RigidBodyAPI` を持つ prim に対して `physics:rigidBodyEnabled = False` を設定してはならない。
   - 重機・ロボット・搬送車・荷物を物理ソルバを通さず `xformOp:translate` の直線補間だけでワープ移動させる「紙芝居（運動学のみの偽装リプレイ）」を本編デモにしてはならない。
   - `[[supports]]` 検査だけを通すために、車体全体のメッシュを隠して「履帯シュー1個だけに `CollisionAPI` を貼る」といったコライダー偽装を禁止する。動的剛体は可視バウンディング体積の **85% 以上** をコライダー群でカバーしなければならない（`harness check --full-physics` で自動検査）。
2. **カメラ内に映る全オブジェクトの必須物理ロール**:
   - **重機・ロボット・車両（ショベル・クローラダンプ・AMR・フォークリフト・四足歩行機等）**: `UsdPhysics.ArticulationRootAPI` または動的 `RigidBodyAPI` ＋ 実測/公開諸元に基づく `MassAPI`（質量・重心・慣性）＋ 可動部ごとの独立リンクと関節（`RevoluteJoint` / `PrismaticJoint` + 力/トルク制限付き `DriveAPI`）＋ 凹形状を正しく保持する複数コライダー（例：バケットやダンプ荷台は底板＋4側壁の5分割以上の凸包または凸分解とし、内部に土砂・岩石・荷物を物理保持できるようにする）。
   - **掘削土砂・岩石・積荷・現場プロップ（砕石塊・岩塊・安全コーン・バリケード・標識スタンド・制御盤・段ボール・カゴ車・パレット等）**: すべて正の質量を持つ動的 `RigidBodyAPI`（または GPU PhysX 粒子系 `PhysxParticleSetAPI`）＋ `CollisionAPI` ＋ `UsdPhysics.MaterialAPI`（静止摩擦・動摩擦・反発係数）を付与し、重力 `9.81 m/s²` 下での静定および接触応答を実計算する。
   - **地形・切羽・路肩盛土・床スラブ・壁・柱**: `/World/Environment` 配下に配置し、すべて静的 `CollisionAPI`（不整地・切羽は三角メッシュ近似 `"none"` または凸分解）＋ `UsdPhysics.MaterialAPI` を付与する。物理コライダーを持たない可視ジオメトリは、無限遠の空背景ドームおよび親コライダー表面に密着した厚さ `3 mm` 未満の光学ラベル印刷面に限る。

---

## 2. 写実性の要件（1:1 実寸・光学4層灯具・曲面窓・自然地形）

1. **実寸プロポーションの 1:1 厳守**:
   - 走行路や棚に合わせて実機・車両の全幅や全長を縮小改変することを禁止する（通路が狭い場合は現場規格に沿って通路幅員を広げる）。メートル（`metersPerUnit = 1.0`）・`upAxis = "Z"`・参照可能な `defaultPrim` を使う。
   - アセット選定は [`docs/asset-catalog.toml`](docs/asset-catalog.toml)（`uv run --locked python -m harness.catalog list`）に従い、公開 OpenUSD がある対象は公開資産を、未公開対象はハーネス制作・SimReady 検証済み資産を使用する。
2. **接写に耐える必須ディテール（ハリボテ禁止）**:
   - **灯具（前照灯・作業灯・尾灯・回転灯）**: 単色の金属箱や錆テクスチャ箱で代用せず、**①ハウジング、②放物面クロームリフレクター、③LED発光体（`emissiveColor`）、④実厚クリア屈折レンズ（`ior >= 1.49`）、⑤保護ガード** を分離造形する。
   - **キャブ窓・ガラス面**: 厚みゼロの単一平面ポリゴンを禁止する。**実厚 `4〜6 mm` のわずかに湾曲した二重面合わせガラス（`ior = 1.52`, 低粗さフレネル反射, 外周黒セラミックフリット＋ゴムシール）** とし、ガラス背後に**シート・操作レバー・ROPS支柱・計器モニター等の室内立体構造**を必ず配置する。
   - **採石切羽・自然岩盤**: `sin` / `cos` 波を重ねた砂丘状の規則的ハイトフィールドを禁止する。発破ベンチ断面・平面劈開（鋭いクリース角 `32〜40°` のハードエッジ節理）・フォトグラメトリ岩塊・法尻の崖錐（崩落角礫）・路肩安全盛土を組み合わせ、不規則なスカイライン稜線を作る。
   - **材質・UV**: universal `UsdPreviewSurface` において BaseColor は `sRGB`、Roughness / Metallic / Normal は `raw`、OpenGL 法線は `scale=(2,2,2,1), bias=(-1,-1,-1,0)` とし、ワールド実寸の `texel/m` を `campaign texel-check` で検証する。

---

## 3. デモ動画・比較映像の品質ゲート（`harness video-check`）

1. **フレームレート・解像度**: **最低 `30 fps`（推奨 `60 fps`）・解像度 `1920×1080` 以上**。`6 fps` 等のコマ送り動画やフレーム重複水増しは `harness video-check` が `exit 1` で拒否する。全描画フレームは固有の物理ステップ時刻に対応していなければならない。
2. **画面構成と1変数対照（Counterfactual Pair）**:
   - 同時比較パネルは **最大2画面（左右1対1対照：1つの物理・環境・制御因子のみ変更）** とし、視認不能になる4分割（2×2）同時比較を禁止する（同一時刻の RGB・西日RGB・距離ヒートマップ・個体マスクを見せる4象限センサービューを除く）。
   - 冒頭の長尺静止画スライドや、末尾の真っ黒な長尺免責スライドで尺を潰してはならない。0秒目から物理動作を開始し、クライマックスは定量KPI（待機秒数・スループット・誤進入0件）で締め、適用境界・未確認事項は画面下部の1行フッターおよび仕様書に誠実に明記する。

---

## 4. 標準実行・検証ワークフロー（全エージェント共通コマンド）

環境・シーン・デモ動画を納品する前に、以下の全ゲートを終了コード `0` で通過させること：

```sh
# 1. 構造・PBR材質・カメラ1/10単位・1mm支持面・全可視物体の物理エンジン搭載検査
uv run --locked python -m harness check <scene_dir> --full-physics --nvidia <out_dir>/nvidia

# 2. 個別コンポーネントの公式 SimReady Robotics-Prop 5.0.0 検査
uv run --locked python -m harness simready <scene_dir>/assets/*/*.usdc --out <out_dir>/simready

# 3. 120Hz/240Hz 物理シミュレーション証跡とデモ動画（>=30fps, >=1920x1080）の品質ゲート検査
uv run --locked python -m harness video-check <demo.mp4> --physics-trace <physics_trace.json> --report <out_dir>/video-check.json

# 4. 原寸静止画試写と目視レビュー・実写受入判定
uv run --locked python -m harness render <scene_dir> --backend cycles --capture-only --out <out_dir>/review
# review.md に原寸観察所見（灯具・窓反射・岩盤稜線・接地・ラベル復号）を記入後:
uv run --locked python -m harness accept <out_dir>/review
```

- Linux RTX ホスト（Isaac Sim 6.2.0 / Isaac Lab v3.0.0）では `runtime/full_scene_physx.py` および `runtime/capture_isaac.py` を実行し、PhysX テンソルビュー上の全剛体・全関節登録と `>= 120 Hz` ステップ静定・非貫通・再撮影一致（マスク IoU `1.00`）の証跡を保存する。
- 実測していない摩擦係数・油圧応答・現地法令適合を「確認済み」と偽装してはならない。シミュレーションで確認した物理・光学範囲と、現地実機試験で確認すべき範囲を明確に区別して報告する。
