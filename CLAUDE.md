# Claude Code Harness Instructions (`issac-harness`)

Claude Code で本リポジトリおよび関連シーン（`scenes/*`、`../issac-*`）を編集・生成・検証する際は、必ず [`AGENTS.md`](AGENTS.md) の全規約（**実寸と接写の写実性・全可視物体の物理検証・デモ動画品質ゲート**）に従ってください。

## 絶対遵守のハードゲート（違反時は自動 `exit 1`）

1. **全可視物体の物理搭載（`--full-physics`）**:
   - カメラに映るすべての重機・ロボット・車両・掘削岩石・安全コーン・バリケード・岩塊・標識・荷物を物理エンジン（PhysX / MuJoCo `>= 120 Hz`）に載せること。
   - `physics:rigidBodyEnabled = False` の設定、物理演算抜きの座標直線補間ワープ、車体メッシュを隠して履帯シュー1個だけにコライダーを付ける偽装は厳禁。
2. **1:1 実寸と接写リアリズム**:
   - 走路幅に合わせて車両寸法を縮小しないこと（走路を実現場幅員へ広げる）。
   - 灯具は「ハウジング＋放物面反射鏡＋LED発光体＋実厚クリア屈折レンズ＋保護ガード」の4層構造、キャブ窓は「実厚曲面合わせガラス＋運転席内装造形」、採石切羽は「発破ベンチ＋鋭角節理面＋崖錐＋路肩盛土（`sin/cos` 砂丘波形は禁止）」で造形すること。
3. **デモ動画品質ゲート（`harness video-check`）**:
   - `>= 30 fps`（推奨 `60 fps`）、解像度 `>= 1920×1080`、比較は左右1対1対照（2×2の4分割小窓禁止）、冒頭静止画や末尾の黒画面免責カードで尺を埋めないこと。
4. **納品前の必須実行コマンド**:
   - `uv run --locked python -m harness check <scene_dir> --full-physics --nvidia <out>/nvidia`
   - `uv run --locked python -m harness video-check <video.mp4> --physics-trace <trace.json> --report <out>/video-check.json`
   - `uv run --locked python -m pytest -q`
   - レンダリング後は生成PNGと動画抜き取りフレームを必ず画像として目視監査し、灯具・窓の反射・岩盤の稜線・バケット内土砂保持を確認してから報告すること。
