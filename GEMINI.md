# Antigravity / Gemini Harness Instructions (`issac-harness`)

Antigravity / Gemini エージェントとして本リポジトリおよび関連プロジェクトの OpenUSD シーン・物理シミュレーション・デモ動画を構築する際は、[`AGENTS.md`](AGENTS.md) の規約に従ってください。

## 必須チェックリスト

1. **アセット管理**: 大容量の公開 OpenUSD（`assets_library/`）、シーン（`scenes/`）、出力証跡（`out/`）はすべて本リポジトリの `.gitignore` 管理下に置き、[`docs/asset-catalog.toml`](docs/asset-catalog.toml) に従って公開資産優先・未公開対象はハーネス制作 SimReady 資産へフォールバックする。
2. **100% 物理エンジン駆動**: デモ映像に映る全物体（多関節ショベル、実寸クローラキャリア、掘削・放土される岩石群、安全コーン、バリケード、崖錐ボルダー、標識、地形・切羽・盛土）に有効なコライダーと物理スキーマ（関節ドライブ・剛体質量・摩擦）を与え、`>= 120 Hz` 物理ステップで計算する（`rigidBodyEnabled = False` や等速ワープ補間は禁止）。
3. **写実性と動画検査**: `harness check --full-physics --nvidia`、`harness simready`、`harness video-check`（`>= 30 fps`, `>= 1920x1080`, 実物理トレース照合）をすべて `PASS` させ、`read_file` で試写PNG・動画フレームを原寸確認してから完了報告を行う。
