# アセット管理と公開 OpenUSD / ハーネス制作資産の使い分け

大容量の外部 OpenUSD ライブラリ・生成済み業界別アセットキャッシュ・個別案件シーンは、Git リポジトリを肥大化させずライセンス境界を明確に保つため、`.gitignore` 管理下のディレクトリ（`assets_library/`・`scenes/`・`out/`）に配置します。

## アセット選定の優先順位（[`docs/asset-catalog.toml`](asset-catalog.toml)）

環境を構築する際は、[`harness/catalog.py`](../harness/catalog.py) および [`docs/asset-catalog.toml`](asset-catalog.toml) に従い、以下の優先順でアセットを選定します。

1. **公開 OpenUSD アセットが存在する対象（`public_openusd = true`）**
   - まず公式配布・CC0 配布の OpenUSD アセット（`assets_library/nvidia_isaac_6.2/` または `assets_library/polyhaven_cc0/`）を使用します。
   - 外部 `.usdc` を取り込む際は、絶対パスの混入（例：配布元サーバーの `/home/...` パス）や非ポータブルなテクスチャ形式がないか `harness check` で検査し、相対パス `./textures/...` に正規化します。
2. **公開 OpenUSD アセットが存在しない対象（`public_openusd = false` → `provider = "harness_authored"`）**
   - 公開 OpenUSD が存在しない機器、あるいは国内 JIS 規格寸法・接写検査用の微細構造を要する対象には、**本ハーネス側で制作し `SimReady Robotics-Prop 5.0.0` および `usd-validation-nvidia` を通過させたアセット**を使用します。
   - **リポジトリ同梱の検査用ハーネス資産（Git 追跡対象）**:
     - `examples/inspection/assets/carton/carton.usdc` — 3 mm FEFCO B フルート正弦波断面・透明テープしわ・10 px/mm EAN-13 ラベル付き段ボール箱（`scripts/build_example.py`）
     - `examples/inspection/assets/handset/handset.usdc` — ハンディバーコード検品端末（`standard` / `matte` バリアント付）
     - `examples/inspection/assets/tray/tray.usdc` — 4辺独立コライダー付きヘアライン金属検品トレー
     - `examples/campaign/families/retail_package.usda` — `Z = 0` 整列済み複数形状バリアント資産

## 確認・解決コマンド

```sh
# カタログ登録アセットとローカル配置状況の一覧表示
uv run --locked python -m harness.catalog list

# 指定キーの OpenUSD 実体パスを解決
uv run --locked python -m harness.catalog resolve inspection_bflute_carton

# 公開 OpenUSD アセットを取得
uv run --locked python scripts/fetch_nvidia_isaac_usd.py
```
