"""Resolve OpenUSD assets: prefer public OpenUSD in assets_library/, fall back to harness-authored assets."""

from __future__ import annotations

import argparse
import json
import tomllib
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CATALOG = ROOT / "docs" / "asset-catalog.toml"


@dataclass(frozen=True)
class CatalogEntry:
    key: str
    public_openusd: bool
    provider: str
    license: str
    rel_path: str
    description: str
    builder: str | None = None
    reason: str | None = None

    def resolve_path(self, root: Path = ROOT) -> Path:
        return (root / self.rel_path).resolve()

    def exists(self, root: Path = ROOT) -> bool:
        return self.resolve_path(root).is_file()


def load_catalog(catalog_path: Path = DEFAULT_CATALOG) -> dict[str, CatalogEntry]:
    data = tomllib.loads(catalog_path.read_text(encoding="utf-8"))
    raw_assets = data.get("assets", {})
    if not isinstance(raw_assets, dict) or not raw_assets:
        raise ValueError(f"{catalog_path}: expected non-empty [assets.<name>] tables")
    entries: dict[str, CatalogEntry] = {}
    for key, item in raw_assets.items():
        public_flag = item.get("public_openusd")
        if not isinstance(public_flag, bool):
            raise ValueError(f"{key}: public_openusd must be a boolean")
        provider = str(item.get("provider", "")).strip()
        rel_path = str(item.get("path", "")).strip()
        if not provider or not rel_path or Path(rel_path).is_absolute():
            raise ValueError(f"{key}: require relative path and provider")
        if not public_flag:
            if provider != "harness_authored":
                raise ValueError(f"{key}: non-public OpenUSD assets must set provider = 'harness_authored'")
            if not str(item.get("reason", "")).strip() or not str(item.get("builder", "")).strip():
                raise ValueError(f"{key}: non-public fallback assets must document 'reason' and 'builder'")
        entries[key] = CatalogEntry(
            key=key,
            public_openusd=public_flag,
            provider=provider,
            license=str(item.get("license", "")),
            rel_path=rel_path,
            description=str(item.get("description", "")),
            builder=item.get("builder"),
            reason=item.get("reason"),
        )
    return entries


def resolve_asset(key: str, catalog_path: Path = DEFAULT_CATALOG, root: Path = ROOT, require_exists: bool = True) -> Path:
    entries = load_catalog(catalog_path)
    if key not in entries:
        raise KeyError(f"Unknown catalog asset {key!r}. Available: {', '.join(sorted(entries))}")
    entry = entries[key]
    target = entry.resolve_path(root)
    if require_exists and not target.is_file():
        hint = f" (rebuild via `{entry.builder}`)" if entry.builder else " (populate `assets_library/`)"
        raise FileNotFoundError(f"Missing OpenUSD asset {key!r} at {target}{hint}")
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    sub = parser.add_subparsers(dest="cmd", required=True)
    ls_p = sub.add_parser("list", help="List registered public OpenUSD and harness-authored fallback assets")
    ls_p.add_argument("--json", action="store_true")
    res_p = sub.add_parser("resolve", help="Resolve an asset key to its local OpenUSD path")
    res_p.add_argument("key")
    sub.add_parser("verify-tracked", help="Verify all git-tracked harness-authored fallback assets exist")
    args = parser.parse_args(argv)

    entries = load_catalog(args.catalog)
    if args.cmd == "list":
        rows = [
            {
                "key": e.key,
                "public_openusd": e.public_openusd,
                "provider": e.provider,
                "path": e.rel_path,
                "present_locally": e.exists(),
                "builder": e.builder,
            }
            for e in entries.values()
        ]
        if args.json:
            print(json.dumps(rows, indent=2, ensure_ascii=False))
        else:
            for r in rows:
                kind = "PUBLIC " if r["public_openusd"] else "HARNESS"
                status = "OK" if r["present_locally"] else "MISSING"
                print(f"[{kind}] [{status:7s}] {r['key']:32s} -> {r['path']}")
        return 0

    if args.cmd == "resolve":
        print(resolve_asset(args.key, args.catalog))
        return 0

    if args.cmd == "verify-tracked":
        missing = [
            e.key for e in entries.values()
            if not e.rel_path.startswith("assets_library/") and not e.exists()
        ]
        if missing:
            raise SystemExit(f"Missing tracked harness assets: {', '.join(missing)}")
        print(f"Verified all tracked harness fallback assets ({len(entries)} total catalog entries).")
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
