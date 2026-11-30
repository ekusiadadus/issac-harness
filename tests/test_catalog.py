from pathlib import Path

import pytest

from harness.catalog import DEFAULT_CATALOG, load_catalog, resolve_asset


def test_catalog_enforces_public_first_and_harness_fallback():
    entries = load_catalog(DEFAULT_CATALOG)
    assert len(entries) >= 20

    public_keys = {k for k, e in entries.items() if e.public_openusd}
    fallback_keys = {k for k, e in entries.items() if not e.public_openusd}
    assert {"hand_truck", "plastic_crate", "warehouse_amr_iwhub"} <= public_keys
    assert {
        "inspection_bflute_carton",
        "handheld_barcode_terminal",
        "steel_inspection_tray",
        "retail_package_family",
    } <= fallback_keys

    # Every non-public asset must explicitly point to a harness_authored builder & documented reason
    for k in fallback_keys:
        entry = entries[k]
        assert entry.provider == "harness_authored"
        assert entry.builder
        assert (DEFAULT_CATALOG.parent.parent / entry.builder).is_file()
        assert entry.reason

    # Built-in tracked harness fallback assets always resolve on fresh clones
    for tracked_key in ("inspection_bflute_carton", "handheld_barcode_terminal", "steel_inspection_tray"):
        resolved = resolve_asset(tracked_key)
        assert resolved.is_file()
        assert resolved.suffix in (".usdc", ".usda", ".usd")


def test_catalog_rejects_undocumented_fallback(tmp_path: Path):
    bad = tmp_path / "bad.toml"
    bad.write_text(
        '[assets.custom_widget]\npublic_openusd = false\nprovider = "harness_authored"\npath = "foo.usdc"\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="reason"):
        load_catalog(bad)
