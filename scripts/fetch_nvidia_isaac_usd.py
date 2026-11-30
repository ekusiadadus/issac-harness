"""Recursively fetch official NVIDIA Isaac Sim 6.2 OpenUSD logistics, warehouse, AMR, forklift, and worker assets with full local dependency closure."""

from __future__ import annotations

import hashlib
import json
import posixpath
import re
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from pxr import UsdUtils

S3_BASE = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2"
DEST_ROOT = Path(__file__).resolve().parents[1] / "assets_library" / "nvidia_isaac_6.2"
MAX_TOTAL_BYTES = 1_600_000_000  # 1.6 GB safety cap

SEEDS = [
    # Warehouse Environments & Core Props
    "/Isaac/Environments/Simple_Warehouse/warehouse.usd",
    "/Isaac/Environments/Simple_Warehouse/warehouse_with_forklifts.usd",
    "/Isaac/Environments/Simple_Warehouse/warehouse_multiple_shelves.usd",
    "/Isaac/Environments/Simple_Warehouse/Props/SM_CardBoxA_01.usd",
    "/Isaac/Environments/Simple_Warehouse/Props/SM_CardBoxB_01.usd",
    "/Isaac/Environments/Simple_Warehouse/Props/SM_CardBoxC_01.usd",
    "/Isaac/Environments/Simple_Warehouse/Props/SM_CardBoxD_01.usd",
    "/Isaac/Environments/Simple_Warehouse/Props/SM_CardBoxD_04.usd",
    "/Isaac/Environments/Simple_Warehouse/Props/SM_CratePlastic_A_01.usd",
    "/Isaac/Environments/Simple_Warehouse/Props/SM_CratePlastic_B_01.usd",
    "/Isaac/Environments/Simple_Warehouse/Props/SM_CratePlastic_C_01.usd",
    "/Isaac/Environments/Simple_Warehouse/Props/SM_BarelPlastic_A_01.usd",
    "/Isaac/Environments/Simple_Warehouse/Props/SM_FloorDecal_QuadRed2x1.usd",
    "/Isaac/Environments/Simple_Warehouse/Props/SM_WallWire_01.usd",
    "/Isaac/Environments/Simple_Warehouse/Props/S_TrafficCone.usd",
    "/Isaac/Environments/Simple_Warehouse/Props/S_WetFloorSign.usd",
    "/Isaac/Environments/Simple_Warehouse/Props/S_Barcode.usd",
    # Logistics Props (Forklift, Pallets, KLT Bins, Dolly, Conveyor)
    "/Isaac/Props/Forklift/forklift.usd",
    "/Isaac/Props/Pallet/pallet.usd",
    "/Isaac/Props/Pallet/o3dyn_pallet.usd",
    "/Isaac/Props/KLT_Bin/small_KLT.usd",
    "/Isaac/Props/KLT_Bin/small_KLT_visual_collision.usd",
    "/Isaac/Props/Dolly/dolly.usd",
    "/Isaac/Props/Conveyors/ConveyorBelt_A06.usd",
    # Logistics AMRs & Articulated Forklifts
    "/Isaac/Robots/Idealworks/iwhub/iw_hub.usd",
    "/Isaac/Robots/Idealworks/iwhub/iw_hub_sensors.usd",
    "/Isaac/Robots/NVIDIA/NovaCarter/nova_carter.usd",
    "/Isaac/Robots/Fraunhofer/O3dyn/o3dyn.usd",
    "/Isaac/Robots/IsaacSim/ForkliftB/forklift_b.usd",
    "/Isaac/Robots/IsaacSim/ForkliftC/forklift_c.usd",
    # Warehouse Worker Character
    "/Isaac/People/Characters/male_adult_construction_01_new/male_adult_construction_01_new.usd",
]

BUILTIN_MDL = {
    "OmniPBR.mdl",
    "OmniGlass.mdl",
    "OmniSurface.mdl",
    "OmniSurfaceLite.mdl",
    "OmniHair.mdl",
    "UsdPreviewSurface.mdl",
}

MDL_TEX_RE = re.compile(r'texture_2d\(\s*"([^"]+)"')


def resolve_s3_rel(parent_rel: str, ref: str) -> str | None:
    if not ref or ref in BUILTIN_MDL:
        return None
    ref = ref.split("?")[0]
    if "://" in ref:
        if S3_BASE in ref:
            return ref.split(S3_BASE, 1)[1]
        if "/Isaac/" in ref:
            return "/Isaac/" + ref.split("/Isaac/", 1)[1]
        return None
    if not ("/" in ref or ref.startswith(".") or ref.lower().endswith((".usd", ".usda", ".usdc", ".png", ".jpg", ".jpeg", ".hdr", ".exr", ".mdl"))):
        return None
    if not ref.startswith(".") and "/" not in ref and ref.endswith(".mdl"):
        return None
    parent_dir = posixpath.dirname(parent_rel)
    joined = posixpath.normpath(posixpath.join(parent_dir, ref))
    if not joined.startswith("/"):
        joined = "/" + joined
    return joined


def fetch_one(rel_path: str) -> tuple[str, Path | None, str | None]:
    local_path = DEST_ROOT / rel_path.lstrip("/")
    if local_path.exists() and local_path.stat().st_size > 0:
        return rel_path, local_path, None
    encoded = "/".join(urllib.parse.quote(seg) for seg in rel_path.split("/"))
    url = S3_BASE + encoded
    local_path.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "issac-harness/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = resp.read()
        local_path.write_bytes(data)
        return rel_path, local_path, None
    except urllib.error.HTTPError as e:
        return rel_path, None, f"HTTP {e.code}"
    except Exception as e:
        return rel_path, None, str(e)


def extract_child_refs(rel_path: str, local_path: Path) -> list[str]:
    suffix = local_path.suffix.lower()
    children: list[str] = []
    if suffix in (".usd", ".usda", ".usdc"):
        try:
            sublayers, refs, payloads = UsdUtils.ExtractExternalReferences(str(local_path))
            for group in (sublayers, refs, payloads):
                for item in group:
                    resolved = resolve_s3_rel(rel_path, item)
                    if resolved:
                        children.append(resolved)
        except Exception as e:
            print(f"WARN ExtractExternalReferences {rel_path}: {e}")
    elif suffix == ".mdl":
        try:
            text = local_path.read_text(encoding="utf-8", errors="ignore")
            for m in MDL_TEX_RE.finditer(text):
                resolved = resolve_s3_rel(rel_path, m.group(1))
                if resolved:
                    children.append(resolved)
        except Exception:
            pass
    return children


def main() -> None:
    DEST_ROOT.mkdir(parents=True, exist_ok=True)
    visited: set[str] = set()
    queue: deque[str] = deque()
    for s in SEEDS:
        visited.add(s)
        queue.append(s)

    downloaded: dict[str, dict] = {}
    skipped_or_missing: dict[str, str] = {}
    total_bytes = 0

    while queue:
        batch = []
        while queue and len(batch) < 24:
            batch.append(queue.popleft())
        with ThreadPoolExecutor(max_workers=12) as pool:
            futures = {pool.submit(fetch_one, rel): rel for rel in batch}
            for fut in as_completed(futures):
                rel, path, err = fut.result()
                if path is None:
                    skipped_or_missing[rel] = err or "unknown"
                    continue
                sz = path.stat().st_size
                total_bytes += sz
                sha = hashlib.sha256(path.read_bytes()).hexdigest()
                downloaded[rel] = {
                    "size": sz,
                    "sha256": sha,
                    "url": S3_BASE + rel,
                }
                if total_bytes > MAX_TOTAL_BYTES:
                    print(f"Reached safety byte cap ({total_bytes:,} B), stopping recursion.")
                    queue.clear()
                    break
                for child in extract_child_refs(rel, path):
                    if child not in visited:
                        visited.add(child)
                        queue.append(child)

    manifest = {
        "source": S3_BASE,
        "license_note": "NVIDIA Omniverse / Isaac Sim Asset Library (subject to NVIDIA Omniverse Licensing Terms / EULA)",
        "seed_count": len(SEEDS),
        "file_count": len(downloaded),
        "total_bytes": total_bytes,
        "seeds": SEEDS,
        "files": dict(sorted(downloaded.items())),
        "unresolved_optional_refs": dict(sorted(skipped_or_missing.items())),
    }
    (DEST_ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        f"Completed NVIDIA Isaac 6.2 OpenUSD fetch: {len(downloaded)} files "
        f"({total_bytes / 1024 / 1024:.2f} MiB), unresolved optional: {len(skipped_or_missing)}"
    )


if __name__ == "__main__":
    main()
