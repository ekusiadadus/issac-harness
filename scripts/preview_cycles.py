# /// script
# requires-python = "==3.11.*"
# dependencies = ["bpy==4.5.17"]
# ///
"""CPU path tracing via Blender's USD importer. Invoked in an isolated process."""

import json
import re
import sys
from pathlib import Path

import bpy


def usd_path(obj):
    # Blender disambiguates names across the entire file; USD names are sibling-local.
    names = []
    while obj:
        names.append(re.sub(r"\.\d{3,}$", "", obj.name))
        obj = obj.parent
    return "/" + "/".join(reversed(names))


def _find_hdri_from_usda(usda_file: Path) -> tuple[Path | None, float]:
    if not usda_file.is_file() or usda_file.suffix.lower() not in (".usda", ".usd"):
        return None, 1.0
    try:
        txt = usda_file.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return None, 1.0
    hdr_match = re.search(r'@([^@]+\.(?:hdr|exr))@', txt, re.IGNORECASE)
    if hdr_match:
        cand = (usda_file.parent / hdr_match.group(1)).resolve()
        if cand.is_file():
            int_m = re.search(r'DomeLight[\s\S]{0,400}?inputs:intensity\s*=\s*([0-9.eE+-]+)', txt)
            strength = float(int_m.group(1)) if int_m else 1.0
            return cand, strength
    for sub in re.findall(r'@([^@]+\.usda)@', txt):
        cand_u = (usda_file.parent / sub).resolve()
        if cand_u != usda_file:
            found, st = _find_hdri_from_usda(cand_u)
            if found:
                return found, st
    return None, 1.0


def _wire_domelight_world(stage_path: str, scene) -> None:
    world = scene.world or bpy.data.worlds.new("USDWorld")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    if any(n.type == "TEX_ENVIRONMENT" for n in nt.nodes):
        return
    hdr_file, strength = _find_hdri_from_usda(Path(stage_path))
    if not hdr_file:
        return
    nt.nodes.clear()
    out_node = nt.nodes.new("ShaderNodeOutputWorld")
    mix_node = nt.nodes.new("ShaderNodeMixShader")
    lp_node = nt.nodes.new("ShaderNodeLightPath")
    zero_bg = nt.nodes.new("ShaderNodeBackground")
    zero_bg.inputs["Strength"].default_value = 0.0
    sky_bg = nt.nodes.new("ShaderNodeBackground")
    env_node = nt.nodes.new("ShaderNodeTexEnvironment")
    env_node.image = bpy.data.images.load(str(hdr_file), check_existing=True)
    sky_bg.inputs["Strength"].default_value = 0.85
    nt.links.new(lp_node.outputs["Is Camera Ray"], mix_node.inputs["Fac"])
    nt.links.new(zero_bg.outputs["Background"], mix_node.inputs[1])
    nt.links.new(env_node.outputs["Color"], sky_bg.inputs["Color"])
    nt.links.new(sky_bg.outputs["Background"], mix_node.inputs[2])
    nt.links.new(mix_node.outputs["Shader"], out_node.inputs["Surface"])


def main(job_path):
    job = json.loads(job_path.read_text())
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.world = bpy.data.worlds.new("USDWorld")
    import_kwargs = dict(
        filepath=job["stage"],
        import_usd_preview=True,
        mtl_purpose="MTL_PREVIEW",
        import_guide=False,
        import_proxy=False,
        import_render=True,
        import_visible_only=True,
        merge_parent_xform=False,
        light_intensity_scale=1.0,
        apply_unit_conversion_scale=True,
    )
    if "convert_world_material" in bpy.ops.wm.usd_import.get_rna_type().properties:
        import_kwargs["convert_world_material"] = True
    status = bpy.ops.wm.usd_import(**import_kwargs)
    if status != {"FINISHED"}:
        raise RuntimeError(f"Blender USD import failed: {status}")
    scene = bpy.context.scene
    _wire_domelight_world(job["stage"], scene)
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = job["samples"]
    scene.cycles.seed = 19
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0
    for name, view in job["views"].items():
        cameras = [obj for obj in scene.objects if obj.type == "CAMERA" and usd_path(obj) == view["camera"]]
        if len(cameras) != 1:
            raise ValueError(f"Could not uniquely resolve imported camera {view['camera']}")
        scene.camera = cameras[0]
        scene.render.resolution_x, scene.render.resolution_y = view["size"]
        scene.render.filepath = str(job_path.parent / (name + ".png"))
        if bpy.ops.render.render(write_still=True) != {"FINISHED"}:
            raise RuntimeError(f"Cycles failed to render {name}")
    result = {
        "renderer": "Blender Cycles CPU",
        "version": bpy.app.version_string,
        "samples": scene.cycles.samples,
        "seed": scene.cycles.seed,
        "denoiser": scene.cycles.denoiser,
        "max_bounces": scene.cycles.max_bounces,
        "view_transform": scene.view_settings.view_transform,
        "look": scene.view_settings.look,
        "display_device": scene.display_settings.display_device,
        "display_exposure": scene.view_settings.exposure,
        "light_import_scale": 1,
    }
    (job_path.parent / "renderer.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
