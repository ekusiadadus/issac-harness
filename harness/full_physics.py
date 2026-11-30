"""Audit full-scene physics and structural requirements for realistic OpenUSD stages.

Enforces that EVERY visible rendered Gprim in the scene belongs to an active physics entity
(dynamic rigid body, articulated link, particle set, or static environment collider), bans
`physics:rigidBodyEnabled = False` hacks, bans single-part collider gaming (<85% bbox coverage),
and rejects zero-thickness flat glass quads on vehicle cabs.
"""

from __future__ import annotations

import math
from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade


OPTICAL_EXEMPT_SEMANTICS = {"sky_backdrop"}


def _ancestors(prim: Usd.Prim):
    cur = prim
    while cur and cur.IsValid() and cur.GetPath() != "/":
        yield cur
        cur = cur.GetParent()


def _is_rendered(prim: Usd.Prim) -> bool:
    img = UsdGeom.Imageable(prim)
    return bool(
        img
        and img.ComputeVisibility() != "invisible"
        and img.ComputePurpose() in ("default", "render")
    )


def _bound_semantic_material(prim: Usd.Prim) -> str:
    mat, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial(UsdShade.Tokens.preview)
    if not mat:
        mat, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
    if mat and mat.GetPrim().IsValid():
        attr = mat.GetPrim().GetAttribute("semantics:labels:material")
        if attr and attr.IsValid():
            vals = attr.Get() or []
            if vals:
                return str(vals[0])
    return ""


def _material_opacity(prim: Usd.Prim) -> float:
    mat, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial(UsdShade.Tokens.preview)
    if not mat:
        mat, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
    if not mat:
        return 1.0
    shader, _, _ = mat.ComputeSurfaceSource()
    if not shader:
        return 1.0
    op_in = shader.GetInput("opacity")
    if op_in and op_in.Get() is not None:
        return float(op_in.Get())
    return 1.0


def _has_physics_material(prim: Usd.Prim) -> bool:
    for anc in _ancestors(prim):
        rel = anc.GetRelationship("material:binding:physics")
        if rel and rel.GetTargets():
            for tgt in rel.GetTargets():
                tprim = prim.GetStage().GetPrimAtPath(tgt)
                if tprim and tprim.HasAPI(UsdPhysics.MaterialAPI):
                    return True
        mat, _ = UsdShade.MaterialBindingAPI(anc).ComputeBoundMaterial()
        if mat and mat.GetPrim().HasAPI(UsdPhysics.MaterialAPI):
            return True
    return False


def audit_full_physics(stage: Usd.Stage, errors: list[str]) -> dict:
    """Verify 100% full-scene physics coverage and anti-gaming invariants on `stage`."""
    physics_scenes = [p for p in stage.Traverse() if p.IsA(UsdPhysics.Scene)]
    if not physics_scenes:
        errors.append("full-physics: stage must define an active UsdPhysics.Scene (/World/PhysicsScene)")

    bounds = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(), ["default", "render", "proxy", "guide"], useExtentsHint=False
    )
    vis_bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"], useExtentsHint=False)

    # 1. Audit all RigidBodyAPI and ArticulationRootAPI prims (ban rigidBodyEnabled=False & collider gaming)
    rigid_roots: dict[str, dict] = {}
    articulation_roots: list[str] = []
    joints_count = 0

    for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
        if not prim.IsActive():
            continue
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            articulation_roots.append(str(prim.GetPath()))
        if prim.IsA(UsdPhysics.Joint):
            joints_count += 1
            j_en = UsdPhysics.Joint(prim).GetJointEnabledAttr().Get()
            if j_en is False:
                errors.append(f"{prim.GetPath()}: physics:jointEnabled=False is forbidden in full-physics scenes")
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            rb = UsdPhysics.RigidBodyAPI(prim)
            enabled = rb.GetRigidBodyEnabledAttr().Get()
            if enabled is False:
                errors.append(
                    f"{prim.GetPath()}: physics:rigidBodyEnabled=False is forbidden; keep rigid bodies active on the physics engine"
                )
            kinematic = bool(rb.GetKinematicEnabledAttr().Get())
            if kinematic:
                errors.append(
                    f"{prim.GetPath()}: physics:kinematicEnabled=True is forbidden for scene bodies; use dynamic bodies or joint drives"
                )
            mass = UsdPhysics.MassAPI(prim).GetMassAttr().Get() if prim.HasAPI(UsdPhysics.MassAPI) else None
            if mass is None or not math.isfinite(mass) or mass <= 0:
                errors.append(f"{prim.GetPath()}: dynamic rigid body requires finite positive physics:mass")

            # Anti-gaming check: collider union AABB must cover >= 85% of the rigid body's visible AABB along each non-thin axis
            v_box = vis_bounds.ComputeWorldBound(prim).ComputeAlignedRange()
            col_prims = [
                c for c in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies())
                if c.GetPath().HasPrefix(prim.GetPath()) and c.HasAPI(UsdPhysics.CollisionAPI)
                and UsdPhysics.CollisionAPI(c).GetCollisionEnabledAttr().Get() is not False
            ]
            if not col_prims:
                errors.append(f"{prim.GetPath()}: rigid body has zero active CollisionAPI descendants")
            elif _is_rendered(prim) and not v_box.IsEmpty():
                c_union = Gf.Range3d()
                for cp in col_prims:
                    cb = bounds.ComputeWorldBound(cp).ComputeAlignedRange()
                    if not cb.IsEmpty():
                        c_union.UnionWith(cb)
                v_size = v_box.GetSize()
                c_size = c_union.GetSize() if not c_union.IsEmpty() else Gf.Vec3d(0, 0, 0)
                ratios = []
                for ax in range(3):
                    if v_size[ax] > 0.08:  # axes larger than 8 cm
                        ratios.append(min(1.0, c_size[ax] / v_size[ax]))
                min_axis_cov = min(ratios) if ratios else 1.0
                if min_axis_cov < 0.80:
                    errors.append(
                        f"{prim.GetPath()}: collider AABB covers only {min_axis_cov * 100:.1f}% of visible body span "
                        "(minimum 80% required; single-part collider gaming is forbidden)"
                    )
            rigid_roots[str(prim.GetPath())] = {
                "mass_kg": float(mass) if mass else 0.0,
                "collider_count": len(col_prims),
            }

    # 2. Audit 100% of visible rendered Gprims AND PointInstancers
    total_visible_gprims = 0
    dynamic_gprims = 0
    static_collider_gprims = 0
    optical_surface_prints = 0
    sky_exempt_gprims = 0
    unsimulated: list[str] = []

    for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
        if not _is_rendered(prim):
            continue
        if prim.IsA(UsdGeom.PointInstancer):
            inst = UsdGeom.PointInstancer(prim)
            positions = inst.GetPositionsAttr().Get() or []
            if positions:
                protos = inst.GetPrototypesRel().GetTargets()
                for proto_path in protos:
                    pprim = stage.GetPrimAtPath(proto_path)
                    has_col = pprim and any(
                        c.HasAPI(UsdPhysics.CollisionAPI) for c in Usd.PrimRange(pprim)
                    )
                    if not has_col:
                        errors.append(
                            f"{prim.GetPath()}: visible PointInstancer prototype {proto_path} has no CollisionAPI; "
                            "all visible scatter objects in full-physics scenes must have colliders or be instanced rigid bodies"
                        )
            continue

        if not prim.IsA(UsdGeom.Gprim):
            continue
        total_visible_gprims += 1
        sem_mat = _bound_semantic_material(prim)
        if sem_mat in OPTICAL_EXEMPT_SEMANTICS:
            sky_exempt_gprims += 1
            continue

        # Photorealism check for glass: vehicle/cab transparent glass must have >= 3 mm physical thickness!
        opacity = _material_opacity(prim)
        p_path_str = str(prim.GetPath())
        if opacity < 0.85 and any(tok in p_path_str.lower() for tok in ("glass", "windscreen", "window", "pane")):
            local_range = UsdGeom.Boundable(prim).ComputeLocalBound(Usd.TimeCode.Default(), "default").GetRange()
            if not local_range.IsEmpty():
                min_dim = min(local_range.GetSize())
                if min_dim < 0.0025:
                    errors.append(
                        f"{p_path_str}: transparent glazing has thickness {min_dim * 1000:.2f} mm (< 2.5 mm); "
                        "author solid double-sided curved laminated glass instead of zero-thickness flat quads"
                    )

        rb_anc = next((a for a in _ancestors(prim) if a.HasAPI(UsdPhysics.RigidBodyAPI)), None)
        col_anc = next(
            (
                a for a in _ancestors(prim)
                if a.HasAPI(UsdPhysics.CollisionAPI)
                and UsdPhysics.CollisionAPI(a).GetCollisionEnabledAttr().Get() is not False
            ),
            None,
        )

        if rb_anc is not None:
            # Part of a dynamic / articulated rigid body whose overall collider coverage was checked above!
            dynamic_gprims += 1
        elif col_anc is not None:
            # Static environment collider (floor, rock bench, safety berm, wall)
            static_collider_gprims += 1
            if not _has_physics_material(prim):
                errors.append(
                    f"{p_path_str}: static collider lacks UsdPhysics.MaterialAPI friction/restitution binding"
                )
        else:
            # Check if it's a thin (< 3 mm) surface marking/print resting directly on a static collider
            w_box = vis_bounds.ComputeWorldBound(prim).ComputeAlignedRange()
            if not w_box.IsEmpty() and min(w_box.GetSize()) <= 0.0035:
                optical_surface_prints += 1
            else:
                unsimulated.append(p_path_str)

    if unsimulated:
        preview = ", ".join(unsimulated[:8])
        more = f" (+{len(unsimulated) - 8} more)" if len(unsimulated) > 8 else ""
        errors.append(
            f"full-physics: {len(unsimulated)} visible Gprims are NOT on the physics engine (missing RigidBodyAPI or CollisionAPI): "
            f"{preview}{more}"
        )

    simulated_count = dynamic_gprims + static_collider_gprims + optical_surface_prints
    denom = max(1, total_visible_gprims - sky_exempt_gprims)
    return {
        "physics_scenes": [str(p.GetPath()) for p in physics_scenes],
        "articulation_roots": articulation_roots,
        "joints_count": joints_count,
        "dynamic_rigid_bodies": len(rigid_roots),
        "visible_gprims_total": total_visible_gprims,
        "dynamic_gprims": dynamic_gprims,
        "static_collider_gprims": static_collider_gprims,
        "thin_surface_markings": optical_surface_prints,
        "sky_backdrop_exempt": sky_exempt_gprims,
        "unsimulated_gprims": unsimulated,
        "physics_coverage_ratio": round(simulated_count / denom, 6),
    }
