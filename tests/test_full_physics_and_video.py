"""Unit tests for the cross-agent Full-Scene Physics & Demo Video Quality Gates."""

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from harness.full_physics import audit_full_physics
from harness.video_gate import check_demo_video


def _make_physics_mat(stage: Usd.Stage, path: str, opacity: float = 1.0) -> UsdShade.Material:
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, f"{path}/Surface")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(opacity)
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    pm = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    pm.CreateStaticFrictionAttr(0.8)
    pm.CreateDynamicFrictionAttr(0.6)
    pm.CreateRestitutionAttr(0.1)
    return mat


class FullPhysicsAndVideoGateTests(unittest.TestCase):
    def _base_stage(self, path: Path) -> Usd.Stage:
        stage = Usd.Stage.CreateNew(str(path))
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        world = UsdGeom.Xform.Define(stage, "/World")
        stage.SetDefaultPrim(world.GetPrim())
        UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
        mat = _make_physics_mat(stage, "/World/Materials/Ground")
        floor = UsdGeom.Cube.Define(stage, "/World/Environment/Floor")
        floor.CreateSizeAttr(10.0)
        UsdPhysics.CollisionAPI.Apply(floor.GetPrim())
        UsdShade.MaterialBindingAPI.Apply(floor.GetPrim()).Bind(mat)
        return stage

    def test_valid_full_physics_stage_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            stage = self._base_stage(Path(tmp) / "ok.usda")
            mat = UsdShade.Material.Get(stage, "/World/Materials/Ground")
            rock = UsdGeom.Xform.Define(stage, "/World/Props/Boulder")
            UsdPhysics.RigidBodyAPI.Apply(rock.GetPrim())
            UsdPhysics.MassAPI.Apply(rock.GetPrim()).CreateMassAttr(120.0)
            mesh = UsdGeom.Cube.Define(stage, "/World/Props/Boulder/Geom")
            mesh.CreateSizeAttr(0.8)
            UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
            errors: list[str] = []
            res = audit_full_physics(stage, errors)
            self.assertEqual(errors, [])
            self.assertEqual(res["physics_coverage_ratio"], 1.0)

    def test_disabled_rigid_body_and_single_shoe_gaming_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            stage = self._base_stage(Path(tmp) / "gamed.usda")
            mat = UsdShade.Material.Get(stage, "/World/Materials/Ground")
            carrier = UsdGeom.Xform.Define(stage, "/World/Props/Carrier")
            rb = UsdPhysics.RigidBodyAPI.Apply(carrier.GetPrim())
            rb.CreateRigidBodyEnabledAttr(False)
            UsdPhysics.MassAPI.Apply(carrier.GetPrim()).CreateMassAttr(11000.0)
            # Huge 5m body with zero collider, plus tiny 0.1m shoe with collider!
            hull = UsdGeom.Cube.Define(stage, "/World/Props/Carrier/HugeBody")
            hull.CreateSizeAttr(5.0)
            UsdShade.MaterialBindingAPI.Apply(hull.GetPrim()).Bind(mat)
            shoe = UsdGeom.Cube.Define(stage, "/World/Props/Carrier/TinyShoe")
            shoe.CreateSizeAttr(0.1)
            UsdPhysics.CollisionAPI.Apply(shoe.GetPrim())
            UsdShade.MaterialBindingAPI.Apply(shoe.GetPrim()).Bind(mat)

            # Uncollided terrain bench & zero-thickness cab glass
            bench = UsdGeom.Cube.Define(stage, "/World/Environment/UncollidedBench")
            bench.CreateSizeAttr(4.0)
            UsdShade.MaterialBindingAPI.Apply(bench.GetPrim()).Bind(mat)

            glass_mat = _make_physics_mat(stage, "/World/Materials/CabGlass", opacity=0.35)
            pane = UsdGeom.Mesh.Define(stage, "/World/Props/Carrier/WindscreenPane")
            pane.CreatePointsAttr([Gf.Vec3f(0, 0, 0), Gf.Vec3f(1, 0, 0), Gf.Vec3f(1, 0, 1), Gf.Vec3f(0, 0, 1)])
            pane.CreateFaceVertexCountsAttr([4])
            pane.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
            UsdShade.MaterialBindingAPI.Apply(pane.GetPrim()).Bind(glass_mat)

            errors: list[str] = []
            audit_full_physics(stage, errors)
            joined = "\n".join(errors)
            self.assertIn("rigidBodyEnabled=False is forbidden", joined)
            self.assertIn("single-part collider gaming is forbidden", joined)
            self.assertIn("UncollidedBench", joined)
            self.assertIn("zero-thickness flat quads", joined)

    def test_video_gate_rejects_6fps_slideshow_and_accepts_30fps_motion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bad_mp4 = root / "bad_6fps.mp4"
            subprocess.run(
                [
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-f", "lavfi", "-i", "testsrc2=size=960x540:rate=6:duration=5",
                    "-pix_fmt", "yuv420p", str(bad_mp4),
                ],
                check=True,
            )
            bad_res = check_demo_video(bad_mp4)
            self.assertEqual(bad_res["status"], "fail")
            self.assertTrue(any("below minimum 30.0 fps" in e for e in bad_res["errors"]))
            self.assertTrue(any("below minimum 1920x1080" in e for e in bad_res["errors"]))

            good_mp4 = root / "good_30fps.mp4"
            subprocess.run(
                [
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-f", "lavfi", "-i", "testsrc2=size=1920x1080:rate=30:duration=5",
                    "-pix_fmt", "yuv420p", str(good_mp4),
                ],
                check=True,
            )
            trace = root / "trace.json"
            trace.write_text(
                json.dumps({
                    "physics_engine": "MuJoCo 4.0.1 / OpenUSD PhysX",
                    "solver_hz": 240,
                    "dynamic_body_count": 48,
                    "joint_count": 6,
                    "total_active_contacts_logged": 12400,
                    "disabled_rigid_bodies": 0,
                })
            )
            good_res = check_demo_video(good_mp4, trace)
            self.assertEqual(good_res["status"], "pass", good_res["errors"])


if __name__ == "__main__":
    unittest.main()
