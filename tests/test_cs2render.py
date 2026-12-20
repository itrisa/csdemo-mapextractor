import unittest
from pathlib import Path

import numpy as np

from csdemo_mapextractor.cs2render import materials as M
from csdemo_mapextractor.cs2render.geometry import vertex_paint
from csdemo_mapextractor.cs2render.gltf_world import _uses_secondary_uv
from csdemo_mapextractor.cs2render import sky
from csdemo_mapextractor.cs2render.build import daylight_exposure


def _material(shader: str, ints: dict | None = None) -> dict:
    return {
        "name": "test",
        "extras": {
            "vmat": {
                "Name": "materials/test.vmat",
                "ShaderName": shader,
                "IntParams": ints or {},
                "TextureParams": {"g_tColor": "color.vtex", "g_tNormal": "normal.vtex"},
            }
        },
    }


class VertexPaintTests(unittest.TestCase):
    def test_foliage_ignores_color0(self):
        spec = M.classify(0, _material("csgo_foliage.vfx", {"F_PAINT_VERTEX_COLORS": 1}))
        color = np.array([[1.0, 0.0, 1.0, 0.5]], dtype=np.float32)
        paint = vertex_paint(color, spec.params["vertexPaint"], 1)
        np.testing.assert_array_equal(paint, [[255, 255, 255, 255]])

    def test_complex_without_paint_flag_is_white(self):
        spec = M.classify(0, _material("csgo_vertexlitgeneric.vfx"))
        paint = vertex_paint(np.zeros((2, 4), dtype=np.float32), spec.params["vertexPaint"], 2)
        np.testing.assert_array_equal(paint, np.full((2, 4), 255))

    def test_complex_paint_is_srgb_decoded(self):
        spec = M.classify(0, _material("csgo_complex.vfx", {"F_PAINT_VERTEX_COLORS": 1}))
        paint = vertex_paint(np.array([[0.5, 1.0, 0.0, 0.2]], dtype=np.float32), spec.params["vertexPaint"], 1)
        np.testing.assert_array_equal(paint, [[55, 255, 0, 255]])

    def test_static_overlay_zero_paint_is_unpainted(self):
        spec = M.classify(0, _material("csgo_static_overlay.vfx", {"F_VERTEX_COLOR": 1}))
        color = np.array([[0.0, 0.0, 0.0, 0.0], [0.5, 0.25, 0.0, 0.0]], dtype=np.float32)
        paint = vertex_paint(color, spec.params["vertexPaint"], 2)
        np.testing.assert_array_equal(paint, [[255, 255, 255, 255], [128, 64, 0, 255]])

    def test_environment_paint_is_raw(self):
        spec = M.classify(0, _material("csgo_environment.vfx"))
        color = np.array([[0.5, 0.25, 1.0, 0.5]], dtype=np.float32)
        paint = vertex_paint(color, spec.params["vertexPaint"], 1)
        np.testing.assert_array_equal(paint, [[128, 64, 255, 128]])


class SecondaryUvTests(unittest.TestCase):
    def test_force_uv2_and_secondary_uv_flags(self):
        self.assertTrue(_uses_secondary_uv(_material("csgo_vertexlitgeneric.vfx", {"F_FORCE_UV2": 1})))
        self.assertTrue(_uses_secondary_uv(_material("csgo_complex.vfx", {"F_SECONDARY_UV": 1})))
        self.assertFalse(_uses_secondary_uv(_material("csgo_complex.vfx")))


class SimpleBlendTests(unittest.TestCase):
    def _material(self, ints: dict) -> dict:
        material = _material("csgo_simple_2way_blend.vfx", ints)
        material["extras"]["vmat"]["TextureParams"] = {
            "g_tColorA": "a.vtex",
            "g_tNormalA": "na.vtex",
            "g_tColorB": "b.vtex",
            "g_tNormalB": "nb.vtex",
            "g_tMask": "mask.vtex",
            "g_tTintMask": "tint.vtex",
        }
        material["pbrMetallicRoughness"] = {"baseColorFactor": [0.75, 0.125, 0.0625, 1.0]}
        return material

    def test_two_layers_blend_by_mask(self):
        spec = M.classify(0, self._material({"F_ENABLE_TINT_MASKS": 1}))
        self.assertEqual(spec.family, M.BLEND)
        a, b = spec.layers
        self.assertEqual((a.color, a.normal, a.blend_mask, a.mask_alpha), ("a.vtex", "na.vtex", None, "none"))
        self.assertEqual((b.color, b.normal, b.blend_mask, b.mask_alpha), ("b.vtex", "nb.vtex", "mask.vtex", "blendmask.r"))
        self.assertEqual((a.tint_mask, a.tint_mask_channel, b.tint_mask, b.tint_mask_channel), ("tint.vtex", 0, "tint.vtex", 1))
        self.assertTrue(spec.params["simpleBlend"])
        self.assertEqual(spec.params["vertexTint"], [0.75, 0.125, 0.0625])
        self.assertEqual(spec.params["blendSoftness"], 0.0)
        self.assertIsNone(spec.overlay)

    def test_tint_covers_everything_without_tint_masks(self):
        spec = M.classify(0, self._material({}))
        self.assertTrue(all(layer.tint_mask is None for layer in spec.layers))


if __name__ == "__main__":
    unittest.main()


class SkyTests(unittest.TestCase):
    def test_prefers_enabled_prefab_sky(self):
        main = [
            {"classname": "env_sky", "skyname": "main.vmat"},
            {"classname": "env_sky", "skyname": "light.vmat", "StartDisabled": True},
        ]
        prefab = [{"classname": "env_sky", "skyname": "prefab.vmat"}]
        self.assertEqual(sky.select_sky(main, prefab)["skyname"], "prefab.vmat")
        self.assertEqual(sky.select_sky(main, [])["skyname"], "main.vmat")
        self.assertEqual(sky.select_sky(main[1:], [])["skyname"], "light.vmat")
        self.assertIsNone(sky.select_sky([], []))

    def test_material_params(self):
        text = """
            m_name = "g_tSkyTexture"
            m_pValue = resource:"materials/skybox/sky_exr_1.vtex"
            m_name = "g_flBrightnessExposureBias"
            m_flValue = 1.000000
            m_name = "g_flRenderOnlyExposureBias"
            m_flValue = -0.500000
        """
        self.assertEqual(sky.material_params(text), ("materials/skybox/sky_exr_1.vtex", 0.5))

    def test_resample_rotates_into_world_azimuth(self):
        # Source2Viewer latlong: pixel (u, v) looks along (sinV cosU, cosV, sinV sinU) = Source (x, z, -y).
        h, w = 64, 128
        u = (np.arange(w) + 0.5) / w * 2 * np.pi
        v = (np.arange(h) + 0.5) / h * np.pi
        source = np.stack(
            [np.sin(v)[:, None] * np.cos(u)[None, :], -np.sin(v)[:, None] * np.sin(u)[None, :], np.repeat(np.cos(v)[:, None], w, 1)],
            axis=-1,
        )
        target = np.array([np.cos(np.radians(30)) * np.cos(np.radians(10)), np.sin(np.radians(30)) * np.cos(np.radians(10)), np.sin(np.radians(10))])
        spot = np.clip(source @ target, 0, None) ** 400
        latlong = np.concatenate([np.repeat(spot[..., None], 3, -1), np.ones((h, w, 1))], -1).astype(np.float32)
        out = sky.resample(latlong, [0.0, 90.0, 0.0], np.array([2.0, 2.0, 2.0]), 128, 0.625)
        self.assertEqual(out.shape, (40, 128, 4))
        row, column = np.unravel_index(np.argmax(out[..., 0]), out.shape[:2])
        self.assertAlmostEqual((column + 0.5) / 128 * 360, 120, delta=4)
        self.assertAlmostEqual((row + 0.5) / 40 * 0.625 * 180, 80, delta=4)
        self.assertAlmostEqual(float(out[..., 0].max()), 2 * float(latlong[..., 0].max()), delta=0.3)

class DaylightExposureTests(unittest.TestCase):
    def test_auto_exposure_settles_on_minimum(self):
        self.assertAlmostEqual(daylight_exposure({"enableexposure": True, "minexposure": 0.8, "maxexposure": 1.1}), 0.8)

    def test_inverted_range_keeps_minimum(self):
        self.assertAlmostEqual(daylight_exposure({"enableexposure": True, "minexposure": 1.0, "maxexposure": 0.85}), 1.0)

    def test_log_exposure_and_compensation(self):
        entity = {"enableexposure": True, "minlogexposure": -1.0, "minexposure": 5.0, "exposurecompensation": 1.0}
        self.assertAlmostEqual(daylight_exposure(entity), 1.0)

    def test_disabled_or_missing(self):
        self.assertEqual(daylight_exposure(None), 1.0)
        self.assertAlmostEqual(daylight_exposure({"enableexposure": False, "minexposure": 0.5}), 1.0)


class UvSetTests(unittest.TestCase):
    def test_uv_set_on_blend_layer(self):
        material = _material("csgo_environment_blend.vfx", {"g_nUVSet1": 2})
        self.assertTrue(_uses_secondary_uv(material))


class WtexAndQuantizedUvTests(unittest.TestCase):
    def test_wtex_array_header_and_alpha_scales(self):
        import struct
        import tempfile
        from csdemo_mapextractor.cs2render import textures as tx

        img = np.zeros((16, 16, 4), dtype=np.float32)
        img[..., 0] = 0.5
        img[..., 3] = 0.8
        blob = tx.encode_webp_color(img, needs_alpha=True)
        scales = tx.compute_alpha_mip_scales(img, 0.5)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a16_c.wtex"
            tx.WtexArray(tx.FORMAT_BC7_SRGB, 16, 16, [blob], mips=True, alpha_scales=[scales]).write(path)
            raw = path.read_bytes()
            self.assertEqual(raw[:4], b"WTEX")
            ver, fmt, w, h, layers, flags = struct.unpack_from("<6I", raw, 4)
            self.assertEqual((ver, w, h, layers), (1, 16, 16, 1))
            self.assertEqual(flags & tx.WTEX_FLAG_MIPS, tx.WTEX_FLAG_MIPS)

    def test_quantize_uv_i16_preserves_sub_quarter_texel_precision(self):
        from csdemo_mapextractor.cs2render.geometry import _quantize_uv_i16

        uv = np.array([[0.0, 0.0], [1.2345, -3.7891], [12.5, -14.25]], dtype=np.float32)
        q, scale = _quantize_uv_i16(uv, 1024)
        self.assertEqual(q.dtype, np.int16)
        reconstructed = q.astype(np.float32) * scale
        self.assertLess(float(np.abs(reconstructed - uv).max()), 1.0 / 4096.0 + 1e-4)

    def test_particles_compact_round_trips_dxt5_to_wtex(self):
        import tempfile
        from csdemo_mapextractor import cs2particles_compact as PC
        from csdemo_mapextractor.cs2render import textures as tx

        rgba = np.full((16, 16, 4), 180, dtype=np.uint8)
        rgba[:, :8, 0] = 40
        rgba[:, :8, 3] = 90
        # Build a valid RGBA8 CTEX (format=10) and DXT1 CTEX (format=1) to verify conversion.
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src"
            dst = Path(tmp) / "dst"
            (src / "textures").mkdir(parents=True)
            import struct as st
            header = b"CTEX" + st.pack("<6I", 1, PC.CTEX_RGBA8_SRGB, 16, 16, 1, 1) + st.pack("<I", rgba.nbytes)
            (src / "textures" / "a.ctex").write_bytes(header + rgba.tobytes())
            (src / "textures.json").write_text('{"a": {"file": "a.ctex", "width": 16, "height": 16, "format": "RGBA8888"}}')
            report = PC.compact_particles(src, dst)
            self.assertEqual(report["converted"], 1)
            self.assertTrue((dst / "textures" / "a.wtex").is_file())
            self.assertEqual((dst / "textures" / "a.wtex").read_bytes()[:4], b"WTEX")

    def test_missing_gltf_normals_fallback_computes_unit_normals(self):
        from csdemo_mapextractor.cs2render.gltf_world import _compute_vertex_normals

        positions = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [5.0, 5.0, 5.0]], dtype=np.float64)
        indices = np.array([0, 1, 2], dtype=np.uint32)
        normals = _compute_vertex_normals(positions, indices)
        np.testing.assert_allclose(normals[:3], [[0.0, 1.0, 0.0]] * 3, atol=1e-6)
        np.testing.assert_allclose(normals[3], [0.0, 1.0, 0.0], atol=1e-6)
        self.assertFalse(_uses_secondary_uv(_material("csgo_environment.vfx", {"g_nUVSet1": 1})))

    def test_shared_overlay_defaults_to_uv2(self):
        self.assertTrue(_uses_secondary_uv(_material("csgo_environment_blend.vfx", {"F_SHARED_COLOR_OVERLAY": 1})))
        self.assertFalse(
            _uses_secondary_uv(
                _material("csgo_environment_blend.vfx", {"F_SHARED_COLOR_OVERLAY": 1, "g_nColorOverlayUVSet": 1})
            )
        )

    def test_spec_carries_layer_uv_sets(self):
        spec = M.classify(0, _material("csgo_environment_blend.vfx", {"g_nUVSet1": 2, "g_nColorOverlayUVSet": 1}))
        self.assertEqual(spec.uv_sets, (2, 1))
        self.assertEqual(spec.overlay_uv_set, 1)


class ProbeSliceOrderTests(unittest.TestCase):
    def test_slices_sort_numerically_past_one_thousand(self):
        from extractor.cs2render.probes import _by_slice_number

        names = ["env_light_probe_volume_atlas_z%03d.exr" % i for i in (1000, 101, 100, 99, 1001)]
        ordered = [path.name for path in _by_slice_number(Path(name) for name in names)]
        self.assertEqual(
            ordered,
            [
                "env_light_probe_volume_atlas_z099.exr",
                "env_light_probe_volume_atlas_z100.exr",
                "env_light_probe_volume_atlas_z101.exr",
                "env_light_probe_volume_atlas_z1000.exr",
                "env_light_probe_volume_atlas_z1001.exr",
            ],
        )


_WORLD_NODE = """<!-- kv3 encoding:text:version{e21c7f3c-8a33-41c5-9977-a76d3a32aa0d} format:generic:version{7412167c-06e9-4698-aff2-e63eb59037e7} -->
{
	m_sceneObjects = [  ]
	m_aggregateSceneObjects =
	[
		{
			m_aggregateMeshes =
			[
				{ m_nDrawCallIndex = 0 m_nLightProbeVolumePrecomputedHandshake = 0 },
				{ m_nDrawCallIndex = 1 m_nLightProbeVolumePrecomputedHandshake = 2015583993 },
			]
			m_renderableModel = resource:"maps/de_test/worldnodes/n0_lr0_agg_merge_bricks_1.vmdl"
		},
	]
}
"""


def _write_world(directory: Path, uv_sets: list[np.ndarray], mesh_name: str = "agg_fragment2") -> Path:
    """A one-triangle glTF whose TEXCOORD_n are uv_sets (each (3, 2))."""
    import json

    positions = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
    normals = np.tile(np.array([[0, 0, 1]], dtype=np.float32), (3, 1))
    indices = np.array([0, 1, 2], dtype=np.uint32)
    blobs = [positions, normals, *[np.asarray(uv, dtype=np.float32) for uv in uv_sets], indices]
    data = b"".join(blob.tobytes() for blob in blobs)
    views, accessors, offset = [], [], 0
    for blob in blobs:
        views.append({"buffer": 0, "byteOffset": offset, "byteLength": blob.nbytes})
        is_index = blob.dtype == np.uint32
        accessor = {
            "bufferView": len(views) - 1,
            "componentType": 5125 if is_index else 5126,
            "count": len(blob),
            "type": "SCALAR" if is_index else ("VEC3" if blob.shape[1] == 3 else "VEC2"),
        }
        if not is_index:
            accessor["min"] = blob.min(axis=0).tolist()
            accessor["max"] = blob.max(axis=0).tolist()
        accessors.append(accessor)
        offset += blob.nbytes
    attributes = {"POSITION": 0, "NORMAL": 1}
    attributes.update({f"TEXCOORD_{i}": 2 + i for i in range(len(uv_sets))})
    document = {
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [
            {"name": mesh_name, "primitives": [{"attributes": attributes, "indices": len(blobs) - 1, "material": 0}]}
        ],
        "materials": [_material("csgo_environment.vfx")],
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"uri": "world.bin", "byteLength": len(data)}],
    }
    (directory / "world.bin").write_bytes(data)
    path = directory / "world.gltf"
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


class LightmapUvTests(unittest.TestCase):
    _UV = np.array([[0.1, 0.1], [0.3, 0.1], [0.1, 0.3]])

    def test_probe_lit_fragments_from_world_node(self):
        from extractor.cs2render.worldnodes import probe_lit_meshes

        self.assertEqual(probe_lit_meshes(_WORLD_NODE), {"n0_lr0_agg_merge_bricks_1_fragment2"})

    def test_probe_lit_mesh_has_no_lightmap(self):
        import tempfile
        from extractor.cs2render.gltf_world import GltfWorld

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            path = _write_world(Path(folder), [self._UV * 4, self._UV])
            (lit,) = GltfWorld(path).primitives()
            np.testing.assert_allclose(lit.lightmap_uv, self._UV, atol=1e-6)
            world = GltfWorld(path, frozenset({"agg_fragment2"}))
            (probe,) = world.primitives()
            self.assertIsNone(probe.lightmap_uv)
            np.testing.assert_allclose(probe.uv1, self._UV, atol=1e-6)
            del lit, world, probe

    def test_chart_layout_picks_lightmap_over_trailing_set(self):
        import tempfile
        from PIL import Image
        from extractor.cs2render.gltf_world import GltfWorld

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            charts = np.zeros((64, 64, 3), dtype=np.uint8)
            charts[:32, :32] = (255, 0, 0)
            charts[:32, 32:] = (0, 255, 0)
            (Path(folder) / "lightmaps").mkdir()
            Image.fromarray(charts).save(Path(folder) / "lightmaps" / "debug_chart_color.png")
            straddling = np.array([[0.2, 0.1], [0.9, 0.1], [0.2, 0.4]])
            path = _write_world(Path(folder), [self._UV * 4, self._UV, straddling])
            (primitive,) = GltfWorld(path).primitives()
            np.testing.assert_allclose(primitive.lightmap_uv, self._UV, atol=1e-6)
            np.testing.assert_allclose(primitive.uv1, straddling, atol=1e-6)
            del primitive


class GlassAndOverlayTests(unittest.TestCase):
    def test_animated_static_overlay_is_skipped(self):
        self.assertIsNone(M.classify(0, _material("csgo_static_overlay.vfx", {"F_TEXTURE_ANIMATION": 1})))
        self.assertIsNotNone(M.classify(0, _material("csgo_static_overlay.vfx")))

    def test_glass_uses_dust_texture_and_translucency_remap(self):
        material = _material("csgo_glass.vfx")
        vmat = material["extras"]["vmat"]
        vmat["TextureParams"] = {"g_tGlassTintColor": "tint.vtex", "g_tGlassDust": "dust.vtex"}
        vmat["VectorParams"] = {"g_flTranslucencyRemap": [0.07, 0.45, 0.0, 0.0]}
        layer = M.classify(0, material).layers[0]
        self.assertEqual(layer.color, "dust.vtex")
        self.assertEqual(layer.alpha_remap, (0.07, 0.45))

    def test_bake_color_remaps_opacity(self):
        from extractor.cs2render import textures as tx

        class Source:
            def load(self, name, size):
                image = np.ones((size, size, 4), dtype=np.float32)
                image[..., 3] = 0.5
                return image

        layer = M.LayerBake(kind="complex", color="dust.vtex", normal=None, alpha="blend", alpha_remap=(0.2, 0.6))
        np.testing.assert_allclose(tx.bake_color(layer, Source(), 2)[..., 3], 0.4, atol=1e-6)


class EntityLayoutTests(unittest.TestCase):
    def _world(self, folder: Path, name: str):
        import json
        from extractor.cs2render.gltf_world import GltfWorld, _SOURCE_FROM_GLTF, INCHES_PER_METER

        path = _write_world(folder, [LightmapUvTests._UV])
        document = json.loads(path.read_text(encoding="utf-8"))
        document["nodes"] = [{"name": f"{name}.mesh", "mesh": 0, "translation": [1.0, 2.0, 3.0]}]
        path.write_text(json.dumps(document), encoding="utf-8")
        origin = _SOURCE_FROM_GLTF @ np.array([1.0, 2.0, 3.0]) * INCHES_PER_METER
        return GltfWorld(path), " ".join(str(v) for v in origin)

    def test_mode_blockers_are_dropped_by_model_and_origin(self):
        import tempfile
        from extractor.cs2render.objects import layout

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            world, origin = self._world(Path(folder), "barricade")
            prop = {"classname": "prop_dynamic", "model": "models/barricade.vmdl", "origin": origin}
            blocker = {**prop, "targetname": "[PR#]props.2v2", "StartDisabled": True}
            self.assertEqual(layout(world, [blocker]).hidden_nodes, {0})
            self.assertEqual(layout(world, [{**prop, "StartDisabled": False}]).hidden_nodes, set())
            self.assertEqual(layout(world, [{**blocker, "origin": "0 0 0"}]).hidden_nodes, set())
            del world

    def test_doors_and_breakables_become_objects(self):
        import tempfile
        from extractor.cs2render.objects import layout

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            world, origin = self._world(Path(folder), "shutter_window_l_remainder")
            remainder = {
                "classname": "prop_dynamic", "model": "models/shutter_window_l_remainder.vmdl", "origin": origin,
                "angles": "0 90 0", "targetname": "[PR#]shutter.l.remainder", "StartDisabled": True,
            }
            result = layout(world, [remainder])
            self.assertEqual(result.hidden_nodes, set())
            self.assertEqual(result.node_objects, {0: 1})
            (obj,) = result.objects
            self.assertEqual((obj["kind"], obj["hidden"], obj["angles"]), ("breakable", True, [0.0, 90.0, 0.0]))
            lantern = {**remainder, "model": "models/lantern_01_glass.vmdl", "StartDisabled": False}
            self.assertEqual(layout(world, [lantern]).objects, [])
            door = {**remainder, "classname": "prop_door_rotating", "StartDisabled": False}
            self.assertEqual(layout(world, [door]).objects[0]["kind"], "door")
            del world


class BindPoseTests(unittest.TestCase):
    def _model(self, folder: Path, reference_rotation: list[float]) -> Path:
        import json

        # One bone bound at -90 degrees about glTF y, as Nuke's metal_door_001_br.
        half = np.sqrt(0.5)
        bind = np.array([[0.0, 0, -1, 0], [0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1]])
        inverse_bind = np.linalg.inv(bind).T.astype(np.float32).tobytes()
        joints = np.zeros((3, 4), dtype=np.uint8).tobytes()
        weights = np.tile(np.array([1.0, 0, 0, 0], dtype=np.float32), (3, 1)).tobytes()
        times = np.zeros(1, dtype=np.float32).tobytes()
        rotation = np.array(reference_rotation, dtype=np.float32).tobytes()
        blob = inverse_bind + joints + weights + times + rotation
        offsets = np.cumsum([0, 64, 12, 48, 4])
        (folder / "door.bin").write_bytes(blob)
        views = [{"buffer": 0, "byteOffset": int(o), "byteLength": n} for o, n in zip(offsets, (64, 12, 48, 4, 16))]
        document = {
            "scenes": [{"nodes": [0]}],
            "nodes": [
                {"name": "models\\door.vmdl_c", "children": [1]},
                {"name": "door_reference", "rotation": [0.0, -half, 0.0, half]},
                {"name": "models\\door.vmdl_c.door_body", "mesh": 0, "skin": 0},
            ],
            "skins": [{"joints": [1], "inverseBindMatrices": 0}],
            "meshes": [{"primitives": [{"attributes": {"JOINTS_0": 1, "WEIGHTS_0": 2}}]}],
            "animations": [
                {
                    "name": "ref",
                    "channels": [{"sampler": 0, "target": {"node": 1, "path": "rotation"}}],
                    "samplers": [{"input": 3, "output": 4}],
                }
            ],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": 1, "type": "MAT4"},
                {"bufferView": 1, "componentType": 5121, "count": 3, "type": "VEC4"},
                {"bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC4"},
                {"bufferView": 3, "componentType": 5126, "count": 1, "type": "SCALAR"},
                {"bufferView": 4, "componentType": 5126, "count": 1, "type": "VEC4"},
            ],
            "bufferViews": views,
            "buffers": [{"uri": "door.bin", "byteLength": len(blob)}],
        }
        path = folder / "door.gltf"
        path.write_text(json.dumps(document), encoding="utf-8")
        return path

    def test_reference_pose_differing_from_bind_pose_is_a_correction(self):
        import tempfile
        from extractor.cs2render.bindpose import corrections_from_gltf, mesh_key

        self.assertEqual(mesh_key("models\\props\\Door.vmdl_c.door_body"), "door.door_body")
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            corrections = corrections_from_gltf(self._model(Path(folder), [0.0, 0.0, 0.0, 1.0]))
            self.assertEqual(list(corrections), ["door.door_body"])
            # Inverse bind: the door's glTF +z (Source +x) swings to glTF +x (Source +y).
            np.testing.assert_allclose(corrections["door.door_body"] @ [0, 0, 1, 0], [1, 0, 0, 0], atol=1e-6)
            half = float(np.sqrt(0.5))
            self.assertEqual(corrections_from_gltf(self._model(Path(folder), [0.0, -half, 0.0, half])), {})


class LightmappedBlendAndDepthBiasTests(unittest.TestCase):
    def _blend_material(self, ints: dict, floats: dict | None = None, vectors: dict | None = None) -> dict:
        return {
            "name": "wall_blend",
            "extras": {
                "vmat": {
                    "Name": "materials/de_dust/hr_dust/hr_dust_blend_plaster.vmat",
                    "ShaderName": "csgo_lightmappedgeneric.vfx",
                    "IntParams": {"F_LAYERS": 1, **ints},
                    "FloatParams": floats or {},
                    "VectorParams": vectors or {},
                    "TextureParams": {
                        "g_tColor": "layer1.vtex",
                        "g_tLayer1NormalRoughness": "n1.vtex",
                        "g_tLayer2Color": "layer2.vtex",
                        "g_tLayer2NormalRoughness": "n2.vtex",
                        "g_tBlendModulation": "mod.vtex",
                    },
                }
            },
        }

    def test_fancy_blending_2_uses_green_mask_and_constant_softness(self):
        from extractor.cs2render.build import FLAG_MOD_SOFTNESS, FLAG_SIMPLE_BLEND, material_table

        spec = M.classify(
            0,
            self._blend_material(
                {"F_FANCY_BLENDING": 2, "F_TEXTURETRANSFORMS": 1},
                floats={"g_flBlendSoftness": 0.013},
                vectors={"g_vLayer2TexCoordScale": [2.0, 2.0, 0.0, 0.0]},
            ),
        )
        self.assertEqual(spec.family, M.BLEND)
        self.assertEqual((spec.layers[0].mask_alpha, spec.layers[1].mask_alpha), ("none", "blendmask.g"))
        self.assertAlmostEqual(spec.params["blendSoftness"], 0.013)
        self.assertTrue(spec.params["simpleBlend"])
        self.assertFalse(spec.params["modSoftness"])
        self.assertTrue(spec.params["constantSoftness"])
        self.assertEqual(spec.uv2_scale, (2.0, 2.0))
        assignment = {spec.layers[0].key: ("o512", 0), spec.layers[1].key: ("o512", 1)}
        flags = int(material_table([spec], assignment, {})[0, 0, 3])
        self.assertTrue(flags & FLAG_SIMPLE_BLEND)
        self.assertFalse(flags & FLAG_MOD_SOFTNESS)

    def test_fancy_blending_1_packs_per_pixel_softness_into_layer1_mask(self):
        from extractor.cs2render.build import FLAG_MOD_SOFTNESS, FLAG_SIMPLE_BLEND, material_table

        spec = M.classify(0, self._blend_material({"F_FANCY_BLENDING": 1}))
        self.assertEqual(spec.family, M.BLEND)
        self.assertEqual((spec.layers[0].mask_alpha, spec.layers[1].mask_alpha), ("blendmask.r", "blendmask.g"))
        self.assertEqual((spec.layers[0].blend_mask, spec.layers[1].blend_mask), ("mod.vtex", "mod.vtex"))
        self.assertTrue(spec.params["modSoftness"])
        assignment = {spec.layers[0].key: ("o512", 0), spec.layers[1].key: ("o512", 1)}
        flags = int(material_table([spec], assignment, {})[0, 0, 3])
        self.assertTrue(flags & FLAG_SIMPLE_BLEND)
        self.assertTrue(flags & FLAG_MOD_SOFTNESS)

    def test_depth_bias_alphatest_and_world_surface_skip_lod(self):
        from extractor.cs2render import geometry as geo

        mat = _material("csgo_vertexlitgeneric.vfx", {"F_ALPHA_TEST": 1, "F_DEPTH_BIAS": 1})
        spec = M.classify(0, mat)
        self.assertEqual(spec.family, M.ALPHATEST)
        self.assertTrue(spec.depth_bias)

        piece = geo.Piece(
            material=0,
            key=(M.ALPHATEST, False, "a128", "", True, False, 0),
            cell=(0, 0),
            positions=np.zeros((60, 3), dtype=np.float64),
            streams={},
            indices=np.arange(60, dtype=np.uint32),
            keep_exact=True,
        )
        self.assertIsNone(geo._simplified_indices(piece, error=4.0, attribute_scale=0.25, lock_border=False))

    def test_bake_mask_reads_green_and_alpha_blend_modulation_channels(self):
        import tempfile
        from PIL import Image
        from extractor.cs2render import textures as tx

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            mod = np.zeros((4, 4, 4), dtype=np.uint8)
            mod[..., 0] = 51   # 0.2
            mod[..., 1] = 153  # 0.6
            mod[..., 3] = 204  # 0.8
            Image.fromarray(mod, "RGBA").save(Path(folder) / "mod.png")
            source = tx.TextureSource(Path(folder))
            for role, expected in (("blendmask.r", 0.2), ("blendmask.g", 0.6), ("blendmask.a", 0.8)):
                layer = M.LayerBake(kind="complex", color=None, normal=None, blend_mask="mod.vtex", mask_alpha=role)
                mask = tx.bake_mask(layer, source, 4)
                np.testing.assert_allclose(mask[..., 3], expected, atol=1e-2)


class AncientEnvironmentTests(unittest.TestCase):
    def test_environment_layer3_wetness_facing_and_uv_scales(self):
        from extractor.cs2render import geometry as geo
        from extractor.cs2render.build import FLAG_LAYER_3, FLAG_WETNESS, material_table

        mat = {
            "name": "ancient_wall",
            "extras": {
                "vmat": {
                    "Name": "materials/de_ancient/wall.vmat",
                    "ShaderName": "csgo_environment_blend.vfx",
                    "IntParams": {
                        "F_ENABLE_LAYER_3": 1,
                        "F_WETNESS": 1,
                        "F_BLEND_BY_FACING_DIRECTION_3": 1,
                    },
                    "FloatParams": {
                        "g_flHeightMapScale3": 2.5,
                        "g_flBlendSoftness3": 0.02,
                        "g_flWetnessDarkeningStrength1": 1.5,
                        "g_fPuddleBlendSoftness": 0.2,
                        "g_fWetEdgeSpread": 0.1,
                        "g_flFacingDirectionMaskSpread3": 0.5,
                        "g_vFacingDirectionMaskFalloff3": 0.1,
                    },
                    "VectorParams": {
                        "g_vTexCoordScale2": [2.0, 3.0, 0.0, 0.0],
                        "g_vFacingDirection3": [0.0, 0.0, 1.0, 0.0],
                    },
                    "TextureParams": {
                        "g_tColor1": "c1.vtex",
                        "g_tColor2": "c2.vtex",
                        "g_tColor3": "c3.vtex",
                    },
                }
            },
        }
        spec = M.classify(0, mat)
        self.assertEqual(len(spec.layers), 3)
        self.assertEqual(spec.uv2_scale, (2.0, 3.0))
        assignment = {
            spec.layers[0].key: ("o512", 0),
            spec.layers[1].key: ("o512", 1),
            spec.layers[2].key: ("o512", 2),
        }
        table = material_table([spec], assignment, {})
        flags = int(table[0, 0, 3])
        self.assertTrue(flags & FLAG_WETNESS)
        self.assertTrue(flags & FLAG_LAYER_3)
        np.testing.assert_allclose(table[0, 6], [2.0, 2.5, 0.5, 0.02], atol=1e-5)
        np.testing.assert_allclose(table[0, 7], [1.5, 0.2, 0.1, 0.0], atol=1e-5)

        # Facing mask: with spread=0.5, falloff=0.1 -> range [0.4, 0.601], up=1.0, horizontal~0.5, down=0.0.
        normals = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float32)
        mask = geo._facing_mask(normals, spec.params["facing3"])
        self.assertAlmostEqual(float(mask[0]), 1.0, places=4)
        self.assertAlmostEqual(float(mask[1]), 0.5, places=2)
        self.assertAlmostEqual(float(mask[2]), 0.0, places=4)

    def test_shared_accessor_with_all_zero_primitive_lightmap_falls_back_to_probes(self):
        import json, tempfile
        from extractor.cs2render.gltf_world import GltfWorld

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            d = Path(folder)
            # 6 verts: verts 0..2 have valid lightmap UVs (so accessor max > 0), verts 3..5 have all-zero lightmap UVs.
            pos = np.zeros((6, 3), dtype=np.float32)
            nrm = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (6, 1))
            uv0 = np.zeros((6, 2), dtype=np.float32)
            lm = np.array([[0.2, 0.2], [0.4, 0.2], [0.2, 0.4], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]], dtype=np.float32)
            idx0 = np.array([0, 1, 2], dtype=np.uint16)
            idx1 = np.array([3, 4, 5], dtype=np.uint16)
            blob = pos.tobytes() + nrm.tobytes() + uv0.tobytes() + lm.tobytes() + idx0.tobytes() + idx1.tobytes()
            (d / "m.bin").write_bytes(blob)
            offs = np.cumsum([0, pos.nbytes, nrm.nbytes, uv0.nbytes, lm.nbytes, idx0.nbytes])
            lens = [pos.nbytes, nrm.nbytes, uv0.nbytes, lm.nbytes, idx0.nbytes, idx1.nbytes]
            doc = {
                "scenes": [{"nodes": [0]}],
                "nodes": [{"name": "agg", "mesh": 0}],
                "materials": [_material("csgo_environment.vfx")],
                "meshes": [{
                    "name": "agg",
                    "primitives": [
                        {"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2, "TEXCOORD_1": 3}, "indices": 4, "material": 0},
                        {"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2, "TEXCOORD_1": 3}, "indices": 5, "material": 0},
                    ],
                }],
                "accessors": [
                    {"bufferView": 0, "componentType": 5126, "count": 6, "type": "VEC3"},
                    {"bufferView": 1, "componentType": 5126, "count": 6, "type": "VEC3"},
                    {"bufferView": 2, "componentType": 5126, "count": 6, "type": "VEC2"},
                    {"bufferView": 3, "componentType": 5126, "count": 6, "type": "VEC2", "min": [0.0, 0.0], "max": [0.4, 0.4]},
                    {"bufferView": 4, "componentType": 5123, "count": 3, "type": "SCALAR"},
                    {"bufferView": 5, "componentType": 5123, "count": 3, "type": "SCALAR"},
                ],
                "bufferViews": [{"buffer": 0, "byteOffset": int(o), "byteLength": int(l)} for o, l in zip(offs, lens)],
                "buffers": [{"uri": "m.bin", "byteLength": len(blob)}],
            }
            path = d / "world.gltf"
            path.write_text(json.dumps(doc), encoding="utf-8")
            prims = list(GltfWorld(path).primitives())
            self.assertIsNotNone(prims[0].lightmap_uv)
            self.assertIsNone(prims[1].lightmap_uv)


