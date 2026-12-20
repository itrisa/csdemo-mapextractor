from pathlib import Path
import tempfile
import unittest

from PIL import Image

from csdemo_mapextractor import cs2effects as E


MATERIAL_DATA = """
		{
			m_name = "g_flNoiseSpeed"
			m_flValue = 1.500000
		},
		{
			m_name = "g_tSmokeNoiseTex"
			m_pValue = resource:"materials/dev/noise/worley_perlin_z0000_tga_37c9ebc1.vtex"
		},
"""


class Cs2EffectsTests(unittest.TestCase):
    def test_finds_the_noise_the_smoke_material_binds(self):
        self.assertEqual(E.smoke_noise_texture(MATERIAL_DATA), "materials/dev/noise/worley_perlin_z0000_tga_37c9ebc1.vtex")
        with self.assertRaises(RuntimeError):
            E.smoke_noise_texture(MATERIAL_DATA.replace("g_tSmokeNoiseTex", "g_tOther"))

    def test_orders_slices_by_z_and_requires_every_slice(self):
        texture = "materials/dev/noise/worley_perlin_z0000_tga_37c9ebc1.vtex"
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary) / "materials" / "dev" / "noise"
            folder.mkdir(parents=True)
            for z in (2, 0, 1):
                (folder / f"worley_perlin_z{z:04d}_tga_37c9ebc1.png").write_bytes(b"")
            (folder / "worley_perlin_z0000_tga_638fe09a.png").write_bytes(b"")  # another texture's slice
            self.assertEqual([p.name[15:19] for p in E.slice_paths(Path(temporary), texture)], ["0000", "0001", "0002"])
            (folder / "worley_perlin_z0001_tga_37c9ebc1.png").unlink()
            with self.assertRaises(RuntimeError):
                E.slice_paths(Path(temporary), texture)

    def test_packs_red_and_green_x_fastest_then_y_then_z(self):
        edge = 2
        slices = []
        for z in range(edge):
            image = Image.new("RGBA", (edge, edge))
            for y in range(edge):
                for x in range(edge):
                    image.putpixel((x, y), (x + 10 * y + 100 * z, 200 + x, 7, 255))
            slices.append(image)
        volume = E.pack_rg_volume(slices)
        self.assertEqual(len(volume), edge**3 * 2)
        for z in range(edge):
            for y in range(edge):
                for x in range(edge):
                    offset = (x + edge * (y + edge * z)) * 2
                    self.assertEqual(tuple(volume[offset : offset + 2]), (x + 10 * y + 100 * z, 200 + x))
        with self.assertRaises(RuntimeError):
            E.pack_rg_volume([Image.new("RGB", (2, 2)), Image.new("RGB", (2, 3))])

    def test_smkn_delta_round_trips_bit_identically(self):
        edge = 4
        raw = bytes((i * 37 + 13) & 0xFF for i in range(edge**3 * 2))
        encoded = E.encode_rg_volume_delta(raw, edge)
        self.assertEqual(encoded[:4], b"SMKN")
        decoded, decoded_edge = E.decode_rg_volume_delta(encoded)
        self.assertEqual(decoded_edge, edge)
        self.assertEqual(decoded, raw)


if __name__ == "__main__":
    unittest.main()
