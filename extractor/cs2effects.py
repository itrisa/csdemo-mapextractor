"""Bake the CS2 effects package: game textures the web client's effects read that belong to no map, weapon,
sound or particle package.

Package layout (published as cs2/effects/<digest>/, marked by effects.json):

    effects.json                each file's source resource and shape
    textures/smoke_noise.rg8    the smoke volume's noise (smoke_volume.vmat's g_tSmokeNoiseTex), gzipped RG8,
                                x fastest then y then z

The noise is a 128³ BC5 volume texture. Source2Viewer exports it as one PNG per z slice; red and green are
the two noise channels the smoke shader reads.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
import re
import shutil
import struct
from typing import Any, Sequence

import numpy as np
from PIL import Image

from . import source2viewer


SMOKE_MATERIAL = "materials/dev/smoke_volume.vmat_c"
SMOKE_NOISE_PARAMETER = "g_tSmokeNoiseTex"
SMOKE_NOISE_FILE = "textures/smoke_noise.rg8"
MARKER = "effects.json"
SMKN_MAGIC = b"SMKN"
SMKN_VERSION = 1


def smoke_noise_texture(material_data: str) -> str:
    """The noise texture (`materials/...vtex`) a smoke_volume material's DATA block binds to g_tSmokeNoiseTex."""
    match = re.search(
        rf'm_name\s*=\s*"{SMOKE_NOISE_PARAMETER}"\s*m_pValue\s*=\s*resource:"([^"]+\.vtex)"', material_data
    )
    if match is None:
        raise RuntimeError(f"{SMOKE_MATERIAL} binds no {SMOKE_NOISE_PARAMETER}")
    return match.group(1)


def slice_paths(export_dir: Path, texture: str) -> list[Path]:
    """The exported z slices of a volume texture, in z order; every slice from 0 up must be present."""
    stem = Path(texture).stem
    if "_z0000" not in stem:
        raise RuntimeError(f"{texture} is not named like a volume texture's first slice")
    pattern = re.compile(re.escape(stem).replace("_z0000", r"_z(\d{4})") + r"\.png")
    folder = export_dir / Path(texture).parent
    slices = {int(m.group(1)): path for path in folder.glob("*.png") if (m := pattern.fullmatch(path.name))}
    if not slices or sorted(slices) != list(range(len(slices))):
        raise RuntimeError(f"Source2Viewer exported slices {sorted(slices)} of {texture}")
    return [slices[z] for z in range(len(slices))]


def pack_rg_volume(slices: Sequence[Image.Image]) -> bytes:
    """Red and green of a cube of square slices as interleaved bytes, x fastest, then y, then z."""
    edge = len(slices)
    volume = bytearray(edge**3 * 2)
    for z, image in enumerate(slices):
        if image.size != (edge, edge):
            raise RuntimeError(f"slice {z} is {image.size[0]}x{image.size[1]}, expected {edge}x{edge}")
        rgba = image.convert("RGBA").tobytes()
        offset = z * edge * edge * 2
        volume[offset : offset + edge * edge * 2 : 2] = rgba[0::4]
        volume[offset + 1 : offset + edge * edge * 2 : 2] = rgba[1::4]
    return bytes(volume)


def encode_rg_volume_delta(volume: bytes, edge: int) -> bytes:
    """Losslessly delta-encodes an interleaved RG8 cube into planar 3D-average residuals (SMKN v1)."""
    if len(volume) != edge**3 * 2:
        raise RuntimeError(f"unexpected RG8 volume length {len(volume)} for edge {edge}")
    arr = np.frombuffer(volume, dtype=np.uint8).reshape(edge, edge, edge, 2)
    out = bytearray(struct.pack("<4sHH", SMKN_MAGIC, SMKN_VERSION, edge))
    for channel in (0, 1):
        plane = arr[..., channel].astype(np.int16)
        left = np.roll(plane, 1, axis=2)
        left[:, :, 0] = 0
        up = np.roll(plane, 1, axis=1)
        up[:, 0, :] = 0
        back = np.roll(plane, 1, axis=0)
        back[0, :, :] = 0
        pred = (left + up + back) // 3
        out.extend(((plane - pred) & 0xFF).astype(np.uint8).tobytes())
    return bytes(out)


def decode_rg_volume_delta(data: bytes) -> tuple[bytes, int]:
    """Reconstructs an interleaved RG8 cube from SMKN v1 bytes."""
    if len(data) < 8 or data[:4] != SMKN_MAGIC:
        raise RuntimeError("not an SMKN volume")
    version, edge = struct.unpack_from("<HH", data, 4)
    if version != SMKN_VERSION:
        raise RuntimeError(f"unsupported SMKN version {version}")
    plane_len = edge**3
    if len(data) != 8 + plane_len * 2:
        raise RuntimeError(f"truncated SMKN volume: got {len(data)} bytes for edge {edge}")
    out = np.empty((edge, edge, edge, 2), dtype=np.uint8)
    for channel in (0, 1):
        res = np.frombuffer(data, dtype=np.uint8, count=plane_len, offset=8 + channel * plane_len).reshape(edge, edge, edge)
        plane = np.zeros((edge, edge, edge), dtype=np.int16)
        for z in range(edge):
            for y in range(edge):
                for x in range(edge):
                    left = int(plane[z, y, x - 1]) if x > 0 else 0
                    up = int(plane[z, y - 1, x]) if y > 0 else 0
                    back = int(plane[z - 1, y, x]) if z > 0 else 0
                    plane[z, y, x] = (int(res[z, y, x]) + (left + up + back) // 3) & 0xFF
        out[..., channel] = plane.astype(np.uint8)
    return out.tobytes(), edge


def build(executable: Path, cs2_dir: Path, output_dir: Path, work_dir: Path) -> dict[str, Any]:
    vpk = cs2_dir / "game" / "csgo" / "pak01_dir.vpk"
    if not vpk.is_file():
        raise FileNotFoundError(f"{vpk} not found")
    texture = smoke_noise_texture(source2viewer.extract_resource_block(executable, vpk, SMOKE_MATERIAL))
    export_dir = work_dir / "smoke_noise"
    shutil.rmtree(export_dir, ignore_errors=True)
    source2viewer.export_resource(executable, vpk, texture + "_c", export_dir)
    paths = slice_paths(export_dir, texture)
    slices = []
    for path in paths:
        with Image.open(path) as image:
            slices.append(image.copy())
    volume = pack_rg_volume(slices)
    edge = len(slices)
    encoded = encode_rg_volume_delta(volume, edge)

    shutil.rmtree(output_dir, ignore_errors=True)
    noise = output_dir / SMOKE_NOISE_FILE
    noise.parent.mkdir(parents=True)
    # no timestamp in the gzip header, so an unchanged texture keeps the package digest
    noise.write_bytes(gzip.compress(encoded, compresslevel=9, mtime=0))
    manifest = {
        "format": "csdemo-cs2-effects-v1",
        "files": {
            SMOKE_NOISE_FILE: {
                "source": texture,
                "size": [edge, edge, edge],
                "channels": "rg8",
                "encoding": "smkn-v1+gzip",
            },
        },
    }
    (output_dir / MARKER).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {"texture": texture, "edge": edge, "bytes": noise.stat().st_size}
