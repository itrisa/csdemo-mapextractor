"""Compacts a cs2particles package by converting non-HDR CTEX sheets (DXT1, DXT5, BC4, RGBA8, and BC7 when
`texture2ddecoder` is installed) into full-resolution WebP-packed WTEX files.

HDR BC6H sheets and any format without an available decoder are copied unchanged so the resulting package is
always 100% complete and valid.
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import shutil
import struct
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .cs2render import textures as tx

CTEX_MAGIC = b"CTEX"
CTEX_BC1_SRGB = 1
CTEX_BC7_SRGB = 2
CTEX_BC7_LINEAR = 3
CTEX_BC5 = 4
CTEX_BC4 = 5
CTEX_BC6H = 6
CTEX_BC1_LINEAR = 7
CTEX_BC3_SRGB = 8
CTEX_RGBA8_SRGB = 10


def _decode_bc1_rgb(blocks: np.ndarray, *, punchthrough_alpha: bool) -> np.ndarray:
    """Decodes (bh, bw, 8) BC1 blocks into (bh*4, bw*4, 4) uint8 RGBA."""
    bh, bw, _ = blocks.shape
    c0 = blocks[..., 0].astype(np.uint16) | (blocks[..., 1].astype(np.uint16) << 8)
    c1 = blocks[..., 2].astype(np.uint16) | (blocks[..., 3].astype(np.uint16) << 8)
    r0 = ((c0 >> 11) & 31) * 255 // 31
    g0 = ((c0 >> 5) & 63) * 255 // 63
    b0 = (c0 & 31) * 255 // 31
    r1 = ((c1 >> 11) & 31) * 255 // 31
    g1 = ((c1 >> 5) & 63) * 255 // 63
    b1 = (c1 & 31) * 255 // 31

    pal = np.zeros((bh, bw, 4, 4), dtype=np.uint8)
    pal[..., 0, 0], pal[..., 0, 1], pal[..., 0, 2], pal[..., 0, 3] = r0, g0, b0, 255
    pal[..., 1, 0], pal[..., 1, 1], pal[..., 1, 2], pal[..., 1, 3] = r1, g1, b1, 255
    gt = c0 > c1
    use_four = gt | (not punchthrough_alpha)
    pal[..., 2, 0] = np.where(use_four, (2 * r0 + r1) // 3, (r0 + r1) // 2)
    pal[..., 2, 1] = np.where(use_four, (2 * g0 + g1) // 3, (g0 + g1) // 2)
    pal[..., 2, 2] = np.where(use_four, (2 * b0 + b1) // 3, (b0 + b1) // 2)
    pal[..., 2, 3] = 255
    pal[..., 3, 0] = np.where(use_four, (r0 + 2 * r1) // 3, 0)
    pal[..., 3, 1] = np.where(use_four, (g0 + 2 * g1) // 3, 0)
    pal[..., 3, 2] = np.where(use_four, (b0 + 2 * b1) // 3, 0)
    pal[..., 3, 3] = np.where(use_four, 255, 0)

    bits = (
        blocks[..., 4].astype(np.uint32)
        | (blocks[..., 5].astype(np.uint32) << 8)
        | (blocks[..., 6].astype(np.uint32) << 16)
        | (blocks[..., 7].astype(np.uint32) << 24)
    )
    out = np.empty((bh, 4, bw, 4, 4), dtype=np.uint8)
    for py in range(4):
        for px in range(4):
            idx = (bits >> ((py * 4 + px) * 2)) & 3
            out[:, py, :, px, :] = np.take_along_axis(pal, idx[..., None, None], axis=2)[..., 0, :]
    return out.reshape(bh * 4, bw * 4, 4)


def _decode_bc4_plane(blocks: np.ndarray) -> np.ndarray:
    """Decodes (bh, bw, 8) BC4/BC3-alpha blocks into (bh*4, bw*4) uint8."""
    bh, bw, _ = blocks.shape
    a0 = blocks[..., 0].astype(np.uint16)
    a1 = blocks[..., 1].astype(np.uint16)
    gt = a0 > a1
    pal = np.zeros((bh, bw, 8), dtype=np.uint8)
    pal[..., 0] = a0
    pal[..., 1] = a1
    for k in range(1, 7):
        pal[..., 1 + k] = np.where(
            gt,
            ((7 - k) * a0 + k * a1) // 7,
            ((5 - k) * a0 + k * a1) // 5 if k <= 4 else (0 if k == 5 else 255),
        )
    bits = np.zeros((bh, bw), dtype=np.uint64)
    for byte_i in range(6):
        bits |= blocks[..., 2 + byte_i].astype(np.uint64) << (byte_i * 8)
    out = np.empty((bh, 4, bw, 4), dtype=np.uint8)
    for py in range(4):
        for px in range(4):
            idx = ((bits >> np.uint64((py * 4 + px) * 3)) & np.uint64(7)).astype(np.intp)
            out[:, py, :, px] = np.take_along_axis(pal, idx[..., None], axis=2)[..., 0]
    return out.reshape(bh * 4, bw * 4)


def decode_ctex_mip0(raw: bytes) -> tuple[int, int, int, int, np.ndarray] | None:
    """Returns `(ctex_fmt, w, h, mips, rgba_u8)` for mip0, or None when the format cannot be decoded locally."""
    if len(raw) < 28 or raw[:4] != CTEX_MAGIC:
        return None
    ver, fmt, w, h, layers, mips = struct.unpack_from("<6I", raw, 4)
    if ver != 1 or layers != 1:
        return None
    mip0_size = struct.unpack_from("<I", raw, 28)[0]
    off = 28 + 4 * mips
    mip0 = raw[off : off + mip0_size]
    bw, bh = max(1, (w + 3) // 4), max(1, (h + 3) // 4)

    if fmt in (CTEX_BC1_SRGB, CTEX_BC1_LINEAR):
        rgba = _decode_bc1_rgb(np.frombuffer(mip0, dtype=np.uint8).reshape(bh, bw, 8), punchthrough_alpha=True)
        return fmt, w, h, mips, rgba[:h, :w]
    if fmt == CTEX_BC3_SRGB:
        b = np.frombuffer(mip0, dtype=np.uint8).reshape(bh, bw, 16)
        alpha = _decode_bc4_plane(b[..., :8])
        rgba = _decode_bc1_rgb(b[..., 8:], punchthrough_alpha=False)
        rgba[..., 3] = alpha
        return fmt, w, h, mips, rgba[:h, :w]
    if fmt == CTEX_BC4:
        plane = _decode_bc4_plane(np.frombuffer(mip0, dtype=np.uint8).reshape(bh, bw, 8))[:h, :w]
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        rgba[..., 0] = rgba[..., 1] = rgba[..., 2] = plane
        rgba[..., 3] = 255
        return fmt, w, h, mips, rgba
    if fmt == CTEX_RGBA8_SRGB:
        rgba = np.frombuffer(mip0, dtype=np.uint8).reshape(h, w, 4).copy()
        return fmt, w, h, mips, rgba
    if fmt in (CTEX_BC7_SRGB, CTEX_BC7_LINEAR):
        try:
            import texture2ddecoder  # type: ignore[import-not-found]
        except ImportError:
            return None
        decoded = texture2ddecoder.decode_bc7(mip0, bw * 4, bh * 4)
        bgra = np.frombuffer(decoded, dtype=np.uint8).reshape(bh * 4, bw * 4, 4)
        rgba = bgra[:h, :w, [2, 1, 0, 3]].copy()
        return fmt, w, h, mips, rgba
    return None


def _target_wtex_format(ctex_fmt: int) -> str:
    if ctex_fmt == CTEX_BC4:
        return tx.FORMAT_BC4
    if ctex_fmt in (CTEX_BC1_LINEAR, CTEX_BC7_LINEAR):
        return tx.FORMAT_BC7
    if ctex_fmt == CTEX_RGBA8_SRGB:
        return tx.FORMAT_BC7_SRGB
    return tx.FORMAT_BC7_SRGB


def compact_particles(src_dir: Path, dst_dir: Path, *, quality: int = 85, alpha_quality: int = 80) -> dict[str, Any]:
    """Converts a cs2particles directory into `dst_dir`, replacing decodable CTEX textures with WTEX."""
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True)

    # Copy top-level JSON / non-texture files verbatim.
    for path in sorted(src_dir.iterdir()):
        if path.is_file() and path.name != "textures.json":
            shutil.copy2(path, dst_dir / path.name)

    raw_index = (src_dir / "textures.json").read_bytes()
    was_gz = raw_index[:2] == b"\x1f\x8b"
    index: dict[str, Any] = json.loads(gzip.decompress(raw_index) if was_gz else raw_index)

    src_tex_dir = src_dir / "textures"
    dst_tex_dir = dst_dir / "textures"
    dst_tex_dir.mkdir(parents=True, exist_ok=True)

    converted = 0
    kept = 0
    before_bytes = 0
    after_bytes = 0
    file_map: dict[str, str] = {}

    for info in index.values():
        old_name = info["file"]
        if old_name in file_map:
            info["file"] = file_map[old_name]
            continue
        src_path = src_tex_dir / old_name
        disk_bytes = src_path.read_bytes()
        before_bytes += len(disk_bytes)
        inflated = gzip.decompress(disk_bytes) if disk_bytes[:2] == b"\x1f\x8b" else disk_bytes
        decoded = decode_ctex_mip0(inflated)
        if decoded is None:
            dst_path = dst_tex_dir / old_name
            dst_path.write_bytes(disk_bytes)
            after_bytes += len(disk_bytes)
            file_map[old_name] = old_name
            kept += 1
            continue

        fmt, w, h, mips, rgba = decoded
        buf = io.BytesIO()
        if fmt == CTEX_BC4:
            Image.fromarray(rgba[..., :3], "RGB").save(buf, format="WEBP", quality=quality, method=4)
        else:
            Image.fromarray(rgba, "RGBA").save(
                buf, format="WEBP", quality=quality, alpha_quality=alpha_quality, method=4
            )
        new_name = old_name[:-5] + ".wtex" if old_name.endswith(".ctex") else old_name + ".wtex"
        out_path = dst_tex_dir / new_name
        written = tx.write_wtex_single(out_path, _target_wtex_format(fmt), w, h, buf.getvalue(), mips=mips > 1)
        after_bytes += written
        file_map[old_name] = new_name
        info["file"] = new_name
        converted += 1

    index_bytes = (json.dumps(index, separators=(",", ":"), sort_keys=True) + "\n").encode("utf-8")
    (dst_dir / "textures.json").write_bytes(gzip.compress(index_bytes, compresslevel=9, mtime=0) if was_gz else index_bytes)
    return {
        "converted": converted,
        "kept": kept,
        "beforeBytes": before_bytes,
        "afterBytes": after_bytes,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compact cs2particles CTEX textures into WebP-packed WTEX.")
    parser.add_argument("src", type=Path, help="Input cs2particles package directory")
    parser.add_argument("dst", type=Path, help="Output compacted cs2particles package directory")
    parser.add_argument("--quality", type=int, default=85)
    parser.add_argument("--alpha-quality", type=int, default=80)
    args = parser.parse_args(argv)
    report = compact_particles(args.src, args.dst, quality=args.quality, alpha_quality=args.alpha_quality)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
