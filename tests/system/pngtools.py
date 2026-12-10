"""Minimal PNG reading and image comparison, using only the standard library.

The renderer writes 8-bit RGBA PNGs with no scanline filtering, so a reader for
exactly that format is enough and keeps the suite free of dependencies.
"""

import struct
import zlib
from dataclasses import dataclass


@dataclass
class Image:
    width: int
    height: int
    pixels: bytes  # RGBA, row by row

    def pixel(self, x, y):
        i = (y * self.width + x) * 4
        return tuple(self.pixels[i:i + 4])


def read_png(path):
    with open(path, "rb") as f:
        data = f.read()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"{path} is not a PNG file")

    pos, width, height, idat = 8, None, None, b""
    while pos < len(data):
        length, kind = struct.unpack(">I4s", data[pos:pos + 8])
        body = data[pos + 8:pos + 8 + length]
        crc = struct.unpack(">I", data[pos + 8 + length:pos + 12 + length])[0]
        if zlib.crc32(kind + body) != crc:
            raise ValueError(f"{path}: bad CRC in {kind.decode()} chunk")
        if kind == b"IHDR":
            width, height, depth, color, _, _, interlace = struct.unpack(">IIBBBBB", body)
            if (depth, color, interlace) != (8, 6, 0):
                raise ValueError(f"{path}: expected 8-bit RGBA without interlacing")
        elif kind == b"IDAT":
            idat += body
        elif kind == b"IEND":
            break
        pos += 12 + length

    raw = zlib.decompress(idat)
    stride = width * 4
    if len(raw) != height * (stride + 1):
        raise ValueError(f"{path}: image data has the wrong size")
    rows = []
    for y in range(height):
        start = y * (stride + 1)
        if raw[start] != 0:
            raise ValueError(f"{path}: unsupported scanline filter {raw[start]}")
        rows.append(raw[start + 1:start + 1 + stride])
    return Image(width, height, b"".join(rows))


def diff(a, b, threshold=2):
    """Returns the fraction of pixels where any channel differs by more than `threshold`."""
    if (a.width, a.height) != (b.width, b.height):
        raise ValueError("images have different sizes")
    bad = 0
    pa, pb = a.pixels, b.pixels
    for i in range(0, len(pa), 4):
        if (abs(pa[i] - pb[i]) > threshold or abs(pa[i + 1] - pb[i + 1]) > threshold
                or abs(pa[i + 2] - pb[i + 2]) > threshold):
            bad += 1
    return bad / (a.width * a.height)
