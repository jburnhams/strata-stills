"""A JPEG tagged with a wider space than sRGB is read in sRGB, and what was cached from it before is made again; anything else keeps its keys."""

import struct

import numpy as np
import tifffile
from PIL import Image, ImageCms

from stratastills import browser, images

P3 = ((0.5151, 0.2412, -0.0011), (0.2920, 0.6922, 0.0419), (0.1571, 0.0666, 0.7841))  # D50-adapted colorants


def srgb_curve(v: float) -> float:
    return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4


def profile(colorants: tuple[tuple[float, float, float], ...], gamma: float | None = None) -> bytes:
    """A minimal matrix ICC profile: the given primaries, with a plain gamma or (None) sRGB's curve as a table."""

    def xyz(x: float, y: float, z: float) -> bytes:
        return b"XYZ \0\0\0\0" + struct.pack(">3i", *(round(v * 65536) for v in (x, y, z)))

    if gamma:
        curve = b"curv\0\0\0\0" + struct.pack(">IH", 1, round(gamma * 256))
    else:
        curve = b"curv\0\0\0\0" + struct.pack(
            ">I1024H", 1024, *(round(srgb_curve(i / 1023) * 65535) for i in range(1024))
        )
    desc = b"desc\0\0\0\0" + struct.pack(">I", 3) + b"XY\0" + bytes(78)
    tags = [(b"desc", desc), (b"wtpt", xyz(0.9642, 1.0, 0.8249))]
    tags += [(n, xyz(*c)) for n, c in zip((b"rXYZ", b"gXYZ", b"bXYZ"), colorants, strict=True)]
    tags += [(n, curve) for n in (b"rTRC", b"gTRC", b"bTRC")]
    offset, table, body = 128 + 4 + 12 * len(tags), b"", b""
    for name, data in tags:
        data += bytes(-len(data) % 4)
        table += name + struct.pack(">II", offset + len(body), len(data))
        body += data
    head = bytearray(128)
    head[0:4] = struct.pack(">I", offset + len(body))
    head[8:12] = struct.pack(">I", 0x02400000)
    head[12:24] = b"mntrRGB XYZ "
    head[36:40] = b"acsp"
    head[68:80] = struct.pack(">3i", 63190, 65536, 54061)
    return bytes(head) + struct.pack(">I", len(tags)) + table + body


def _jpeg(path, profile=None):
    Image.new("RGB", (32, 24), (200, 60, 60)).save(path, quality=95, **({"icc_profile": profile} if profile else {}))
    return str(path)


def test_untagged_and_srgb_pictures_keep_their_keys(tmp_path):
    srgb = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    for path in (_jpeg(tmp_path / "a.jpg"), _jpeg(tmp_path / "b.jpg", srgb), str(tmp_path / "missing.jpg")):
        assert images.colour_key(path) == []


def test_a_wide_picture_is_converted_and_keyed_apart(tmp_path, monkeypatch):
    from strata_python import images as shared

    path = _jpeg(tmp_path / "a.jpg", b"a profile")
    monkeypatch.setattr(shared, "to_srgb", lambda im: im.copy() if im.info.get("icc_profile") else im)
    images._wide.cache_clear()
    assert images.colour_key(path) == ["srgb"]
    images._wide.cache_clear()


def test_a_real_display_p3_jpeg_comes_out_in_srgb(tmp_path):
    """Nothing mocked: a P3 red is a redder sRGB red, in the loaded picture and in the Browser's thumbnail."""
    path = _jpeg(tmp_path / "p.jpg", profile(P3))
    plain = _jpeg(tmp_path / "s.jpg")
    images._wide.cache_clear()
    assert images.colour_key(path) == ["srgb"]
    for read in (
        lambda p: images.load(p, 32),
        lambda p: images.cv2.imdecode(
            np.frombuffer(browser._make(p, "picture", 32), np.uint8), images.cv2.IMREAD_COLOR
        ),
    ):
        wide, narrow = read(path)[12, 16].astype(int), read(plain)[12, 16].astype(int)
        assert wide[2] > narrow[2] + 8 and wide[1] < narrow[1] - 8  # BGR


def test_a_16_bit_p3_tiff_comes_out_in_srgb(tmp_path):
    a = np.full((24, 32, 3), (200 * 257, 60 * 257, 60 * 257), np.uint16)
    icc = profile(P3)
    path = str(tmp_path / "p.tif")
    tifffile.imwrite(path, a, photometric="rgb", extratags=[(34675, 7, len(icc), icc, True)])
    got = images.load(path, 32)[12, 16].astype(int)
    assert got[2] > 208 and got[1] < 52


def test_a_16_bit_tiff_is_keyed_by_its_profile(tmp_path):
    a = np.full((24, 32, 3), 1000, np.uint16)
    srgb = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    for name, icc, want in (("p3", profile(P3), ["srgb"]), ("srgb", srgb, []), ("none", None, [])):
        path = str(tmp_path / f"{name}.tif")
        tags = [(34675, 7, len(icc), icc, True)] if icc else []
        tifffile.imwrite(path, a, photometric="rgb", extratags=tags)
        assert images.colour_key(path) == want, name
