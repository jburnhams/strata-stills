"""HEIC as an input (iPhone photos): decoded upright, in sRGB, with its EXIF kept; a JPEG of the same name wins."""

import struct
import subprocess
import sys

import numpy as np
import pytest

from stratastills import browser, export, images, ingest, meta, nsfw

# Encoded in a child process: libheif's x265 encoder lowers the priority of the threads it starts, and on macOS that is the whole process's (see
# strata_python.testing.tiny_picture, which cannot set a profile, EXIF or bit depth).
ENCODE = """
import sys
import numpy as np
import pillow_heif
from PIL import Image

path, profile, bits, orientation = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
pillow_heif.register_heif_opener()
a = np.zeros((48, 64, 3), np.uint8)
a[:] = (200, 60, 60)
a[:, 32:] = (60, 60, 200)
exif = Image.Exif()
exif[271], exif[272] = "Apple", "iPhone test"
exif.get_ifd(0x8769)[36867] = "2024:05:06 07:08:09"
exif[0x0112] = orientation
extra = {"exif": exif.tobytes()}
if profile:
    extra["icc_profile"] = open(profile, "rb").read()
if bits == 8:
    Image.fromarray(a).save(path, quality=95, **extra)
else:
    pillow_heif.options.SAVE_HDR_TO_12_BIT = False
    f = pillow_heif.from_bytes(mode="RGB;16", size=(64, 48), data=(a.astype(np.uint16) * 257).tobytes())
    f.save(path, quality=95, **extra)
"""


def heic(path, profile=None, bits=8, orientation=1):
    args = [sys.executable, "-c", ENCODE, str(path), str(profile or ""), str(bits), str(orientation)]
    subprocess.run(args, check=True, capture_output=True)
    return str(path)


def p3_profile(path):
    """A minimal matrix ICC profile with the Display P3 primaries (adapted to D50) and a 2.2 gamma."""

    def xyz(x, y, z):
        return b"XYZ \0\0\0\0" + struct.pack(">3i", *(round(v * 65536) for v in (x, y, z)))

    curve = b"curv\0\0\0\0" + struct.pack(">IH", 1, round(2.2 * 256)) + b"\0\0"
    desc = b"desc\0\0\0\0" + struct.pack(">I", 3) + b"P3\0" + bytes(78)
    tags = [(b"desc", desc), (b"wtpt", xyz(0.9642, 1.0, 0.8249)), (b"rXYZ", xyz(0.5151, 0.2412, -0.0011))]
    tags += [(b"gXYZ", xyz(0.2920, 0.6922, 0.0419)), (b"bXYZ", xyz(0.1571, 0.0666, 0.7841))]
    tags += [(b"rTRC", curve), (b"gTRC", curve), (b"bTRC", curve)]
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
    path.write_bytes(bytes(head) + struct.pack(">I", len(tags)) + table + body)
    return path


def left_pixel(bgr):
    return bgr[bgr.shape[0] // 2, bgr.shape[1] // 4][::-1].astype(int)  # RGB


@pytest.mark.parametrize("bits", [8, 10])
def test_decodes_to_8_bit(tmp_path, bits):
    im = images.load(heic(tmp_path / "a.heic", bits=bits), 2048)
    assert im.shape == (48, 64, 3) and im.dtype == np.uint8
    assert np.abs(left_pixel(im) - (200, 60, 60)).max() <= 6


def test_orientation_is_applied_once(tmp_path):
    im = images.load(heic(tmp_path / "a.heic", orientation=6), 2048)
    assert im.shape[:2] == (64, 48)
    assert im[5, 24, 2] > 150 and im[-5, 24, 0] > 150  # the left half (red) is now at the top


def test_display_p3_becomes_srgb(tmp_path):
    p = heic(tmp_path / "a.heic", profile=p3_profile(tmp_path / "p3.icc"))
    r, g, b = left_pixel(images.load(p, 2048))
    assert r > 208 and g < 58  # the same colour needs a stronger red in the smaller sRGB space
    assert browser.cached(p, "picture", 320)


def test_exif_is_read_and_carried(tmp_path):
    p = heic(tmp_path / "a.heic")
    info = meta.photo_info(p)
    assert info["camera"] == "Apple iPhone test" and info["taken"].year == 2024
    assert b"iPhone test" in export._exif_of(dict(variants=[dict(kind="jpeg", ext=".heic", path=p)]))


@pytest.mark.parametrize("names", [("a.HEIC", "a.jpg"), ("a.JPG", "a.heic"), ("a.heic", "a.png")])
def test_another_picture_of_the_same_name_wins(tmp_path, names):
    for n in names:
        (tmp_path / n).write_bytes(b"x")
    (shot,) = ingest.scan(str(tmp_path), filter=False)
    assert not shot.jpeg.lower().endswith(".heic")


def test_live_photo_is_a_still_and_raw_pairs(tmp_path):
    for n in ("IMG_1.HEIC", "IMG_1.MOV", "IMG_2.HEIC", "IMG_2.DNG"):
        (tmp_path / n).write_bytes(b"x")
    a, b = ingest.scan(str(tmp_path), filter=False)
    assert a.kind == "still" and a.jpeg.endswith(".HEIC")
    assert b.raw.endswith(".DNG") and b.jpeg.endswith(".HEIC")


def test_the_nudity_command_looks_at_heic(tmp_path, monkeypatch, capsys):
    heic(tmp_path / "a.heic")
    monkeypatch.setattr(nsfw, "_detector", lambda bgr: [])
    assert nsfw.main([str(tmp_path)]) == 0
    assert "1 " in capsys.readouterr().out.splitlines()[-1]


def test_a_turned_p3_picture_is_both_upright_and_converted(tmp_path):
    p = heic(tmp_path / "a.heic", profile=p3_profile(tmp_path / "p3.icc"), orientation=6)
    im = images.load(p, 2048)
    assert im.shape[:2] == (64, 48)
    r, g, b = im[5, 24][::-1].astype(int)
    assert r > 208 and g < 58
