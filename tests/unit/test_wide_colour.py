"""A JPEG tagged with a wider space than sRGB is read in sRGB, and what was cached from it before is made again; anything else keeps its keys."""

from PIL import Image, ImageCms

from stratastills import images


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
