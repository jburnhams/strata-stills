"""stratastills: turns raw(ish) drone and camera stills into finished, levelled, framed and labelled pictures, automatically."""

import pillow_heif

# Every place that opens a picture uses Pillow, worker processes included: registering here teaches all of them HEIC and HEIF (iPhones).
pillow_heif.register_heif_opener()  # pyright: ignore[reportUnknownMemberType]

__version__ = "0.1.0"
