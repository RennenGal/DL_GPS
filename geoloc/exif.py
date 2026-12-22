"""Read GPS labels and capture metadata from phone photos (JPEG and iPhone HEIC).

Latitude is the angle north (+) or south (-) of the equator; longitude is
the angle east (+) or west (-) of the Greenwich meridian. EXIF stores each
as degrees/minutes/seconds rationals plus a hemisphere letter (N/S, E/W),
which we convert to signed decimal degrees.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path

from PIL import Image, ImageOps

try:  # HEIC support is optional so the module imports without it
    from pillow_heif import register_heif_opener

    register_heif_opener()
    HEIC_SUPPORTED = True
except ImportError:  # pragma: no cover
    HEIC_SUPPORTED = False

# EXIF tag ids
_TAG_MAKE, _TAG_MODEL = 271, 272
_IFD_EXIF, _IFD_GPS = 0x8769, 0x8825
_EXIF_DATETIME_ORIGINAL, _EXIF_OFFSET_TIME_ORIGINAL = 36867, 36881
_EXIF_DIGITAL_ZOOM, _EXIF_FOCAL_35MM = 41988, 41989
_GPS_LAT_REF, _GPS_LAT, _GPS_LON_REF, _GPS_LON = 1, 2, 3, 4
_GPS_ALT_REF, _GPS_ALT = 5, 6
_GPS_IMG_DIR_REF, _GPS_IMG_DIR = 16, 17
_GPS_H_POS_ERROR = 31

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".heic", ".heif"}


@dataclass
class PhotoMeta:
    lat: float | None
    lon: float | None
    altitude_m: float | None
    h_accuracy_m: float | None   # horizontal GPS error estimate (iPhone writes this)
    heading_deg: float | None    # compass direction the camera faced
    heading_ref: str | None      # 'T' true north / 'M' magnetic north
    datetime_original: str | None
    utc_offset: str | None
    make: str | None
    model: str | None
    digital_zoom: float | None
    focal_35mm: float | None
    width: int                   # after applying EXIF orientation
    height: int

    @property
    def has_gps(self) -> bool:
        return self.lat is not None and self.lon is not None

    def as_dict(self) -> dict:
        return asdict(self)


def _to_float(value) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def _dms_to_degrees(dms) -> float | None:
    """(deg, min, sec) rationals -> decimal degrees. Also accepts a single value."""
    if dms is None:
        return None
    if isinstance(dms, (tuple, list)):
        parts = [_to_float(x) for x in dms]
        if any(p is None for p in parts) or not parts:
            return None
        parts += [0.0] * (3 - len(parts))
        return parts[0] + parts[1] / 60.0 + parts[2] / 3600.0
    return _to_float(dms)


def _ref(value) -> str | None:
    if value is None:
        return None
    if isinstance(value, bytes):
        value = value.decode("ascii", "ignore")
    value = str(value).strip("\x00 ").upper()
    return value or None


def _clean_str(value) -> str | None:
    if value is None:
        return None
    if isinstance(value, bytes):
        value = value.decode("utf-8", "ignore")
    value = str(value).strip("\x00 ")
    return value or None


def read_gps_from_exif(exif: Image.Exif) -> tuple[float | None, float | None]:
    gps = exif.get_ifd(_IFD_GPS)
    lat = _dms_to_degrees(gps.get(_GPS_LAT))
    lon = _dms_to_degrees(gps.get(_GPS_LON))
    if lat is not None and _ref(gps.get(_GPS_LAT_REF)) == "S":
        lat = -lat
    if lon is not None and _ref(gps.get(_GPS_LON_REF)) == "W":
        lon = -lon
    # Some phones write 0/0 when there is no fix.
    if lat == 0.0 and lon == 0.0:
        return None, None
    return lat, lon


def read_photo(path: str | Path) -> tuple[Image.Image, PhotoMeta]:
    """Open a photo, apply its EXIF orientation, and return (RGB image, metadata)."""
    path = Path(path)
    if path.suffix.lower() in {".heic", ".heif"} and not HEIC_SUPPORTED:
        raise RuntimeError("Reading HEIC needs `pip install pillow-heif`.")

    with Image.open(path) as im:
        exif = im.getexif()
        upright = ImageOps.exif_transpose(im).convert("RGB")

    gps = exif.get_ifd(_IFD_GPS)
    exif_ifd = exif.get_ifd(_IFD_EXIF)
    lat, lon = read_gps_from_exif(exif)

    alt = _to_float(gps.get(_GPS_ALT))
    if alt is not None and gps.get(_GPS_ALT_REF) in (1, b"\x01"):
        alt = -alt

    meta = PhotoMeta(
        lat=lat,
        lon=lon,
        altitude_m=alt,
        h_accuracy_m=_to_float(gps.get(_GPS_H_POS_ERROR)),
        heading_deg=_to_float(gps.get(_GPS_IMG_DIR)),
        heading_ref=_ref(gps.get(_GPS_IMG_DIR_REF)),
        datetime_original=_clean_str(exif_ifd.get(_EXIF_DATETIME_ORIGINAL)),
        utc_offset=_clean_str(exif_ifd.get(_EXIF_OFFSET_TIME_ORIGINAL)),
        make=_clean_str(exif.get(_TAG_MAKE)),
        model=_clean_str(exif.get(_TAG_MODEL)),
        digital_zoom=_to_float(exif_ifd.get(_EXIF_DIGITAL_ZOOM)),
        focal_35mm=_to_float(exif_ifd.get(_EXIF_FOCAL_35MM)),
        width=upright.width,
        height=upright.height,
    )
    return upright, meta


def is_four_by_three(width: int, height: int, tol: float = 0.02) -> bool:
    """True for 4:3 photos held either way (landscape 4:3 or upright 3:4)."""
    ratio = max(width, height) / min(width, height)
    return abs(ratio - 4.0 / 3.0) <= tol * 4.0 / 3.0
