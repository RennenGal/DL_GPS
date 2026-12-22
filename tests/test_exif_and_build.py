"""End-to-end check of EXIF reading and dataset building on synthetic geotagged photos."""
import csv
from fractions import Fraction

import numpy as np
import pytest
from PIL import Image, TiffImagePlugin

from geoloc.exif import HEIC_SUPPORTED, is_four_by_three, read_photo
from geoloc.geo import haversine_m
from scripts.build_dataset import build

R = TiffImagePlugin.IFDRational


def _dms(value: float):
    value = abs(value)
    d = int(value)
    m = int((value - d) * 60)
    s = (value - d - m / 60) * 3600
    sf = Fraction(s).limit_denominator(1_000_000)
    return (R(d, 1), R(m, 1), R(sf.numerator, sf.denominator))


def make_exif(lat, lon, heading=None, accuracy=None, orientation=1, model="TestPhone"):
    exif = Image.Exif()
    exif[271] = "TestMaker"
    exif[272] = model
    exif[274] = orientation
    gps = exif.get_ifd(0x8825)
    gps[1] = "N" if lat >= 0 else "S"
    gps[2] = _dms(lat)
    gps[3] = "E" if lon >= 0 else "W"
    gps[4] = _dms(lon)
    if heading is not None:
        gps[16] = "T"
        gps[17] = R(int(heading * 100), 100)
    if accuracy is not None:
        gps[31] = R(int(accuracy * 100), 100)
    exif.get_ifd(0x8769)[36867] = "2026:12:15 15:52:47"
    return exif


def write_photo(path, size=(400, 300), **exif_kwargs):
    rng = np.random.default_rng(0)
    arr = rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)
    img = Image.fromarray(arr)
    exif = make_exif(**exif_kwargs)
    if path.suffix.lower() == ".heic":
        img.save(path, exif=exif.tobytes())
    else:
        img.save(path, "JPEG", exif=exif)
    return path


LAT, LON = 31.2618123, 34.8043456


def test_read_jpeg_gps_heading_accuracy(tmp_path):
    p = write_photo(tmp_path / "a.jpg", lat=LAT, lon=LON, heading=123.45, accuracy=4.7)
    _, meta = read_photo(p)
    assert haversine_m(meta.lat, meta.lon, LAT, LON) < 0.01
    assert meta.heading_deg == pytest.approx(123.45)
    assert meta.heading_ref == "T"
    assert meta.h_accuracy_m == pytest.approx(4.7)
    assert meta.model == "TestPhone"
    assert meta.datetime_original == "2026:12:15 15:52:47"


def test_southern_western_hemisphere_sign(tmp_path):
    p = write_photo(tmp_path / "sw.jpg", lat=-33.5, lon=-70.25)
    _, meta = read_photo(p)
    assert meta.lat == pytest.approx(-33.5)
    assert meta.lon == pytest.approx(-70.25)


def test_orientation_is_applied(tmp_path):
    # orientation 6 = rotate 90 CW on display, so a 400x300 sensor image becomes 300x400
    p = write_photo(tmp_path / "rot.jpg", lat=LAT, lon=LON, orientation=6)
    img, meta = read_photo(p)
    assert img.size == (300, 400)
    assert (meta.width, meta.height) == (300, 400)


@pytest.mark.skipif(not HEIC_SUPPORTED, reason="pillow-heif not installed")
def test_read_heic(tmp_path):
    p = write_photo(tmp_path / "IMG_0001.HEIC", lat=LAT, lon=LON, accuracy=3.2)
    _, meta = read_photo(p)
    assert haversine_m(meta.lat, meta.lon, LAT, LON) < 0.01
    assert meta.h_accuracy_m == pytest.approx(3.2)


def test_four_by_three():
    assert is_four_by_three(4032, 3024)
    assert is_four_by_three(3024, 4032)
    assert not is_four_by_three(4000, 2250)  # 16:9
    assert not is_four_by_three(3000, 3000)


def test_build_dataset(tmp_path):
    raw = tmp_path / "raw"
    (raw / "phoneA").mkdir(parents=True)
    (raw / "phoneB").mkdir(parents=True)
    write_photo(raw / "phoneA" / "IMG_0001.jpg", lat=LAT, lon=LON)
    write_photo(raw / "phoneB" / "IMG_0001.jpg", lat=LAT + 1e-4, lon=LON)  # same name
    write_photo(raw / "phoneB" / "wide.jpg", size=(400, 225), lat=LAT, lon=LON)  # 16:9
    Image.new("RGB", (400, 300)).save(raw / "phoneB" / "nogps.jpg")

    out = tmp_path / "dataset"
    stats = build([raw], out, max_side=200, quality=90, keep_non_4_3=False, overwrite=False)
    assert stats == {"kept": 2, "skipped": 2}

    with open(out / "gt.csv", newline="") as f:
        rows = list(csv.reader(f))
    assert rows[0] == ["image_name", "Latitude", "Longitude"]
    names = [r[0] for r in rows[1:]]
    assert len(set(names)) == 2                      # name collision resolved
    for name, lat, lon in rows[1:]:
        assert (out / "images" / name).exists()
        assert haversine_m(float(lat), float(lon), LAT, LON) < 12
        assert max(Image.open(out / "images" / name).size) == 200

    with open(out / "skipped.csv", newline="") as f:
        reasons = sorted(r["reason"].split(" ")[0] for r in csv.DictReader(f))
    assert reasons == ["no", "not"]                  # "no GPS ...", "not 4:3 ..."
