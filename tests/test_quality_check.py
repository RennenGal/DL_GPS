import csv

import numpy as np
from PIL import Image, ImageFilter

from geoloc.quality import blur_metrics, sharpness, to_gray
from scripts.quality_check import run
from test_exif_and_build import LAT, LON, make_exif


def textured(size=(800, 600), seed=0) -> Image.Image:
    """A detailed scene: blocks of random grey levels with hard edges."""
    rng = np.random.default_rng(seed)
    blocks = rng.integers(0, 255, (size[1] // 8, size[0] // 8), dtype=np.uint8)
    arr = np.kron(blocks, np.ones((8, 8), dtype=np.uint8))
    return Image.fromarray(np.stack([arr] * 3, axis=-1))


def save(img: Image.Image, path, gps=True):
    if gps:
        img.save(path, "JPEG", quality=95, exif=make_exif(lat=LAT, lon=LON))
    else:
        img.save(path, "JPEG", quality=95)
    return path


def motion_blur(img: Image.Image, length: int = 25) -> Image.Image:
    """Horizontal camera-shake blur: average of `length` horizontally shifted copies."""
    arr = np.asarray(img, dtype=np.float64)
    out = sum(np.roll(arr, k, axis=1) for k in range(length)) / length
    return Image.fromarray(out.astype(np.uint8))


def test_sharp_photo_passes():
    assert blur_metrics(to_gray(textured()))["blur_score"] > 1.0


def test_defocus_blur_is_caught():
    blurred = textured().filter(ImageFilter.GaussianBlur(6))
    m = blur_metrics(to_gray(blurred))
    assert m["blur_score"] < 1.0
    assert m["detail_ratio"] < blur_metrics(to_gray(textured()))["detail_ratio"]


def test_motion_blur_is_caught_by_direction_balance():
    m = blur_metrics(to_gray(motion_blur(textured())))
    assert m["blur_score"] < 1.0
    assert m["direction_balance"] < 0.7


def test_flat_image_is_not_judged():
    flat = Image.new("RGB", (800, 600), (128, 128, 128))
    assert blur_metrics(to_gray(flat))["textured_tiles"] == 0


def test_smooth_sky_does_not_count_as_blur():
    """Sharp lower half + flat upper half (sky) should still score as sharp."""
    img = np.asarray(textured()).copy()
    img[: img.shape[0] // 2] = 200
    half = sharpness(to_gray(Image.fromarray(img)))
    full = sharpness(to_gray(textured()))
    assert half["sharpness"] > 0.5 * full["sharpness"]
    assert half["sharpness_global"] < full["sharpness_global"]


def test_run_flags_and_quarantines(tmp_path):
    raw = tmp_path / "raw"
    (raw / "phoneA").mkdir(parents=True)
    save(textured(seed=1), raw / "phoneA" / "good.jpg")
    save(textured(seed=2).filter(ImageFilter.GaussianBlur(6)), raw / "phoneA" / "blurry.jpg")
    save(textured(seed=3), raw / "phoneA" / "nogps.jpg", gps=False)
    save(textured(size=(800, 450), seed=4), raw / "phoneA" / "wide.jpg")  # 16:9

    quarantine = tmp_path / "rejected"
    rows = run([raw], tmp_path / "qc", blur_threshold=1.0, max_gps_error=15,
               quarantine_dir=quarantine)
    by_name = {r["source_path"].replace("\\", "/").rsplit("/", 1)[-1]: r for r in rows}

    assert by_name["good.jpg"]["verdict"] == "ok"
    assert by_name["blurry.jpg"]["flags"] == "blurry"
    assert by_name["nogps.jpg"]["flags"] == "no_gps"
    assert by_name["wide.jpg"]["verdict"] == "reject"
    assert by_name["wide.jpg"]["flags"] == "not_4_3"

    # rejected photos are moved (not deleted), keeping their sub-folder
    assert (raw / "phoneA" / "good.jpg").exists()
    assert (quarantine / "phoneA" / "blurry.jpg").exists()
    assert (quarantine / "phoneA" / "nogps.jpg").exists()
    assert not (raw / "phoneA" / "blurry.jpg").exists()

    assert (tmp_path / "qc" / "review.html").exists()
    with open(tmp_path / "qc" / "qc_report.csv", newline="") as f:
        assert len(list(csv.DictReader(f))) == 4


def test_blur_review_moves_only_blurry_and_is_skipped_next_time(tmp_path):
    raw = tmp_path / "raw"
    (raw / "phoneA").mkdir(parents=True)
    save(textured(seed=1), raw / "phoneA" / "good.jpg")
    save(textured(seed=2).filter(ImageFilter.GaussianBlur(6)), raw / "phoneA" / "blurry.jpg")
    save(textured(seed=3), raw / "phoneA" / "nogps.jpg", gps=False)
    # a photo already under review with the same name must not be overwritten
    review = raw / "blur_review" / "phoneA"
    review.mkdir(parents=True)
    save(textured(seed=5), review / "blurry.jpg")

    rows = run([raw], tmp_path / "qc", blur_threshold=1.0, max_gps_error=15,
               thumbnails=False, blur_review=True)
    assert len(rows) == 3  # the photo already in blur_review/ is not re-checked

    assert not (raw / "phoneA" / "blurry.jpg").exists()
    assert (review / "blurry.jpg").exists() and (review / "blurry_2.jpg").exists()
    assert (raw / "phoneA" / "good.jpg").exists()
    assert (raw / "phoneA" / "nogps.jpg").exists()  # other rejects stay put

    # second run: nothing left to move, review folder untouched
    rows = run([raw], tmp_path / "qc", blur_threshold=1.0, max_gps_error=15,
               thumbnails=False, blur_review=True)
    assert len(rows) == 2 and not any(r.get("moved_to") for r in rows)


def test_build_dataset_skips_blur_review(tmp_path):
    from scripts.build_dataset import find_photos
    (tmp_path / "blur_review").mkdir()
    save(textured(seed=1), tmp_path / "keep.jpg")
    save(textured(seed=2), tmp_path / "blur_review" / "held.jpg")
    assert [p.name for p in find_photos([tmp_path])] == ["keep.jpg"]
