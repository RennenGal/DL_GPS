"""Turn raw phone photos into the course dataset format.

    dataset_root/
    ├── images/      upright RGB JPEGs (HEIC converted, EXIF orientation applied)
    ├── gt.csv       image_name, Latitude, Longitude    (the required format)
    ├── meta.csv     everything else we know about each photo (for analysis/splits)
    └── skipped.csv  photos left out, and why

Usage:
    python scripts/build_dataset.py --raw /path/to/GPS_DATA --out data/dataset
    python scripts/build_dataset.py --raw dirA dirB --out data/dataset --max-side 1600
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from geoloc.exif import IMAGE_EXTENSIONS, is_four_by_three, read_photo  # noqa: E402
from geoloc.geo import latlon_to_en  # noqa: E402

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(x, **_):
        return x

GT_COLUMNS = ["image_name", "Latitude", "Longitude"]
META_COLUMNS = [
    "image_name", "source_path", "lat", "lon", "east_m", "north_m",
    "h_accuracy_m", "heading_deg", "heading_ref", "altitude_m",
    "datetime_original", "utc_offset", "make", "model", "phone",
    "digital_zoom", "focal_35mm", "width", "height", "aspect_4_3",
]


# Sub-folders that hold photos set aside for review (see quality_check.py);
# they are never read into the dataset or re-checked.
EXCLUDED_DIRS = {"blur_review"}


def find_photos(roots: list[Path]) -> list[Path]:
    files = []
    for root in roots:
        if root.is_file():
            files.append(root)
            continue
        files += [p for p in root.rglob("*")
                  if p.suffix.lower() in IMAGE_EXTENSIONS
                  and not EXCLUDED_DIRS.intersection(p.relative_to(root).parts[:-1])]
    return sorted(set(files), key=lambda p: (p.name.lower(), str(p)))


def unique_name(stem: str, used: set[str]) -> str:
    name, n = f"{stem}.jpg", 2
    while name.lower() in used:
        name, n = f"{stem}_{n}.jpg", n + 1
    used.add(name.lower())
    return name


def build(raw_dirs: list[Path], out: Path, max_side: int, quality: int,
          keep_non_4_3: bool, overwrite: bool) -> dict:
    images_dir = out / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    gt_rows, meta_rows, skipped = [], [], []
    used: set[str] = set()

    for src in tqdm(find_photos(raw_dirs), desc="photos"):
        try:
            image, meta = read_photo(src)
        except Exception as exc:  # unreadable / corrupt file
            skipped.append({"source_path": str(src), "reason": f"unreadable: {exc}"})
            continue

        if not meta.has_gps:
            skipped.append({"source_path": str(src), "reason": "no GPS in EXIF"})
            continue
        aspect_ok = is_four_by_three(meta.width, meta.height)
        if not aspect_ok and not keep_non_4_3:
            skipped.append({"source_path": str(src),
                            "reason": f"not 4:3 ({meta.width}x{meta.height})"})
            continue

        name = unique_name(src.stem, used)
        dst = images_dir / name
        if overwrite or not dst.exists():
            if max_side and max(image.size) > max_side:
                image.thumbnail((max_side, max_side), resample=3)  # 3 = BICUBIC
            image.save(dst, "JPEG", quality=quality)

        east, north = latlon_to_en(meta.lat, meta.lon)
        gt_rows.append({"image_name": name,
                        "Latitude": f"{meta.lat:.8f}",
                        "Longitude": f"{meta.lon:.8f}"})
        row = meta.as_dict()
        row.update(
            image_name=name,
            source_path=str(src),
            east_m=round(float(east), 3),
            north_m=round(float(north), 3),
            phone=" ".join(x for x in (meta.make, meta.model) if x) or "unknown",
            aspect_4_3=aspect_ok,
        )
        meta_rows.append(row)

    _write_csv(out / "gt.csv", GT_COLUMNS, gt_rows)
    _write_csv(out / "meta.csv", META_COLUMNS, meta_rows)
    _write_csv(out / "skipped.csv", ["source_path", "reason"], skipped)
    return {"kept": len(gt_rows), "skipped": len(skipped)}


def _write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", nargs="+", type=Path, required=True,
                    help="folder(s) of raw photos, searched recursively")
    ap.add_argument("--out", type=Path, required=True, help="dataset_root to create")
    ap.add_argument("--max-side", type=int, default=1600,
                    help="downscale so the long side is at most this (0 = keep full size)")
    ap.add_argument("--quality", type=int, default=95, help="JPEG quality")
    ap.add_argument("--keep-non-4-3", action="store_true",
                    help="keep photos that are not 4:3 (flagged in meta.csv)")
    ap.add_argument("--overwrite", action="store_true",
                    help="re-encode images that already exist in the output")
    args = ap.parse_args(argv)

    stats = build(args.raw, args.out, args.max_side, args.quality,
                  args.keep_non_4_3, args.overwrite)
    print(f"kept {stats['kept']} photos, skipped {stats['skipped']} "
          f"(see {args.out / 'skipped.csv'})")


if __name__ == "__main__":
    main()
