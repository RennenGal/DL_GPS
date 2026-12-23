"""Screen raw photos before building the dataset.

Checks every photo for:
  no_gps        no GPS position in the EXIF            -> rejected
  blurry        blur score below --blur-threshold (1.0) -> rejected
  unreadable    file can't be opened                    -> rejected
  not_4_3       aspect ratio isn't 4:3 (brief: invalid) -> rejected
  zoomed        digital zoom was used                   (warning)
  weak_gps      phone reported GPS error > --max-gps-error metres (warning)

Outputs, in --report:
  qc_report.csv  one row per photo: scores, GPS, flags, verdict
  review.html    thumbnails sorted from blurriest to sharpest, so you can
                 check the blur threshold by eye before acting on it
  thumbs/        the thumbnails used by review.html

Nothing is ever deleted; photos are only ever *moved*, keeping their
sub-folders, and an existing file is never overwritten:
  --blur-review      blurry photos -> <raw folder>/blur_review/ for a human to
                     check. That folder is skipped by later checks and by
                     build_dataset.py; move a photo back out to keep it.
  --quarantine DIR   every other rejected photo -> DIR

Usage:
    python scripts/quality_check.py --raw /path/to/GPS_DATA --report data/qc
    python scripts/quality_check.py --raw /path/to/GPS_DATA --report data/qc --blur-review
"""
from __future__ import annotations

import argparse
import csv
import html
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from geoloc.exif import is_four_by_three, read_photo  # noqa: E402
from geoloc.quality import blur_metrics, brightness, sharpness, to_gray  # noqa: E402
from scripts.build_dataset import find_photos  # noqa: E402

BLUR_REVIEW_DIR = "blur_review"

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(x, **_):
        return x

REJECT_FLAGS = {"no_gps", "blurry", "unreadable", "not_4_3"}
COLUMNS = ["source_path", "verdict", "flags", "blur_score", "detail_ratio",
           "direction_balance", "sharpness", "sharpness_global",
           "brightness", "lat", "lon", "h_accuracy_m", "phone", "width", "height", "thumb"]


def check_photo(path: Path, blur_threshold: float, max_gps_error: float,
                thumbs_dir: Path | None, index: int) -> dict:
    row = {"source_path": str(path)}
    try:
        image, meta = read_photo(path)
    except Exception as exc:
        row.update(verdict="reject", flags="unreadable", error=str(exc))
        return row

    gray = to_gray(image)
    scores = sharpness(gray)
    blur = blur_metrics(gray)
    flags = []
    if not meta.has_gps:
        flags.append("no_gps")
    if blur["blur_score"] < blur_threshold:  # NaN (no texture at all) is not flagged
        flags.append("blurry")
    if not is_four_by_three(meta.width, meta.height):
        flags.append("not_4_3")
    if meta.digital_zoom is not None and meta.digital_zoom > 1.0:
        flags.append("zoomed")
    if meta.h_accuracy_m is not None and meta.h_accuracy_m > max_gps_error:
        flags.append("weak_gps")

    thumb = ""
    if thumbs_dir is not None:
        thumb_img = image.copy()
        thumb_img.thumbnail((320, 320))
        thumb = f"thumbs/{index:05d}_{path.stem}.jpg"
        thumb_img.save(thumbs_dir.parent / thumb, "JPEG", quality=80)

    row.update(
        verdict="reject" if REJECT_FLAGS.intersection(flags) else ("warn" if flags else "ok"),
        flags=";".join(flags),
        blur_score=round(blur["blur_score"], 3),
        detail_ratio=round(blur["detail_ratio"], 3),
        direction_balance=round(blur["direction_balance"], 3),
        sharpness=round(scores["sharpness"], 1),
        sharpness_global=round(scores["sharpness_global"], 1),
        brightness=round(brightness(gray), 1),
        lat=meta.lat, lon=meta.lon, h_accuracy_m=meta.h_accuracy_m,
        phone=" ".join(x for x in (meta.make, meta.model) if x) or "unknown",
        width=meta.width, height=meta.height, thumb=thumb,
    )
    return row


def write_review_html(rows: list[dict], path: Path, blur_threshold: float) -> None:
    scored = sorted((r for r in rows if r.get("sharpness") is not None),
                    key=lambda r: (r["blur_score"] != r["blur_score"], r["blur_score"]))
    cards = []
    for r in scored:
        colour = {"reject": "#d33", "warn": "#e90", "ok": "#3a3"}[r["verdict"]]
        cards.append(
            f'<figure style="border:3px solid {colour}">'
            f'<img src="{html.escape(r["thumb"])}" loading="lazy">'
            f'<figcaption><b>{html.escape(Path(r["source_path"]).name)}</b><br>'
            f'blur score {r["blur_score"]} · brightness {r["brightness"]}<br>'
            f'{html.escape(r["flags"] or "ok")}</figcaption></figure>')
    unreadable = [r for r in rows if r.get("sharpness") is None]
    body = "".join(cards)
    extra = ("<h2>Unreadable</h2><ul>" + "".join(
        f"<li>{html.escape(r['source_path'])}</li>" for r in unreadable) + "</ul>"
             if unreadable else "")
    path.write_text(f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<title>Photo quality review</title><style>
body{{font-family:system-ui,sans-serif;margin:16px}}
main{{display:flex;flex-wrap:wrap;gap:8px}}
figure{{margin:0;width:240px;padding:4px}} img{{width:100%}}
figcaption{{font-size:12px;word-break:break-all}}</style></head><body>
<h1>Photo quality review</h1>
<p>Sorted from blurriest to sharpest by blur score (below <b>{blur_threshold}</b> = rejected).
Thumbnails hide mild blur: open the original file to judge borderline cases.
Border: red = rejected, orange = warning, green = ok. If sharp photos sit below the
threshold (or blurry ones above it), rerun with a different <code>--blur-threshold</code>.</p>
<main>{body}</main>{extra}</body></html>""", encoding="utf-8")


def _relative(src: Path, raw_roots: list[Path]) -> tuple[Path, Path]:
    """(raw root containing src, path of src inside it)."""
    for root in raw_roots:
        if root.is_dir() and src.is_relative_to(root):
            return root, src.relative_to(root)
    return src.parent, Path(src.name)


def _move(src: Path, target: Path) -> Path:
    """Move without ever overwriting: name clashes get _2, _3, ..."""
    target.parent.mkdir(parents=True, exist_ok=True)
    final, n = target, 2
    while final.exists():
        final, n = target.with_name(f"{target.stem}_{n}{target.suffix}"), n + 1
    shutil.move(str(src), str(final))
    return final


def move_blurry(rows: list[dict], raw_roots: list[Path]) -> int:
    """Move photos flagged blurry into <raw root>/blur_review/ for review."""
    moved = 0
    for r in rows:
        if "blurry" not in (r.get("flags") or "").split(";") or r.get("moved_to"):
            continue
        src = Path(r["source_path"])
        root, rel = _relative(src, raw_roots)
        r["moved_to"] = str(_move(src, root / BLUR_REVIEW_DIR / rel))
        moved += 1
    return moved


def quarantine(rows: list[dict], raw_roots: list[Path], dest: Path) -> int:
    """Move rejected photos (not already moved) into dest."""
    moved = 0
    for r in rows:
        if r["verdict"] != "reject" or r.get("moved_to"):
            continue
        src = Path(r["source_path"])
        _, rel = _relative(src, raw_roots)
        r["moved_to"] = str(_move(src, dest / rel))
        moved += 1
    return moved


def run(raw: list[Path], report: Path, blur_threshold: float, max_gps_error: float,
        quarantine_dir: Path | None = None, thumbnails: bool = True,
        blur_review: bool = False) -> list[dict]:
    report.mkdir(parents=True, exist_ok=True)
    thumbs_dir = report / "thumbs" if thumbnails else None
    if thumbs_dir:
        thumbs_dir.mkdir(exist_ok=True)

    rows = [check_photo(p, blur_threshold, max_gps_error, thumbs_dir, i)
            for i, p in enumerate(tqdm(find_photos(raw), desc="checking"))]

    if blur_review:
        move_blurry(rows, raw)
    if quarantine_dir is not None:
        quarantine(rows, raw, quarantine_dir)

    with open(report / "qc_report.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS + ["moved_to", "error"],
                                extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    if thumbnails:
        write_review_html(rows, report / "review.html", blur_threshold)
    return rows


def summarise(rows: list[dict]) -> str:
    from collections import Counter
    verdicts = Counter(r["verdict"] for r in rows)
    flags = Counter(f for r in rows for f in (r.get("flags") or "").split(";") if f)
    moved = [r["moved_to"] for r in rows if r.get("moved_to")]
    to_review = sum(1 for m in moved if BLUR_REVIEW_DIR in Path(m).parts)
    lines = [f"{len(rows)} photos: {verdicts.get('ok', 0)} ok, "
             f"{verdicts.get('warn', 0)} warnings, {verdicts.get('reject', 0)} rejected"]
    lines += [f"  {flag}: {n}" for flag, n in flags.most_common()]
    if to_review:
        lines.append(f"moved {to_review} blurry photos to {BLUR_REVIEW_DIR}/")
    if len(moved) > to_review:
        lines.append(f"moved {len(moved) - to_review} rejected photos to quarantine")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", nargs="+", type=Path, required=True,
                    help="folder(s) of raw photos, searched recursively")
    ap.add_argument("--report", type=Path, required=True, help="where to write the report")
    ap.add_argument("--blur-threshold", type=float, default=1.0,
                    help="photos whose blur score is below this are rejected as blurry "
                         "(check review.html and adjust)")
    ap.add_argument("--max-gps-error", type=float, default=15.0,
                    help="warn when the phone's own GPS error estimate exceeds this (m)")
    ap.add_argument("--blur-review", action="store_true",
                    help=f"move blurry photos into <raw folder>/{BLUR_REVIEW_DIR}/ (never deletes)")
    ap.add_argument("--quarantine", type=Path, default=None,
                    help="move other rejected photos into this folder (never deletes)")
    ap.add_argument("--no-thumbnails", action="store_true", help="skip review.html")
    args = ap.parse_args(argv)

    rows = run(args.raw, args.report, args.blur_threshold, args.max_gps_error,
               args.quarantine, not args.no_thumbnails, args.blur_review)
    print(summarise(rows))
    print(f"report: {args.report / 'qc_report.csv'}")
    if not args.no_thumbnails:
        print(f"review: {args.report / 'review.html'}")


if __name__ == "__main__":
    main()
