# Campus Image-to-GPS

Predict where on campus a photo was taken, as GPS latitude and longitude, from that single photo.
Final project for *Introduction to Deep Learning* (BGU).

> **Status:** work in progress. The data pipeline and the evaluation API wrapper exist; models, training and evaluation are being built. The sections below say which parts are done (✅) and which are planned (🚧).

## Approach

| Component | What it does | Status |
|---|---|---|
| Data pipeline | Converts HEIC photos to JPEG, fixes orientation, reads GPS/heading/accuracy from EXIF, and writes `gt.csv` | ✅ |
| Local metric coordinates | Trains in east/north metres around a fixed campus origin and converts back to lat/lon at the output | ✅ |
| Retrieval baseline | DINOv2 embeddings, then nearest training images, then a kernel-weighted average of their GPS positions, then a residual correction head | 🚧 |
| Image ↔ GPS contrastive model (main method) | An image encoder and a location encoder trained to agree. Prediction scores a 1 m grid over the area, which also gives a probability heatmap | 🚧 |
| Geometric re-ranking | Re-ranks the retrieved images by keypoint matches that agree geometrically (SuperPoint + LightGlue) | 🚧 |
| Attention pooling | Learned attention over patch tokens, so the model weights buildings over people and cars | 🚧 |
| Night robustness | Real night photos plus synthetic low-light augmentation | 🚧 |
| Multi-crop voting | Predicts from overlapping crops and combines them with a robust median, for robustness to occlusion | 🚧 |
| Active data collection | Uses the model's uncertainty map to decide where to photograph next | 🚧 |
| Navigation demo | Shows the predicted spot, an uncertainty ellipse and a walking route to a chosen building | 🚧 |

Each component is evaluated with an ablation (the model with vs without it).

## Repository layout

```
geoloc/
  geo.py            lat/lon <-> local east/north metres, haversine distance
  exif.py           read photos (JPEG/HEIC) and their EXIF metadata
  quality.py        sharpness (blur) and brightness measures
scripts/
  quality_check.py  screen raw photos: missing GPS, blur, aspect, zoom
  build_dataset.py  raw photos -> dataset_root/{images, gt.csv, meta.csv}
predict.py          predict_gps(image) — the graded evaluation API
tests/              unit tests
```

## Setup

Requires Python 3.10+.

```bash
git clone https://github.com/RennenGal/DL_GPS.git
cd DL_GPS
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS/Colab: source .venv/bin/activate
pip install -r requirements.txt
```

On Colab, skip the venv and just run `pip install -r requirements.txt`.

## Data

### Collecting photos
These rules come from the project brief:
- 4:3 aspect ratio. No zoom, and no portrait/night/panorama or other special camera modes.
- Location services on, so the GPS position is saved in the photo.
- Taken from chest–head height. No photos of the sky, rooftops, ground, or blank walls.
- Inside the predefined area only. Cover daytime and nighttime (08:00–20:00).
- Our raw photos are not shared with other teams.

The raw photos are in our shared Google Drive folder `GPS_DATA`.

### Quality check
Before building the dataset, screen the raw photos:

```bash
python scripts/quality_check.py --raw /path/to/GPS_DATA --report data/qc
```

The script **rejects** photos with no GPS in their EXIF, photos that are blurry, photos that aren't 4:3 (the brief makes them invalid), and files it can't read. It **warns** about photos that used digital zoom or have a reported GPS error above 15 m.

Blur score: in each tile of the photo, the script compares fine edge detail with the detail left after halving the resolution. It does this separately for horizontal and vertical edges.
- Blur removes fine detail first, so a low ratio means the photo is blurry.
- A large gap between the two directions means camera shake.
- Comparing a photo with itself makes the score independent of the scene, so a plain wall or sky isn't mistaken for blur.

Scores below 1.0 count as blurry. We calibrated the cut-offs by eye on full-resolution crops of our own photos.

It writes:
- `data/qc/qc_report.csv`: every photo's scores, flags and verdict.
- `data/qc/review.html`: thumbnails sorted from blurriest to sharpest. Open it to check that the blur threshold (default 1.0) sits between the blurry and the sharp photos, and rerun with `--blur-threshold N` if it doesn't.

To run the check directly on the Drive folder, open [`notebooks/quality_check.ipynb`](https://colab.research.google.com/github/RennenGal/DL_GPS/blob/main/notebooks/quality_check.ipynb) in Colab and choose Runtime → Run all.

Nothing is ever deleted. Photos are only moved, keeping their sub-folders, and never onto an existing file:
- `--blur-review` moves blurry photos into `GPS_DATA/blur_review/` for a person to check. Move any photo you want to keep back out. Photos still in `blur_review/` are skipped by later checks and left out of the dataset.
- `--quarantine /path/to/GPS_DATA_rejected` moves every other rejected photo (no GPS, not 4:3, unreadable) out of the folder.

### Building the dataset
```bash
python scripts/build_dataset.py --raw /path/to/GPS_DATA --out data/dataset
```

This produces the required course format plus extra metadata files:

```
data/dataset/
├── images/       upright RGB JPEGs, long side ≤ 1600 px (--max-side 0 keeps full size)
├── gt.csv        image_name, Latitude, Longitude
├── meta.csv      east/north metres, GPS accuracy, compass heading, time, phone model, ...
└── skipped.csv   photos left out (no GPS fix, not 4:3, unreadable) and why
```

On Colab, mount Drive first:

```python
from google.colab import drive
drive.mount('/content/drive')
!git clone https://github.com/RennenGal/DL_GPS.git && cd DL_GPS && pip install -r requirements.txt
!cd DL_GPS && python scripts/build_dataset.py --raw "/content/drive/MyDrive/GPS_DATA" --out "/content/drive/MyDrive/GPS_dataset"
```

### About the coordinates
**Latitude** is the angle north (+) or south (−) of the equator. **Longitude** is the angle east (+) or west (−) of the Greenwich meridian. Our campus is at roughly 31.26° N, 34.80° E.

Near that latitude, 0.00001° of latitude is about 1.11 m and 0.00001° of longitude is about 0.95 m. That difference is why we train in metres rather than in raw degrees. `geoloc/geo.py` handles the conversion on a local tangent plane, which is accurate to under a centimetre across the campus.

## Inference

```python
import numpy as np
from PIL import Image
from predict import predict_gps

image = np.array(Image.open("photo.jpg").convert("RGB"))  # (H, W, 3) uint8 RGB
lat, lon = predict_gps(image)                              # np.float32 array of shape (2,)
```

🚧 `predict_gps` validates its input and output, but it needs trained weights. Until training lands it raises `NotImplementedError`. A demo script for running inference on the train, validation and test images will be added along with the model.

## Training and evaluation
🚧 Coming next: leak-free splits (burst shots stay in one split), training scripts, and evaluation. Evaluation will report mean and median error in metres, the % of predictions within 5/10/20 m, breakdowns by phone and by day vs night, and interactive maps of true vs predicted points.

### Colab tips
Colab sessions time out. The training scripts will therefore cache backbone features to Drive, save a checkpoint every epoch, and support resuming an interrupted run.

## Tests
```bash
pytest
```
