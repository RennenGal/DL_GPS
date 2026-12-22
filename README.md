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
scripts/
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
