"""Graded evaluation entry point: predict_gps(image) -> np.array([lat, lon], float32).

Spec (Final Instructions, "Evaluation API Specification"):
  input  : np.ndarray, shape (H, W, 3), RGB, uint8, values in [0, 255]
  output : np.ndarray, shape (2,), float32, [latitude, longitude] in absolute degrees
"""
from __future__ import annotations

import numpy as np

from geoloc.geo import en_to_latlon

_MODEL = None


def _check_input(image: np.ndarray) -> None:
    if not isinstance(image, np.ndarray):
        raise TypeError(f"image must be a numpy array, got {type(image).__name__}")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"image must have shape (H, W, 3), got {image.shape}")
    if image.dtype != np.uint8:
        raise ValueError(f"image must be uint8, got {image.dtype}")


def check_output(pred: np.ndarray) -> None:
    """The same checks the course evaluator runs on our output."""
    assert isinstance(pred, np.ndarray), "output must be np.ndarray"
    assert pred.shape == (2,), f"output shape must be (2,), got {pred.shape}"
    assert pred.dtype == np.float32, f"output dtype must be float32, got {pred.dtype}"
    assert np.all(np.isfinite(pred)), "output must be finite"
    assert -90.0 <= pred[0] <= 90.0 and -180.0 <= pred[1] <= 180.0, "lat/lon out of range"


def _load_model():
    """Load the trained model once (weights are downloaded on first use)."""
    global _MODEL
    if _MODEL is None:
        # TODO: load the final model and its gallery once training exists.
        raise NotImplementedError("No trained model yet: training is not implemented.")
    return _MODEL


def predict_gps(image: np.ndarray) -> np.ndarray:
    """Predict GPS latitude and longitude from a single RGB image."""
    _check_input(image)
    model = _load_model()
    east, north = model.predict_en(image)          # metres relative to geo.ORIGIN
    lat, lon = en_to_latlon(east, north)           # computed in float64
    return np.array([lat, lon], dtype=np.float32)  # cast only at the very end
