"""Coordinate helpers: WGS84 lat/lon <-> local east/north metres, and distances.

The campus area is a few hundred metres across, so we use a local tangent
plane anchored at a fixed origin. Over that range the plane approximation
errs by well under a centimetre, far below GPS noise (~5 m).

Models train in metres (isotropic: 1 unit north = 1 unit east), and the
public API converts back to absolute lat/lon.
"""
from __future__ import annotations

import numpy as np

# Fixed anchor near the centre of the predefined area (BGU campus,
# buildings 30/34/35). The exact value is arbitrary but must never change
# after training, because checkpoints are expressed relative to it.
ORIGIN_LAT = 31.2620
ORIGIN_LON = 34.8040

# WGS84 ellipsoid
_A = 6378137.0                 # semi-major axis [m]
_E2 = 6.69437999014e-3         # first eccentricity squared
_MEAN_EARTH_RADIUS = 6371008.8  # IUGG mean radius [m], for haversine


def _radii(lat0_deg: float) -> tuple[float, float]:
    """Meridian (north-south) and prime-vertical (east-west) radii of curvature."""
    s = np.sin(np.radians(lat0_deg))
    w = 1.0 - _E2 * s * s
    meridian = _A * (1.0 - _E2) / w ** 1.5
    prime_vertical = _A / np.sqrt(w)
    return meridian, prime_vertical


_M0, _N0 = _radii(ORIGIN_LAT)
_COS0 = np.cos(np.radians(ORIGIN_LAT))


def latlon_to_en(lat, lon):
    """Absolute lat/lon in degrees -> (east, north) metres from the origin.

    Accepts scalars or arrays; returns an array whose last axis is (east, north).
    """
    lat = np.asarray(lat, dtype=np.float64)
    lon = np.asarray(lon, dtype=np.float64)
    north = np.radians(lat - ORIGIN_LAT) * _M0
    east = np.radians(lon - ORIGIN_LON) * _N0 * _COS0
    return np.stack([east, north], axis=-1)


def en_to_latlon(east, north):
    """Inverse of :func:`latlon_to_en`. Returns an array whose last axis is (lat, lon)."""
    east = np.asarray(east, dtype=np.float64)
    north = np.asarray(north, dtype=np.float64)
    lat = ORIGIN_LAT + np.degrees(north / _M0)
    lon = ORIGIN_LON + np.degrees(east / (_N0 * _COS0))
    return np.stack([lat, lon], axis=-1)


def haversine_m(lat1, lon1, lat2, lon2):
    """Great-circle distance in metres. This is the evaluation metric."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = p2 - p1
    dl = np.radians(np.asarray(lon2) - np.asarray(lon1))
    h = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * _MEAN_EARTH_RADIUS * np.arcsin(np.sqrt(np.clip(h, 0.0, 1.0)))
