import numpy as np

from geoloc.geo import ORIGIN_LAT, ORIGIN_LON, en_to_latlon, haversine_m, latlon_to_en


def test_origin_maps_to_zero():
    np.testing.assert_allclose(latlon_to_en(ORIGIN_LAT, ORIGIN_LON), [0.0, 0.0], atol=1e-9)


def test_round_trip_over_campus():
    rng = np.random.default_rng(0)
    lat = ORIGIN_LAT + rng.uniform(-0.003, 0.003, 500)   # roughly ±330 m
    lon = ORIGIN_LON + rng.uniform(-0.003, 0.003, 500)
    en = latlon_to_en(lat, lon)
    back = en_to_latlon(en[:, 0], en[:, 1])
    np.testing.assert_allclose(back[:, 0], lat, atol=1e-10)
    np.testing.assert_allclose(back[:, 1], lon, atol=1e-10)


def test_plane_distance_matches_haversine():
    """Euclidean distance in the local plane should agree with great-circle distance."""
    rng = np.random.default_rng(1)
    lat = ORIGIN_LAT + rng.uniform(-0.003, 0.003, (200, 2))
    lon = ORIGIN_LON + rng.uniform(-0.003, 0.003, (200, 2))
    en_a = latlon_to_en(lat[:, 0], lon[:, 0])
    en_b = latlon_to_en(lat[:, 1], lon[:, 1])
    plane = np.linalg.norm(en_a - en_b, axis=1)
    great_circle = haversine_m(lat[:, 0], lon[:, 0], lat[:, 1], lon[:, 1])
    # Spherical vs ellipsoidal radii differ by up to ~0.5%; both are far below GPS noise.
    np.testing.assert_allclose(plane, great_circle, rtol=6e-3, atol=0.01)


def test_known_scale():
    # 0.00001 deg of latitude is ~1.11 m; of longitude at 31.26 N is ~0.95 m
    east, north = latlon_to_en(ORIGIN_LAT + 1e-5, ORIGIN_LON + 1e-5)
    assert 1.10 < north < 1.11
    assert 0.94 < east < 0.96
