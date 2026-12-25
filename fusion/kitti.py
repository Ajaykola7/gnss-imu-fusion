"""KITTI raw OXTS records: the car's reference pose, and its IMU readings.

The OXTS RT3003 combines RTK GPS and its IMU into a pose good to centimetres, which serves as the truth here. The
same unit's accelerations and turn rates are the IMU input. The raw GPS fixes are not part of the dataset, so GPS
measurements are made from the reference position plus noise.
"""

from __future__ import annotations

import datetime
import pathlib
from dataclasses import dataclass

import numpy as np

from . import rotation

A, F = 6378137.0, 1 / 298.257223563                                                         # WGS84
E2 = F * (2 - F)


def ecef(lat, lon, alt):
    lat, lon = np.radians(lat), np.radians(lon)
    n = A / np.sqrt(1 - E2 * np.sin(lat) ** 2)
    return np.stack([(n + alt) * np.cos(lat) * np.cos(lon), (n + alt) * np.cos(lat) * np.sin(lon), (n * (1 - E2) + alt) * np.sin(lat)], -1)


def enu(lat, lon, alt, origin):
    """East, north, up in metres from the origin (lat, lon, alt)."""
    lat0, lon0 = np.radians(origin[0]), np.radians(origin[1])
    d = ecef(lat, lon, alt) - ecef(*origin)
    R = np.array([[-np.sin(lon0), np.cos(lon0), 0],
                  [-np.sin(lat0) * np.cos(lon0), -np.sin(lat0) * np.sin(lon0), np.cos(lat0)],
                  [np.cos(lat0) * np.cos(lon0), np.cos(lat0) * np.sin(lon0), np.sin(lat0)]])
    return d @ R.T


@dataclass
class Record:
    t: np.ndarray            # (n,) seconds from the start
    position: np.ndarray     # (n, 3) east, north, up
    velocity: np.ndarray     # (n, 3)
    attitude: np.ndarray     # (n, 3, 3) body (x forward, y left, z up) to east-north-up
    force: np.ndarray        # (n, 3) specific force in the body frame: what an accelerometer measures, gravity included
    turn_rate: np.ndarray    # (n, 3) in the body frame


def timestamps(path):
    """Seconds since the first line. Kept apart as whole seconds and nanoseconds: one float of seconds since 1970
    cannot hold nanoseconds."""
    clocks, nanoseconds = [], []
    for line in pathlib.Path(path).read_text().split("\n"):
        if line.strip():
            whole, _, fraction = line.strip().partition(".")
            clocks.append(datetime.datetime.strptime(whole, "%Y-%m-%d %H:%M:%S"))
            nanoseconds.append(int(fraction.ljust(9, "0")[:9]))
    return np.array([(c - clocks[0]).total_seconds() + (n - nanoseconds[0]) * 1e-9 for c, n in zip(clocks, nanoseconds)])


def read(folder):
    folder = pathlib.Path(folder) / "oxts"
    rows = np.array([np.loadtxt(path) for path in sorted((folder / "data").glob("*.txt"))])
    lat, lon, alt, roll, pitch, yaw = rows[:, :6].T
    position = enu(lat, lon, alt, rows[0, :3])
    attitude = rotation.from_euler(roll, pitch, yaw)
    ve, vn, vu = rows[:, 7], rows[:, 6], rows[:, 10]
    return Record(timestamps(folder / "timestamps.txt"), position, np.stack([ve, vn, vu], 1), attitude, rows[:, 11:14], rows[:, 17:20])
