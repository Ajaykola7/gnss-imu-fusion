"""A drive with exact truth: what the IMU and GPS would measure, with the noise and biases put in by us."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import rotation
from .eskf import GRAVITY


@dataclass
class Drive:
    t: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    attitude: np.ndarray
    force: np.ndarray            # exact, noise free
    turn_rate: np.ndarray


def drive(duration=120.0, rate=100.0, seed=0):
    """City driving: speed changes, turns of either sign, and gentle hills. Roll stays zero.

    Each signal is a sum of slow sine waves, so the readings an exact IMU would give are known in closed form.
    """
    rng = np.random.default_rng(seed)
    fine = np.arange(0, duration + 1e-9, 1e-3)

    def smooth_signal(scale, count):
        k = np.arange(1, count + 1)
        a, phase = rng.normal(0, 1, count) / k, rng.uniform(0, 2 * np.pi, count)
        f = 2 * np.pi * k / 40.0                                                  # slowest swing takes 40 s
        value = lambda t: scale * (a * np.sin(f * t[:, None] + phase)).sum(1)                          # noqa: E731
        rate_of = lambda t: scale * (a * f * np.cos(f * t[:, None] + phase)).sum(1)                    # noqa: E731
        accel_of = lambda t: -scale * (a * f ** 2 * np.sin(f * t[:, None] + phase)).sum(1)             # noqa: E731
        return value, rate_of, accel_of

    speed_v, speed_d, _ = smooth_signal(2.0, 6)
    yaw_v, yaw_d, _ = smooth_signal(1.2, 6)
    pitch_v, pitch_d, _ = smooth_signal(0.02, 4)
    speed = lambda t: 8.0 + speed_v(t)                                                                  # noqa: E731

    def at(t):
        yaw, pitch, s = yaw_v(t), pitch_v(t), speed(t)
        R = rotation.from_euler(np.zeros_like(t), pitch, yaw)
        w = np.stack([-yaw_d(t) * np.sin(pitch), pitch_d(t), yaw_d(t) * np.cos(pitch)], 1)                   # body turn rate (roll = 0)
        force = np.stack([speed_d(t), np.zeros_like(t), np.zeros_like(t)], 1) + s[:, None] * np.cross(w, [1.0, 0, 0])
        force = force - np.einsum("nji,j->ni", R, GRAVITY)                                               # f = a_body - R^T g
        return R, w, force, s[:, None] * R[:, :, 0]

    _, _, _, v_fine = at(fine)
    position_fine = np.concatenate([[np.zeros(3)], np.cumsum(0.5 * (v_fine[1:] + v_fine[:-1]) * 1e-3, axis=0)])
    t = np.arange(0, duration + 1e-9, 1 / rate)
    index = np.round(t * 1000).astype(int)
    R, w, force, v = at(t)
    return Drive(t, position_fine[index], v, R, force, w)


def imu_readings(drive, rng, accel_noise=0.05, gyro_noise=0.002, accel_bias=0.05, gyro_bias=0.002):
    """Add white noise (given as densities) and a constant bias drawn once per drive."""
    dt = np.median(np.diff(drive.t))
    ba, bg = rng.normal(0, accel_bias, 3), rng.normal(0, gyro_bias, 3)
    force = drive.force + ba + rng.normal(0, accel_noise / np.sqrt(dt), drive.force.shape)
    turn = drive.turn_rate + bg + rng.normal(0, gyro_noise / np.sqrt(dt), drive.turn_rate.shape)
    return force, turn, ba, bg


def gps_fixes(t, truth, rng, every=1.0, sigma=(2.0, 2.0, 4.0), correlation_time=None, outages=(), outliers=()):
    """{index: position} once every `every` seconds, none inside the outages.

    With a correlation time the error wanders slowly (first-order Gauss-Markov), as real GPS errors do, instead of
    being fresh at every fix. outliers: (time, metres) pairs where one fix is off by that much to the east.
    """
    sigma = np.asarray(sigma, float)
    fixes, error, last, due = {}, rng.normal(0, 1, 3) * sigma, None, t[0]
    for k in range(len(t)):
        if t[k] < due - 1e-9:
            continue
        due += every * np.ceil((t[k] - due + 1e-9) / every) if t[k] > due else every                      # the next whole second
        if correlation_time:
            a = np.exp(-(t[k] - (last if last is not None else t[k])) / correlation_time)
            error = a * error + np.sqrt(1 - a * a) * rng.normal(0, 1, 3) * sigma
        else:
            error = rng.normal(0, 1, 3) * sigma
        last = t[k]
        if any(begin <= t[k] < end for begin, end in outages):
            continue
        fixes[k] = truth[k] + error + sum((np.array([size, 0, 0]) for when, size in outliers if abs(t[k] - when) < 0.5 * every), np.zeros(3))
    return fixes
