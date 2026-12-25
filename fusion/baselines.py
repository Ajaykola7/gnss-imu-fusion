"""What you get without the filter: GPS alone, and a motion model without an IMU."""

from __future__ import annotations

import numpy as np


def hold_last_fix(t, fixes):
    """Each moment gets the most recent fix."""
    keys = sorted(fixes)
    out, j = np.zeros((len(t), 3)), 0
    for k in range(len(t)):
        while j + 1 < len(keys) and keys[j + 1] <= k:
            j += 1
        out[k] = fixes[keys[j]]
    return out


def constant_velocity(t, fixes, sigma=(2.0, 2.0, 4.0), accel=1.0, start_velocity=None):
    """A Kalman filter on position and velocity alone: between fixes it keeps going in a straight line."""
    x = np.zeros(6)
    first = min(fixes)
    x[:3] = fixes[first]
    if start_velocity is not None:
        x[3:] = start_velocity
    P = np.diag([sigma[0] ** 2, sigma[1] ** 2, sigma[2] ** 2, 4, 4, 4]).astype(float)
    R, H = np.diag(np.square(sigma)), np.hstack([np.eye(3), np.zeros((3, 3))])
    out = np.zeros((len(t), 3))
    out[0] = x[:3]
    for k in range(1, len(t)):
        dt = t[k] - t[k - 1]
        F = np.eye(6)
        F[:3, 3:] = dt * np.eye(3)
        q = accel ** 2 * np.block([[dt ** 3 / 3 * np.eye(3), dt ** 2 / 2 * np.eye(3)], [dt ** 2 / 2 * np.eye(3), dt * np.eye(3)]])
        x, P = F @ x, F @ P @ F.T + q
        if k in fixes:
            S = H @ P @ H.T + R
            K = P @ H.T @ np.linalg.inv(S)
            x = x + K @ (fixes[k] - H @ x)
            P = (np.eye(6) - K @ H) @ P
        out[k] = x[:3]
    return out
