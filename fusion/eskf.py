"""Error-state Kalman filter for an IMU with GPS, and the Rauch-Tung-Striebel smoother on top of it.

The full state (position, velocity, attitude, accelerometer and gyro bias) is carried as is. The filter only
estimates a small error in it, with 15 numbers: errors in position, velocity, attitude (a small rotation), and
the two biases. Each correction is added to the full state and the error starts again from zero.

Optionally three more numbers carry the GPS error itself. Real GPS errors wander slowly over tens of seconds
(atmosphere, satellite geometry, reflections), so successive fixes share most of their error. A filter that
treats each fix as fresh believes ten fixes are ten times as good as one, and becomes overconfident.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from . import rotation

GRAVITY = np.array([0.0, 0.0, -9.81])
P, V, TH, BA, BG, GE = (slice(3 * k, 3 * k + 3) for k in range(6))
CHI2_3, CHI2_2 = 16.27, 13.82                                                                # 99.9% gates


@dataclass
class State:
    position: np.ndarray
    velocity: np.ndarray
    attitude: np.ndarray                    # body to navigation frame
    accel_bias: np.ndarray = field(default_factory=lambda: np.zeros(3))
    gyro_bias: np.ndarray = field(default_factory=lambda: np.zeros(3))
    gps_error: np.ndarray = None            # only when the filter models the GPS error

    def plus(self, d):
        """This state moved by an error vector d (15 or 18 numbers)."""
        return State(self.position + d[P], self.velocity + d[V], self.attitude @ rotation.exp(d[TH]), self.accel_bias + d[BA], self.gyro_bias + d[BG],
                     None if self.gps_error is None else self.gps_error + d[GE])

    def minus(self, other):
        """The error vector that moves `other` to this state."""
        parts = [self.position - other.position, self.velocity - other.velocity, rotation.log(other.attitude.T @ self.attitude),
                 self.accel_bias - other.accel_bias, self.gyro_bias - other.gyro_bias]
        if self.gps_error is not None:
            parts.append(self.gps_error - other.gps_error)
        return np.concatenate(parts)


@dataclass
class Noise:
    """Continuous-time noise densities, and the measurement noise."""
    accel: float = 0.05                     # m/s^2 per sqrt(Hz)
    gyro: float = 0.002                     # rad/s per sqrt(Hz)
    accel_bias: float = 1e-3                # m/s^3 per sqrt(Hz): how fast the bias may wander
    gyro_bias: float = 1e-5                 # rad/s^2 per sqrt(Hz)
    gps: tuple = (2.0, 2.0, 4.0)            # metres, east, north, up
    sideways: float = 0.1                   # m/s: how much a car may slide sideways or up
    gps_wander: float = None                # seconds: carry the GPS error as a state that wanders with this time scale
    gps_fresh: float = 0.3                  # metres: the part of each fix's error that is new, when the rest is carried


def propagate(state, force, turn, dt):
    """Move the state over dt with the IMU readings averaged over that time. Returns the state and the transition matrix."""
    w, f = turn - state.gyro_bias, force - state.accel_bias
    attitude = state.attitude @ rotation.exp(w * dt)
    middle = state.attitude @ rotation.exp(w * dt / 2)
    accel = middle @ f + GRAVITY
    velocity = state.velocity + accel * dt
    position = state.position + state.velocity * dt + 0.5 * accel * dt ** 2
    F = np.zeros((15, 15))
    F[P, V] = np.eye(3)
    F[V, TH] = -middle @ rotation.skew(f)
    F[V, BA] = -middle
    F[TH, TH] = -rotation.skew(w)
    F[TH, BG] = -np.eye(3)
    Fd = F * dt
    return State(position, velocity, attitude, state.accel_bias, state.gyro_bias), np.eye(15) + Fd + 0.5 * Fd @ Fd


def process_noise(noise, dt):
    Q = np.zeros((15, 15))
    for part, density in ((V, noise.accel), (TH, noise.gyro), (BA, noise.accel_bias), (BG, noise.gyro_bias)):
        Q[part, part] = density ** 2 * dt * np.eye(3)
    return Q


@dataclass
class Step:
    """What the smoother needs from each step of the filter."""
    t: float
    state: State
    covariance: np.ndarray
    predicted: State = None
    predicted_covariance: np.ndarray = None
    transition: np.ndarray = None           # from the previous step to this one
    rejected: bool = False


class Filter:
    def __init__(self, state, covariance, noise=None, sideways=True, gate=True):
        self.noise = noise or Noise()
        if self.noise.gps_wander and state.gps_error is None:
            state = replace(state, gps_error=np.zeros(3))
            covariance = np.block([[covariance, np.zeros((15, 3))], [np.zeros((3, 15)), np.diag(np.square(self.noise.gps))]])
        self.state, self.P, self.n = state, covariance.copy(), len(covariance)
        self.sideways, self.gate = sideways, gate
        self.refused = 0                          # GPS fixes rejected in a row

    def predict(self, force, turn, dt):
        state, Phi = propagate(self.state, force, turn, dt)
        Q = process_noise(self.noise, dt)
        if self.n == 18:
            a = np.exp(-dt / self.noise.gps_wander)                                         # first-order Gauss-Markov
            state.gps_error = a * self.state.gps_error
            Phi = np.block([[Phi, np.zeros((15, 3))], [np.zeros((3, 15)), a * np.eye(3)]])
            Q = np.block([[Q, np.zeros((15, 3))], [np.zeros((3, 15)), np.diag(np.square(self.noise.gps)) * (1 - a * a)]])
        self.state = state
        self.P = Phi @ self.P @ Phi.T + Q
        return Phi

    def _correct(self, residual, H, R, gate, force=False):
        S = H @ self.P @ H.T + R
        if self.gate and not force and residual @ np.linalg.solve(S, residual) > gate:
            return False
        K = self.P @ H.T @ np.linalg.inv(S)
        d = K @ residual
        self.state = self.state.plus(d)
        A = np.eye(self.n) - K @ H
        self.P = A @ self.P @ A.T + K @ R @ K.T                                             # Joseph form keeps P symmetric and positive
        G = np.eye(self.n)
        G[TH, TH] -= 0.5 * rotation.skew(d[TH])                                            # the error frame moved with the correction
        self.P = G @ self.P @ G.T
        return True

    def gps(self, position):
        """A position fix. Returns False if it was rejected as an outlier.

        One fix far from the prediction is more likely wrong than the filter. Several in a row that all disagree mean
        the filter itself is off, after a long outage for example, so the third one is accepted whatever it says. The
        filter then admits it was lost: its position uncertainty grows to the size of the disagreement first, or it
        would only move part of the way and refuse the next fix again.
        """
        H = np.zeros((3, self.n))
        H[:, P] = np.eye(3)
        predicted, R = self.state.position, np.diag(np.square(self.noise.gps))
        if self.n == 18:
            H[:, GE] = np.eye(3)
            predicted, R = predicted + self.state.gps_error, self.noise.gps_fresh ** 2 * np.eye(3)
        lost = self.refused >= 2
        if lost:
            self.P[P, P] += np.diag(np.square(position - predicted))
        accepted = self._correct(position - predicted, H, R, CHI2_3, force=lost)
        self.refused = 0 if accepted else self.refused + 1
        return accepted

    def no_sliding(self):
        """A car's wheels stop it moving sideways or up relative to itself: those two velocities are close to zero."""
        R, v = self.state.attitude, self.state.velocity
        body = R.T @ v
        H = np.zeros((2, self.n))
        H[:, V] = R.T[1:]
        H[:, TH] = rotation.skew(body)[1:]
        return self._correct(-body[1:], H, self.noise.sideways ** 2 * np.eye(2), CHI2_2)


def run(start, covariance, t, force, turn, fixes, noise=None, sideways=True, gate=True):
    """Filter a whole drive. fixes: {index: position} for the samples with a GPS fix. Returns the list of steps."""
    f = Filter(start, covariance, noise, sideways, gate)
    steps = [Step(t[0], f.state, f.P.copy())]
    for k in range(1, len(t)):
        Phi = f.predict(0.5 * (force[k - 1] + force[k]), 0.5 * (turn[k - 1] + turn[k]), t[k] - t[k - 1])
        step = Step(t[k], None, None, f.state, f.P.copy(), Phi)
        if f.sideways:
            f.no_sliding()
        if k in fixes:
            step.rejected = not f.gps(fixes[k])
        step.state, step.covariance = f.state, f.P.copy()
        steps.append(step)
    return steps


def smooth(steps):
    """Rauch-Tung-Striebel: let every estimate also use the measurements that came after it. Offline only."""
    out = [replace(steps[-1])]
    for k in range(len(steps) - 2, -1, -1):
        now, after = steps[k], steps[k + 1]
        C = now.covariance @ after.transition.T @ np.linalg.inv(after.predicted_covariance)
        later = out[-1]
        d = C @ later.state.minus(after.predicted)
        out.append(replace(now, state=now.state.plus(d),
                           covariance=now.covariance + C @ (later.covariance - after.predicted_covariance) @ C.T))
    return out[::-1]


def positions(steps):
    return np.array([s.state.position for s in steps])


def sigmas(steps):
    return np.sqrt(np.array([np.diag(s.covariance) for s in steps]))
