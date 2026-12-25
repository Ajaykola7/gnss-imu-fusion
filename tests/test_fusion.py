import pathlib
import tempfile
import unittest
from dataclasses import replace

import numpy as np

from fusion import baselines, eskf, kitti, rotation, simulate

P0 = np.diag([4.0] * 3 + [0.25] * 3 + [1e-4] * 3 + [0.0025] * 3 + [4e-6] * 3)


def honest_start(drive, rng):
    """The true start moved by an error of the size P0 claims."""
    truth = eskf.State(drive.position[0], drive.velocity[0], drive.attitude[0])
    return truth.plus(rng.normal(0, 1, 15) * np.sqrt(np.diag(P0)))


class Rotations(unittest.TestCase):
    def test_exp_and_log(self):
        rng = np.random.default_rng(0)
        for w in rng.normal(0, 1, (20, 3)):
            R = rotation.exp(w)
            np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-12)
            self.assertAlmostEqual(np.linalg.det(R), 1.0)
            np.testing.assert_allclose(rotation.log(R), w if np.linalg.norm(w) < np.pi else rotation.log(R), atol=1e-9)
        np.testing.assert_allclose(rotation.exp([0, 0, 1e-12]), np.eye(3), atol=1e-12)
        np.testing.assert_allclose(rotation.skew([1, 2, 3]) @ [4, 5, 6], np.cross([1, 2, 3], [4, 5, 6]))

    def test_euler_angles(self):
        np.testing.assert_allclose(rotation.from_euler(0.1, 0.2, 0.3), rotation.exp([0, 0, 0.3]) @ rotation.exp([0, 0.2, 0]) @ rotation.exp([0.1, 0, 0]), atol=1e-12)
        np.testing.assert_allclose(rotation.from_euler(0, 0, np.pi / 2) @ [1, 0, 0], [0, 1, 0], atol=1e-12)        # facing north
        self.assertAlmostEqual(rotation.yaw_of(rotation.from_euler(0.05, -0.1, 2.0)), 2.0)


class Kitti(unittest.TestCase):
    def test_east_north_up(self):
        origin = (49.0, 8.4, 110.0)
        np.testing.assert_allclose(kitti.enu(49.0, 8.4, 120.0, origin), [0, 0, 10], atol=1e-6)
        s = np.sin(np.radians(49.0)) ** 2
        meridian = kitti.A * (1 - kitti.E2) / (1 - kitti.E2 * s) ** 1.5 + 110                       # radii of curvature at 49 degrees north
        prime = kitti.A / np.sqrt(1 - kitti.E2 * s) + 110
        self.assertAlmostEqual(kitti.enu(49.001, 8.4, 110.0, origin)[1], meridian * np.radians(0.001), delta=0.01)      # about 111.2 m
        self.assertAlmostEqual(kitti.enu(49.0, 8.401, 110.0, origin)[0], prime * np.cos(np.radians(49.0)) * np.radians(0.001), delta=0.01)

    def test_reading_a_drive(self):
        row = np.zeros(30)
        row[:3], row[5] = (49.0, 8.4, 110.0), 0.5                                     # latitude, longitude, altitude; yaw
        row[6], row[7], row[10] = 2.0, 3.0, 0.25                                      # velocity north, east, up: the file's order
        row[11:14], row[17:20] = (0.1, 0.2, 9.8), (0.01, 0.02, 0.03)
        north = row.copy()
        north[0] += 1e-5
        with tempfile.TemporaryDirectory() as folder:
            data = pathlib.Path(folder) / "oxts" / "data"
            data.mkdir(parents=True)
            np.savetxt(data / "0000000000.txt", row[None])
            np.savetxt(data / "0000000001.txt", north[None])
            (data.parent / "timestamps.txt").write_text("2011-09-30 12:00:00.000000000\n2011-09-30 12:00:00.100000000\n")
            record = kitti.read(folder)
        np.testing.assert_allclose(record.t, [0, 0.1])
        np.testing.assert_allclose(record.velocity[0], [3.0, 2.0, 0.25])              # east, north, up
        np.testing.assert_allclose(record.position, [[0, 0, 0], [0, 1.112, 0]], atol=2e-3)
        np.testing.assert_allclose(record.force[0], [0.1, 0.2, 9.8])
        np.testing.assert_allclose(record.turn_rate[1], [0.01, 0.02, 0.03])
        np.testing.assert_allclose(record.attitude[0] @ [1, 0, 0], [np.cos(0.5), np.sin(0.5), 0], atol=1e-12)

    def test_timestamps_keep_nanoseconds(self):
        with tempfile.NamedTemporaryFile("w", suffix=".txt") as f:
            f.write("2011-09-30 12:40:25.563262528\n2011-09-30 12:40:25.666976000\n2011-09-30 12:40:26.000000001\n")
            f.flush()
            np.testing.assert_allclose(kitti.timestamps(f.name), [0, 0.103713472, 0.436737473], atol=1e-9)


class Motion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.drive = simulate.drive(duration=60.0)

    def test_perfect_readings_follow_the_drive(self):
        d, state = self.drive, eskf.State(self.drive.position[0], self.drive.velocity[0], self.drive.attitude[0])
        for k in range(1, len(d.t)):
            state, _ = eskf.propagate(state, 0.5 * (d.force[k - 1] + d.force[k]), 0.5 * (d.turn_rate[k - 1] + d.turn_rate[k]), d.t[k] - d.t[k - 1])
        self.assertLess(np.linalg.norm(state.position - d.position[-1]), 0.05)
        self.assertLess(np.linalg.norm(rotation.log(state.attitude.T @ d.attitude[-1])), 1e-4)

    def test_transition_matrix_matches_the_motion(self):
        """Each column of the transition matrix: how a small error in one number grows over one step."""
        rng = np.random.default_rng(1)
        state = eskf.State(rng.normal(0, 5, 3), rng.normal(0, 5, 3), rotation.exp(rng.normal(0, 1, 3)), rng.normal(0, 0.1, 3), rng.normal(0, 0.01, 3))
        force, turn, dt, eps = np.array([0.5, -0.2, 9.9]), np.array([0.05, -0.02, 0.3]), 0.01, 1e-6
        moved, Phi = eskf.propagate(state, force, turn, dt)
        for j in range(15):
            e = np.zeros(15)
            e[j] = eps
            column = (eskf.propagate(state.plus(e), force, turn, dt)[0].minus(moved) - eskf.propagate(state.plus(-e), force, turn, dt)[0].minus(moved)) / (2 * eps)
            np.testing.assert_allclose(Phi[:, j], column, atol=2e-5, err_msg=f"column {j}")


class Filtering(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.drive = simulate.drive(duration=60.0)

    def run_filter(self, seed, outages=(), noise=None, wander=None, sideways=True):
        rng = np.random.default_rng(seed)
        force, turn, ba, bg = simulate.imu_readings(self.drive, rng)
        fixes = simulate.gps_fixes(self.drive.t, self.drive.position, rng, outages=outages, correlation_time=wander)
        return eskf.run(honest_start(self.drive, rng), P0, self.drive.t, force, turn, fixes, noise=noise, sideways=sideways), ba, bg

    def test_honest_about_its_own_errors(self):
        """With the noise it was told about, the filter's errors match its covariance: NEES averages 15."""
        values = []
        for seed in range(4):
            steps, ba, bg = self.run_filter(seed)
            for k in range(1500, len(steps), 25):
                truth = eskf.State(self.drive.position[k], self.drive.velocity[k], self.drive.attitude[k], ba, bg)
                e = truth.minus(steps[k].state)
                values.append(e @ np.linalg.solve(steps[k].covariance, e))
        self.assertTrue(10 < np.mean(values) < 21, np.mean(values))

    def test_learns_the_accelerometer_bias(self):
        steps, ba, _ = self.run_filter(5)
        self.assertLess(np.linalg.norm(steps[-1].state.accel_bias - ba), 0.5 * np.linalg.norm(ba))

    def test_smoother_beats_the_filter(self):
        steps, _, _ = self.run_filter(2, outages=((20.0, 35.0),))
        smoothed = eskf.smooth(steps)
        error = lambda s: np.sqrt(np.mean(np.sum((eskf.positions(s) - self.drive.position) ** 2, 1)))     # noqa: E731
        self.assertLess(error(smoothed), 0.8 * error(steps))
        np.testing.assert_allclose(smoothed[-1].state.position, steps[-1].state.position)               # the last one knows everything already
        self.assertTrue(np.all(eskf.sigmas(smoothed)[:, 0] <= eskf.sigmas(steps)[:, 0] + 1e-9))

    def test_wandering_gps_error_states(self):
        steps, _, _ = self.run_filter(3, noise=eskf.Noise(gps_wander=30.0), wander=30.0)
        self.assertEqual(steps[-1].covariance.shape, (18, 18))
        smoothed = eskf.smooth(steps)
        self.assertEqual(len(smoothed[0].state.minus(steps[0].state)), 18)
        f = eskf.Filter(replace(steps[-1].state, gps_error=np.array([3.0, 0, 0])), steps[-1].covariance, eskf.Noise(gps_wander=30.0))
        f.predict(np.array([0, 0, 9.81]), np.zeros(3), 3.0)
        np.testing.assert_allclose(f.state.gps_error, [3 * np.exp(-0.1), 0, 0])
        before = f.state
        self.assertTrue(f.gps(before.position + before.gps_error))                    # the fix it expects: its position plus the GPS error
        np.testing.assert_allclose(f.state.position, before.position, atol=1e-9)
        np.testing.assert_allclose(f.state.gps_error, before.gps_error, atol=1e-9)

    def test_one_bad_fix_is_refused(self):
        rng = np.random.default_rng(4)
        force, turn, _, _ = simulate.imu_readings(self.drive, rng)
        fixes = simulate.gps_fixes(self.drive.t, self.drive.position, rng, outliers=((40.0, 30.0),))
        steps = eskf.run(honest_start(self.drive, rng), P0, self.drive.t, force, turn, fixes)
        rejected = [s.t for s in steps if s.rejected]
        self.assertEqual(rejected, [steps[min(k for k in fixes if self.drive.t[k] >= 39.5)].t])
        self.assertLess(np.linalg.norm(steps[4100].state.position - self.drive.position[4100]), 5)

    def test_a_lost_filter_finds_its_way_back(self):
        """Started 200 m off and sure of itself: the first fixes look like outliers, but the third is taken."""
        rng = np.random.default_rng(6)
        force, turn, _, _ = simulate.imu_readings(self.drive, rng)
        fixes = simulate.gps_fixes(self.drive.t, self.drive.position, rng)
        start = eskf.State(self.drive.position[0] + [200.0, 0, 0], self.drive.velocity[0], self.drive.attitude[0])
        steps = eskf.run(start, P0, self.drive.t, force, turn, fixes)
        self.assertEqual(sum(s.rejected for s in steps[:300]), 2)
        self.assertLess(np.linalg.norm(steps[-1].state.position - self.drive.position[-1]), 5)
        self.assertLess(np.linalg.norm(steps[300].state.position - self.drive.position[300]), 10)            # right after the third fix

    def test_wheels_stop_sideways_sliding(self):
        R = rotation.from_euler(0, 0, 0.7)
        f = eskf.Filter(eskf.State(np.zeros(3), R @ [10.0, 2.0, 0.5], R), P0.copy(), gate=False)
        for _ in range(3):                                                              # three time steps' worth
            f.no_sliding()
        body = f.state.attitude.T @ f.state.velocity
        self.assertLess(abs(body[1]), 0.1)
        self.assertLess(abs(body[2]), 0.1)
        self.assertAlmostEqual(body[0], 10.0, delta=0.2)


class Simulation(unittest.TestCase):
    def test_readings_match_the_motion(self):
        d = simulate.drive(duration=20.0)
        accel = np.einsum("nij,nj->ni", d.attitude, d.force) + eskf.GRAVITY
        np.testing.assert_allclose(accel[1:-1], (d.velocity[2:] - d.velocity[:-2]) / 0.02, atol=0.02)
        np.testing.assert_allclose((d.position[2:] - d.position[:-2]) / 0.02, d.velocity[1:-1], atol=0.01)

    def test_fix_schedule(self):
        t = np.arange(0, 30.0001, 0.01)
        fixes = simulate.gps_fixes(t, np.zeros((len(t), 3)), np.random.default_rng(0), outages=((10.0, 15.0),), outliers=((20.0, 100.0),))
        times = t[sorted(fixes)]
        np.testing.assert_allclose(times, [s for s in range(31) if not 10 <= s < 15], atol=1e-9)
        self.assertGreater(fixes[2000][0], 90)
        self.assertLess(np.abs(fixes[1900]).max(), 20)


class Baselines(unittest.TestCase):
    def test_last_fix(self):
        t = np.arange(6.0)
        fixes = {0: np.zeros(3), 3: np.ones(3)}
        out = baselines.hold_last_fix(t, fixes)
        np.testing.assert_allclose(out[:, 0], [0, 0, 0, 1, 1, 1])

    def test_straight_line(self):
        t = np.arange(0, 20.0001, 0.1)
        truth = np.stack([3 * t, -t, 0 * t], 1)
        fixes = {k: truth[k] for k in range(0, len(t), 10)}
        out = baselines.constant_velocity(t, fixes, sigma=(0.01, 0.01, 0.01), start_velocity=[3, -1, 0])
        np.testing.assert_allclose(out, truth, atol=1e-6)

    def test_follows_a_turn(self):
        t = np.arange(0, 60.0001, 0.1)
        truth = np.stack([np.where(t < 30, 5 * t, 150.0), np.where(t < 30, 0.0, 5 * (t - 30)), 0 * t], 1)      # east, then north
        fixes = {k: truth[k] for k in range(0, len(t), 10)}
        out = baselines.constant_velocity(t, fixes, sigma=(1.0, 1.0, 1.0), start_velocity=[5, 0, 0])
        self.assertLess(np.linalg.norm(out[-1] - truth[-1]), 1.0)                     # it must not settle on the old heading


if __name__ == "__main__":
    unittest.main()
