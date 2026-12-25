# gnss-imu-fusion

A car's position from its IMU and GPS, fused with an error-state Kalman filter and tested on a real drive from the
KITTI dataset with two long GPS outages. It adds the pieces real navigation filters need: a no-sliding constraint for
wheeled vehicles, a model of how GPS errors wander, an outlier test, recovery when the filter gets lost, and a
smoother for offline use. A simulated drive with exact truth checks that the filter is honest about its own errors.

![One run on the KITTI drive](docs/kitti_run.png)

## Results

KITTI raw drive 2011_09_30_0027: 115 seconds, 692 m through a residential area, IMU readings at 10 Hz. GPS fixes once a
second, with no GPS from 25 to 45 s and from 65 to 95 s. Means over 50 runs, each with different GPS noise and a
different error in the starting state. Horizontal error against the reference:

| Method | Whole drive (RMS) | While GPS is there | Worst during outages | At the end of the 20 s outage | At the end of the 30 s outage | Heading (RMS) |
|---|---|---|---|---|---|---|
| GPS only, last fix | 44.44 m | 4.47 m | 149.31 m | 92.70 m | 149.31 m | - |
| GPS with a motion model, no IMU | 94.32 m | 3.62 m | 315.50 m | 189.90 m | 315.50 m | - |
| IMU only, from a known start | 121.57 m | 140.27 m | 183.78 m | 14.12 m | 183.78 m | 0.72° |
| IMU + GPS (error-state Kalman filter) | 15.29 m | 2.96 m | 57.95 m | 40.39 m | 46.33 m | 3.18° |
| + no sliding sideways | 3.24 m | 2.72 m | 6.48 m | 4.21 m | 4.35 m | 1.67° |
| + GPS error carried as a state | 2.85 m | 2.41 m | 5.96 m | 3.66 m | 3.84 m | 1.53° |
| + smoother (offline) | **2.08 m** | **2.02 m** | **3.21 m** | **1.94 m** | **2.32 m** | **0.90°** |

Each "+" row adds to the row above it. What the table shows:

- **GPS alone fails in outages**, and a motion model makes it worse: it keeps driving straight while the car turns.
- **The IMU alone drifts**: 184 m off by the end, from a perfect start.
- **The plain filter is good with GPS but drifts 40 to 58 m in each outage.** Its heading is poor (3.18°): position
  fixes only reveal heading while the car speeds up or turns.
- **The no-sliding constraint cuts the outage error by about 9 times** (57.95 m to 6.48 m worst case). A car's wheels
  stop it moving sideways or upwards relative to itself; told so, the filter can work out its heading from its own
  velocity.
- **Carrying the GPS error as a state** helps a little more, and above all makes the filter honest (next table).
- **The smoother** lets every moment use the fixes that came after it too, which closes the outages from both ends.
  It only works offline, for mapping or for making reference paths.

### Is the filter honest about its errors?

A filter's covariance says how wrong it thinks it is. If that is too small, it ignores good measurements and anything
built on top of it (outlier tests, sensor fusion with other sources) goes wrong. On the KITTI drive, the share of
moments where the true horizontal error fell inside the filter's own 95% ellipse:

| Filter | Inside its 95% ellipse | Honest would be |
|---|---|---|
| + no sliding sideways (15 states) | 68% | 95% |
| + GPS error carried as a state (18 states) | 98% | 95% |
| + smoother | 96% | 95% |

The GPS errors in these runs wander slowly, with a 30 s time scale, as real GPS errors do (atmosphere, satellite
geometry, reflections). A filter that treats every fix as fresh believes ten fixes are ten times better than one, and
becomes overconfident. Three more states for the GPS error fix that.

On a simulated drive, where every error is known exactly (50 drives of 120 s, IMU at 100 Hz with noise and constant
biases, GPS with fresh errors and the same outages):

| Check | Result | Honest would be |
|---|---|---|
| NEES, all 15 error states | 13.7 on average, 90% of runs between 9.4 and 19.6 | 15 |
| Accelerometer bias recovered | to within 18% of its size (median) | |
| Gyro bias recovered | to within 11% of its size (median) | |
| Horizontal error | 1.85 m | |

NEES is the squared error weighted by the inverse covariance; its average should equal the number of states.

### Bad fixes

Three GPS fixes 25 m off (at 15, 55 and 105 s). Worst horizontal error in the 5 s after each, mean over 50 runs:

| | Worst error |
|---|---|
| With the outlier test | 4.2 m |
| Without it | 9.9 m |

The test rejects a fix when it is too far from the prediction for the filter's own uncertainty (chi-square, 99.9%).
That test alone would be dangerous: a filter that is truly lost would reject every fix forever. So the third
rejection in a row is accepted, and the filter first widens its position uncertainty to the size of the disagreement.
A test starts the filter 200 m off and sure of itself: it rejects the fixes at 1 s and 2 s, takes the one at 3 s, and
is 4.3 m off right after it.

## How it works

**The error-state Kalman filter** ([`fusion/eskf.py`](fusion/eskf.py)) keeps the full state (position, velocity,
attitude as a rotation matrix, accelerometer bias, gyro bias) as it is, and only estimates a small error in it: 15
numbers, with the attitude error as a small rotation vector. Each IMU reading moves the full state forward. Each
correction is added to the full state, and the error starts again from zero. This keeps the attitude a proper
rotation and the linearisation accurate, which is why most real navigation filters work this way.

- **Prediction**: the IMU's specific force is rotated into the east-north-up frame, gravity is added back, and the
  result is integrated. The transition matrix is checked column by column against finite differences of the motion
  itself in the tests.
- **GPS update**: a position fix, with the chi-square outlier test and the lost-filter rule above.
- **No sliding**: sideways and upward velocity in the car's frame are measured as zero (0.1 m/s noise) at every IMU
  step.
- **GPS error states** (optional, 18 states): the GPS error is a first-order Gauss-Markov process, decaying by
  exp(-dt/30 s) with matching process noise. A fix then measures position plus GPS error, with only 0.3 m of fresh
  noise.
- **Covariance updates** use the Joseph form, which keeps the covariance symmetric and positive, and the reset after
  each correction accounts for the error frame rotating with the correction.
- **The smoother** ([`eskf.smooth`](fusion/eskf.py)) is a Rauch-Tung-Striebel pass backwards over the stored filter
  steps.

**Baselines** ([`fusion/baselines.py`](fusion/baselines.py)): holding the last fix, and a constant-velocity Kalman
filter on GPS alone.

## Limits

- **The GPS fixes are made, not measured.** KITTI's raw data has the output of an OXTS RT3003 (RTK GPS combined with
  its own IMU), good to a few centimetres, but not the raw GPS fixes. The fixes here are that reference plus
  simulated noise (2 m east and north, 4 m up, wandering with a 30 s time scale). The reference doubles as the truth.
- **The IMU is better than a phone or a cheap car IMU.** The readings come from the same OXTS unit, at 10 Hz, and may
  be filtered inside it. A consumer IMU would drift faster, and the benefit of the no-sliding constraint and the
  smoother would be larger still.
- **One drive, 115 s.** The 50 runs vary the GPS noise and the starting error, not the road.
- **Small-area assumptions**: a flat local east-north-up frame, constant gravity (9.81 m/s²), no Earth rotation, and
  the IMU at the car's reference point (no lever arm). All are fine over 700 m and 2 minutes, not for long drives or
  an aircraft.
- The noise settings were set by hand for this IMU, not tuned on the results.

## Run it

Python 3.9 or later.

```bash
pip install -r requirements.txt
python3 -m unittest discover -s tests -t .
```

The tests need no data. For the KITTI numbers, download the synced drive 2011_09_30_drive_0027 from the
[KITTI raw data page](https://www.cvlibs.net/datasets/kitti/raw_data.php) (only its `oxts` folder is read). KITTI is
licensed CC BY-NC-SA 3.0, so it is not included here.

```bash
python3 scripts/benchmark.py kitti --drive /path/to/2011_09_30_drive_0027_sync     # about 4 minutes
python3 scripts/benchmark.py simulated                                              # about 2 minutes
python3 scripts/plot.py --drive /path/to/2011_09_30_drive_0027_sync
```

Results are written to `results/`, the figure to `docs/`.

## Layout

| Path | What it holds |
|---|---|
| `fusion/eskf.py` | The error-state filter, its updates and the smoother |
| `fusion/rotation.py` | Rotation matrices, the exponential map, Euler angles |
| `fusion/kitti.py` | Reads OXTS records; latitude and longitude to east-north-up |
| `fusion/simulate.py` | A drive with exact IMU readings, IMU noise and biases, GPS fixes with outages and outliers |
| `fusion/baselines.py` | GPS-only baselines |
| `scripts/benchmark.py` | Every number in this README |
| `scripts/plot.py` | The figure |
| `tests/` | 19 tests: rotations, coordinates, reading a drive's files, timestamps, the transition matrix against finite differences, filter honesty (NEES), bias learning, the smoother, outliers, recovery, the no-sliding update, the simulation, baselines on a straight line and through a turn |

## Where the numbers come from

Every number in this README comes from running the code in this repository.

## License

MIT, see [LICENSE](LICENSE).
