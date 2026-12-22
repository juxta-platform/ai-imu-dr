# Real-time IMU tracking

A Kalman filter and a centreline particle filter for a phone fixed in a car. One sample at a time: the Kalman filter runs on every IMU sample, and the particle filter takes one step every 0.1 s. Neither filter reads a later sample, and neither filter uses GPS.

This tree is the real-time path only. `evaluate.py` scores a result against GPS and draws a plot. It is not part of the deployed filter.

## Command

```
python make_map.py recording.csv --out-dir maps/run --stem occupancy
python run.py recording.csv --map occupancy.npy --centreline roads.json --seed 0 --out results/run
python run.py recording.csv --map occupancy.npy --centreline roads_z.json --terrain --seed 0 --out results/run
```

`make_map.py` writes the occupancy grid, its metadata, `occupancy_roads.json`, and `occupancy_roads_z.json` with a height sample every 5 m on each edge. Pass an existing `occupancy.npy` to add heights to a map that already has the road graph. Cached DEM tiles go in `dem/` beside the occupancy file; pass `--dem-dir` to reuse another cache. US maps use USGS 3DEP. Maps whose southern bound is north of 48° use NRCan HRDEM.

`--mount-rpy ROLL PITCH YAW` is the phone-to-car rotation in degrees. Leave it out when the CSV is already in the car frame.

The occupancy `.npy` is not read by the filter. Its sibling `*_metadata.json` (UTM origin and EPSG) turns the start fix into a map position. `--centreline` is the road graph JSON (`edges` with `pts`, `n0`, `n1`).

## Inputs

Per IMU sample, about 100 Hz:

- time, seconds from the start of the trimmed recording
- gyro, rad/s, three axes
- specific force, m/s^2, three axes (the phone's acceleration-including-gravity, negated)
- the phone's own attitude: roll, pitch, yaw in radians. Yaw is the magnetometer heading
- the age of that attitude sample, seconds. A heading older than 0.5 s is not a measurement

Once per trip:

- a start latitude and longitude. Today this is the first GPS fix of the recording, after the handling trim below. It is the only GPS value the filters use. The server has to get this from somewhere; the filters do not read a live GPS stream
- the map metadata and the road file
- the mount angles

`io_csv.py` reads a phone DeviceMotion CSV into those arrays. It is not part of the deployed filter. It drops samples at the start and end of the file while the phone is being handled (tilt above 15 deg or gyro norm above 0.5 rad/s, within 30 s of either end), rotates by the mount, and rounds the arrays through float32. In a real-time deployment, the filter itself assumes the first sample is already valid.

## Outputs

`run.py` writes one `.npz` and one `.json` per recording and seed.

Kalman filter, one row per sample: `v` (m/s), `p` (m), `stop`, `jolt`.

Particle filter, one row per 0.1 s step: `pf_xy` in the map frame, and the step inputs `pf_dt`, `pf_vx`, `pf_vy`, `pf_mag_yaw`, `pf_att_age`. The first row of `pf_xy` is the initial cloud, before any step. `p_enu` is that 10 Hz path interpolated onto the sample times, in the ENU frame of the start fix.

## Settings

All of them are in `config.py`

Kalman filter. Measurement noise is fixed at 0.1 (lateral) and 1.0 (up), so there is no learned covariance. Process noise and the initial covariance are the hand-set KITTI values. A stop is a 2 s window whose gyro mean is under 0.02 rad/s, whose accelerometer variation is under 0.03 m/s^2 after a 0.2 s average (so engine idle still counts as stopped), and whose specific force is within 0.5 m/s^2 of gravity. During a stop the velocity is measured as zero, the gyro bias is measured (`0.03` rad/s), and the velocity is then set to zero. At the first sample of each stop the car frame is measured as level, with 5 deg of noise, which is what learns the mount roll and pitch. Phone roll and pitch are a measurement only when they differ from the filter by more than 5 deg, and only every 10th sample. A jolt (gyro norm above 1.5 rad/s, or specific force more than 8 m/s^2 from gravity) skips the update until 0.1 s after the last such sample. The 0.1 s before the jolt is not skipped: that would need a future sample. The window length uses the median sample period of the recording.

Particle filter. 1000 particles on the road graph, one step every 0.1 s, driven by the mean Kalman velocity over that step rotated into the map frame. Each particle has a speed scale and a heading bias, and the bias is limited to ±30 deg. Below 0.5 m/s the particle is held still. The random walks are scaled by the square root of the real step time. The magnetometer heading reweights particles (weights 1 and 1) when the car is faster than 3 m/s and the heading is younger than 0.5 s.

Terrain (`--terrain`). The centreline JSON carries a road height per edge, and the barometer altitude is averaged over ±1 s after altimeter restarts (steps above 5 m) are removed. That average needs the next second of readings, so each particle-filter step runs 1 s late; the Kalman filter is not delayed. Every 10 m of travel each particle predicts the barometer from its own road height, a per-particle offset tracked by a one-number Kalman filter, and a per-particle height scale drawn at the start (std 0.03). The misfit, with sigma 3 m widened for steps shorter than 50 m, reweights the particle. A particle on a bridge or tunnel edge, or on an edge without height, is not checked and receives the mean weight of the checked ones. When the weighted-mean misfit is beyond 4 sigma the offsets are rebased and no particle is reweighted.

## Test vectors

A separate zip, not in this repo, holds the phone CSVs, the per-sample Kalman outputs, the per-step particle-filter inputs and estimates for seeds 0, 1 and 2, and the full-recording results used as the target. The Kalman filter is deterministic. The particle filter matches for a given seed and the same random-number generator; treat any other port as a statistical comparison. See the README inside the zip.

## Layout

| File | Role |
|---|---|
| `config.py` | Every constant |
| `kalman.py` | One-sample Kalman filter, stop detector, jolt detector |
| `particle_filter.py` | Road graph and one particle-filter step |
| `run.py` | The loop and the command line |
| `io_csv.py` | CSV reader. Not part of the deployed filter |
| `make_map.py` | Occupancy grid, metadata, OSM road graph, and road heights |
| `evaluate.py` | GPS score and plot. Not part of the deployed filter |

`kalman.py` and `particle_filter.py` depend on NumPy and SciPy (`scipy.linalg`). `evaluate.py` and `make_map.py` also use Matplotlib. `make_map.py` uses `tifffile` for NRCan tiles.
