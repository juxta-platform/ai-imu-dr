"""Real-time (streaming) KF + centreline PF on a saved CSV.

Processes one IMU sample at a time, exactly as the iOS app does:
  - KF at ~100 Hz: propagate + update each sample, online ZUPT detector.
  - PF at  ~10 Hz: every 0.1 s of accumulated KF velocity, one centreline step.

The final trajectory and metrics match the batch pipeline closely but not
exactly, because ZUPT detection is causal (ring buffer, not a look-ahead
rolling window) and the PF step boundaries fall on a wall-clock 0.1 s grid
rather than on sub-sampled IMU indices.

Usage (from src/):
    python pf/run_kf_pf_realtime.py data/our_data/recording.csv \\
        --map /path/to/occupancy.npy --centreline /path/to/roads.json \\
        --scale --seed 0 --out results/kf_pf_realtime
"""
import argparse
import collections
import copy
import json
import math
import os
import sys
import time as _time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np

from centreline_pf import (
    RoadGraph, init_road_particles, pf_step_road, estimate_road,
    MagAid,
)
from eval_pf import metrics, path_velocity
from iphone_dataset import PhoneDataset
from main_iphone import PhoneArgs
from main_pf import load_phone_dataset, map_frame_pose, plot_pf, load_occupancy_map
from particle_filter import load_map_metadata
from utils import prepare_data
from utils_numpy_filter import NUMPYIEKF
from main_kitti import KITTIParameters
import pf_vec


# ---------------------------------------------------------------------------
# Online ZUPT detector (ring buffer, same thresholds as the batch detector)
# ---------------------------------------------------------------------------

class ZUPTWindow:
    """Causal zero-velocity detector: a ring buffer of the last ``capacity``
    samples, same thresholds as NUMPYIEKF.detect_zupt."""

    def __init__(self, capacity=200, gyro_thresh=0.02, acc_std_thresh=0.10, gravity_tol=0.5, g=9.80655):
        self.capacity = capacity
        self.gyro_thresh = gyro_thresh
        self.acc_std_thresh = acc_std_thresh
        self.gravity_tol = gravity_tol
        self.g = g
        self._gyro = collections.deque(maxlen=capacity)
        self._ax = collections.deque(maxlen=capacity)
        self._ay = collections.deque(maxlen=capacity)
        self._az = collections.deque(maxlen=capacity)
        self._gyro_sum = 0.0
        self._ax_sum = 0.0; self._ax_sq = 0.0
        self._ay_sum = 0.0; self._ay_sq = 0.0
        self._az_sum = 0.0; self._az_sq = 0.0
        self._anorm_sum = 0.0

    def push(self, gyro_norm, acc):
        """Push one sample, return True if the window says the sensor is still."""
        if len(self._gyro) == self.capacity:
            old_g = self._gyro[0]
            self._gyro_sum -= old_g
            old_ax, old_ay, old_az = self._ax[0], self._ay[0], self._az[0]
            self._ax_sum -= old_ax; self._ax_sq -= old_ax ** 2
            self._ay_sum -= old_ay; self._ay_sq -= old_ay ** 2
            self._az_sum -= old_az; self._az_sq -= old_az ** 2
            self._anorm_sum -= math.sqrt(old_ax ** 2 + old_ay ** 2 + old_az ** 2)
        self._gyro.append(gyro_norm)
        self._gyro_sum += gyro_norm
        ax, ay, az = float(acc[0]), float(acc[1]), float(acc[2])
        self._ax.append(ax); self._ax_sum += ax; self._ax_sq += ax ** 2
        self._ay.append(ay); self._ay_sum += ay; self._ay_sq += ay ** 2
        self._az.append(az); self._az_sum += az; self._az_sq += az ** 2
        self._anorm_sum += math.sqrt(ax ** 2 + ay ** 2 + az ** 2)
        n = len(self._gyro)
        if n < self.capacity:
            return False
        gyro_mean = self._gyro_sum / n
        def std(s, sq):
            return math.sqrt(max(sq / n - (s / n) ** 2, 0.0))
        acc_std = max(std(self._ax_sum, self._ax_sq),
                      std(self._ay_sum, self._ay_sq),
                      std(self._az_sum, self._az_sq))
        grav_err = abs(self._anorm_sum / n - self.g)
        return gyro_mean < self.gyro_thresh and acc_std < self.acc_std_thresh and grav_err < self.gravity_tol


# ---------------------------------------------------------------------------
# Streaming IEKF (one sample at a time, matches the batch filter)
# ---------------------------------------------------------------------------

class StreamingIEKF:
    """One-sample-at-a-time IEKF, same maths as NUMPYIEKF."""

    def __init__(self, ang0, u0, cov_lat=0.1, cov_up=1.0, zaru_std=0.03, zupt_window_s=2.0):
        self._iekf = NUMPYIEKF()
        self._iekf.filter_parameters = KITTIParameters()
        self._iekf.set_param_attr()
        self._iekf.zaru_std = zaru_std
        self.Rot = NUMPYIEKF.from_rpy(ang0[0], ang0[1], ang0[2])
        self.v = np.zeros(3)
        self.p = np.zeros(3)
        self.b_omega = np.zeros(3)
        self.b_acc = np.zeros(3)
        self.Rot_c_i = np.eye(3)
        self.t_c_i = np.zeros(3)
        self.P = self._iekf.init_covariance()
        self._cov = np.array([cov_lat, cov_up])
        self._step = 0
        cap = max(1, int(round(zupt_window_s / 0.01)))
        self._zupt = ZUPTWindow(capacity=cap)
        # Pre-fill the ring buffer with the first IMU sample so the detector
        # can report stationary from sample 0, matching the batch detector's
        # edge-padding behaviour.
        gyro_norm0 = float(np.linalg.norm(u0[:3]))
        for _ in range(cap):
            self._zupt.push(gyro_norm0, u0[3:6])

    def step(self, u, dt):
        """Propagate + update one IMU sample. Returns (v, p, stationary)."""
        self.Rot, self.v, self.p, self.b_omega, self.b_acc, self.Rot_c_i, self.t_c_i, self.P = \
            self._iekf.propagate(self.Rot, self.v, self.p, self.b_omega, self.b_acc,
                                 self.Rot_c_i, self.t_c_i, self.P, u, dt)
        gyro_norm = float(np.linalg.norm(u[:3]))
        stationary = self._zupt.push(gyro_norm, u[3:6])
        self.Rot, self.v, self.p, self.b_omega, self.b_acc, self.Rot_c_i, self.t_c_i, self.P = \
            self._iekf.update(self.Rot, self.v, self.p, self.b_omega, self.b_acc,
                              self.Rot_c_i, self.t_c_i, self.P, u, self._step, self._cov, stationary)
        self._step += 1
        if self._step % 100 == 0:
            self.Rot = self._iekf.normalize_rot(self.Rot)
        if self._step % 1000 == 0:
            self.Rot_c_i = self._iekf.normalize_rot(self.Rot_c_i)
        return self.v.copy(), self.p.copy(), stationary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_cli():
    parser = argparse.ArgumentParser(description='Real-time (streaming) KF + centreline PF on a saved CSV.')
    parser.add_argument('csv', help='Path to the recording CSV.')
    parser.add_argument('--map', required=True)
    parser.add_argument('--centreline', required=True)
    parser.add_argument('--scale', action='store_true')
    parser.add_argument('--mag-road-weight', type=float, default=None)
    parser.add_argument('--mag-bias-weight', type=float, default=None)
    parser.add_argument('--gps', action='store_true')
    parser.add_argument('--gps_spawn', action='store_true')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--num-particles', type=int, default=1000)
    parser.add_argument('--out', default=None)
    parser.add_argument('--no-plot', action='store_true')
    parser.add_argument('--zupt-window', type=float, default=2.0, dest='zupt_window_s')
    parser.add_argument('--zaru-std', type=float, default=0.03)
    parser.add_argument('--fixed-cov', nargs=2, type=float, default=[0.1, 1.0])
    parser.add_argument('--rate-hz', type=float, default=10.0, dest='rate_hz')
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def load_recording(cli):
    """Load recording, same as run_kf_pf.load_recording."""
    csv_path = os.path.abspath(cli.csv)
    if not os.path.isfile(csv_path):
        raise SystemExit('CSV not found: {}'.format(csv_path))
    args = PhoneArgs()
    args.csv_path = csv_path
    args.test_sequences = [os.path.splitext(os.path.basename(csv_path))[0]]
    dataset = load_phone_dataset(args)
    name = dataset.datasets[0]
    t, ang_gt, p_gt, v_gt, u = prepare_data(args, dataset, name, 0, to_numpy=True)
    loaded = PhoneDataset.load(args.path_data_save, name)
    if 'lla0' not in loaded:
        raise SystemExit('Recording pickle has no lla0; the map start fix needs it.')
    gps = None
    if cli.gps or cli.gps_spawn:
        source = loaded
        if 'gps_accuracy' not in loaded or 'gps_age' not in loaded:
            from iphone_dataset import csv_to_mondict
            source = csv_to_mondict(csv_path, name)
        gps = {key: np.asarray(source[key], dtype=np.float64).reshape(-1)
               for key in ('gps_accuracy', 'gps_age')}
    return name, t, ang_gt, p_gt, v_gt, u, np.asarray(loaded['lla0'], dtype=np.float64), gps


def main():
    cli = parse_cli()
    name, t, ang_gt, p_gt, v_gt, u, lla0, gps = load_recording(cli)
    meta = load_map_metadata(cli.map)

    # ---- Streaming KF at full rate ----
    started = _time.time()
    kf = StreamingIEKF(ang_gt[0], u[0], cov_lat=cli.fixed_cov[0], cov_up=cli.fixed_cov[1],
                       zaru_std=cli.zaru_std, zupt_window_s=cli.zupt_window_s)
    N = len(t)
    v_all = np.zeros((N, 3))
    p_all = np.zeros((N, 3))
    zupt_mask = np.zeros(N, dtype=bool)
    for i in range(1, N):
        dt = float(t[i] - t[i - 1])
        v_all[i], p_all[i], zupt_mask[i] = kf.step(u[i], dt)
    kf_time = _time.time() - started
    print('Streaming KF: {:.1f} s, ZUPT {:.1f}%'.format(kf_time, 100.0 * zupt_mask.mean()))

    # ---- Prepare map-frame velocity for the PF ----
    prep = pf_vec.prepare_input(v_all, p_gt, lla0, meta)
    v_map = prep['v_map']

    # ---- Streaming PF at rate_hz ----
    pf_started = _time.time()
    graph = RoadGraph(cli.centreline)
    params = pf_vec.make_params('centreline', num_particles=cli.num_particles,
                                seed=cli.seed, use_scale=cli.scale)
    particles, rng = init_road_particles(graph, prep['init_xy'], params)
    step_prm = copy.copy(params)

    mag_aid = None
    if cli.mag_road_weight is not None or cli.mag_bias_weight is not None:
        mag_aid = MagAid(
            road_weight=0.1 if cli.mag_road_weight is None else cli.mag_road_weight,
            bias_weight=0.1 if cli.mag_bias_weight is None else cli.mag_bias_weight)
    mag_yaw = np.asarray(ang_gt[:, 2], dtype=np.float64)

    gps_sched = pf_vec.make_gps_schedule(
        t, prep['p_gt_map'] if gps else None,
        gps['gps_accuracy'] if gps else None,
        gps['gps_age'] if gps else None,
        pf_vec.GPS_INTERVAL_S)

    # Same step boundaries as pf_vec.step_schedule: a step ends at the first
    # sample at or past each 1/rate_hz mark, and its dt is the real gap.
    mark_k = 1
    last_b = 0
    cum = np.zeros(2)
    cum_last = np.zeros(2)
    est = estimate_road(particles, (particles[0].x, particles[0].y), params)
    last_xy = est['xy']

    pf_positions = [(0, est['p'])]
    pf_step_times = [float(t[0])]
    n_gps = 0
    n_gps_held = 0
    n_gps_spawn = 0
    gps_fixes = []
    frames = [(0, [])]

    for i in range(1, N):
        cum = cum + v_map[i, :2] * (t[i] - t[i - 1])

        at_mark = t[i] >= t[0] + mark_k / float(cli.rate_hz) - 1e-9
        if at_mark or i == N - 1:
            while t[i] >= t[0] + mark_k / float(cli.rate_hz) - 1e-9:
                mark_k += 1
            step_dt = float(t[i] - t[last_b])
            disp = cum - cum_last
            vx = float(disp[0] / step_dt)
            vy = float(disp[1] / step_dt)
            r = math.sqrt(step_dt / pf_vec.DT_REF)
            step_prm.heading_walk_sigma_rad = params.heading_walk_sigma_rad * r
            step_prm.heading_rate_walk_sigma_radps = params.heading_rate_walk_sigma_radps * r
            step_prm.scale_walk_sigma = params.scale_walk_sigma * r

            fix = None
            if gps_sched is not None:
                fix = gps_sched.fix(float(t[i]), i, math.hypot(vx, vy))

            cloud = particles
            particles, est, gps_applied, n_spawn = pf_step_road(
                particles, vx, vy, step_dt, graph, step_prm, rng, last_xy,
                mag=mag_aid,
                mag_yaw=math.nan if mag_aid is None else float(mag_yaw[i]),
                gps_xy=None if fix is None else fix[0],
                gps_radius_m=None if fix is None else fix[1],
                gps_spawn=cli.gps_spawn)
            if gps_applied:
                n_gps += 1
                n_gps_held += 0 if fix[2] else 1
                n_gps_spawn += 1 if n_spawn else 0
                gps_fixes.append((float(fix[0][0]), float(fix[0][1]), float(fix[1]), bool(fix[2])))
            last_xy = est['xy']
            pf_positions.append((i, est['p']))
            pf_step_times.append(float(t[i]))

            last_b = i
            cum_last = cum

    pf_time = _time.time() - pf_started
    total_time = _time.time() - started
    print('Streaming PF: {:.1f} s, total: {:.1f} s'.format(pf_time, total_time))

    # ---- Interpolate PF to full rate for scoring ----
    step_indices = np.array([idx for idx, _ in pf_positions])
    step_map = np.array([pos for _, pos in pf_positions])
    p_pf_full = pf_vec.to_full_rate(t, np.array(pf_step_times), pf_vec.map_to_enu(step_map, prep['init_xy'], prep['yaw']))
    p_kf = np.asarray(p_all, dtype=np.float64)

    pf_score = metrics(p_pf_full[::10], p_gt[::10], t[::10],
                       v=path_velocity(t, p_pf_full)[::10], v_gt=v_gt[::10])
    kf_score = metrics(p_kf[::10], p_gt[::10], t[::10], v=v_all[::10], v_gt=v_gt[::10])
    ate, rte, end, jumps = pf_score
    print('realtime  seed {}  ATE {:.1f} m  final {:.1f} m  RTE60 {:.1f} m  jumps {}  '
          'heading {:.1f} deg  speed scale {:.3f}'.format(
              cli.seed, ate, end, rte, jumps, pf_score.heading_deg, pf_score.speed_scale))
    print('Kalman filter  ATE {:.1f} m  final {:.1f} m  RTE60 {:.1f} m  jumps {}  '
          'heading {:.1f} deg  speed scale {:.3f}'.format(
              kf_score[0], kf_score[2], kf_score[1], kf_score[3], kf_score.heading_deg, kf_score.speed_scale))
    if cli.gps or cli.gps_spawn:
        print('GPS updates: {} ({} held)'.format(n_gps, n_gps_held))
    if cli.gps_spawn:
        print('GPS spawns: {}'.format(n_gps_spawn))

    # ---- Save ----
    repo = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    out_dir = os.path.abspath(cli.out) if cli.out else os.path.join(repo, 'results', 'kf_pf_realtime')
    os.makedirs(out_dir, exist_ok=True)
    tag = name + '_realtime_centreline'
    if cli.scale:
        tag += '_scale'
    if cli.mag_road_weight is not None or cli.mag_bias_weight is not None:
        tag += '_mag'
    if cli.gps_spawn:
        tag += '_gps_spawn'
    elif cli.gps:
        tag += '_gps'

    np.savez(os.path.join(out_dir, tag + '.npz'), t=t, p_enu=p_pf_full, p_gt=p_gt, v_kf=v_all)
    result = dict(
        traj=name, mode='realtime_centreline', seed=cli.seed,
        ate_m=ate, rte60_m=rte, final_m=end, jumps=jumps,
        heading_deg=pf_score.heading_deg, speed_scale=pf_score.speed_scale,
        kf_ate_m=kf_score[0], kf_rte60_m=kf_score[1], kf_final_m=kf_score[2],
        kf_heading_deg=kf_score.heading_deg, kf_speed_scale=kf_score.speed_scale,
        runtime_s=total_time, kf_runtime_s=kf_time, pf_runtime_s=pf_time,
        rate_hz=cli.rate_hz, zupt_window_s=cli.zupt_window_s, zaru_std=cli.zaru_std,
        zupt_pct=float(100.0 * zupt_mask.mean()),
    )
    if cli.gps or cli.gps_spawn:
        result['gps_interval_s'] = pf_vec.GPS_INTERVAL_S
        result['n_gps'] = n_gps
        result['n_gps_held'] = n_gps_held
    if cli.gps_spawn:
        result['n_gps_spawn'] = n_gps_spawn
    with open(os.path.join(out_dir, tag + '.json'), 'w') as f:
        json.dump(result, f, indent=1)
    print('Wrote {}'.format(os.path.join(out_dir, tag + '.json')))

    if cli.no_plot:
        return
    # Plot
    occ = load_occupancy_map(cli.map)
    b = step_indices
    p_kf_map = map_frame_pose(np.zeros_like(p_kf), np.zeros_like(p_kf), p_kf,
                               prep['yaw'], prep['init_xy'], 0.0)[2][b]
    particles_xy = np.array([[r.x, r.y] for r in particles], dtype=np.float64)
    particles_log_w = np.array([r.log_w for r in particles], dtype=np.float64)
    title = '{}  realtime  {} particles'.format(name, cli.num_particles)
    png = os.path.join(out_dir, tag + '.png')
    plot_pf(png, occ, step_map, p_kf_map, prep['p_gt_map'][b], particles_xy, particles_log_w, title,
            gps_fixes=gps_fixes)
    print('Wrote {}'.format(png))


if __name__ == '__main__':
    main()
