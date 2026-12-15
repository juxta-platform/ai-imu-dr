"""Real-time KF + centreline PF on a saved CSV.

One loop. At each IMU sample the script sees only that sample's gyro and
specific force, runs one Kalman step, and keeps the velocity. On the first
sample at or after each 0.1 s mark it takes one centreline step, using the
real time since the previous step. Nothing in the loop reads a later sample.

Usage (from src/):
    python pf/run_kf_pf_realtime.py data/our_data/recording.csv \\
        --map /path/to/occupancy.npy --centreline /path/to/roads.json \\
        --scale --seed 0 --out results/kf_pf_realtime

    python pf/run_kf_pf_realtime.py data/our_data/recording.csv \\
        --map /path/to/occupancy.npy --centreline /path/to/roads.json \\
        --scale --mag-road-weight 1 --mag-bias-weight 1 --seed 0 \\
        --zupt-hard --game-rv-meas --tilt-gap 5 --level-stops 5 --shock-gyro 1.5 --shock-delay \\
        --zupt-smooth 0.2 0.03 --stop-speed 0.5 --bias-bound 30 --no-plot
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
from main_pf import map_frame_pose, plot_pf, load_occupancy_map
from particle_filter import load_map_metadata
from run_kf_pf import load_recording
from utils_numpy_filter import NUMPYIEKF
from main_kitti import KITTIParameters
import pf_vec


# ---------------------------------------------------------------------------
# Online ZUPT detector (ring buffer, same thresholds as the batch detector)
# ---------------------------------------------------------------------------

class ZUPTWindow:
    """Causal zero-velocity detector: a ring buffer of the last ``capacity``
    samples, same thresholds as NUMPYIEKF.detect_zupt.

    ``smooth_n`` > 1: trailing average of that many accelerometer samples, then
    the existing variance window. Returns False until both buffers are full.
    """

    def __init__(self, capacity=200, gyro_thresh=0.02, acc_std_thresh=0.10, gravity_tol=0.5, g=9.80655,
                 smooth_n=0):
        self.capacity = capacity
        self.gyro_thresh = gyro_thresh
        self.acc_std_thresh = acc_std_thresh
        self.gravity_tol = gravity_tol
        self.g = g
        self.smooth_n = int(smooth_n) if smooth_n and smooth_n > 1 else 0
        self._gyro = collections.deque(maxlen=capacity)
        self._ax = collections.deque(maxlen=capacity)
        self._ay = collections.deque(maxlen=capacity)
        self._az = collections.deque(maxlen=capacity)
        self._gyro_sum = 0.0
        self._ax_sum = 0.0; self._ax_sq = 0.0
        self._ay_sum = 0.0; self._ay_sq = 0.0
        self._az_sum = 0.0; self._az_sq = 0.0
        self._anorm_sum = 0.0
        if self.smooth_n:
            self._sax = collections.deque(maxlen=self.smooth_n)
            self._say = collections.deque(maxlen=self.smooth_n)
            self._saz = collections.deque(maxlen=self.smooth_n)
            self._sax_sum = 0.0
            self._say_sum = 0.0
            self._saz_sum = 0.0

    def push(self, gyro_norm, acc):
        """Push one sample, return True if the window says the sensor is still."""
        ax, ay, az = float(acc[0]), float(acc[1]), float(acc[2])
        if self.smooth_n:
            if len(self._sax) == self.smooth_n:
                self._sax_sum -= self._sax[0]
                self._say_sum -= self._say[0]
                self._saz_sum -= self._saz[0]
            self._sax.append(ax)
            self._say.append(ay)
            self._saz.append(az)
            self._sax_sum += ax
            self._say_sum += ay
            self._saz_sum += az
            if len(self._sax) < self.smooth_n:
                return False
            ax = self._sax_sum / self.smooth_n
            ay = self._say_sum / self.smooth_n
            az = self._saz_sum / self.smooth_n
        return self._push_window(gyro_norm, ax, ay, az)

    def _push_window(self, gyro_norm, ax, ay, az):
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


def _shock_hit(u, gyro_thresh, acc_thresh, g):
    gyro = float(np.linalg.norm(u[:3]))
    acc_n = float(np.linalg.norm(u[3:6]))
    return gyro > gyro_thresh or abs(acc_n - g) > acc_thresh


class ShockTracker:
    """Causal jolt: True from the first sample over threshold until ``pad_n`` samples after the last.

    The samples before the jolt are not flagged. ``shock_start`` in the filter is the sample
    before the first hit, which is the rotation ``step_imu`` already keeps.
    """

    def __init__(self, gyro_thresh, acc_thresh, pad_n, g):
        self.gyro_thresh = gyro_thresh
        self.acc_thresh = acc_thresh
        self.pad_n = int(pad_n)
        self.g = g
        self._remain = 0

    def push(self, u):
        if _shock_hit(u, self.gyro_thresh, self.acc_thresh, self.g):
            self._remain = self.pad_n
            return True
        if self._remain > 0:
            self._remain -= 1
            return True
        return False


class DelayedShock:
    """Same both-sides pad as NUMPYIEKF.detect_shock. The flag for sample i is known once i+pad_n has arrived."""

    def __init__(self, gyro_thresh, acc_thresh, pad_n, g):
        self.gyro_thresh = gyro_thresh
        self.acc_thresh = acc_thresh
        self.pad_n = int(pad_n)
        self.g = g
        self._hits = []

    def push(self, u):
        self._hits.append(_shock_hit(u, self.gyro_thresh, self.acc_thresh, self.g))

    def flag(self, i):
        lo = max(i - self.pad_n, 0)
        hi = min(i + self.pad_n, len(self._hits) - 1)
        return any(self._hits[lo:hi + 1])


# ---------------------------------------------------------------------------
# Streaming IEKF (one sample at a time, matches the batch filter)
# ---------------------------------------------------------------------------

def _median_dt(t):
    dt = np.median(np.diff(t)) if len(t) > 1 else 0.01
    if not np.isfinite(dt) or dt <= 0:
        return 0.01
    return float(dt)


class StreamingIEKF:
    """One-sample-at-a-time IEKF. Each sample goes through NUMPYIEKF.step_imu."""

    def __init__(self, ang0, cov_lat=0.1, cov_up=1.0, zaru_std=0.03, zupt_window_s=2.0,
                 dt=0.01, n_samples=None, zupt_hard=False, zupt_smooth=None, shock_gyro_thresh=None,
                 tilt_gap_deg=None, level_std_deg=None, game_rv_meas=False, ang_meas=None,
                 shock_delay=False):
        self._iekf = NUMPYIEKF()
        self._iekf.filter_parameters = KITTIParameters()
        self._iekf.set_param_attr()
        self._iekf.zupt_window_s = zupt_window_s
        self._iekf.zaru_std = zaru_std
        self._iekf.zupt_hard = zupt_hard
        if zupt_smooth is not None:
            self._iekf.zupt_acc_smooth_s, self._iekf.zupt_acc_std_thresh = zupt_smooth
        self._iekf.shock_gyro_thresh = shock_gyro_thresh
        self._iekf.game_rv_gap_deg = tilt_gap_deg
        self._iekf.level_std_deg = level_std_deg
        self._iekf.game_rv_meas = game_rv_meas
        self._iekf._ang_meas = ang_meas if game_rv_meas else None
        self._iekf.reset_step_state()
        self.Rot = NUMPYIEKF.from_rpy(ang0[0], ang0[1], ang0[2])
        self.v = np.zeros(3)
        self.p = np.zeros(3)
        self.b_omega = np.zeros(3)
        self.b_acc = np.zeros(3)
        self.Rot_c_i = np.eye(3)
        self.t_c_i = np.zeros(3)
        self.P = self._iekf.init_covariance()
        self._cov = np.array([cov_lat, cov_up])
        n = n_samples if n_samples is not None else 10 ** 9
        g = float(np.linalg.norm(self._iekf.g)) if self._iekf.g is not None else 9.80655
        cap = min(max(int(round(zupt_window_s / dt)), 1), n)
        smooth_n = 0
        if self._iekf.zupt_acc_smooth_s:
            smooth_n = min(max(int(round(self._iekf.zupt_acc_smooth_s / dt)), 1), n)
        self._zupt = ZUPTWindow(
            capacity=cap, gyro_thresh=self._iekf.zupt_gyro_thresh,
            acc_std_thresh=self._iekf.zupt_acc_std_thresh, gravity_tol=self._iekf.zupt_gravity_tol,
            g=g, smooth_n=smooth_n)
        self._shock = None
        if shock_gyro_thresh is not None and not shock_delay:
            pad_n = int(round(self._iekf.shock_pad_s / dt))
            self._shock = ShockTracker(shock_gyro_thresh, self._iekf.shock_acc_thresh, pad_n, g)

    def _flags(self, u):
        gyro_norm = float(np.linalg.norm(u[:3]))
        stationary = self._zupt.push(gyro_norm, u[3:6])
        shock = False if self._shock is None else self._shock.push(u)
        return stationary, shock

    def observe(self, u):
        """Feed sample 0 to the detectors. No Kalman step; the filter state stays at the initial value."""
        stationary, _shock = self._flags(u)
        self._iekf._prev_zupt = bool(stationary)
        return stationary

    def step(self, u, dt, i, shock=None):
        """Propagate + update one IMU sample. ``i`` is the sample index. Returns (v, p, stationary).

        ``shock`` overrides the causal jolt flag. ``--shock-delay`` passes the both-sides pad, which is
        known only after ``shock_pad_s`` of later samples.
        """
        gyro_norm = float(np.linalg.norm(u[:3]))
        stationary = self._zupt.push(gyro_norm, u[3:6])
        if shock is None:
            shock = False if self._shock is None else self._shock.push(u)
        self.Rot, self.v, self.p, self.b_omega, self.b_acc, self.Rot_c_i, self.t_c_i, self.P = \
            self._iekf.step_imu(
                self.Rot, self.v, self.p, self.b_omega, self.b_acc, self.Rot_c_i, self.t_c_i, self.P,
                u, dt, i, self._cov, stationary, shock)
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
    parser.add_argument('--viz', action='store_true', help='Live visualizer: show map, particles, and trails updating in real time.')
    parser.add_argument('--zupt-window', type=float, default=2.0, dest='zupt_window_s')
    parser.add_argument('--zaru-std', type=float, default=0.03)
    parser.add_argument('--fixed-cov', nargs=2, type=float, default=[0.1, 1.0])
    parser.add_argument('--zupt-hard', action='store_true', help='Hard clamp: force v=0 and reset velocity covariance during ZUPT.')
    parser.add_argument('--game-rv-meas', action='store_true', help='Use phone roll and pitch as a measurement. Yaw stays with the filter.')
    parser.add_argument('--tilt-gap', type=float, default=None, dest='tilt_gap_deg', help='With --game-rv-meas: use the phone tilt only when it differs from the filter by more than this, deg.')
    parser.add_argument('--level-stops', type=float, default=None, dest='level_std_deg', help='At the start of every stop, measure the car frame as level with this noise (deg). Learns the mount roll and pitch.')
    parser.add_argument('--shock-gyro', type=float, default=None, dest='shock_gyro_thresh', help='Skip updates during IMU bursts above this gyro norm (rad/s), then re-learn the car-to-IMU rotation.')
    parser.add_argument('--shock-delay', action='store_true', help='Hold the filter by the jolt pad (0.1 s) so the burst is skipped before it as well as after, matching the batch detector. The estimate is that late. Needs --shock-gyro.')
    parser.add_argument('--zupt-smooth', nargs=2, type=float, default=None, metavar=('SECONDS', 'ACC_STD'), help='Stop detector: average the accelerometer over SECONDS before its variation test and use ACC_STD (m/s^2) as that threshold, so engine idle counts as a stop. The filter still integrates the raw IMU. Off by default.')
    parser.add_argument('--rate-hz', type=float, default=10.0, dest='rate_hz')
    parser.add_argument('--stop-speed', type=float, default=None, metavar='MPS', help='Centreline: below this Kalman speed, hold every particle (no move, no heading weight, no heading-bias or scale walk). Off by default.')
    parser.add_argument('--bias-bound', type=float, default=None, metavar='DEG', help='Centreline: limit each particle heading bias to +/- this many degrees. Off by default.')
    parser.add_argument('--noise-speed', type=float, default=None, metavar='MPS', help='Centreline: scale the change of each particle heading bias (its drift rate and random walk) by speed / (speed + MPS): zero when stopped, half at this speed. Off by default.')
    parser.add_argument('--mount-rpy', nargs=3, type=float, metavar=('ROLL', 'PITCH', 'YAW'),
                        help='Fixed phone->car rotation [roll, pitch, yaw] in degrees.')
    args = parser.parse_args()
    args.estimate_mount = False
    return args


# ---------------------------------------------------------------------------
# Live visualizer
# ---------------------------------------------------------------------------

class RealtimeViz:
    """Matplotlib live display of the streaming KF + PF."""

    def __init__(self, occ, p_gt_map, graph, title='', update_every_s=0.5):
        import matplotlib
        matplotlib.use('TkAgg')
        import matplotlib.pyplot as plt
        self._plt = plt
        self._update_every_s = update_every_s
        self._last_wall = 0.0

        fig, ax = plt.subplots(1, 1, figsize=(10, 10))
        self._fig = fig
        self._ax = ax

        # Draw occupancy map
        if occ is not None:
            extent = [occ.origin_x, occ.origin_x + occ.nx * occ.res,
                      occ.origin_y, occ.origin_y + occ.ny * occ.res]
            ax.imshow(occ.occupied.astype(float).T, origin='lower', cmap='gray_r',
                      extent=extent, alpha=0.4, vmin=0, vmax=1)

        # Trails (will grow). GPS is revealed only up to the current sample.
        self._gps_line, = ax.plot([], [], color='green', lw=1.2, alpha=0.8, label='gps')
        self._gps_dot, = ax.plot([], [], 'o', color='green', ms=4, zorder=10)
        self._kf_line, = ax.plot([], [], color='blue', lw=1.2, alpha=0.8, label='iekf')
        self._pf_line, = ax.plot([], [], color='red', lw=1.5, label='pf')
        self._particles_scat = ax.scatter([], [], s=3, c='orange', alpha=0.45, label='particles')
        self._pf_dot, = ax.plot([], [], 'o', color='red', ms=6, zorder=10)
        self._kf_dot, = ax.plot([], [], 'o', color='blue', ms=5, zorder=10)

        # Text overlay
        self._text = ax.text(0.02, 0.98, '', transform=ax.transAxes, va='top', fontsize=9,
                             fontfamily='monospace', bbox=dict(facecolor='white', alpha=0.8))

        ax.set_title(title)
        ax.legend(loc='upper right', fontsize=8)
        ax.set_aspect('equal')

        # Auto-zoom to GT with margin
        margin = 100
        ax.set_xlim(p_gt_map[:, 0].min() - margin, p_gt_map[:, 0].max() + margin)
        ax.set_ylim(p_gt_map[:, 1].min() - margin, p_gt_map[:, 1].max() + margin)

        self._gps_xs, self._gps_ys = [], []
        self._kf_xs, self._kf_ys = [], []
        self._pf_xs, self._pf_ys = [], []

        plt.ion()
        plt.show(block=False)
        fig.canvas.draw()
        fig.canvas.flush_events()

    def update(self, sim_time, speed, stationary, pf_pos, kf_pos, gps_pos, particles, n_steps, n_gps):
        """Called at each PF step. Throttled to update_every_s wall time."""
        self._gps_xs.append(gps_pos[0])
        self._gps_ys.append(gps_pos[1])
        self._pf_xs.append(pf_pos[0])
        self._pf_ys.append(pf_pos[1])
        self._kf_xs.append(kf_pos[0])
        self._kf_ys.append(kf_pos[1])

        now = _time.time()
        if now - self._last_wall < self._update_every_s:
            return
        self._last_wall = now

        self._gps_line.set_data(self._gps_xs, self._gps_ys)
        self._gps_dot.set_data([gps_pos[0]], [gps_pos[1]])
        self._kf_line.set_data(self._kf_xs, self._kf_ys)
        self._pf_line.set_data(self._pf_xs, self._pf_ys)
        self._pf_dot.set_data([pf_pos[0]], [pf_pos[1]])
        self._kf_dot.set_data([kf_pos[0]], [kf_pos[1]])

        if particles is not None:
            px = np.array([p.x for p in particles])
            py = np.array([p.y for p in particles])
            self._particles_scat.set_offsets(np.column_stack([px, py]))

        status = 'STOP' if stationary else '{:.1f} m/s'.format(speed)
        self._text.set_text(
            't={:.0f}s  step={}  {}\nGPS updates: {}'.format(
                sim_time, n_steps, status, n_gps))

        self._fig.canvas.draw_idle()
        self._fig.canvas.flush_events()

    def finish(self):
        self._plt.ioff()
        self._plt.show()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    cli = parse_cli()
    name, t, ang_gt, p_gt, v_gt, u, lla0, gps, att_age = load_recording(cli)
    meta = load_map_metadata(cli.map)
    from main_pf import utm_start_pose
    init_xy, yaw = utm_start_pose(lla0, meta)
    cos_y, sin_y = math.cos(yaw), math.sin(yaw)

    # GT in map frame (for scoring and viz)
    ang0 = np.zeros(3)
    _, _, p_gt_map = map_frame_pose(
        np.tile(ang0, (len(p_gt), 1)), np.zeros((len(p_gt), 3)),
        np.asarray(p_gt, dtype=np.float64), yaw, init_xy, 0.0)

    N = len(t)
    graph = RoadGraph(cli.centreline)

    # GPS schedule (uses GT map positions as the "GPS fixes")
    gps_sched = pf_vec.make_gps_schedule(
        t, p_gt_map if gps else None,
        gps['gps_accuracy'] if gps else None,
        gps['gps_age'] if gps else None,
        pf_vec.GPS_INTERVAL_S)

    mag_yaw = np.asarray(ang_gt[:, 2], dtype=np.float64)

    # ---- Init KF ----
    started = _time.time()
    dt_med = _median_dt(t)
    kf = StreamingIEKF(
        ang_gt[0], cov_lat=cli.fixed_cov[0], cov_up=cli.fixed_cov[1],
        zaru_std=cli.zaru_std, zupt_window_s=cli.zupt_window_s, dt=dt_med, n_samples=N,
        zupt_hard=cli.zupt_hard, zupt_smooth=cli.zupt_smooth, shock_gyro_thresh=cli.shock_gyro_thresh,
        tilt_gap_deg=cli.tilt_gap_deg, level_std_deg=cli.level_std_deg, game_rv_meas=cli.game_rv_meas,
        ang_meas=ang_gt, shock_delay=cli.shock_delay)

    # ---- Init PF ----
    params = pf_vec.make_params('centreline', num_particles=cli.num_particles,
                                seed=cli.seed, use_scale=cli.scale)
    if cli.stop_speed is not None or cli.bias_bound is not None or cli.noise_speed is not None:
        params.stop_speed_mps = cli.stop_speed
        params.heading_bias_bound_rad = None if cli.bias_bound is None else math.radians(cli.bias_bound)
        params.noise_speed_mps = cli.noise_speed
    particles, rng = init_road_particles(graph, init_xy, params)
    step_prm = copy.copy(params)

    mag_aid = None
    if cli.mag_road_weight is not None or cli.mag_bias_weight is not None:
        mag_aid = MagAid(
            road_weight=0.1 if cli.mag_road_weight is None else cli.mag_road_weight,
            bias_weight=0.1 if cli.mag_bias_weight is None else cli.mag_bias_weight)

    # ---- Live visualizer ----
    viz = None
    if cli.viz:
        occ = load_occupancy_map(cli.map)
        viz = RealtimeViz(occ, p_gt_map, graph, title=name)

    # ---- Storage ----
    v_all = np.zeros((N, 3))
    p_all = np.zeros((N, 3))
    zupt_mask = np.zeros(N, dtype=bool)
    n_zupt = 0

    est = estimate_road(particles, (particles[0].x, particles[0].y), params)
    last_xy = est['xy']
    pf_positions = [(0, est['p'])]
    pf_step_times = [float(t[0])]
    n_gps = 0
    n_gps_held = 0
    n_gps_spawn = 0
    gps_fixes = []

    # PF step schedule state
    mark_k = 1
    last_b = 0
    disp_x, disp_y = 0.0, 0.0

    # Sample 0 is the initial state. The detectors still see it so later windows line up with the batch mask.
    kf.observe(u[0])
    shock_delay = None
    if cli.shock_delay:
        if cli.shock_gyro_thresh is None:
            raise SystemExit('--shock-delay needs --shock-gyro')
        g_shock = float(np.linalg.norm(kf._iekf.g)) if kf._iekf.g is not None else 9.80655
        pad_n = int(round(kf._iekf.shock_pad_s / dt_med))
        shock_delay = DelayedShock(cli.shock_gyro_thresh, kf._iekf.shock_acc_thresh, pad_n, g_shock)
        shock_delay.push(u[0])
        shock_seen = 1

    # ---- Single interleaved loop: KF at 100 Hz, PF at 10 Hz ----
    for i in range(1, N):
        dt_i = float(t[i] - t[i - 1])
        shock = None
        if shock_delay is not None:
            need = min(i + shock_delay.pad_n, N - 1)
            while shock_seen <= need:
                shock_delay.push(u[shock_seen])
                shock_seen += 1
            shock = shock_delay.flag(i)

        # --- KF step ---
        v_i, p_i, stationary = kf.step(u[i], dt_i, i, shock)
        v_all[i] = v_i
        p_all[i] = p_i
        zupt_mask[i] = stationary
        if stationary:
            n_zupt += 1

        # --- Rotate KF velocity to map frame ---
        vx_map = cos_y * v_i[0] - sin_y * v_i[1]
        vy_map = sin_y * v_i[0] + cos_y * v_i[1]

        # --- Accumulate displacement for PF ---
        disp_x += vx_map * dt_i
        disp_y += vy_map * dt_i

        # --- PF step at each 0.1 s mark ---
        at_mark = t[i] >= t[0] + mark_k / float(cli.rate_hz) - 1e-9
        if at_mark or i == N - 1:
            while t[i] >= t[0] + mark_k / float(cli.rate_hz) - 1e-9:
                mark_k += 1
            step_dt = float(t[i] - t[last_b])
            vx = disp_x / step_dt
            vy = disp_y / step_dt
            r = math.sqrt(step_dt / pf_vec.DT_REF)
            step_prm.heading_walk_sigma_rad = params.heading_walk_sigma_rad * r
            step_prm.heading_rate_walk_sigma_radps = params.heading_rate_walk_sigma_radps * r
            step_prm.scale_walk_sigma = params.scale_walk_sigma * r

            fix = None
            if gps_sched is not None:
                fix = gps_sched.fix(float(t[i]), i, math.hypot(vx, vy))

            particles, est, gps_applied, n_spawn = pf_step_road(
                particles, vx, vy, step_dt, graph, step_prm, rng, last_xy,
                mag=mag_aid,
                mag_yaw=math.nan if mag_aid is None else float(mag_yaw[i]),
                att_age=math.inf if mag_aid is None else float(att_age[i]),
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

            if viz is not None:
                # KF position in map frame
                kf_map_x = init_xy[0] + cos_y * p_i[0] - sin_y * p_i[1]
                kf_map_y = init_xy[1] + sin_y * p_i[0] + cos_y * p_i[1]
                viz.update(
                    sim_time=float(t[i] - t[0]),
                    speed=math.hypot(vx, vy),
                    stationary=stationary,
                    pf_pos=est['p'],
                    kf_pos=(kf_map_x, kf_map_y),
                    gps_pos=p_gt_map[i],
                    particles=particles,
                    n_steps=len(pf_positions),
                    n_gps=n_gps)

            last_b = i
            disp_x, disp_y = 0.0, 0.0

    total_time = _time.time() - started
    zupt_pct = 100.0 * n_zupt / max(N - 1, 1)
    print('Streaming KF+PF: {:.1f} s, ZUPT {:.1f}%'.format(total_time, zupt_pct))

    # ---- Interpolate PF to full rate for scoring ----
    step_indices = np.array([idx for idx, _ in pf_positions])
    step_map = np.array([pos for _, pos in pf_positions])
    p_pf_full = pf_vec.to_full_rate(t, np.array(pf_step_times), pf_vec.map_to_enu(step_map, init_xy, yaw))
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
    tag = '{}_realtime_centreline_s{}'.format(name, cli.seed)
    if cli.zupt_smooth is not None:
        tag += '_zsm{:g}_{:g}'.format(cli.zupt_smooth[0], cli.zupt_smooth[1])
    if cli.scale:
        tag += '_scale'
    if cli.stop_speed is not None:
        tag += '_stop{:g}'.format(cli.stop_speed)
    if cli.bias_bound is not None:
        tag += '_bias{:g}'.format(cli.bias_bound)
    if cli.shock_delay:
        tag += '_sdelay'
    if cli.noise_speed is not None:
        tag += '_nspd{:g}'.format(cli.noise_speed)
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
        runtime_s=total_time,
        rate_hz=cli.rate_hz, zupt_window_s=cli.zupt_window_s, zaru_std=cli.zaru_std,
        zupt_pct=zupt_pct, zupt_hard=cli.zupt_hard, game_rv_meas=cli.game_rv_meas,
        tilt_gap_deg=cli.tilt_gap_deg, level_std_deg=cli.level_std_deg,
        shock_gyro=cli.shock_gyro_thresh, shock_delay=cli.shock_delay,
        zupt_smooth=None if cli.zupt_smooth is None else [cli.zupt_smooth[0], cli.zupt_smooth[1]],
        stop_speed=cli.stop_speed, bias_bound=cli.bias_bound, noise_speed=cli.noise_speed,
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

    if viz is not None:
        viz.finish()

    if cli.no_plot:
        return
    # Plot
    occ_plot = load_occupancy_map(cli.map) if not cli.viz else occ
    b = step_indices
    p_kf_map = map_frame_pose(np.zeros_like(p_kf), np.zeros_like(p_kf), p_kf,
                               yaw, init_xy, 0.0)[2][b]
    particles_xy = np.array([[r.x, r.y] for r in particles], dtype=np.float64)
    particles_log_w = np.array([r.log_w for r in particles], dtype=np.float64)
    title = '{}  realtime  {} particles'.format(name, cli.num_particles)
    png = os.path.join(out_dir, tag + '.png')
    plot_pf(png, occ_plot, step_map, p_kf_map, p_gt_map[b], particles_xy, particles_log_w, title,
            gps_fixes=gps_fixes)
    print('Wrote {}'.format(png))


if __name__ == '__main__':
    main()
