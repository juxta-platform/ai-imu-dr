"""Run the Kalman filter on one CSV, then the particle filter.

Defaults match the earlier-pick Kalman settings and the 10 Hz particle filter
(fixed covariance 0.1 1.0, 2 s ZUPT window, ZARU 0.03, continuous-time noise).

    cd src
    python pf/run_kf_pf.py recording.csv --map map.npy --seed 0
    python pf/run_kf_pf.py recording.csv --map map.npy --gps --seed 0
    python pf/run_kf_pf.py recording.csv --map map.npy --no-slide --seed 0
    python pf/run_kf_pf.py recording.csv --map map.npy --road roads.json --seed 0
    python pf/run_kf_pf.py recording.csv --map map.npy --snap roads.json --seed 0
    python pf/run_kf_pf.py recording.csv --map map.npy --centreline roads.json --scale --turn-jump --seed 0
    python pf/run_kf_pf.py recording.csv --map map.npy --centreline roads.json --scale \\
        --mag-road-weight 0.1 --mag-bias-weight 0.1 --seed 0

    # Original Kalman (1 s window, no ZARU), then the same particle filter
    python pf/run_kf_pf.py recording.csv --map map.npy --zupt-window 1 --no-zaru --seed 0

Prints absolute trajectory error (metres, 10 Hz samples, no alignment).
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import argparse
import json
import math

import numpy as np

from centreline_pf import RoadDistanceMap, RoadGraph, run_centreline
from eval_pf import metrics, path_velocity
from iphone_dataset import PhoneDataset
from main_iphone import PhoneArgs
from main_kitti import KITTIParameters
from main_pf import load_phone_dataset, map_frame_pose, plot_pf, save_particle_html
from particle_filter import _particle_snapshot, load_map_metadata, load_occupancy_map
from utils import prepare_data
from utils_numpy_filter import NUMPYIEKF
import pf_vec


def parse_cli():
    parser = argparse.ArgumentParser(
        description='Kalman filter on one CSV, then the particle filter.')
    parser.add_argument('csv', help='iPhone DeviceMotion CSV.')
    parser.add_argument('--map', required=True, help='Occupancy .npy. A sibling *_metadata.json supplies the UTM grid.')
    parser.add_argument('--out', default=None, help='Output directory. Default: results/kf_pf.')
    parser.add_argument('--estimate-mount', action='store_true')
    parser.add_argument('--mount-rpy', nargs=3, type=float, metavar=('ROLL', 'PITCH', 'YAW'))

    kf = parser.add_argument_group('Kalman filter')
    kf.add_argument('--fixed-cov', nargs=2, type=float, default=[0.1, 1.0], metavar=('COV_LAT', 'COV_UP'))
    kf.add_argument('--zupt-window', type=float, default=2.0, dest='zupt_window_s', help='Seconds. 2 matches the earlier-pick rows; 1 is the original filter.')
    kf.add_argument('--zaru-std', type=float, default=0.03, help='rad/s during stops. 0.03 matches the earlier-pick rows.')
    kf.add_argument('--no-zaru', action='store_true', help='Turn ZARU off (original Kalman filter).')
    kf.add_argument('--zupt-hard', action='store_true', help='Hard clamp: force v=0 and reset velocity covariance during ZUPT.')
    kf.add_argument('--tilt-gap', type=float, default=None, dest='tilt_gap_deg', help='With --game-rv-meas: use the phone tilt only when it differs from the filter by more than this, deg.')
    kf.add_argument('--level-stops', type=float, default=None, dest='level_std_deg', help='At the start of every stop, measure the car frame as level with this noise (deg). Learns the mount roll and pitch.')
    kf.add_argument('--shock-gyro', type=float, default=None, dest='shock_gyro_thresh', help='Skip updates during IMU bursts above this gyro norm (rad/s), then re-learn the car-to-IMU rotation.')
    kf.add_argument('--zupt-smooth', nargs=2, type=float, default=None, metavar=('SECONDS', 'ACC_STD'), help='Stop detector: average the accelerometer over SECONDS before its variation test and use ACC_STD (m/s^2) as that threshold, so engine idle counts as a stop. The filter still integrates the raw IMU. Off by default.')
    kf.add_argument('--no-zupt', action='store_true')
    reverse = kf.add_mutually_exclusive_group()
    reverse.add_argument('--no-reverse', action='store_true', help='Inside the update, forward speed cannot change sign without a stop.')
    reverse.add_argument('--no-reverse-outside', action='store_true', help='Clamp a reversed forward speed after the update. The covariance is unchanged.')
    reverse.add_argument('--output-reverse', action='store_true', help='Apply the no-reverse rule to the saved velocity only, after the filter.')
    kf.add_argument('--zupt-gate', type=float, default=None, dest='zupt_gate_chi2', help='Skip a zero-velocity update whose innovation exceeds this chi-square per degree of freedom. Off by default.')
    attitude = kf.add_mutually_exclusive_group()
    attitude.add_argument('--game-rv', action='store_true', dest='use_game_rv', help='Replace the integrated attitude with the phone attitude.')
    attitude.add_argument('--game-rv-input', action='store_true', help='Take attitude from the phone and drop attitude and gyro bias from the error state.')
    attitude.add_argument('--game-rv-meas', action='store_true', help='Use phone roll and pitch as a measurement. Yaw stays with the filter.')

    pf = parser.add_argument_group('Particle filter')
    mode = pf.add_mutually_exclusive_group()
    mode.add_argument('--no-slide', action='store_true', help='Free particles, occupancy penalty.')
    mode.add_argument('--road', default=None, metavar='ROADS_JSON', help='Free particles, distance-to-road weight.')
    mode.add_argument('--snap', default=None, metavar='ROADS_JSON', help='Free particles snapped to the centreline.')
    mode.add_argument('--centreline', default=None, metavar='ROADS_JSON', help='Edge-locked centreline.')
    pf.add_argument('--road-sigma', type=float, default=8.0)
    pf.add_argument('--snap-sigma', type=float, default=8.0)
    pf.add_argument('--rate-hz', type=float, default=10.0)
    pf.add_argument('--no-continuous-noise', action='store_true')
    pf.add_argument('--num-particles', type=int, default=1000)
    pf.add_argument('--seed', type=int, default=0)
    pf.add_argument('--scale', action='store_true', help='Speed-scale state (centreline).')
    pf.add_argument('--turn-jump', action='store_true', help='Turn jump (centreline).')
    pf.add_argument('--stop-speed', type=float, default=None, metavar='MPS', help='Centreline: below this Kalman speed, hold every particle (no move, no heading weight, no heading-bias or scale walk). Off by default.')
    pf.add_argument('--bias-bound', type=float, default=None, metavar='DEG', help='Centreline: limit each particle heading bias to +/- this many degrees. Off by default.')
    pf.add_argument('--noise-speed', type=float, default=None, metavar='MPS', help='Centreline: scale the change of each particle heading bias (its drift rate and random walk) by speed / (speed + MPS): zero when stopped, half at this speed. Off by default.')
    pf.add_argument('--mag-road-weight', type=float, default=None)
    pf.add_argument('--mag-bias-weight', type=float, default=None)
    pf.add_argument('--start-align', action='store_true', help='Rotate the Kalman velocity by the GPS start-alignment angle.')
    pf.add_argument('--gps', action='store_true', help='After every 60 s boundary, weight particles by the first new GPS fix: the same weight inside its gps_accuracy circle, lower outside. With no new fix within 2 s, the held fix is used with its radius widened by speed x age. Particles are not moved. Off by default.')
    pf.add_argument('--gps_spawn', action='store_true', help='Centreline GPS weight, as --gps. When the accuracy circle contains no particle but does contain a centreline, replace the lowest-weight 5%% with new particles on that centreline. Needs --centreline.')
    return parser.parse_args()


def load_recording(cli):
    csv_path = os.path.abspath(cli.csv)
    if not os.path.isfile(csv_path):
        raise SystemExit('CSV not found: {}'.format(csv_path))
    args = PhoneArgs()
    args.csv_path = csv_path
    args.test_sequences = [os.path.splitext(os.path.basename(csv_path))[0]]
    args.estimate_mount = cli.estimate_mount
    if cli.mount_rpy is not None:
        args.mount_rpy_deg = cli.mount_rpy
        args.estimate_mount = False
    dataset = load_phone_dataset(args)
    name = dataset.datasets[0]
    t, ang_gt, p_gt, v_gt, u = prepare_data(args, dataset, name, 0, to_numpy=True)
    loaded = PhoneDataset.load(args.path_data_save, name)
    if 'lla0' not in loaded:
        raise SystemExit('Recording pickle has no lla0; the map start fix needs it.')
    source = loaded
    needs_gps = cli.gps or cli.gps_spawn
    if 'att_age' not in source or (needs_gps and ('gps_accuracy' not in source or 'gps_age' not in source)):
        from iphone_dataset import csv_to_mondict
        source = csv_to_mondict(
            csv_path, name, estimate_mount=args.estimate_mount,
            mount_rpy_deg=getattr(args, 'mount_rpy_deg', None))
    gps = None
    if needs_gps:
        gps = {key: np.asarray(source[key], dtype=np.float64).reshape(-1)
               for key in ('gps_accuracy', 'gps_age')}
        for key, values in gps.items():
            if len(values) != len(t):
                raise SystemExit('{} length {} != trajectory {}'.format(key, len(values), len(t)))
    att_age = np.asarray(source['att_age'], dtype=np.float64).reshape(-1)
    if len(att_age) != len(t):
        raise SystemExit('att_age length {} != trajectory {}'.format(len(att_age), len(t)))
    return name, t, ang_gt, p_gt, v_gt, u, np.asarray(loaded['lla0'], dtype=np.float64), gps, att_age


def run_kalman(cli, t, u, v_gt, p_gt, ang_gt):
    iekf = NUMPYIEKF()
    iekf.filter_parameters = KITTIParameters()
    iekf.set_param_attr()
    iekf.zupt = not cli.no_zupt
    iekf.no_reverse = cli.no_reverse or cli.no_reverse_outside
    iekf.no_reverse_outside = cli.no_reverse_outside
    iekf.zupt_window_s = cli.zupt_window_s
    iekf.zaru_std = None if cli.no_zaru else cli.zaru_std
    iekf.zupt_hard = cli.zupt_hard
    if cli.zupt_smooth is not None:
        iekf.zupt_acc_smooth_s, iekf.zupt_acc_std_thresh = cli.zupt_smooth
    iekf.shock_gyro_thresh = cli.shock_gyro_thresh
    iekf.game_rv_gap_deg = cli.tilt_gap_deg
    iekf.level_std_deg = cli.level_std_deg
    iekf.zupt_gate_chi2 = cli.zupt_gate_chi2
    iekf.use_game_rv = cli.use_game_rv
    iekf.game_rv_input = cli.game_rv_input
    iekf.game_rv_meas = cli.game_rv_meas
    cov = np.tile(cli.fixed_cov, (u.shape[0], 1)).astype(float)
    Rot, v, p, b_omega, b_acc, Rot_c_i, t_c_i = iekf.run(
        t, u, cov, v_gt, p_gt, None, ang_gt[0], ang_gt=ang_gt)
    if cli.output_reverse:
        v, p = iekf.output_only_reverse(t, Rot, v, p, Rot_c_i)
    return v, p


def rotate_start(v, p, p_gt, v_gt):
    from align import start_align
    _, rot_deg, _ = start_align(p, p_gt, v_gt)
    c, s = np.cos(np.radians(rot_deg)), np.sin(np.radians(rot_deg))
    v = v.copy()
    v[:, :2] = v[:, :2].dot(np.array([[c, -s], [s, c]]).T)
    print('Start alignment: {:.1f} deg'.format(rot_deg))
    return v, rot_deg


class _ArrayParticle(object):
    """One row of a PfState, so the pushed snapshot can read it like a particle."""

    def __init__(self, state, i):
        self.x = state.x[i]
        self.y = state.y[i]
        self.heading_bias = state.heading_bias[i]
        self.vel_scale = state.vel_scale[i]
        self.blocked_ema = state.blocked_ema[i]
        self.log_w = state.log_w[i]


def _snapshot(state):
    if isinstance(state, pf_vec.PfState):
        state = [_ArrayParticle(state, i) for i in range(state.n)]
    return _particle_snapshot(state, 400)


def _frame_observer(t_step):
    """Keep one particle cloud per second, plus the first and last step."""
    frames = []
    last = [None]

    def observe(i, state):
        t_i = float(t_step[i])
        if i not in (0, len(t_step) - 1) and last[0] is not None and t_i - last[0] < 1.0 - 1e-6:
            return
        frames.append([i, _snapshot(state)])
        last[0] = t_i

    return frames, observe


def run_particles(cli, t, v, p_gt, lla0, ang_gt, meta, gps, att_age):
    prep = pf_vec.prepare_input(v, p_gt, lla0, meta)
    gps_args = {} if gps is None else dict(
        gps_xy=prep['p_gt_map'], gps_accuracy=gps['gps_accuracy'], gps_age=gps['gps_age'])
    frames, observe = _frame_observer(np.asarray(t, dtype=np.float64)[pf_vec.step_schedule(t, cli.rate_hz)])
    if cli.centreline:
        mode = 'centreline'
    elif cli.snap:
        mode = 'snap'
    elif cli.road:
        mode = 'road'
    elif cli.no_slide:
        mode = 'noslide'
    else:
        mode = 'slide'
    params = pf_vec.make_params(mode, num_particles=cli.num_particles, seed=cli.seed, use_scale=cli.scale)
    if cli.stop_speed is not None or cli.bias_bound is not None or cli.noise_speed is not None:
        if mode != 'centreline':
            raise SystemExit('--stop-speed, --bias-bound and --noise-speed need --centreline')
        params.stop_speed_mps = cli.stop_speed
        params.heading_bias_bound_rad = None if cli.bias_bound is None else math.radians(cli.bias_bound)
        params.noise_speed_mps = cli.noise_speed
    step = dict(rate_hz=cli.rate_hz, continuous_noise=not cli.no_continuous_noise)
    if cli.gps_spawn and mode != 'centreline':
        raise SystemExit('--gps_spawn needs --centreline')
    if mode == 'centreline':
        if cli.mag_road_weight is not None or cli.mag_bias_weight is not None:
            mag = dict(road_weight=0.1 if cli.mag_road_weight is None else cli.mag_road_weight,
                       bias_weight=0.1 if cli.mag_bias_weight is None else cli.mag_bias_weight)
            mag_yaw = np.asarray(ang_gt[:, 2], dtype=np.float64)
        else:
            mag, mag_yaw = None, None
        out = run_centreline(
            t, prep['v_map'], prep['init_xy'], RoadGraph(cli.centreline), params,
            turn={} if cli.turn_jump else None, mag=mag, mag_yaw=mag_yaw, att_age=att_age,
            observe=observe,
            gps_spawn=cli.gps_spawn, **dict(step, **gps_args))
    else:
        if cli.scale or cli.turn_jump or cli.mag_road_weight is not None or cli.mag_bias_weight is not None:
            raise SystemExit('--scale, --turn-jump, and --mag-*-weight need --centreline')
        occ = load_occupancy_map(cli.map)
        snapper = None
        if mode == 'road':
            pf_map = RoadDistanceMap(RoadGraph(cli.road), occ, sigma_m=cli.road_sigma)
        elif mode == 'snap':
            pf_map = occ
            snapper = pf_vec.CentrelineSnapper(RoadGraph(cli.snap))
        else:
            pf_map = occ
        out = pf_vec.run_pf(
            t, prep['v_map'], prep['init_xy'], pf_map, params,
            snapper=snapper, snap_sigma=cli.snap_sigma, observe=observe,
            **dict(step, **gps_args))
    return mode, prep, out, frames


def _result_tag(name, mode, cli, rot_deg):
    """Stem including the stop window, gyro-bias update, covariance, and reverse rule."""
    tag = '{}_{}_s{}'.format(name, mode, cli.seed)
    if cli.no_zupt:
        tag += '_nozupt'
    else:
        tag += '_zupt{:g}'.format(cli.zupt_window_s)
        tag += '_nozaru' if cli.no_zaru else '_zaru{:g}'.format(cli.zaru_std)
        if cli.zupt_smooth is not None:
            tag += '_zsm{:g}_{:g}'.format(*cli.zupt_smooth)
    tag += '_cov{:g}_{:g}'.format(cli.fixed_cov[0], cli.fixed_cov[1])
    if cli.no_reverse:
        tag += '_norev'
    elif cli.no_reverse_outside:
        tag += '_norevout'
    elif cli.output_reverse:
        tag += '_outrev'
    if cli.scale:
        tag += '_scale'
    if cli.turn_jump:
        tag += '_turn'
    if cli.stop_speed is not None:
        tag += '_stop{:g}'.format(cli.stop_speed)
    if cli.bias_bound is not None:
        tag += '_bias{:g}'.format(cli.bias_bound)
    if cli.noise_speed is not None:
        tag += '_nspd{:g}'.format(cli.noise_speed)
    if cli.mag_road_weight is not None or cli.mag_bias_weight is not None:
        tag += '_mag'
    if rot_deg is not None:
        tag += '_aligned'
    if cli.gps_spawn:
        tag += '_gps_spawn'
    elif cli.gps:
        tag += '_gps'
    return tag


def main():
    cli = parse_cli()
    name, t, ang_gt, p_gt, v_gt, u, lla0, gps, att_age = load_recording(cli)
    meta = load_map_metadata(cli.map)
    if meta is None or 'utm_epsg' not in meta:
        raise SystemExit('Map metadata with utm_epsg is required next to the occupancy npy.')
    print('Kalman filter: cov {} {}, ZUPT window {} s, ZARU {}'.format(
        cli.fixed_cov[0], cli.fixed_cov[1], cli.zupt_window_s,
        'off' if cli.no_zaru or cli.no_zupt else cli.zaru_std))
    switches = []
    if cli.no_reverse:
        switches.append('no-reverse')
    elif cli.no_reverse_outside:
        switches.append('no-reverse outside')
    elif cli.output_reverse:
        switches.append('output reverse')
    if cli.zupt_gate_chi2 is not None:
        switches.append('ZUPT gate {}'.format(cli.zupt_gate_chi2))
    if cli.use_game_rv:
        switches.append('phone attitude')
    elif cli.game_rv_input:
        switches.append('phone attitude as input')
    elif cli.game_rv_meas:
        switches.append('phone roll and pitch measurement')
    if switches:
        print('Kalman switches: {}'.format(', '.join(switches)))
    if cli.gps or cli.gps_spawn:
        print('GPS weight update every {:.0f} s on the first new fix, flat inside gps_accuracy, Gaussian outside; '
              'held fix with radius + speed x age after {:.0f} s'.format(pf_vec.GPS_INTERVAL_S, pf_vec.GPS_FRESH_WAIT_S))
    if cli.gps_spawn:
        print('GPS spawn: when the accuracy circle is empty, place new particles on the centreline inside it')
    v, p = run_kalman(cli, t, u, v_gt, p_gt, ang_gt)
    rot_deg = None
    if cli.start_align:
        v, rot_deg = rotate_start(v, p, p_gt, v_gt)
    mode, prep, out, frames = run_particles(cli, t, v, p_gt, lla0, ang_gt, meta, gps, att_age)
    p_enu = pf_vec.to_full_rate(t, out['t_step'], pf_vec.map_to_enu(out['p_map'], prep['init_xy'], prep['yaw']))
    p_kf = np.asarray(p, dtype=np.float64)
    if rot_deg is not None:
        c, s = np.cos(np.radians(rot_deg)), np.sin(np.radians(rot_deg))
        p_kf = p_kf.copy()
        p_kf[:, :2] = p_kf[:, :2].dot(np.array([[c, -s], [s, c]]).T)
    pf_score = metrics(p_enu[::10], p_gt[::10], t[::10], v=path_velocity(t, p_enu)[::10], v_gt=v_gt[::10])
    kf_score = metrics(p_kf[::10], p_gt[::10], t[::10], v=v[::10], v_gt=v_gt[::10])
    ate, rte, end, jumps = pf_score
    print('{}  seed {}  ATE {:.1f} m  final {:.1f} m  RTE60 {:.1f} m  jumps {}  '
          'heading {:.1f} deg  speed scale {:.3f}'.format(
              mode, cli.seed, ate, end, rte, jumps, pf_score.heading_deg, pf_score.speed_scale))
    print('Kalman filter  ATE {:.1f} m  final {:.1f} m  RTE60 {:.1f} m  jumps {}  '
          'heading {:.1f} deg  speed scale {:.3f}'.format(
              kf_score[0], kf_score[2], kf_score[1], kf_score[3], kf_score.heading_deg, kf_score.speed_scale))
    repo = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    out_dir = os.path.abspath(cli.out) if cli.out else os.path.join(repo, 'results', 'kf_pf')
    os.makedirs(out_dir, exist_ok=True)
    tag = _result_tag(name, mode, cli, rot_deg)
    np.savez(os.path.join(out_dir, tag + '.npz'), t=t, p_enu=p_enu, p_gt=p_gt, v_kf=v)
    result = dict(traj=name, mode=mode, seed=cli.seed, ate_m=ate, rte60_m=rte, final_m=end, jumps=jumps,
                  heading_deg=pf_score.heading_deg, speed_scale=pf_score.speed_scale,
                  kf_ate_m=kf_score[0], kf_rte60_m=kf_score[1], kf_final_m=kf_score[2], kf_jumps=kf_score[3],
                  kf_heading_deg=kf_score.heading_deg, kf_speed_scale=kf_score.speed_scale,
                  rate_hz=cli.rate_hz, zupt_window_s=cli.zupt_window_s,
                  zaru_std=None if cli.no_zaru else cli.zaru_std, runtime_s=out['runtime_s'])
    if rot_deg is not None:
        result['start_rot_deg'] = rot_deg
    if cli.gps or cli.gps_spawn:
        result['gps_interval_s'] = pf_vec.GPS_INTERVAL_S
        result['gps_radius'] = 'gps_accuracy'
        result['gps_fresh_wait_s'] = pf_vec.GPS_FRESH_WAIT_S
        result['n_gps'] = int(out['n_gps'])
        result['n_gps_held'] = int(out['n_gps_held'])
        print('GPS updates: {} ({} with a held fix)'.format(out['n_gps'], out['n_gps_held']))
    if cli.gps_spawn:
        result['n_gps_spawn'] = int(out['n_gps_spawn'])
        print('GPS spawns: {}'.format(out['n_gps_spawn']))
    with open(os.path.join(out_dir, tag + '.json'), 'w') as handle:
        json.dump(result, handle, indent=1)
    print('Wrote {}'.format(os.path.join(out_dir, tag + '.json')))
    b = out['step_idx']
    p_kf = map_frame_pose(np.zeros_like(p_kf), np.zeros_like(p_kf), p_kf,
                          prep['yaw'], prep['init_xy'], 0.0)[2][b]
    occ = load_occupancy_map(cli.map)
    title = '{}  {}  {} particles'.format(name, mode, cli.num_particles)
    last = frames[-1][1]
    particles_xy = np.array([[row[0], row[1]] for row in last], dtype=np.float64)
    particles_log_w = np.array([row[5] for row in last], dtype=np.float64)
    png = os.path.join(out_dir, tag + '.png')
    plot_pf(png, occ, out['p_map'], p_kf, prep['p_gt_map'][b], particles_xy, particles_log_w, title,
            gps_fixes=out.get('gps_fixes', []))
    print('Wrote {}'.format(png))
    html = os.path.join(out_dir, tag + '_particles.html')
    save_particle_html(
        html, occ, out['t_step'], p_kf, prep['p_gt_map'][b], out['p_map'], frames, title)
    print('Wrote {}'.format(html))


if __name__ == '__main__':
    main()
