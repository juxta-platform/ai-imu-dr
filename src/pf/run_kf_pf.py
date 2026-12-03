"""Run the Kalman filter on one CSV, then the particle filter that the report used.

Defaults match the earlier-pick Kalman settings and the 10 Hz particle filter
(fixed covariance 0.1 1.0, 2 s ZUPT window, ZARU 0.03, continuous-time noise).

    cd src
    python pf/run_kf_pf.py recording.csv --map map.npy --seed 0
    python pf/run_kf_pf.py recording.csv --map map.npy --no-slide --seed 0
    python pf/run_kf_pf.py recording.csv --map map.npy --road roads.json --seed 0
    python pf/run_kf_pf.py recording.csv --map map.npy --snap roads.json --seed 0
    python pf/run_kf_pf.py recording.csv --map map.npy --centreline roads.json --scale --turn-jump --seed 0
    python pf/run_kf_pf.py recording.csv --map map.npy --centreline roads.json --scale \\
        --mag-road-weight 0.1 --mag-bias-weight 0.1 --seed 0

    # Original Kalman (1 s window, no ZARU), then the same particle filter
    python pf/run_kf_pf.py recording.csv --map map.npy --zupt-window 1 --no-zaru --seed 0

Prints the same ATE as the report (metres, 10 Hz samples, no alignment).
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import argparse
import json

import numpy as np

from centreline_pf import RoadDistanceMap, RoadGraph, run_centreline
from eval_pf import metrics as ate_rte_end_jumps
from iphone_dataset import PhoneDataset
from main_iphone import PhoneArgs
from main_kitti import KITTIParameters
from main_pf import load_phone_dataset
from particle_filter import load_map_metadata, load_occupancy_map
from utils import prepare_data
from utils_numpy_filter import NUMPYIEKF
import pf_vec


def parse_cli():
    parser = argparse.ArgumentParser(
        description='Kalman filter on one CSV, then the report particle filter.')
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
    kf.add_argument('--no-zupt', action='store_true')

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
    pf.add_argument('--mag-road-weight', type=float, default=None)
    pf.add_argument('--mag-bias-weight', type=float, default=None)
    pf.add_argument('--start-align', action='store_true', help='Rotate the Kalman velocity by the GPS start-alignment angle.')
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
    return name, t, ang_gt, p_gt, v_gt, u, np.asarray(loaded['lla0'], dtype=np.float64)


def run_kalman(cli, t, u, v_gt, p_gt, ang_gt):
    iekf = NUMPYIEKF()
    iekf.filter_parameters = KITTIParameters()
    iekf.set_param_attr()
    iekf.zupt = not cli.no_zupt
    iekf.no_reverse = False
    iekf.zupt_window_s = cli.zupt_window_s
    iekf.zaru_std = None if cli.no_zaru else cli.zaru_std
    cov = np.tile(cli.fixed_cov, (u.shape[0], 1)).astype(float)
    Rot, v, p, b_omega, b_acc, Rot_c_i, t_c_i = iekf.run(
        t, u, cov, v_gt, p_gt, None, ang_gt[0], ang_gt=ang_gt)
    return v, p


def rotate_start(v, p, p_gt, v_gt):
    from align import start_align
    _, rot_deg, _ = start_align(p, p_gt, v_gt)
    c, s = np.cos(np.radians(rot_deg)), np.sin(np.radians(rot_deg))
    v = v.copy()
    v[:, :2] = v[:, :2].dot(np.array([[c, -s], [s, c]]).T)
    print('Start alignment: {:.1f} deg'.format(rot_deg))
    return v, rot_deg


def run_particles(cli, t, v, p_gt, lla0, ang_gt, meta):
    prep = pf_vec.prepare_input(v, p_gt, lla0, meta)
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
    step = dict(rate_hz=cli.rate_hz, continuous_noise=not cli.no_continuous_noise)
    if mode == 'centreline':
        if cli.mag_road_weight is not None or cli.mag_bias_weight is not None:
            mag = dict(road_weight=0.1 if cli.mag_road_weight is None else cli.mag_road_weight,
                       bias_weight=0.1 if cli.mag_bias_weight is None else cli.mag_bias_weight)
            mag_yaw = np.asarray(ang_gt[:, 2], dtype=np.float64)
        else:
            mag, mag_yaw = None, None
        out = run_centreline(
            t, prep['v_map'], prep['init_xy'], RoadGraph(cli.centreline), params,
            turn={} if cli.turn_jump else None, mag=mag, mag_yaw=mag_yaw, **step)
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
            snapper=snapper, snap_sigma=cli.snap_sigma, **step)
    return mode, prep, out


def main():
    cli = parse_cli()
    name, t, ang_gt, p_gt, v_gt, u, lla0 = load_recording(cli)
    meta = load_map_metadata(cli.map)
    if meta is None or 'utm_epsg' not in meta:
        raise SystemExit('Map metadata with utm_epsg is required next to the occupancy npy.')
    print('Kalman filter: cov {} {}, ZUPT window {} s, ZARU {}'.format(
        cli.fixed_cov[0], cli.fixed_cov[1], cli.zupt_window_s,
        'off' if cli.no_zaru or cli.no_zupt else cli.zaru_std))
    v, p = run_kalman(cli, t, u, v_gt, p_gt, ang_gt)
    rot_deg = None
    if cli.start_align:
        v, rot_deg = rotate_start(v, p, p_gt, v_gt)
    mode, prep, out = run_particles(cli, t, v, p_gt, lla0, ang_gt, meta)
    p_enu = pf_vec.to_full_rate(t, out['t_step'], pf_vec.map_to_enu(out['p_map'], prep['init_xy'], prep['yaw']))
    ate, rte, end, jumps = ate_rte_end_jumps(p_enu[::10], p_gt[::10], t[::10])
    print('{}  seed {}  ATE {:.1f} m  final {:.1f} m  RTE60 {:.1f} m  jumps {}'.format(
        mode, cli.seed, ate, end, rte, jumps))
    repo = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    out_dir = os.path.abspath(cli.out) if cli.out else os.path.join(repo, 'results', 'kf_pf')
    os.makedirs(out_dir, exist_ok=True)
    tag = '{}_{}_s{}'.format(name, mode, cli.seed)
    if cli.scale:
        tag += '_scale'
    if cli.turn_jump:
        tag += '_turn'
    if cli.mag_road_weight is not None or cli.mag_bias_weight is not None:
        tag += '_mag'
    if rot_deg is not None:
        tag += '_aligned'
    np.savez(os.path.join(out_dir, tag + '.npz'), t=t, p_enu=p_enu, p_gt=p_gt, v_kf=v)
    result = dict(traj=name, mode=mode, seed=cli.seed, ate_m=ate, rte60_m=rte, final_m=end, jumps=jumps,
                  rate_hz=cli.rate_hz, zupt_window_s=cli.zupt_window_s,
                  zaru_std=None if cli.no_zaru else cli.zaru_std, runtime_s=out['runtime_s'])
    if rot_deg is not None:
        result['start_rot_deg'] = rot_deg
    with open(os.path.join(out_dir, tag + '.json'), 'w') as handle:
        json.dump(result, handle, indent=1)
    print('Wrote {}'.format(os.path.join(out_dir, tag + '.json')))


if __name__ == '__main__':
    main()
