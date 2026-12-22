"""GPS scoring and plots. Not part of the deployed filter.

    python evaluate.py result.npz --csv recording.csv --map occupancy.npy
    python evaluate.py result.npz --csv recording.csv --map occupancy.npy --plot out.png
"""
import argparse
import json
import os

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import particle_filter
from io_csv import read_recording


def main():
    cli = _parse_args()
    z = np.load(cli.result)
    _name, t, _ang, p_gt, v_gt, _u, _lla0, _att_age, _baro = read_recording(cli.csv, cli.mount_rpy)
    if len(t) != len(z['t']) or np.max(np.abs(t - z['t'])) != 0:
        raise SystemExit(f'CSV time base does not match {cli.result}. Pass the same --mount-rpy as run.py.')
    pct = _within_m(z['p_enu'], p_gt, 50.0)
    score = metrics(z['p_enu'], p_gt, z['t'], v=path_velocity(z['t'], z['p_enu']), v_gt=v_gt)
    print(f'within 50 m: {pct:.2f}%')
    print(f'ATE {score[0]:.1f} m  final {score[2]:.1f} m  RTE60 {score[1]:.1f} m  jumps {score[3]}')
    print(f'heading {score[4]:.2f} deg  speed scale {score[5]:.3f}')
    summary = {
        'result': os.path.abspath(cli.result),
        'within_50m_pct': pct,
        'ate_m': score[0], 'rte60_m': score[1], 'final_m': score[2], 'jumps': score[3],
        'heading_deg': score[4], 'speed_scale': score[5],
    }
    if cli.json:
        with open(cli.json, 'w') as handle:
            json.dump(summary, handle, indent=1)
            handle.write('\n')
    if cli.plot:
        if cli.map is None:
            raise SystemExit('--map is required for --plot.')
        _plot(cli, z, p_gt)
        print(cli.plot)


def _within_m(p_enu, p_gt, radius_m):
    err = np.linalg.norm(np.asarray(p_enu)[:, :2] - np.asarray(p_gt)[:, :2], axis=1)
    return 100.0 * float(np.mean(err < radius_m))


def path_velocity(t, p, window_s=1.0):
    t = np.asarray(t, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    lo = np.searchsorted(t, t - 0.5 * window_s, side='left')
    hi = np.clip(np.searchsorted(t, t + 0.5 * window_s, side='right') - 1, 0, len(t) - 1)
    span = np.maximum(t[hi] - t[lo], 1e-6)
    return (p[hi] - p[lo]) / span[:, None]


def metrics(p, p_gt, t, rte_s=60.0, rte_step_s=10.0, jump_m=20.0, v=None, v_gt=None, moving_speed=3.0):
    n = min(len(p), len(p_gt), len(t))
    p = np.asarray(p, dtype=np.float64)[:n, :2]
    g = np.asarray(p_gt, dtype=np.float64)[:n, :2]
    t = np.asarray(t, dtype=np.float64)[:n]
    finite = np.isfinite(p).all(axis=1) & np.isfinite(g).all(axis=1)
    err = np.full(n, np.nan)
    err[finite] = np.linalg.norm(p[finite] - g[finite], axis=1)
    ate = float(np.sqrt(np.nanmean(err ** 2)))
    end = float(err[np.where(finite)[0][-1]])
    jumps = int(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1) > jump_m))
    rte_err = []
    cursor = float(t[0])
    while cursor + rte_s <= float(t[-1]):
        i0 = min(int(np.searchsorted(t, cursor)), n - 1)
        i1 = min(int(np.searchsorted(t, cursor + rte_s)), n - 1)
        if finite[i0] and finite[i1]:
            rte_err.append(np.linalg.norm((p[i1] - p[i0]) - (g[i1] - g[i0])))
        cursor += rte_step_s
    rte = float(np.sqrt(np.mean(np.square(rte_err)))) if rte_err else float('nan')
    heading, scale = (float('nan'), float('nan')) if v is None or v_gt is None else _heading_and_scale(
        v, v_gt, finite, moving_speed)
    return ate, rte, end, jumps, heading, scale


def _heading_and_scale(v, v_gt, finite, moving_speed):
    v = np.asarray(v, dtype=np.float64)[:, :2]
    vg = np.asarray(v_gt, dtype=np.float64)[:, :2]
    n = min(len(v), len(vg), len(finite))
    v, vg, finite = v[:n], vg[:n], finite[:n]
    usable = finite & np.isfinite(v).all(axis=1) & np.isfinite(vg).all(axis=1)
    speed = np.linalg.norm(v, axis=1)
    speed_gt = np.linalg.norm(vg, axis=1)
    moving = usable & (speed_gt > moving_speed)
    if not np.any(moving):
        return float('nan'), float('nan')
    dh = np.arctan2(v[moving, 1], v[moving, 0]) - np.arctan2(vg[moving, 1], vg[moving, 0])
    dh = np.degrees(np.abs((dh + np.pi) % (2 * np.pi) - np.pi))
    return float(np.median(dh)), float(np.sum(speed[moving]) / np.sum(speed_gt[moving]))


def _plot(cli, z, p_gt):
    occ = _load_occupancy(cli.map)
    b = z['pf_index']
    yaw = float(z['yaw'])
    init_xy = z['init_xy']
    p_gt_map = particle_filter.enu_to_map(p_gt, yaw, init_xy)
    p_kf_map = particle_filter.enu_to_map(z['p'], yaw, init_xy)
    fig, ax = plt.subplots(figsize=(8, 8))
    occupied = occ['occupied'].astype(float).T
    ax.imshow(
        1.0 - 0.35 * occupied, origin='lower', cmap='gray', vmin=0.0, vmax=1.0, interpolation='nearest',
        extent=[occ['origin_x'], occ['origin_x'] + occ['nx'] * occ['res'],
                occ['origin_y'], occ['origin_y'] + occ['ny'] * occ['res']])
    ax.plot(p_gt_map[b, 0], p_gt_map[b, 1], color='#248c46', lw=1.0, label='gps')
    ax.plot(p_kf_map[b, 0], p_kf_map[b, 1], color='#1976d2', lw=1.0, label='iekf')
    ax.plot(z['pf_xy'][:, 0], z['pf_xy'][:, 1], color='#d62728', lw=1.5, label='pf')
    weights = particle_filter.normalized_weights(z['particles_log_w'])
    ax.scatter(z['particles_xy'][:, 0], z['particles_xy'][:, 1], c=weights, s=12, cmap='plasma',
               zorder=4, label='particles')
    xs = [z['pf_xy'][:, 0], z['particles_xy'][:, 0], p_kf_map[b, 0], p_gt_map[b, 0]]
    ys = [z['pf_xy'][:, 1], z['particles_xy'][:, 1], p_kf_map[b, 1], p_gt_map[b, 1]]
    x = np.concatenate(xs)
    y = np.concatenate(ys)
    pad = 15.0
    ax.set_xlim(float(np.min(x)) - pad, float(np.max(x)) + pad)
    ax.set_ylim(float(np.min(y)) - pad, float(np.max(y)) + pad)
    ax.set_aspect('equal')
    ax.set_xlabel('x (m)')
    ax.set_ylabel('y (m)')
    ax.set_title(os.path.splitext(os.path.basename(cli.result))[0])
    ax.legend(loc='best')
    fig.tight_layout()
    fig.savefig(cli.plot, dpi=120)
    plt.close(fig)


def _load_occupancy(path):
    grid = np.squeeze(np.load(path))
    if grid.ndim == 3 and grid.shape[-1] <= 4:
        grid = grid[..., 0]
    meta = particle_filter.load_map_metadata(path)
    res = float(meta.get('grid_cell_size_m', meta.get('cell_size_m')))
    if meta.get('y_direction') == 'down' and 'grid_rows' in meta:
        grid = np.flipud(grid).T
        origin_x = float(meta['grid_min_x'])
        origin_y = -float(meta['grid_max_y'])
    else:
        grid = np.flipud(grid)
        origin_x, origin_y = 0.0, 0.0
    if np.issubdtype(grid.dtype, np.bool_):
        occupied = grid
    else:
        vals = grid.astype(np.float64)
        finite = np.isfinite(vals)
        if np.any(finite) and np.max(vals[finite]) > 1.5:
            vals = vals / 255.0
        occupied = ~np.isfinite(vals) | (vals > 0.5)
    return {'occupied': occupied, 'res': res, 'origin_x': origin_x, 'origin_y': origin_y,
            'nx': occupied.shape[0], 'ny': occupied.shape[1]}


def _parse_args():
    parser = argparse.ArgumentParser(description='Score a run.py result against GPS. Not used by the filter.')
    parser.add_argument('result', help='.npz written by run.py.')
    parser.add_argument('--csv', required=True)
    parser.add_argument('--map', default=None, help='Occupancy .npy, required for --plot.')
    parser.add_argument('--mount-rpy', nargs=3, type=float, metavar=('ROLL', 'PITCH', 'YAW'))
    parser.add_argument('--plot', default=None, help='Write a PNG.')
    parser.add_argument('--json', default=None, help='Write the score JSON.')
    return parser.parse_args()


if __name__ == '__main__':
    main()
