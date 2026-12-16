"""Real-time Kalman filter and centreline particle filter.

One loop. Each IMU sample updates the Kalman filter. On the first sample at or
after each 0.1 s mark, the particle filter takes one step from the displacement
since the previous step. Nothing in the loop reads a later sample.

GPS is not an input of either filter. The start latitude and longitude (the
first fix of the recording) places the particle filter on the map. Scoring
against the rest of the GPS track is evaluate.py.

    python run.py recording.csv --map occupancy.npy --centreline roads.json --seed 0 --out results/run
    python run.py recording.csv --map occupancy.npy --centreline roads.json --mount-rpy 90 0 -90 --seed 0 --out results/run
"""
import argparse
import json
import math
import os
import time

import numpy as np

import config
import kalman
import particle_filter
from io_csv import read_recording


def main():
    cli = _parse_args()
    name, t, ang, _p_gt, _v_gt, u, lla0, att_age = read_recording(cli.csv, cli.mount_rpy)
    meta = particle_filter.load_map_metadata(cli.map)
    init_xy, yaw = particle_filter.utm_start_pose(lla0, meta)
    cos_y, sin_y = math.cos(yaw), math.sin(yaw)
    graph = particle_filter.RoadGraph(cli.centreline)

    n = len(t)
    started = time.time()
    kf = kalman.Kalman(ang[0, 0], ang[0, 1], ang[0, 2], kalman.median_dt(t), n)
    particles, rng = particle_filter.init_road_particles(graph, init_xy, cli.seed)
    base_walk = particle_filter.Walk()
    est = particle_filter.estimate_road(particles, (particles[0].x, particles[0].y))
    last_xy = est['xy']

    v_all = np.zeros((n, 3))
    p_all = np.zeros((n, 3))
    stop = np.zeros(n, dtype=bool)
    jolt = np.zeros(n, dtype=bool)
    pf_index = [0]
    pf_xy = [est['p']]
    pf_t = [float(t[0])]
    pf_dt = []
    pf_vx = []
    pf_vy = []
    pf_mag_yaw = []
    pf_att_age = []

    stop[0], jolt[0] = kf.observe(u[0])
    mark_k = 1
    last_b = 0
    disp_x, disp_y = 0.0, 0.0
    for i in range(1, n):
        dt_i = float(t[i] - t[i - 1])
        v_i, p_i, stationary, shock = kf.step(u[i], dt_i, i, ang[i, 0], ang[i, 1])
        v_all[i] = v_i
        p_all[i] = p_i
        stop[i] = stationary
        jolt[i] = shock

        vx_map = cos_y * v_i[0] - sin_y * v_i[1]
        vy_map = sin_y * v_i[0] + cos_y * v_i[1]
        disp_x += vx_map * dt_i
        disp_y += vy_map * dt_i

        at_mark = t[i] >= t[0] + mark_k / config.RATE_HZ - 1e-9
        if at_mark or i == n - 1:
            while t[i] >= t[0] + mark_k / config.RATE_HZ - 1e-9:
                mark_k += 1
            step_dt = float(t[i] - t[last_b])
            vx = disp_x / step_dt
            vy = disp_y / step_dt
            scale = math.sqrt(step_dt / config.DT_REF)
            walk = particle_filter.Walk()
            walk.heading_walk_sigma_rad = base_walk.heading_walk_sigma_rad * scale
            walk.heading_rate_walk_sigma_radps = base_walk.heading_rate_walk_sigma_radps * scale
            walk.scale_walk_sigma = base_walk.scale_walk_sigma * scale
            particles, est = particle_filter.pf_step_road(
                particles, vx, vy, step_dt, graph, walk, rng, last_xy,
                float(ang[i, 2]), float(att_age[i]))
            last_xy = est['xy']
            pf_index.append(i)
            pf_xy.append(est['p'])
            pf_t.append(float(t[i]))
            pf_dt.append(step_dt)
            pf_vx.append(vx)
            pf_vy.append(vy)
            pf_mag_yaw.append(float(ang[i, 2]))
            pf_att_age.append(float(att_age[i]))
            last_b = i
            disp_x, disp_y = 0.0, 0.0

    elapsed = time.time() - started
    step_xy = np.asarray(pf_xy, dtype=np.float64)
    step_t = np.asarray(pf_t, dtype=np.float64)
    p_enu = particle_filter.to_full_rate(t, step_t, particle_filter.map_to_enu(step_xy, init_xy, yaw))
    os.makedirs(cli.out, exist_ok=True)
    tag = f'{name}_s{cli.seed}'
    npz_path = os.path.join(cli.out, tag + '.npz')
    np.savez(
        npz_path, t=t, v=v_all, p=p_all, stop=stop, jolt=jolt,
        pf_index=np.asarray(pf_index, dtype=np.int64), pf_t=step_t, pf_xy=step_xy, p_enu=p_enu,
        pf_dt=np.asarray(pf_dt), pf_vx=np.asarray(pf_vx), pf_vy=np.asarray(pf_vy),
        pf_mag_yaw=np.asarray(pf_mag_yaw), pf_att_age=np.asarray(pf_att_age),
        init_xy=np.asarray(init_xy), yaw=np.asarray(yaw),
        particles_xy=np.array([[r.x, r.y] for r in particles], dtype=np.float64),
        particles_log_w=np.array([r.log_w for r in particles], dtype=np.float64))
    result = {
        'traj': name, 'seed': cli.seed, 'runtime_s': elapsed,
        'n': n, 'n_pf': len(pf_index),
        'stop_frac': float(stop[1:].mean()) if n > 1 else 0.0,
        'jolt_frac': float(jolt[1:].mean()) if n > 1 else 0.0,
    }
    json_path = os.path.join(cli.out, tag + '.json')
    with open(json_path, 'w') as handle:
        json.dump(result, handle, indent=1)
        handle.write('\n')
    print('{}  seed {}  {:.1f} s  stop {:.1f}%  jolt {:.1f}%'.format(
        name, cli.seed, elapsed, 100.0 * result['stop_frac'], 100.0 * result['jolt_frac']))
    print(json_path)


def _parse_args():
    parser = argparse.ArgumentParser(description='Real-time Kalman filter and centreline particle filter.')
    parser.add_argument('csv', help='Phone DeviceMotion CSV.')
    parser.add_argument('--map', required=True, help='Occupancy .npy. Its sibling *_metadata.json places the start fix.')
    parser.add_argument('--centreline', required=True, help='Road graph JSON.')
    parser.add_argument('--mount-rpy', nargs=3, type=float, metavar=('ROLL', 'PITCH', 'YAW'),
                        help='Phone-to-car rotation in degrees. Omit when the CSV is already in the car frame.')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--out', required=True, help='Directory for the .npz and .json.')
    return parser.parse_args()


if __name__ == '__main__':
    main()
