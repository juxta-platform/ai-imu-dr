"""Phone DeviceMotion CSV to per-sample arrays. Not part of the filter.

The Kalman filter and the particle filter see time, gyro, specific force, phone
attitude, attitude age, and the start latitude/longitude. Position and velocity
from GPS are for evaluate.py.

Arrays are rounded through float32, matching the recording pickles the reference
results were computed from.
"""
import csv
import os

import numpy as np

import config
from kalman import from_rpy, to_rpy

# xTrueNorthZVertical is (x north, y west, z up). The filter uses ENU.
_ROT_NWU_TO_ENU = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])

# navpy wgs84._ecc_sqrd, the published rounded constant, not f*(2-f).
_A = 6378137.0
_ECC2 = 6.69437999014e-3


def read_recording(csv_path, mount_rpy_deg=None):
    """Return name, t, attitude, gps position, gps velocity, imu, start lla, attitude age, barometer altitude."""
    name = os.path.splitext(os.path.basename(csv_path))[0]
    d = _read_csv(csv_path)
    t_ms = d['timestamp']
    t = (t_ms - t_ms[0]) / 1000.0

    wx = np.deg2rad(d['rotationRate_gamma'])
    wy = np.deg2rad(d['rotationRate_beta'])
    wz = np.deg2rad(d['rotationRate_alpha'])
    # iOS specific force is opposite the filter convention (at rest az is about -9.8).
    ax = -d['accelerationIncludingGravity_x']
    ay = -d['accelerationIncludingGravity_y']
    az = -d['accelerationIncludingGravity_z']
    u = np.stack([wx, wy, wz, ax, ay, az], axis=1)

    # Raw barometer altitude, NaN where missing. Read only with --terrain.
    baro_alt = d['barometer_altitude'].copy()

    lat = d['gps_lat']
    lon = d['gps_lon']
    alt = np.nan_to_num(d['barometer_altitude'], nan=0.0)
    valid_gps = np.isfinite(lat) & np.isfinite(lon) & (np.abs(lat) > 1e-6)
    if not np.any(valid_gps):
        raise RuntimeError(f'No valid GPS in {csv_path}')
    i0 = int(np.argmax(valid_gps))
    lat0, lon0, alt0 = lat[i0], lon[i0], alt[i0]

    lat_f, lon_f, alt_f = lat.copy(), lon.copy(), alt.copy()
    last_lat, last_lon, last_alt = lat[i0], lon[i0], alt[i0]
    for i in range(len(lat_f)):
        if np.isfinite(lat_f[i]) and abs(lat_f[i]) > 1e-6 and np.isfinite(lon_f[i]):
            last_lat, last_lon = lat_f[i], lon_f[i]
            if np.isfinite(alt_f[i]):
                last_alt = alt_f[i]
        lat_f[i], lon_f[i], alt_f[i] = last_lat, last_lon, last_alt
    p_gt = _lla_to_enu(lat_f, lon_f, alt_f, lat0, lon0, alt0)

    speed = d['gps_speed']
    course = d['gps_course']
    course_rad = np.deg2rad(course)
    valid_vel = (course >= 0) & np.isfinite(speed) & np.isfinite(course)
    ve = np.where(valid_vel, speed * np.sin(course_rad), 0.0)
    vn = np.where(valid_vel, speed * np.cos(course_rad), 0.0)
    last_v = np.zeros(3)
    v_gt = np.zeros((len(speed), 3))
    for i in range(len(speed)):
        if valid_vel[i]:
            last_v = np.array([ve[i], vn[i], 0.0])
        v_gt[i] = last_v

    qx = d['xTrueNorthZVertical_quat_x']
    qy = d['xTrueNorthZVertical_quat_y']
    qz = d['xTrueNorthZVertical_quat_z']
    qw = d['xTrueNorthZVertical_quat_w']
    ang = np.zeros((len(t), 3))
    for i in range(len(t)):
        if not np.isfinite([qx[i], qy[i], qz[i], qw[i]]).all():
            ang[i] = ang[i - 1] if i else 0.0
            continue
        rot = _ROT_NWU_TO_ENU.dot(_quat_to_rotmat(qx[i], qy[i], qz[i], qw[i]))
        ang[i] = to_rpy(rot)
    q_ok = np.isfinite(np.stack([qx, qy, qz, qw], axis=1)).all(axis=1)
    ang[:int(np.argmax(q_ok))] = ang[int(np.argmax(q_ok))]
    att_age = np.empty(len(t), dtype=np.float64)
    last_att_t = np.nan
    for i in range(len(t)):
        if q_ok[i]:
            last_att_t = t[i]
        att_age[i] = (t[i] - last_att_t) if np.isfinite(last_att_t) else np.inf

    if mount_rpy_deg is not None:
        r, p, y = np.deg2rad(mount_rpy_deg)
        rot_c_p = from_rpy(r, p, y)
        u = np.concatenate([u[:, :3].dot(rot_c_p.T), u[:, 3:].dot(rot_c_p.T)], axis=1)
        ang = np.array([to_rpy(from_rpy(*a).dot(rot_c_p.T)) for a in ang])

    handling = ((np.rad2deg(np.abs(ang[:, :2]).max(axis=1)) > config.MAX_MOUNT_TILT_DEG)
                | (np.linalg.norm(u[:, :3], axis=1) > config.MAX_HANDLING_GYRO))
    head = np.where(handling & (t < t[0] + config.HANDLING_WINDOW_S))[0]
    tail = np.where(handling & (t > t[-1] - config.HANDLING_WINDOW_S))[0]
    i_end = int(tail[0]) if len(tail) else len(t)
    i0 = max(i0, int(head[-1]) + 1 if len(head) else 0)
    lla0 = [float(lat_f[i0]), float(lon_f[i0]), float(alt_f[i0])]
    if i_end - i0 < 2:
        raise RuntimeError(f'Trimming leaves fewer than two usable samples in {csv_path}')
    if i0 > 0 or i_end < len(t):
        t = t[i0:i_end] - t[i0]
        u = u[i0:i_end]
        p_gt = p_gt[i0:i_end] - p_gt[i0]
        v_gt = v_gt[i0:i_end]
        ang = ang[i0:i_end]
        att_age = att_age[i0:i_end]
        baro_alt = baro_alt[i0:i_end]

    t, ang, p_gt, v_gt, u, att_age, baro_alt = (
        _f32(t), _f32(ang), _f32(p_gt), _f32(v_gt), _f32(u), _f32(att_age), _f32(baro_alt))
    return name, t, ang, p_gt, v_gt, u, lla0, att_age, baro_alt


def _f32(a):
    return np.asarray(a, dtype=np.float32).astype(np.float64)


def _read_csv(csv_path):
    wanted = [
        'timestamp',
        'accelerationIncludingGravity_x', 'accelerationIncludingGravity_y',
        'accelerationIncludingGravity_z',
        'rotationRate_alpha', 'rotationRate_beta', 'rotationRate_gamma',
        'gps_lat', 'gps_lon', 'gps_speed', 'gps_course',
        'xTrueNorthZVertical_quat_x', 'xTrueNorthZVertical_quat_y',
        'xTrueNorthZVertical_quat_z', 'xTrueNorthZVertical_quat_w',
        'barometer_altitude',
    ]
    cols = {k: [] for k in wanted}
    with open(csv_path, newline='') as handle:
        reader = csv.DictReader(handle)
        missing = [k for k in wanted if k not in reader.fieldnames]
        if missing:
            raise KeyError(f'CSV missing columns: {missing}')
        for row in reader:
            for k in wanted:
                v = row[k]
                cols[k].append(float(v) if v not in ('', None) else np.nan)
    return {k: np.asarray(v, dtype=np.float64) for k, v in cols.items()}


def _quat_to_rotmat(qx, qy, qz, qw):
    n = np.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
    ], dtype=np.float64)


def _lla_to_ecef(lat_deg, lon_deg, alt):
    lat = np.deg2rad(np.asarray(lat_deg, dtype=np.float64))
    lon = np.deg2rad(np.asarray(lon_deg, dtype=np.float64))
    alt = np.asarray(alt, dtype=np.float64)
    rew = _A / np.sqrt(1.0 - _ECC2 * np.sin(lat) ** 2)
    cl, sl = np.cos(lat), np.sin(lat)
    co, so = np.cos(lon), np.sin(lon)
    x = (rew + alt) * cl * co
    y = (rew + alt) * cl * so
    z = ((1.0 - _ECC2) * rew + alt) * sl
    return np.stack([x, y, z], axis=-1)


def _lla_to_enu(lat, lon, alt, lat0, lon0, alt0):
    delta = _lla_to_ecef(lat, lon, alt) - _lla_to_ecef(lat0, lon0, alt0)
    lat_r = np.deg2rad(lat0)
    lon_r = np.deg2rad(lon0)
    sl, cl = np.sin(lat_r), np.cos(lat_r)
    so, co = np.sin(lon_r), np.cos(lon_r)
    C = np.array([
        [-sl * co, -sl * so, cl],
        [-so, co, 0.0],
        [-cl * co, -cl * so, -sl],
    ])
    ned = delta.dot(C.T)
    return np.stack([ned[:, 1], ned[:, 0], -ned[:, 2]], axis=1)
