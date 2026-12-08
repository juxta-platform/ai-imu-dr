"""NumPy-vectorized map-matching particle filter (equivalent of particle_filter.py).

Same model as ``particle_filter.step_particle / estimate_cloud / maybe_resample /
init_particles`` for the three free-moving modes:

    mode 'slide'   occupancy map, ray-cast slide (default, ``PfParams.slide=True``)
    mode 'noslide' occupancy map, wall_penalty_per_s per second inside occupied cells
    mode 'road'    RoadDistanceMap, wall_penalty_per_s * 0.5*(d/sigma)^2 per second

Particle state arrays: x, y, heading_bias, heading_rate, vel_scale, blocked_ema, log_w.
The initial cloud is built by the legacy ``init_particles`` (same seed, same RNG
stream), and every later random draw is made in the legacy order (per particle:
heading rate, heading, [scale], vx, vy, dx, dy; then the resample offset and the
roughening draws per child), so with the default options the filter consumes the
same random numbers as the original and differs only by floating-point rounding
(sin/cos, hypot).

Three options, all OFF by default (legacy model):

``rate_hz``  PF step rate. ``None``: one PF step per IMU sample, ``dt = t[i]-t[i-1]``,
    velocity ``v[i]``. A number: steps are placed on the time grid ``t0 + k/rate_hz``
    (first sample at or after each mark). The KF velocity is integrated over the step
    (``sum v[i]*dt[i-1]``) and the PF is driven by the mean velocity ``disp/dt_step``.

``continuous_noise``  express the stochastic terms per sqrt(second) / per second so the
    result does not depend on the step rate. With ``DT_REF = 0.01 s`` (the legacy 100 Hz
    sample interval) and ``r = sqrt(dt / DT_REF)``, ``s = dt / DT_REF``:

        heading-rate walk sigma   k * heading_rate_walk_sigma_radps * r   (rad/s per step)
        heading walk sigma        k * heading_walk_sigma_rad * r          (rad per step)
        scale walk sigma          k * scale_walk_sigma * r
        position noise sigma      k * pos_noise_sigma_m * min(speed, 1) * r   (per axis, m)
        velocity noise sigma      (vel_noise_frac*speed + floor) / r   (m/s; the displacement
                                  noise is then sigma_v*sqrt(DT_REF*dt), variance ~ dt)
        slide blocked penalty     blocked_penalty * blocked_frac * s
        blocked_ema alpha         1 - (1 - alpha)**s

    ``k`` is 0.1 when ``noise_per_s`` else 1. At dt = DT_REF every factor is 1, i.e. the
    legacy per-sample values. Variances of the random walks then grow linearly in time,
    so e.g. the heading-walk std is ``k*sigma/sqrt(DT_REF)`` rad per sqrt(s).
    Resample roughening is per resampling event (not per second) and is unchanged;
    ``wall_penalty_per_s`` is already per second.

``gps_xy``  map-frame GPS positions, one row per sample of ``t``, with ``gps_accuracy``
    in metres and ``gps_age``, the seconds since that fix arrived. After every
    ``GPS_INTERVAL_S`` (60 s) boundary the update waits for the first new fix. If none
    arrives within ``GPS_FRESH_WAIT_S``, the held fix is used with its radius widened by
    speed times its age. Particles inside the circle keep their log weight. Particles
    outside it are down-weighted by a Gaussian in the distance past the circle.
    Positions are not moved. The start fix is already the initial pose, so the first
    update is at 60 s.

Functions are ordered as they are called in the run loop.
"""
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..')))

import numpy as np

from particle_filter import (  # noqa: E402
    PfParams, _cluster, init_particles, load_map_metadata, load_occupancy_map,
    normalized_weights)
from centreline_pf import RoadDistanceMap, RoadGraph  # noqa: E402
from main_pf import map_frame_pose, rotate_velocity_to_map, utm_start_pose  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

DT_REF = 0.01  # s, legacy per-sample interval that the PfParams noise values refer to
BLOCKED_MIN_FRAC = 1e-3  # a particle counts as blocked in the diagnostics above this fraction
GPS_INTERVAL_S = 60.0
GPS_FRESH_WAIT_S = 2.0

def _default_maps():
    base = os.environ.get('AI_IMU_MAP_DIR', '')
    if not base:
        return {}
    return {
        'james': (os.path.join(base, 'outdoor_walk_occupancy', 'outdoor_walk_occupancy.npy'),
                  os.path.join(base, 'outdoor_walk_occupancy', 'outdoor_walk_occupancy_roads.json')),
        'sachini': (os.path.join(base, 'sachini_occupancy', 'sachini_occupancy.npy'),
                    os.path.join(base, 'sachini_occupancy', 'sachini_occupancy_roads.json')),
    }

MAPS = _default_maps()
_MAP_CACHE = {}


# ---------------------------------------------------------------------------
# Map and input preparation
# ---------------------------------------------------------------------------

def map_key(traj_id):
    return 'james' if traj_id.startswith('james') else 'sachini'


def load_pf_map(traj_id, mode, road_sigma=8.0):
    """(map, meta) for a trajectory. ``mode='road'`` wraps the occupancy map in a RoadDistanceMap."""
    npy, roads = MAPS[map_key(traj_id)]
    key = (npy, mode, road_sigma if mode == 'road' else None)
    if key not in _MAP_CACHE:
        meta = load_map_metadata(npy)
        occ = load_occupancy_map(npy)
        pf_map = RoadDistanceMap(RoadGraph(roads), occ, sigma_m=road_sigma) if mode == 'road' else occ
        _MAP_CACHE[key] = (pf_map, meta)
    return _MAP_CACHE[key]


class CentrelineSnapper(object):
    """KD-tree of densely sampled centreline points for fast vectorized snapping."""

    def __init__(self, graph, spacing=1.0):
        pts = []
        for edge_pts in graph.pts:
            for a, b in zip(edge_pts[:-1], edge_pts[1:]):
                seg_len = np.linalg.norm(b - a)
                n = max(int(np.ceil(seg_len / spacing)), 1)
                pts.append(a + np.linspace(0.0, 1.0, n, endpoint=False)[:, None] * (b - a))
            pts.append(edge_pts[-1:])
        self.all_pts = np.vstack(pts)
        self.tree = cKDTree(self.all_pts)
        print('CentrelineSnapper: {} points, spacing {:.1f} m'.format(len(self.all_pts), spacing))

    def snap(self, x, y):
        """Snap (x, y) arrays to nearest centreline point. Returns (new_x, new_y, distances)."""
        xy = np.stack([x, y], axis=1)
        dist, idx = self.tree.query(xy)
        nearest = self.all_pts[idx]
        return nearest[:, 0], nearest[:, 1], dist


_SNAP_CACHE = {}


def load_snapper(traj_id, spacing=1.0):
    npy, roads = MAPS[map_key(traj_id)]
    key = (roads, spacing)
    if key not in _SNAP_CACHE:
        graph = RoadGraph(roads)
        _SNAP_CACHE[key] = CentrelineSnapper(graph, spacing)
    return _SNAP_CACHE[key]


def prepare_input(v_enu, p_gt, lla0, meta):
    """Map-frame velocity, start pose and GT, as main_pf.py does (UTM start fix + grid convergence)."""
    init_xy, yaw = utm_start_pose(lla0, meta)
    v_map = rotate_velocity_to_map(np.asarray(v_enu, dtype=np.float64), yaw)
    ang0 = np.zeros(3)
    _, _, p_gt_map = map_frame_pose(np.tile(ang0, (len(p_gt), 1)), np.zeros((len(p_gt), 3)),
                                    np.asarray(p_gt, dtype=np.float64), yaw, init_xy, 0.0)
    return {'init_xy': init_xy, 'yaw': yaw, 'v_map': v_map, 'p_gt_map': p_gt_map}


def make_params(mode, **overrides):
    params = PfParams(**overrides)
    params.slide = (mode == 'slide')
    return params


def step_schedule(t, rate_hz):
    """Sample indices at which a PF step ends (first is 0). None: every sample."""
    n = len(t)
    if rate_hz is None:
        return np.arange(n)
    marks = t[0] + np.arange(1, int(math.floor((t[-1] - t[0]) * rate_hz + 1e-9)) + 1) / float(rate_hz)
    b = np.searchsorted(t, marks - 1e-9, side='left')
    b = np.unique(np.clip(b, 1, n - 1))
    if b.size == 0 or b[-1] != n - 1:
        b = np.append(b, n - 1)
    return np.concatenate([[0], b])


def step_inputs(t, v_map, b, rate_hz):
    """Per step (dt, vx, vy): legacy sample values, or KF velocity integrated over the step."""
    if rate_hz is None:
        dt = t[1:] - t[:-1]
        return dt, v_map[1:, 0], v_map[1:, 1]
    dts = t[1:] - t[:-1]
    cum = np.concatenate([np.zeros((1, 2)), np.cumsum(v_map[1:, :2] * dts[:, None], axis=0)])
    dt = t[b[1:]] - t[b[:-1]]
    disp = cum[b[1:]] - cum[b[:-1]]
    return dt, disp[:, 0] / dt, disp[:, 1] / dt


# ---------------------------------------------------------------------------
# Particle state and init
# ---------------------------------------------------------------------------

class PfState(object):
    FIELDS = ('x', 'y', 'heading_bias', 'heading_rate', 'vel_scale', 'blocked_ema', 'log_w')

    def __init__(self, **arrays):
        for name in self.FIELDS:
            setattr(self, name, arrays[name])

    @property
    def n(self):
        return self.x.shape[0]

    def take(self, idx):
        return PfState(**{name: getattr(self, name)[idx].copy() for name in self.FIELDS})


def init_state(pf_map, init_xy, params):
    """Legacy ``init_particles`` (same RNG stream), converted to state arrays."""
    particles, rng, center = init_particles(pf_map, init_xy, params)
    arrays = {name: np.array([getattr(p, name) for p in particles], dtype=np.float64)
              for name in PfState.FIELDS}
    return PfState(**arrays), rng, center


# ---------------------------------------------------------------------------
# Propagate: noise, rotate, map constraint
# ---------------------------------------------------------------------------

def draw_noise(rng, n, sigmas):
    """Column j ~ N(0, sigmas[j]); like legacy ``_normal`` no draw is made when sigma <= 0.

    One (n, m) standard-normal fill consumes the stream in particle-major order, i.e. the
    same numbers the legacy per-particle loop draws one by one.
    """
    sigmas = np.asarray(sigmas, dtype=np.float64)
    out = np.zeros((n, sigmas.shape[0]))
    active = np.flatnonzero(sigmas > 0.0)
    if active.size:
        out[:, active] = rng.standard_normal((n, active.size)) * sigmas[active]
    return out


def step_particles(S, dt, vx, vy, pf_map, prm, rng, continuous_noise=False):
    """One propagation of all particles. Returns the per-particle blocked amount (diagnostic)."""
    n = S.n
    k = 0.1 if prm.noise_per_s else 1.0
    r = math.sqrt(dt / DT_REF) if continuous_noise else 1.0
    s = dt / DT_REF if continuous_noise else 1.0

    mean_scale = float(np.mean(S.vel_scale)) if prm.use_mean_reversion else 1.0
    mean_rate = float(np.mean(S.heading_rate)) if prm.use_mean_reversion else 0.0
    revert = prm.state_reversion_per_s * dt if prm.use_mean_reversion else 0.0

    speed = math.hypot(vx, vy)
    vel_sigma = (prm.vel_noise_frac * speed + prm.vel_noise_floor_mps) / r
    pos_sigma = k * prm.pos_noise_sigma_m * min(speed / 1.0, 1.0) * r
    sigmas = [k * prm.heading_rate_walk_sigma_radps * r, k * prm.heading_walk_sigma_rad * r]
    if prm.use_scale:
        sigmas.append(k * prm.scale_walk_sigma * r)
    sigmas += [vel_sigma, vel_sigma, pos_sigma, pos_sigma]
    z = draw_noise(rng, n, sigmas)
    c = 0

    S.heading_rate = np.clip(
        S.heading_rate + revert * (mean_rate - S.heading_rate) + z[:, c],
        -prm.heading_rate_bound_radps, prm.heading_rate_bound_radps)
    S.heading_bias = S.heading_bias + S.heading_rate * dt + z[:, c + 1]
    c += 2
    if prm.use_scale:
        S.vel_scale = np.clip(
            S.vel_scale + revert * (mean_scale - S.vel_scale) + z[:, c],
            prm.scale_bounds[0], prm.scale_bounds[1])
        c += 1

    sin_b = np.sin(S.heading_bias)
    cos_b = np.cos(S.heading_bias)
    rvx = (cos_b * vx - sin_b * vy) * S.vel_scale + z[:, c]
    rvy = (sin_b * vx + cos_b * vy) * S.vel_scale + z[:, c + 1]
    dx = rvx * dt + z[:, c + 2]
    dy = rvy * dt + z[:, c + 3]

    alpha = 1.0 - (1.0 - prm.blocked_ema_alpha) ** s if continuous_noise else prm.blocked_ema_alpha
    if not prm.slide:
        S.x = S.x + dx
        S.y = S.y + dy
        blocked = cost_vec(pf_map, S.x, S.y)
        S.log_w = S.log_w - prm.wall_penalty_per_s * blocked * dt
        S.blocked_ema = S.blocked_ema + alpha * (np.minimum(blocked, 1.0) - S.blocked_ema)
        return blocked

    nx, ny = move_with_slide_vec(pf_map, S.x, S.y, dx, dy)
    want = np.hypot(dx, dy)
    blocked_frac = np.zeros(n)
    moving = want > 1e-9
    progress = ((nx[moving] - S.x[moving]) * dx[moving] + (ny[moving] - S.y[moving]) * dy[moving]) / want[moving]
    blocked_frac[moving] = np.clip(1.0 - progress / want[moving], 0.0, 1.0)
    S.log_w = S.log_w - prm.blocked_penalty * blocked_frac * s
    S.blocked_ema = S.blocked_ema + alpha * (blocked_frac - S.blocked_ema)
    S.x = nx
    S.y = ny
    return blocked_frac


def move_with_slide_vec(occ, x, y, dx, dy):
    """Vectorized OccupancyMap.move_with_slide: new (x, y). Direct move, else best axis-aligned slide."""
    want = np.hypot(dx, dy)
    fx, fy, frac = cast_ray_vec(occ, x, y, dx, dy)
    nx, ny = fx.copy(), fy.copy()
    blk = np.flatnonzero(frac < 1.0)
    if blk.size == 0:
        return nx, ny
    bx, by, bdx, bdy = x[blk], y[blk], dx[blk], dy[blk]
    best_x, best_y, best_d = fx[blk], fy[blk], frac[blk] * want[blk]
    zero = np.zeros_like(bdx)

    xa, ya, fa = cast_ray_vec(occ, bx, by, bdx, zero)
    xa2, ya2, fa2 = cast_ray_vec(occ, xa, ya, zero, bdy)
    d_xy = fa * np.abs(bdx) + fa2 * np.abs(bdy)
    take = d_xy > best_d
    best_x, best_y, best_d = np.where(take, xa2, best_x), np.where(take, ya2, best_y), np.where(take, d_xy, best_d)

    xb, yb, fb = cast_ray_vec(occ, bx, by, zero, bdy)
    xb2, yb2, fb2 = cast_ray_vec(occ, xb, yb, bdx, zero)
    d_yx = fb * np.abs(bdy) + fb2 * np.abs(bdx)
    take = d_yx > best_d
    best_x, best_y = np.where(take, xb2, best_x), np.where(take, yb2, best_y)
    nx[blk], ny[blk] = best_x, best_y
    return nx, ny


def cast_ray_vec(occ, x, y, dx, dy):
    """Vectorized OccupancyMap.cast_ray: (x', y', reached fraction)."""
    length = np.hypot(dx, dy)
    out_x, out_y = x + dx, y + dy
    reached = np.ones_like(x)
    short = length < 1e-12
    out_x[short], out_y[short] = x[short], y[short]
    trace = np.flatnonzero(~short & contains_free_vec(occ, x, y))
    if trace.size:
        tx, ty, tdx, tdy = x[trace], y[trace], dx[trace], dy[trace]
        steps = np.maximum(np.ceil(length[trace] / (occ.res * 0.4)).astype(np.int64), 1)
        got = np.zeros(trace.size)
        alive = np.ones(trace.size, dtype=bool)
        for i in range(1, int(steps.max()) + 1):
            act = np.flatnonzero(alive & (i <= steps))
            if act.size == 0:
                break
            f = i / steps[act]
            free = contains_free_vec(occ, tx[act] + tdx[act] * f, ty[act] + tdy[act] * f)
            got[act[free]] = f[free]
            alive[act[~free]] = False
        out_x[trace] = tx + tdx * got
        out_y[trace] = ty + tdy * got
        reached[trace] = got
    return out_x, out_y, reached


def contains_free_vec(occ, x, y):
    ix = np.floor((x - occ.origin_x) / occ.res).astype(np.int64)
    iy = np.floor((y - occ.origin_y) / occ.res).astype(np.int64)
    inside = (ix >= 0) & (iy >= 0) & (ix < occ.nx) & (iy < occ.ny)
    free = np.zeros(x.shape, dtype=bool)
    free[inside] = ~occ.occupied[ix[inside], iy[inside]]
    return free


def cost_vec(pf_map, x, y):
    """Vectorized ``cost``: 0/1 occupied (OccupancyMap) or 0.5*(d/sigma)^2 (RoadDistanceMap)."""
    if not isinstance(pf_map, RoadDistanceMap):
        return np.where(contains_free_vec(pf_map, x, y), 0.0, 1.0)
    ix = np.floor((x - pf_map.origin_x) / pf_map.res).astype(np.int64)
    iy = np.floor((y - pf_map.origin_y) / pf_map.res).astype(np.int64)
    inside = (ix >= 0) & (iy >= 0) & (ix < pf_map.nx) & (iy < pf_map.ny)
    cost = np.full(x.shape, 0.5 * 9.0)
    d = pf_map.dist[ix[inside], iy[inside]].astype(np.float64) / pf_map.sigma_m
    cost[inside] = 0.5 * d * d
    return cost


# ---------------------------------------------------------------------------
# Estimate
# ---------------------------------------------------------------------------

def estimate_cloud_vec(S, pf_map, last_xy, params, weights=None):
    """Cluster mean position (legacy ``estimate_cloud``). Also returns the weights used."""
    if weights is None:
        weights = normalized_weights(S.log_w)
    positions = np.stack([S.x, S.y], axis=1)
    ess = 1.0 / float(np.dot(weights, weights))
    mean_xy = weights.dot(positions)
    spread = np.sum((positions - mean_xy) ** 2, axis=1)
    conf = math.sqrt(float(weights.dot(spread)))

    best = int(np.argmax(weights))
    top = _cluster(positions, weights, positions[best, 0], positions[best, 1], params.cluster_radius_m)
    if last_xy is None:
        chosen = top
    else:
        prev = _cluster(positions, weights, last_xy[0], last_xy[1], params.cluster_radius_m)
        chosen = prev if prev['mass'] * params.cluster_switch_ratio >= top['mass'] else top

    p_mean = np.array(chosen['p'], dtype=np.float64, copy=True)
    if not pf_map.contains_free(p_mean[0], p_mean[1]):
        p_mean[0], p_mean[1] = pf_map.nearest_free_point(p_mean[0], p_mean[1])
    return {
        'p': p_mean, 'heading_bias': float(S.heading_bias[chosen['index']]),
        'conf': conf, 'ess': ess,
        'xy': (float(chosen['p'][0]), float(chosen['p'][1])),
    }, weights


# ---------------------------------------------------------------------------
# Resample
# ---------------------------------------------------------------------------

def maybe_resample_vec(S, weights, ess, rng, pf_map, params):
    """ESS-triggered systematic resampling + roughening. Returns (state, n_unique_parents or 0)."""
    n = S.n
    if ess >= params.resample_ess_frac * n:
        return S, 0
    positions = (np.arange(n) + float(rng.random())) / n
    cdf = np.cumsum(weights)
    cdf[-1] = 1.0
    indices = np.clip(np.searchsorted(cdf, positions, side='left'), 0, n - 1)
    child = S.take(indices)
    child.log_w[:] = 0.0

    sigmas = []
    if params.roughen_pos_sigma_m > 0.0:
        sigmas += [params.roughen_pos_sigma_m] * 2
    if params.roughen_heading_sigma_rad > 0.0:
        sigmas.append(params.roughen_heading_sigma_rad)
    zz = draw_noise(rng, n, sigmas)
    c = 0
    if params.roughen_pos_sigma_m > 0.0:
        px, py = child.x + zz[:, 0], child.y + zz[:, 1]
        ok = contains_free_vec(pf_map, px, py)
        child.x = np.where(ok, px, child.x)
        child.y = np.where(ok, py, child.y)
        c = 2
    if params.roughen_heading_sigma_rad > 0.0:
        child.heading_bias = child.heading_bias + zz[:, c]
    return child, int(np.unique(indices).size)


# ---------------------------------------------------------------------------
# GPS weight (position likelihood only)
# ---------------------------------------------------------------------------

def gps_due(t_i, t0, last_minute, interval_s=GPS_INTERVAL_S):
    """(minute, due). Minute 0 is the initial pose, so the first fix is at ``interval_s``."""
    minute = int(math.floor((float(t_i) - float(t0)) / interval_s + 1e-9))
    if minute <= last_minute:
        return last_minute, False
    return minute, True


class GpsSchedule(object):
    """Chooses the PF step and radius for each minute's GPS update.

    After each ``interval_s`` boundary, the update uses the first fix that arrived at or
    after the boundary, with its own accuracy as the radius. If no new fix arrives
    within ``wait_s``, the held fix is used and its radius grows by speed × fix age.
    """

    def __init__(self, t0, gps_xy, gps_accuracy, gps_age, interval_s=GPS_INTERVAL_S,
                 wait_s=GPS_FRESH_WAIT_S):
        self.t0 = float(t0)
        self.xy = gps_xy
        self.accuracy = gps_accuracy
        self.age = gps_age
        self.interval_s = interval_s
        self.wait_s = wait_s
        self.minute = 0
        self.due_t = None

    def fix(self, t_i, k, speed):
        """(xy, radius_m, fresh) for sample ``k`` at time ``t_i``, or None when not due."""
        minute, due = gps_due(t_i, self.t0, self.minute, self.interval_s)
        if due:
            self.minute = minute
            self.due_t = self.t0 + minute * self.interval_s
        if self.due_t is None:
            return None
        xy = self.xy[k, :2]
        age = float(self.age[k])
        if not np.isfinite(xy).all() or not math.isfinite(age):
            return None
        if float(t_i) - age >= self.due_t - 1e-9:
            radius, fresh = float(self.accuracy[k]), True
        elif float(t_i) - self.due_t >= self.wait_s:
            radius, fresh = float(self.accuracy[k]) + float(speed) * age, False
        else:
            return None
        self.due_t = None
        return xy, radius, fresh


def make_gps_schedule(t, gps_xy, gps_accuracy, gps_age, interval_s=GPS_INTERVAL_S):
    """GpsSchedule for arrays aligned with ``t``, or None when GPS is off."""
    if gps_xy is None:
        return None
    gps_xy = np.asarray(gps_xy, dtype=np.float64)
    if gps_xy.shape[0] != len(t):
        raise ValueError('gps_xy length {} != t length {}'.format(gps_xy.shape[0], len(t)))
    if gps_accuracy is None or gps_age is None:
        raise ValueError('gps_accuracy and gps_age are required with gps_xy')
    gps_accuracy = np.asarray(gps_accuracy, dtype=np.float64).reshape(-1)
    gps_age = np.asarray(gps_age, dtype=np.float64).reshape(-1)
    if gps_accuracy.shape[0] != len(t) or gps_age.shape[0] != len(t):
        raise ValueError('gps_accuracy / gps_age length != t length {}'.format(len(t)))
    return GpsSchedule(t[0], gps_xy, gps_accuracy, gps_age, interval_s)


def weight_gps(state_or_particles, gps_xy, radius_m):
    """Flat-top GPS likelihood: constant inside the accuracy circle, Gaussian decay outside.

    Particles within ``radius_m`` of the fix keep their log weight. Particles outside
    are penalised by ``-0.5 * ((d - radius) / radius)^2`` where d is the distance to
    the fix. The radius doubles as the Gaussian sigma for the tail. Positions are not
    written. Returns False (weights unchanged) when the radius is unusable.
    """
    radius_m = float(radius_m)
    if not math.isfinite(radius_m) or radius_m <= 0.0:
        return False
    if isinstance(state_or_particles, PfState):
        d = np.hypot(state_or_particles.x - gps_xy[0], state_or_particles.y - gps_xy[1])
        excess = np.maximum(d - radius_m, 0.0)
        state_or_particles.log_w = state_or_particles.log_w - 0.5 * (excess / radius_m) ** 2
        return True
    for part in state_or_particles:
        d = math.hypot(part.x - gps_xy[0], part.y - gps_xy[1])
        excess = max(d - radius_m, 0.0)
        part.log_w = part.log_w - 0.5 * (excess / radius_m) ** 2
    return True


# ---------------------------------------------------------------------------
# Run loop
# ---------------------------------------------------------------------------

def run_pf(t, v_map, init_xy, pf_map, params, rate_hz=None, continuous_noise=False, snapper=None,
           snap_sigma=8.0, observe=None, gps_xy=None, gps_accuracy=None, gps_age=None,
           gps_interval_s=GPS_INTERVAL_S):
    """Run the PF over a KF velocity sequence (map frame, 100 Hz).

    Returns dict with step times ``t_step`` (S,), map-frame estimate ``p_map`` (S, 2) and
    per-step diagnostics (S,): ess, conf, blocked_frac (fraction of particles blocked this
    step: slide fraction > BLOCKED_MIN_FRAC, noslide cost > 0, road cost > 0.5),
    resampled (0/1), unique_parents (0 if no resampling), hb_mean/hb_std (unweighted
    heading_bias), runtime_s. Step 0 is the initial cloud.

    If ``snapper`` is a CentrelineSnapper, after each propagation every particle is snapped
    to the nearest centreline point and the pre-snap distance penalises the weight
    (Gaussian, sigma = ``snap_sigma`` m).

    ``gps_xy`` is map-frame GPS aligned with ``t``. ``gps_accuracy`` is the radius, in
    metres, and ``gps_age`` the seconds since that fix arrived. After each
    ``gps_interval_s`` boundary the first new fix is used (see GpsSchedule). Particles
    inside the circle share one GPS weight and particles outside it are down-weighted.
    """
    started = time.time()
    t = np.asarray(t, dtype=np.float64)
    gps = make_gps_schedule(t, gps_xy, gps_accuracy, gps_age, gps_interval_s)
    b = step_schedule(t, rate_hz)
    dts, vxs, vys = step_inputs(t, v_map, b, rate_hz)
    S, rng, center = init_state(pf_map, init_xy, params)
    road = isinstance(pf_map, RoadDistanceMap)
    blocked_min = 0.5 if road else (0.0 if not params.slide else BLOCKED_MIN_FRAC)

    m = len(b)
    out = {'p_map': np.zeros((m, 2)), 'ess': np.zeros(m), 'conf': np.zeros(m),
           'blocked_frac': np.zeros(m), 'resampled': np.zeros(m, dtype=np.int8),
           'unique_parents': np.zeros(m, dtype=np.int32), 'hb_mean': np.zeros(m),
           'hb_std': np.zeros(m), 'hb_wstd': np.zeros(m)}

    def record(i, est, weights, blocked, uniq):
        out['p_map'][i] = est['p']
        out['ess'][i] = est['ess']
        out['conf'][i] = est['conf']
        out['blocked_frac'][i] = 0.0 if blocked is None else float(np.mean(blocked > blocked_min))
        out['resampled'][i] = 1 if uniq else 0
        out['unique_parents'][i] = uniq
        out['hb_mean'][i] = float(np.mean(S_est.heading_bias))
        out['hb_std'][i] = float(np.std(S_est.heading_bias))
        wm = float(weights.dot(S_est.heading_bias))
        out['hb_wstd'][i] = math.sqrt(float(weights.dot((S_est.heading_bias - wm) ** 2)))

    est, weights = estimate_cloud_vec(S, pf_map, center, params)
    S_est = S
    record(0, est, weights, None, 0)
    if observe is not None:
        observe(0, S)
    last_xy = est['xy']
    n_gps = 0
    n_gps_held = 0
    gps_fixes = []
    for i in range(1, m):
        blocked = step_particles(S, float(dts[i - 1]), float(vxs[i - 1]), float(vys[i - 1]),
                                 pf_map, params, rng, continuous_noise)
        if snapper is not None:
            nx, ny, dist = snapper.snap(S.x, S.y)
            S.log_w -= 0.5 * (dist / snap_sigma) ** 2
            S.x = nx
            S.y = ny
        if gps is not None:
            fix = gps.fix(t[b[i]], b[i], math.hypot(float(vxs[i - 1]), float(vys[i - 1])))
            if fix is not None and weight_gps(S, fix[0], fix[1]):
                n_gps += 1
                n_gps_held += 0 if fix[2] else 1
                gps_fixes.append((float(fix[0][0]), float(fix[0][1]), float(fix[1]), bool(fix[2])))
        est, weights = estimate_cloud_vec(S, pf_map, last_xy, params)
        S_est = S
        S, uniq = maybe_resample_vec(S, weights, est['ess'], rng, pf_map, params)
        record(i, est, weights, blocked, uniq)
        if observe is not None:
            observe(i, S)
        last_xy = est['xy']
    out['t_step'] = t[b]
    out['step_idx'] = b
    out['runtime_s'] = time.time() - started
    out['n_gps'] = n_gps
    out['n_gps_held'] = n_gps_held
    out['gps_fixes'] = gps_fixes
    out['final_state'] = S
    return out


# ---------------------------------------------------------------------------
# Outputs: ENU conversion, full-rate interpolation, 1 Hz diagnostics
# ---------------------------------------------------------------------------

def map_to_enu(p_map, init_xy, yaw):
    """Undo ``map_frame_pose``: ENU from the origin (first GPS fix)."""
    c, s = math.cos(yaw), math.sin(yaw)
    q = np.asarray(p_map, dtype=np.float64) - np.asarray(init_xy)
    return np.stack([c * q[:, 0] + s * q[:, 1], -s * q[:, 0] + c * q[:, 1]], axis=1)


def to_full_rate(t, t_step, p):
    """Linear interpolation of the step estimates onto the sample times (identity if already there)."""
    if len(t_step) == len(t):
        return p
    return np.stack([np.interp(t, t_step, p[:, 0]), np.interp(t, t_step, p[:, 1])], axis=1)


def decimate_1hz(t, out):
    """Per-second diagnostics. Instant values at second marks; events aggregated over (s-1, s]."""
    t_step = out['t_step']
    secs = np.arange(0.0, math.floor(t[-1] - t[0]) + 1e-9)
    marks = t[0] + secs
    pick = np.clip(np.searchsorted(t_step, marks - 1e-9, side='left'), 0, len(t_step) - 1)
    bins = np.clip(np.ceil(t_step - t[0] - 1e-9).astype(int), 0, len(secs) - 1)
    res = {'t': marks}
    for name in ('ess', 'conf', 'hb_mean', 'hb_std', 'hb_wstd'):
        res[name] = out[name][pick]
    res['ess_min'] = np.full(len(secs), np.nan)
    res['blocked_frac'] = np.full(len(secs), np.nan)
    res['n_resample'] = np.zeros(len(secs), dtype=np.int32)
    res['unique_parents_mean'] = np.full(len(secs), np.nan)
    res['unique_parents_min'] = np.full(len(secs), np.nan)
    for s_idx in range(len(secs)):
        sel = bins == s_idx
        if not sel.any():
            continue
        res['ess_min'][s_idx] = out['ess'][sel].min()
        res['blocked_frac'][s_idx] = out['blocked_frac'][sel].mean()
        flag = out['resampled'][sel] > 0
        res['n_resample'][s_idx] = int(flag.sum())
        if flag.any():
            up = out['unique_parents'][sel][flag]
            res['unique_parents_mean'][s_idx] = up.mean()
            res['unique_parents_min'][s_idx] = up.min()
    res['step_pick'] = pick
    return res
