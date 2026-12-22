"""Centreline particle filter driven by Kalman velocity. No GPS inside the filter.

The start latitude and longitude are turned into a map position with the map metadata.
After that, a step needs the step time, the velocity in the map frame, the magnetometer
heading, and the age of that heading.
"""
import bisect
import json
import math

import numpy as np

import config


def latlon_to_utm(lat_deg, lon_deg, zone):
    """WGS84 to UTM, northern hemisphere, metres."""
    a = 6378137.0
    f = 1.0 / 298.257223563
    e2 = f * (2.0 - f)
    ep2 = e2 / (1.0 - e2)
    k0 = 0.9996
    lat = math.radians(lat_deg)
    lon0 = math.radians((zone - 1) * 6 - 180 + 3)
    n = a / math.sqrt(1.0 - e2 * math.sin(lat) ** 2)
    t = math.tan(lat) ** 2
    c = ep2 * math.cos(lat) ** 2
    aa = math.cos(lat) * (math.radians(lon_deg) - lon0)
    e4 = e2 * e2
    e6 = e4 * e2
    m = a * ((1 - e2 / 4 - 3 * e4 / 64 - 5 * e6 / 256) * lat
             - (3 * e2 / 8 + 3 * e4 / 32 + 45 * e6 / 1024) * math.sin(2 * lat)
             + (15 * e4 / 256 + 45 * e6 / 1024) * math.sin(4 * lat)
             - (35 * e6 / 3072) * math.sin(6 * lat))
    easting = k0 * n * (aa + (1 - t + c) * aa ** 3 / 6
                        + (5 - 18 * t + t * t + 72 * c - 58 * ep2) * aa ** 5 / 120) + 500000.0
    northing = k0 * (m + n * math.tan(lat) * (
        aa * aa / 2 + (5 - t + 9 * c + 4 * c * c) * aa ** 4 / 24
        + (61 - 58 * t + t * t + 600 * c - 330 * ep2) * aa ** 6 / 720))
    return easting, northing


def latlon_to_map_xy(lat_deg, lon_deg, meta):
    """Map frame of a y-down UTM grid, as loaded: x east, y north."""
    epsg = int(meta['utm_epsg'])
    if not 32601 <= epsg <= 32660:
        raise ValueError(f'only northern UTM (EPSG 326xx) is supported, got {epsg}')
    easting, northing = latlon_to_utm(lat_deg, lon_deg, epsg - 32600)
    return (easting - float(meta['utm_origin_easting']),
            northing - float(meta['utm_origin_northing']))


def utm_start_pose(lla0, meta):
    """Start xy on the map and the true-north to grid-north yaw offset."""
    x0, y0 = latlon_to_map_xy(lla0[0], lla0[1], meta)
    x1, y1 = latlon_to_map_xy(lla0[0] + 1e-4, lla0[1], meta)
    yaw = math.atan2(y1 - y0, x1 - x0) - math.pi / 2.0
    return (x0, y0), yaw


def load_map_metadata(path):
    """Sibling ``*_metadata.json`` of an occupancy ``.npy``."""
    meta_path = path[:-4] + '_metadata.json' if path.endswith('.npy') else ''
    if not meta_path:
        raise ValueError(f'map path must be an occupancy .npy, got {path}')
    with open(meta_path, 'r') as handle:
        return json.load(handle)


def normalized_weights(log_w):
    log_w = np.asarray(log_w, dtype=np.float64)
    n = log_w.shape[0]
    peak = np.max(log_w)
    if not np.isfinite(peak):
        return np.full(n, 1.0 / n)
    weights = np.exp(log_w - peak)
    total = np.sum(weights)
    if not np.isfinite(total) or total <= 0.0:
        return np.full(n, 1.0 / n)
    return weights / total


def _wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _normal(rng, sigma):
    if sigma <= 0.0:
        return 0.0
    return float(rng.normal(0.0, sigma))


class RoadGraph:
    def __init__(self, path):
        with open(path) as handle:
            raw = json.load(handle)
        self.pts = []
        self.cum = []
        self.length = []
        self.n0 = []
        self.n1 = []
        self.adj = {}
        self.z_s = []
        self.z = []
        self.span = []
        self.has_elevation = bool(raw.get('has_elevation', False))
        for edge in raw['edges']:
            pts = np.asarray(edge['pts'], dtype=np.float64)
            if pts.shape[0] < 2:
                continue
            step = np.linalg.norm(np.diff(pts, axis=0), axis=1)
            cum = np.concatenate([[0.0], np.cumsum(step)])
            length = float(cum[-1])
            if length < 1e-3:
                continue
            idx = len(self.pts)
            self.pts.append(pts)
            self.cum.append(cum)
            self.length.append(length)
            n0 = int(edge['n0'])
            n1 = int(edge['n1'])
            self.n0.append(n0)
            self.n1.append(n1)
            self.adj.setdefault(n0, []).append((idx, 1))
            self.adj.setdefault(n1, []).append((idx, -1))
            if 'z_s' in edge and 'z' in edge and len(edge['z']) > 0:
                self.z_s.append(np.asarray(edge['z_s'], dtype=np.float64))
                self.z.append(np.asarray(edge['z'], dtype=np.float64))
            else:
                self.z_s.append(None)
                self.z.append(None)
            bridge = edge.get('bridge', '')
            tunnel = edge.get('tunnel', '')
            self.span.append(bridge not in ('', 'no', None) or tunnel not in ('', 'no', None))
        self.length = np.asarray(self.length, dtype=np.float64)
        self.n0 = np.asarray(self.n0, dtype=np.int64)
        self.n1 = np.asarray(self.n1, dtype=np.int64)

    def pose(self, edge, s):
        """Point and +s unit tangent at distance s from the start of the edge."""
        pts = self.pts[edge]
        cum = self.cum[edge]
        s = min(max(float(s), 0.0), float(cum[-1]))
        i = int(np.searchsorted(cum, s, side='right') - 1)
        i = min(max(i, 0), len(pts) - 2)
        span = float(cum[i + 1] - cum[i])
        t = 0.0 if span < 1e-9 else (s - float(cum[i])) / span
        x = float(pts[i, 0] + t * (pts[i + 1, 0] - pts[i, 0]))
        y = float(pts[i, 1] + t * (pts[i + 1, 1] - pts[i, 1]))
        tx = float(pts[i + 1, 0] - pts[i, 0])
        ty = float(pts[i + 1, 1] - pts[i, 1])
        nrm = math.hypot(tx, ty) or 1.0
        return x, y, tx / nrm, ty / nrm

    def height(self, edge, s):
        """Interpolated road height at distance s along the edge. NaN if no elevation data."""
        zs = self.z_s[edge]
        z = self.z[edge]
        if zs is None or z is None or len(z) == 0:
            return math.nan
        s = min(max(float(s), 0.0), float(zs[-1]))
        i = int(np.searchsorted(zs, s, side='right') - 1)
        i = min(max(i, 0), len(z) - 2)
        span = float(zs[i + 1] - zs[i])
        t = 0.0 if span < 1e-9 else (s - float(zs[i])) / span
        z_val = float(z[i]) + t * (float(z[i + 1]) - float(z[i]))
        return z_val if math.isfinite(z_val) else math.nan

    def nearest(self, x, y, radius):
        """Edges whose polyline comes within ``radius`` of (x, y): (edge, s, distance)."""
        hits = []
        r2 = radius * radius
        for e, pts in enumerate(self.pts):
            if (pts[:, 0].min() - radius > x or pts[:, 0].max() + radius < x or
                    pts[:, 1].min() - radius > y or pts[:, 1].max() + radius < y):
                continue
            best_d2 = r2
            best_s = 0.0
            cum = self.cum[e]
            for i in range(len(pts) - 1):
                ax, ay = float(pts[i, 0]), float(pts[i, 1])
                bx, by = float(pts[i + 1, 0]), float(pts[i + 1, 1])
                dx, dy = bx - ax, by - ay
                span2 = dx * dx + dy * dy
                t = 0.0 if span2 < 1e-12 else ((x - ax) * dx + (y - ay) * dy) / span2
                t = min(max(t, 0.0), 1.0)
                px, py = ax + t * dx, ay + t * dy
                d2 = (px - x) ** 2 + (py - y) ** 2
                if d2 < best_d2:
                    best_d2 = d2
                    best_s = float(cum[i]) + t * math.sqrt(span2)
            if best_d2 < r2:
                hits.append((e, best_s, math.sqrt(best_d2)))
        return hits


class RoadParticle:
    __slots__ = (
        'baro_b',
        'baro_scale',
        'baro_vb',
        'baro_z0',
        'blocked_ema',
        'direction',
        'edge',
        'heading_bias',
        'heading_rate',
        'log_w',
        'mag_offset',
        's',
        'vel_scale',
        'x',
        'y',
    )

    def __init__(self, edge, s, direction, heading_bias, heading_rate, vel_scale=1.0):
        self.edge = int(edge)
        self.s = float(s)
        self.direction = 1 if direction >= 0 else -1
        self.heading_bias = float(heading_bias)
        self.heading_rate = float(heading_rate)
        self.vel_scale = float(vel_scale)
        self.blocked_ema = 0.0
        self.log_w = 0.0
        self.x = 0.0
        self.y = 0.0
        self.mag_offset = math.nan
        self.baro_b = 0.0
        self.baro_vb = 1.0
        self.baro_z0 = math.nan
        self.baro_scale = 1.0

    def copy(self):
        other = RoadParticle(
            self.edge, self.s, self.direction, self.heading_bias, self.heading_rate, self.vel_scale)
        other.blocked_ema = self.blocked_ema
        other.log_w = self.log_w
        other.mag_offset = self.mag_offset
        other.x = self.x
        other.y = self.y
        other.baro_b = self.baro_b
        other.baro_vb = self.baro_vb
        other.baro_z0 = self.baro_z0
        other.baro_scale = self.baro_scale
        return other

    def place(self, graph):
        self.x, self.y, tx, ty = graph.pose(self.edge, self.s)
        if self.direction < 0:
            tx, ty = -tx, -ty
        return tx, ty


class Walk:
    """Per-step random-walk sigmas. The run loop scales these by sqrt(dt / DT_REF)."""

    def __init__(self):
        self.heading_walk_sigma_rad = config.HEADING_WALK_SIGMA_RAD
        self.heading_rate_walk_sigma_radps = config.HEADING_RATE_WALK_SIGMA_RADPS
        self.scale_walk_sigma = config.SCALE_WALK_SIGMA


def init_road_particles(graph, init_xy, seed):
    radius = config.INIT_ROAD_RADIUS_M
    hits = graph.nearest(init_xy[0], init_xy[1], radius)
    if not hits:
        hits = graph.nearest(init_xy[0], init_xy[1], radius * 4.0)
    if not hits:
        raise ValueError(f'no centreline within {radius * 4.0:.0f} m of the start')
    dist = np.array([h[2] for h in hits])
    pick_w = np.exp(-0.5 * (dist / config.INIT_ROAD_PICK_SIGMA_M) ** 2)
    pick_w /= pick_w.sum()
    rng = np.random.default_rng(seed)
    particles = []
    for _ in range(config.NUM_PARTICLES):
        e, s, _d = hits[int(rng.choice(len(hits), p=pick_w))]
        s = min(max(s + _normal(rng, config.INIT_POS_SIGMA_M), 0.0), float(graph.length[e]))
        direction = 1 if rng.random() < 0.5 else -1
        part = RoadParticle(
            e, s, direction,
            _normal(rng, config.INIT_YAW_SIGMA_RAD),
            _normal(rng, config.INIT_HEADING_RATE_SIGMA_RADPS))
        part.vel_scale = min(max(
            config.INIT_SCALE_MEAN + _normal(rng, config.INIT_SCALE_SIGMA),
            config.SCALE_BOUNDS[0]), config.SCALE_BOUNDS[1])
        part.place(graph)
        particles.append(part)
    return particles, rng


def _choose_exit(graph, node, arrival_edge, heading, rng):
    options = graph.adj.get(int(node), [])
    if not options:
        return None
    logs = []
    for edge, direction in options:
        _x, _y, tx, ty = graph.pose(edge, 0.0 if direction > 0 else float(graph.length[edge]))
        if direction < 0:
            tx, ty = -tx, -ty
        err = _wrap(heading - math.atan2(ty, tx))
        logp = -0.5 * (err / config.EXIT_SIGMA_RAD) ** 2
        if edge == arrival_edge:
            logp -= config.EXIT_UTURN_LOG_PENALTY
        logs.append(logp)
    logs = np.asarray(logs, dtype=np.float64)
    logs -= logs.max()
    prob = np.exp(logs)
    prob /= prob.sum()
    return options[int(rng.choice(len(options), p=prob))]


def _weigh_magnetometer(part, heading, road, speed, mag_yaw, dt, att_age):
    if speed < config.MAG_MIN_SPEED_MPS or not math.isfinite(mag_yaw) or att_age > config.MAG_MAX_AGE_S:
        return
    if math.isnan(part.mag_offset):
        part.mag_offset = _wrap(heading - mag_yaw)
    ref = mag_yaw + part.mag_offset
    cap = math.radians(config.MAG_CAP_DEG)
    e_road = min(abs(_wrap(road - ref)), cap)
    e_bias = min(abs(_wrap(heading - ref)), cap)
    part.log_w -= dt * (config.MAG_ROAD_WEIGHT * e_road * e_road + config.MAG_BIAS_WEIGHT * e_bias * e_bias)


def step_road_particle(part, dt, vx, vy, graph, walk, rng, mag_yaw, att_age):
    if math.hypot(vx, vy) < config.STOP_SPEED_MPS:
        part.place(graph)
        part.blocked_ema += config.BLOCKED_EMA_ALPHA * (0.0 - part.blocked_ema)
        return
    k = config.NOISE_FACTOR
    part.heading_rate = min(max(
        part.heading_rate + _normal(rng, k * walk.heading_rate_walk_sigma_radps),
        -config.HEADING_RATE_BOUND_RADPS), config.HEADING_RATE_BOUND_RADPS)
    part.heading_bias += part.heading_rate * dt + _normal(rng, k * walk.heading_walk_sigma_rad)
    bias_bound = math.radians(config.BIAS_BOUND_DEG)
    part.heading_bias = min(max(part.heading_bias, -bias_bound), bias_bound)
    part.vel_scale = min(max(
        part.vel_scale + _normal(rng, k * walk.scale_walk_sigma),
        config.SCALE_BOUNDS[0]), config.SCALE_BOUNDS[1])

    sin_b = math.sin(part.heading_bias)
    cos_b = math.cos(part.heading_bias)
    rvx = cos_b * vx - sin_b * vy
    rvy = sin_b * vx + cos_b * vy
    speed = math.hypot(rvx, rvy)
    if speed < 1e-3:
        part.place(graph)
        part.blocked_ema += config.BLOCKED_EMA_ALPHA * (0.0 - part.blocked_ema)
        return

    heading = math.atan2(rvy, rvx)
    tx, ty = part.place(graph)
    err_fwd = abs(_wrap(heading - math.atan2(ty, tx)))
    err_back = abs(_wrap(heading - math.atan2(-ty, -tx)))
    if err_back + config.FLIP_MARGIN_RAD < err_fwd:
        part.direction = -part.direction
        tx, ty = -tx, -ty
        part.log_w -= config.FLIP_LOG_PENALTY
    err = _wrap(heading - math.atan2(ty, tx))
    part.log_w -= config.HEADING_ERROR_WEIGHT * err * err * dt
    _weigh_magnetometer(part, heading, math.atan2(ty, tx), speed, mag_yaw, dt, att_age)
    part.blocked_ema += config.BLOCKED_EMA_ALPHA * (abs(err) / math.pi - part.blocked_ema)
    ds = speed * part.vel_scale * dt

    hops = 0
    while ds > 1e-6 and hops < config.MAX_EDGE_HOPS:
        hops += 1
        if part.direction > 0:
            room = float(graph.length[part.edge]) - part.s
            if ds <= room + 1e-9:
                part.s += ds
                ds = 0.0
                break
            ds -= room
            node = int(graph.n1[part.edge])
        else:
            room = part.s
            if ds <= room + 1e-9:
                part.s -= ds
                ds = 0.0
                break
            ds -= room
            node = int(graph.n0[part.edge])
        nxt = _choose_exit(graph, node, part.edge, heading, rng)
        if nxt is None:
            part.direction = -part.direction
            break
        part.edge, part.direction = nxt
        part.s = 0.0 if part.direction > 0 else float(graph.length[part.edge])
    part.place(graph)


def estimate_road(particles, last_xy):
    n = len(particles)
    positions = np.empty((n, 2))
    log_w = np.empty(n)
    for k, part in enumerate(particles):
        positions[k, 0] = part.x
        positions[k, 1] = part.y
        log_w[k] = part.log_w
    weights = normalized_weights(log_w)
    ess = 1.0 / float(np.dot(weights, weights))
    mean_xy = weights.dot(positions)
    spread = np.sum((positions - mean_xy) ** 2, axis=1)
    conf = math.sqrt(float(weights.dot(spread)))
    best = int(np.argmax(weights))
    radius = config.CLUSTER_RADIUS_M

    def cluster(seed_x, seed_y):
        d2 = (positions[:, 0] - seed_x) ** 2 + (positions[:, 1] - seed_y) ** 2
        mask = d2 <= radius * radius
        if not np.any(mask):
            return None
        mass = float(weights[mask].sum())
        chosen = weights[mask] / mass
        idx = np.flatnonzero(mask)
        mode = int(idx[np.argmax(weights[idx])])
        return {'p': chosen.dot(positions[mask]), 'mass': mass, 'index': mode}

    top = cluster(positions[best, 0], positions[best, 1])
    if last_xy is None:
        chosen = top
    else:
        prev = cluster(last_xy[0], last_xy[1])
        if prev is not None and prev['mass'] * config.CLUSTER_SWITCH_RATIO >= top['mass']:
            chosen = prev
        else:
            chosen = top
    mode = particles[chosen['index']]
    return {
        'p': np.array(chosen['p'], dtype=np.float64, copy=True),
        'heading_bias': mode.heading_bias,
        'vel_scale': mode.vel_scale,
        'conf': conf,
        'ess': ess,
        'xy': (float(chosen['p'][0]), float(chosen['p'][1])),
    }


def maybe_resample_road(particles, rng, graph):
    n = len(particles)
    log_w = np.array([p.log_w for p in particles], dtype=np.float64)
    weights = normalized_weights(log_w)
    ess = 1.0 / float(np.dot(weights, weights))
    if ess >= config.RESAMPLE_ESS_FRAC * n:
        return particles
    positions = (np.arange(n) + float(rng.random())) / n
    cdf = np.cumsum(weights)
    cdf[-1] = 1.0
    indices = np.clip(np.searchsorted(cdf, positions, side='left'), 0, n - 1)
    children = []
    for idx in indices:
        parent = particles[int(idx)]
        child = parent.copy()
        child.log_w = 0.0
        if config.ROUGHEN_POS_SIGMA_M > 0.0:
            child.s += _normal(rng, config.ROUGHEN_POS_SIGMA_M) * child.direction
            child.s = min(max(child.s, 0.0), float(graph.length[child.edge]))
        if config.ROUGHEN_HEADING_SIGMA_RAD > 0.0:
            child.heading_bias += _normal(rng, config.ROUGHEN_HEADING_SIGMA_RAD)
        child.place(graph)
        children.append(child)
    return children


class Barometer:
    """Online barometer: altimeter restarts removed, then a centred +-BARO_HALF_S average.

    The average at time t needs readings up to t + BARO_HALF_S, so it is read BARO_HALF_S late.
    """

    def __init__(self):
        self.shift = 0.0
        self.prev = math.nan
        self.t = []
        self.alt = []  # corrected altitude of every sample so far, NaN where missing

    def update(self, t, raw):
        """Feed one raw reading (NaN where missing)."""
        if math.isfinite(raw):
            if math.isfinite(self.prev) and abs(raw - self.prev) > config.BARO_JUMP_M:
                self.shift += raw - self.prev
            self.prev = raw
            raw = raw - self.shift
        self.t.append(t)
        self.alt.append(raw)

    def ready(self, t, final=False):
        """True once every reading the average at time t needs has been fed."""
        return final or self.t[-1] >= t + config.BARO_HALF_S

    def mean_at(self, t):
        """Centred average at time t. NaN if no reading in the window is finite."""
        j0 = bisect.bisect_left(self.t, t - config.BARO_HALF_S)
        j1 = bisect.bisect_right(self.t, t + config.BARO_HALF_S)
        window = np.asarray(self.alt[j0:j1], dtype=np.float64)
        finite = window[np.isfinite(window)]
        return float(np.mean(finite)) if len(finite) else math.nan


class Terrain:
    """Weight particles by barometer altitude against road height.

    Each particle carries a barometer offset, tracked by a one-number Kalman filter, and a
    barometer height scale. The update fires once per TERRAIN_STEP_M of accumulated travel.
    """

    def __init__(self):
        self.accum_m = 0.0
        self.initialized = False
        self.n_updates = 0
        self.n_gate_rejected = 0

    def init_particles(self, particles, graph, alt, rng):
        """Set each particle's barometer offset from the road height under its own start."""
        for part in particles:
            z = graph.height(part.edge, part.s)
            part.baro_z0 = z
            part.baro_b = alt - z if math.isfinite(z) and math.isfinite(alt) else 0.0
            part.baro_vb = config.BIAS_SIGMA0_M ** 2
            part.baro_scale = min(max(float(rng.normal(1.0, config.BARO_SCALE_SIGMA)),
                                      config.BARO_SCALE_BOUNDS[0]), config.BARO_SCALE_BOUNDS[1])
        self.initialized = True

    def accumulate(self, ds):
        """Add distance travelled. Returns True when TERRAIN_STEP_M has been reached."""
        self.accum_m += ds
        return self.accum_m >= config.TERRAIN_STEP_M

    def weigh(self, particles, graph, alt):
        """Apply the terrain weight. Call only when accumulate() returned True."""
        if not self.initialized or not math.isfinite(alt):
            self.accum_m = 0.0
            return
        ds = self.accum_m
        self.accum_m = 0.0
        if ds < 1e-3:
            return
        sig = config.ALT_SIGMA_M * math.sqrt(max(config.ALT_CORR_M / ds, 1.0))

        # A bridge or tunnel height is the straight line between its ends, not the
        # elevation model, so it is not a terrain measurement.
        heights = []
        residuals = []
        for part in particles:
            z = graph.height(part.edge, part.s)
            heights.append(z)
            if graph.span[part.edge] or not (math.isfinite(z) and math.isfinite(part.baro_z0)):
                residuals.append(math.nan)
            else:
                residuals.append(alt - (part.baro_b + (part.baro_z0 + (z - part.baro_z0) * part.baro_scale)))

        bias_walk = config.BIAS_WALK_M * math.sqrt(ds / 100.0)
        log_w = np.array([p.log_w for p in particles], dtype=np.float64)
        w = np.exp(log_w - log_w.max())
        w /= w.sum()
        r_arr = np.array(residuals, dtype=np.float64)
        r_finite = np.isfinite(r_arr)
        if r_finite.any():
            wmean_r = float(np.sum(w[r_finite] * r_arr[r_finite]) / max(np.sum(w[r_finite]), 1e-12))
        else:
            wmean_r = 0.0
        gate_reject = abs(wmean_r) > config.GATE_SIGMAS * sig

        self.n_updates += 1
        if gate_reject:
            self.n_gate_rejected += 1

        lw_sum = 0.0
        lw_wsum = 0.0
        for k, part in enumerate(particles):
            r = residuals[k]
            if not math.isfinite(r):
                continue
            part.baro_vb += bias_walk * bias_walk
            if gate_reject:
                # Rebase the offset without reweighting.
                z = heights[k]
                part.baro_b = alt - (part.baro_z0 + (z - part.baro_z0) * part.baro_scale)
                part.baro_vb = max(part.baro_vb, config.BIAS_SIGMA0_M ** 2)
            else:
                s_var = part.baro_vb + sig * sig
                gain = part.baro_vb / s_var
                part.baro_b += gain * r
                part.baro_vb = (1.0 - gain) * part.baro_vb
                lw = -0.5 * r * r / s_var - 0.5 * math.log(s_var / (sig * sig))
                part.log_w += lw
                lw_sum += w[k] * lw
                lw_wsum += w[k]

        # Particles without a trusted road height get the weighted mean log-weight of the
        # checked ones, so "no information" does not score better than a correct match.
        if lw_wsum > 1e-12 and not r_finite.all():
            lw_mean = lw_sum / lw_wsum
            for k, part in enumerate(particles):
                if not r_finite[k]:
                    part.log_w += lw_mean


def pf_step_road(particles, vx, vy, dt, graph, walk, rng, last_xy, mag_yaw, att_age,
                 terrain=None, alt=math.nan, ds=0.0):
    for part in particles:
        step_road_particle(part, dt, vx, vy, graph, walk, rng, mag_yaw, att_age)
    if terrain is not None and terrain.accumulate(ds):
        terrain.weigh(particles, graph, alt)
    est = estimate_road(particles, last_xy)
    particles = maybe_resample_road(particles, rng, graph)
    return particles, est


def map_to_enu(p_map, init_xy, yaw):
    """Map-frame positions back to ENU about the start fix."""
    c, s = math.cos(yaw), math.sin(yaw)
    q = np.asarray(p_map, dtype=np.float64) - np.asarray(init_xy)
    return np.stack([c * q[:, 0] + s * q[:, 1], -s * q[:, 0] + c * q[:, 1]], axis=1)


def to_full_rate(t, t_step, p):
    """Linear interpolation of the step estimates onto the sample times."""
    if len(t_step) == len(t):
        return p
    return np.stack([np.interp(t, t_step, p[:, 0]), np.interp(t, t_step, p[:, 1])], axis=1)


def enu_to_map(p_enu, yaw, init_xy):
    """ENU positions into the map frame. ``p_enu`` is Nx2 or Nx3."""
    c = math.cos(yaw)
    s = math.sin(yaw)
    p = np.asarray(p_enu, dtype=np.float64)
    out = np.array(p, dtype=np.float64, copy=True)
    out[:, 0] = c * p[:, 0] - s * p[:, 1] + init_xy[0]
    out[:, 1] = s * p[:, 0] + c * p[:, 1] + init_xy[1]
    return out
