"""Particle filter on a centreline graph.

Same IEKF velocity input as the occupancy filter. A particle stores an edge,
a distance along that edge, and a direction. Heading is the edge tangent.
At a node the particle is sent down one of the leaving edges, with the
probability set by how well that edge matches the inertial heading.
"""
import copy
import json
import math
import time
from collections import deque

import numpy as np

from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

from particle_filter import OccupancyMap, PfParams, normalized_weights


def _wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _normal(rng, sigma):
    if sigma <= 0.0:
        return 0.0
    return float(rng.normal(0.0, sigma))


class RoadGraph(object):
    def __init__(self, path):
        with open(path) as handle:
            raw = json.load(handle)
        self.pts = []
        self.cum = []
        self.length = []
        self.n0 = []
        self.n1 = []
        self.adj = {}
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
        self.length = np.asarray(self.length, dtype=np.float64)
        self.n0 = np.asarray(self.n0, dtype=np.int64)
        self.n1 = np.asarray(self.n1, dtype=np.int64)
        print('Centreline {} edges  {:.0f} m'.format(len(self.pts), float(self.length.sum())))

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

    def nearest(self, x, y, radius):
        """Edges whose polyline comes within ``radius`` of (x, y).

        Returns a list of (edge, s, distance).
        """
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


class RoadDistanceMap(OccupancyMap):
    """Free-moving particles weighted by distance to the nearest centreline.

    Rasterised over the occupancy map extent. Cells farther than ``3 * sigma_m``
    from a road count as occupied; ``cost`` is ``0.5 * (d / sigma_m)^2``.
    """

    def __init__(self, graph, occ, sigma_m=8.0, res=1.0):
        nx = int(math.ceil(occ.nx * occ.res / res))
        ny = int(math.ceil(occ.ny * occ.res / res))
        on_road = np.zeros((nx, ny), dtype=bool)
        for pts in graph.pts:
            for a, b in zip(pts[:-1], pts[1:]):
                n = max(int(math.ceil(np.linalg.norm(b - a) / (0.5 * res))), 1)
                seg = a + np.linspace(0.0, 1.0, n + 1)[:, None] * (b - a)
                ix = np.floor((seg[:, 0] - occ.origin_x) / res).astype(int)
                iy = np.floor((seg[:, 1] - occ.origin_y) / res).astype(int)
                ok = (ix >= 0) & (iy >= 0) & (ix < nx) & (iy < ny)
                on_road[ix[ok], iy[ok]] = True
        self.dist = distance_transform_edt(~on_road, sampling=res).astype(np.float32)
        self.sigma_m = float(sigma_m)
        OccupancyMap.__init__(self, self.dist > 3.0 * self.sigma_m, res, occ.origin_x, occ.origin_y)
        print('Road distance field {}x{} at {} m  sigma {} m'.format(nx, ny, res, sigma_m))

    def cost(self, x, y):
        ix = math.floor((x - self.origin_x) / self.res)
        iy = math.floor((y - self.origin_y) / self.res)
        if ix < 0 or iy < 0 or ix >= self.nx or iy >= self.ny:
            return 0.5 * 9.0
        d = float(self.dist[ix, iy]) / self.sigma_m
        return 0.5 * d * d


class RoadParticle(object):
    __slots__ = ('x', 'y', 'heading_bias', 'heading_rate', 'vel_scale',
                 'blocked_ema', 'log_w', 'edge', 's', 'direction', 'mag_offset')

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

    def copy(self):
        other = RoadParticle(
            self.edge, self.s, self.direction, self.heading_bias, self.heading_rate, self.vel_scale)
        other.blocked_ema = self.blocked_ema
        other.log_w = self.log_w
        other.mag_offset = self.mag_offset
        other.x = self.x
        other.y = self.y
        return other

    def place(self, graph):
        tx, ty = 0.0, 0.0
        self.x, self.y, tx, ty = graph.pose(self.edge, self.s)
        if self.direction < 0:
            tx, ty = -tx, -ty
        return tx, ty


def init_road_particles(graph, init_xy, params, radius=40.0):
    if params.num_particles < 1:
        raise ValueError('num_particles must be positive')
    hits = graph.nearest(init_xy[0], init_xy[1], radius)
    if not hits:
        hits = graph.nearest(init_xy[0], init_xy[1], radius * 4.0)
    if not hits:
        raise ValueError('no centreline within {:.0f} m of the start'.format(radius * 4.0))
    dist = np.array([h[2] for h in hits])
    # Wide enough that the next street over still gets particles, not only the nearest segment.
    pick_w = np.exp(-0.5 * (dist / 15.0) ** 2)
    pick_w /= pick_w.sum()
    rng = np.random.default_rng(params.seed)
    particles = []
    for _ in range(params.num_particles):
        e, s, _d = hits[int(rng.choice(len(hits), p=pick_w))]
        s = min(max(s + _normal(rng, params.init_pos_sigma_m), 0.0), float(graph.length[e]))
        direction = 1 if rng.random() < 0.5 else -1
        part = RoadParticle(
            e, s, direction,
            _normal(rng, params.init_yaw_sigma_rad),
            _normal(rng, params.init_heading_rate_sigma_radps))
        if params.use_scale:
            part.vel_scale = min(max(params.init_scale_mean + _normal(rng, params.init_scale_sigma),
                                     params.scale_bounds[0]), params.scale_bounds[1])
        part.place(graph)
        particles.append(part)
    return particles, rng


def _choose_exit(graph, node, arrival_edge, heading, rng, sigma=0.5):
    """Pick a leaving edge. ``heading`` is the inertial heading, radians."""
    options = graph.adj.get(int(node), [])
    if not options:
        return None
    logs = []
    for edge, direction in options:
        _x, _y, tx, ty = graph.pose(edge, 0.0 if direction > 0 else float(graph.length[edge]))
        if direction < 0:
            tx, ty = -tx, -ty
        err = _wrap(heading - math.atan2(ty, tx))
        logp = -0.5 * (err / sigma) ** 2
        if edge == arrival_edge:
            logp -= 4.0
        logs.append(logp)
    logs = np.asarray(logs, dtype=np.float64)
    logs -= logs.max()
    prob = np.exp(logs)
    prob /= prob.sum()
    return options[int(rng.choice(len(options), p=prob))]


def step_road_particle(part, dt, vx, vy, graph, params, rng, mag=None, mag_yaw=math.nan,
                       att_age=math.inf):
    prm = params
    stop_speed = getattr(prm, 'stop_speed_mps', None)
    if stop_speed is not None and math.hypot(vx, vy) < stop_speed:
        # Stopped or creeping: the velocity direction is noise, so the particle is held as it is.
        part.place(graph)
        part.blocked_ema += prm.blocked_ema_alpha * (0.0 - part.blocked_ema)
        return
    k = 0.1 if prm.noise_per_s else 1.0
    noise_speed = getattr(prm, 'noise_speed_mps', None)
    # Heading drift scaled by speed: none when stopped, half at noise_speed_mps, full on open road.
    g = 1.0 if noise_speed is None else math.hypot(vx, vy) / (math.hypot(vx, vy) + noise_speed)
    part.heading_rate = min(max(
        part.heading_rate
        + _normal(rng, g * k * prm.heading_rate_walk_sigma_radps),
        -prm.heading_rate_bound_radps), prm.heading_rate_bound_radps)
    part.heading_bias += g * (part.heading_rate * dt + _normal(rng, k * prm.heading_walk_sigma_rad))
    bias_bound = getattr(prm, 'heading_bias_bound_rad', None)
    if bias_bound is not None:
        part.heading_bias = min(max(part.heading_bias, -bias_bound), bias_bound)
    if prm.use_scale:
        part.vel_scale = min(max(part.vel_scale + _normal(rng, k * prm.scale_walk_sigma),
                                 prm.scale_bounds[0]), prm.scale_bounds[1])

    sin_b = math.sin(part.heading_bias)
    cos_b = math.cos(part.heading_bias)
    rvx = cos_b * vx - sin_b * vy
    rvy = sin_b * vx + cos_b * vy
    speed = math.hypot(rvx, rvy)
    if speed < 1e-3:
        part.place(graph)
        part.blocked_ema += prm.blocked_ema_alpha * (0.0 - part.blocked_ema)
        return

    heading = math.atan2(rvy, rvx)
    tx, ty = part.place(graph)
    err_fwd = abs(_wrap(heading - math.atan2(ty, tx)))
    err_back = abs(_wrap(heading - math.atan2(-ty, -tx)))
    # Hysteresis so a heading across the road does not flip the particle every sample.
    if err_back + 0.35 < err_fwd:
        part.direction = -part.direction
        tx, ty = -tx, -ty
        part.log_w -= 1.0
    err = _wrap(heading - math.atan2(ty, tx))
    part.log_w -= 0.4 * err * err * dt
    if mag is not None:
        mag.weigh(part, heading, math.atan2(ty, tx), speed, mag_yaw, dt, rng, att_age)
    part.blocked_ema += prm.blocked_ema_alpha * (abs(err) / math.pi - part.blocked_ema)
    # Travel the inertial distance along the road. The heading error is a weight, not a brake,
    # so a particle still reaches the next junction when the road it is on points the wrong way.
    ds = speed * part.vel_scale * dt

    hops = 0
    while ds > 1e-6 and hops < 8:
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


class MagAid(object):
    """Weight particles by agreement with the magnetometer heading; the IEKF heading still drives them.

    The magnetometer heading is the phone yaw, off from the car heading by the unknown mount angle.
    Each particle keeps its own offset, set at its first step faster than ``min_speed`` to its heading
    (IEKF heading + heading_bias) minus the magnetometer heading, then random-walked by
    ``offset_walk_deg`` per sqrt(s). With ref = magnetometer heading + offset, the log weight drops by
    ``dt * (road_weight * e_road^2 + bias_weight * e_bias^2)``, where e_road is the edge direction
    minus ref and e_bias is the particle heading minus ref, each capped at ``cap_deg`` so a magnetic
    disturbance costs every particle the same. A heading older than 0.5 s is not a measurement.
    """

    def __init__(self, road_weight=0.1, bias_weight=0.1, cap_deg=30.0, min_speed=3.0,
                 offset_walk_deg=0.0):
        self.road_weight = float(road_weight)
        self.bias_weight = float(bias_weight)
        self.cap = math.radians(cap_deg)
        self.min_speed = float(min_speed)
        self.offset_walk = math.radians(offset_walk_deg)

    def weigh(self, part, heading, road, speed, mag_yaw, dt, rng, att_age=math.inf):
        """``heading``: particle heading (IEKF + heading_bias); ``road``: its edge direction, rad.
        ``att_age``: seconds since the last valid heading sample."""
        if speed < self.min_speed or not math.isfinite(mag_yaw) or att_age > 0.5:
            return
        if math.isnan(part.mag_offset):
            part.mag_offset = _wrap(heading - mag_yaw)
        elif self.offset_walk > 0.0:
            part.mag_offset += _normal(rng, self.offset_walk * math.sqrt(dt))
        ref = mag_yaw + part.mag_offset
        e_road = min(abs(_wrap(road - ref)), self.cap)
        e_bias = min(abs(_wrap(heading - ref)), self.cap)
        part.log_w -= dt * (self.road_weight * e_road * e_road + self.bias_weight * e_bias * e_bias)


class TurnJump(object):
    """Move particles that miss a turn to a nearby junction where that turn exists.

    A turn is the IEKF heading changing by more than ``turn_deg`` within ``window_s`` while faster
    than ``min_speed``. A particle whose edge then points more than ``mismatch_deg`` away from its
    heading goes to the start of a leaving edge at a node within reach. With ``relative`` false (the
    version in the particle-filter comparison) the node needs an arriving edge within ``match_deg`` of
    the heading before the turn and a different leaving edge within ``match_deg`` of the heading after
    it. With ``relative`` true the match uses the turn angle, so a constant heading offset cancels.
    Reach is
    ``radius_min_m + radius_frac * d``, capped at
    ``radius_max_m``, where d is the IEKF distance since the last turn. The node is drawn with
    probability exp(-0.5 * (jump / reach)^2) and the particle loses that log weight.
    """

    def __init__(self, graph, turn_deg=60.0, window_s=8.0, min_speed=2.0, refractory_s=10.0,
                 mismatch_deg=45.0, match_deg=30.0, radius_min_m=30.0, radius_frac=0.2,
                 radius_max_m=300.0, relative=False):
        self.graph = graph
        self.turn = math.radians(turn_deg)
        self.window_s = float(window_s)
        self.min_speed = float(min_speed)
        self.refractory_s = float(refractory_s)
        self.mismatch = math.radians(mismatch_deg)
        self.match = math.radians(match_deg)
        self.radius_min = float(radius_min_m)
        self.radius_frac = float(radius_frac)
        self.radius_max = float(radius_max_m)
        self.relative = bool(relative)
        nodes = {}
        for e, pts in enumerate(graph.pts):
            nodes[int(graph.n0[e])] = pts[0]
            nodes[int(graph.n1[e])] = pts[-1]
        self.node_ids = np.fromiter(nodes.keys(), dtype=np.int64, count=len(nodes))
        self.node_xy = np.array([nodes[n] for n in self.node_ids], dtype=np.float64)
        self.tree = cKDTree(self.node_xy)
        self._exits = {}
        self.history = deque()
        self.time = 0.0
        self.dist = 0.0
        self.last_turn = -math.inf
        self.events = []

    def step(self, particles, vx, vy, dt, rng):
        """Call after the particles have moved. Returns how many particles were moved."""
        self.time += dt
        speed = math.hypot(vx, vy)
        self.dist += speed * dt
        if speed < self.min_speed:
            return 0
        heading = math.atan2(vy, vx)
        self.history.append((self.time, heading))
        while self.history[0][0] < self.time - self.window_s:
            self.history.popleft()
        t_ref, h_ref = self.history[0]
        if self.time - t_ref < 0.5 * self.window_s or self.time - self.last_turn < self.refractory_s:
            return 0
        if abs(_wrap(heading - h_ref)) < self.turn:
            return 0
        reach = min(self.radius_min + self.radius_frac * self.dist, self.radius_max)
        self.last_turn = self.time
        self.dist = 0.0
        self.history.clear()
        moved = self._relocate(particles, h_ref, heading, reach, rng)
        self.events.append((self.time, moved, reach))
        return moved

    def _relocate(self, particles, old_kf, new_kf, reach, rng):
        missed = []
        for part in particles:
            tx, ty = part.place(self.graph)
            if abs(_wrap(new_kf + part.heading_bias - math.atan2(ty, tx))) > self.mismatch:
                missed.append(part)
        if not missed:
            return 0
        near = self.tree.query_ball_point(np.array([[p.x, p.y] for p in missed]), reach)
        moved = 0
        for part, idx in zip(missed, near):
            old = old_kf + part.heading_bias
            new = new_kf + part.heading_bias
            turn = _wrap(new - old)
            options = []
            dist = []
            for k in idx:
                d = math.hypot(self.node_xy[k, 0] - part.x, self.node_xy[k, 1] - part.y)
                node = int(self.node_ids[k])
                exits = self._feasible_relative(node, turn) if self.relative else self._feasible(node, old, new)
                for exit_edge in exits:
                    options.append(exit_edge)
                    dist.append(d)
            if not options:
                continue
            logp = -0.5 * (np.asarray(dist) / reach) ** 2
            prob = np.exp(logp - logp.max())
            prob /= prob.sum()
            j = int(rng.choice(len(options), p=prob))
            part.edge, part.direction = options[j]
            part.s = 0.0 if part.direction > 0 else float(self.graph.length[part.edge])
            part.log_w += float(logp[j])
            part.place(self.graph)
            moved += 1
        return moved

    def _feasible(self, node, old, new):
        """Leaving (edge, direction) at ``node`` matching heading ``new``, reached along heading ``old``."""
        exits = self._node_exits(node)
        out = []
        for edge, direction, ang in exits:
            if abs(_wrap(ang - new)) < self.match and any(
                    abs(_wrap(a + math.pi - old)) < self.match for e, _d, a in exits if e != edge):
                out.append((edge, direction))
        return out

    def _feasible_relative(self, node, turn):
        """Leaving (edge, direction) at ``node`` whose turn from another edge there matches ``turn``."""
        exits = self._node_exits(node)
        out = []
        for edge, direction, ang in exits:
            if any(abs(_wrap(ang - (a + math.pi) - turn)) < self.match for e, _d, a in exits if e != edge):
                out.append((edge, direction))
        return out

    def _node_exits(self, node):
        if node not in self._exits:
            out = []
            for edge, direction in self.graph.adj.get(node, []):
                _x, _y, tx, ty = self.graph.pose(edge, 0.0 if direction > 0 else float(self.graph.length[edge]))
                if direction < 0:
                    tx, ty = -tx, -ty
                out.append((edge, direction, math.atan2(ty, tx)))
            self._exits[node] = out
        return self._exits[node]


def estimate_road(particles, last_xy, params):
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
    radius = params.cluster_radius_m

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
        if prev is not None and prev['mass'] * params.cluster_switch_ratio >= top['mass']:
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


def maybe_resample_road(particles, rng, graph, params):
    n = len(particles)
    log_w = np.array([p.log_w for p in particles], dtype=np.float64)
    weights = normalized_weights(log_w)
    ess = 1.0 / float(np.dot(weights, weights))
    if ess >= params.resample_ess_frac * n:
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
        if params.roughen_pos_sigma_m > 0.0:
            child.s += _normal(rng, params.roughen_pos_sigma_m) * child.direction
            child.s = min(max(child.s, 0.0), float(graph.length[child.edge]))
        if params.roughen_heading_sigma_rad > 0.0:
            child.heading_bias += _normal(rng, params.roughen_heading_sigma_rad)
        child.place(graph)
        children.append(child)
    return children


GPS_SPAWN_FRAC = 0.05
GPS_SPAWN_MOVE_MPS = 1.0


def _spawn_direction(graph, edge, s, heading, moving, rng):
    """Travel direction along an edge. Both ways when the car is stopped."""
    if not moving:
        return 1 if rng.random() < 0.5 else -1
    _x, _y, tx, ty = graph.pose(edge, s)
    forward = abs(_wrap(heading - math.atan2(ty, tx)))
    backward = abs(_wrap(heading - math.atan2(-ty, -tx)))
    return 1 if forward <= backward else -1


def spawn_gps_particles(particles, graph, gps_xy, radius_m, vx, vy, params, rng, last_xy):
    """Replace the lowest-weight particles when the accuracy circle holds none.

    New particles sit on a centreline inside the circle. Their heading bias is drawn
    fresh, their speed scale is copied from the current estimate, and their log weight
    matches the best particle so the GPS weight can keep them. Returns 0 when a
    particle is already inside, or when the circle contains no centreline.
    """
    radius_m = float(radius_m)
    if not particles or not math.isfinite(radius_m) or radius_m <= 0.0:
        return 0
    gx, gy = float(gps_xy[0]), float(gps_xy[1])
    for part in particles:
        if math.hypot(part.x - gx, part.y - gy) <= radius_m:
            return 0
    hits = graph.nearest(gx, gy, radius_m)
    if not hits:
        return 0
    n_spawn = min(len(particles), max(1, int(round(GPS_SPAWN_FRAC * len(particles)))))
    order = sorted(range(len(particles)), key=lambda i: particles[i].log_w)
    best_log = max(part.log_w for part in particles)
    scale = float(estimate_road(particles, last_xy, params)['vel_scale'])
    if params.use_scale:
        scale = min(max(scale, params.scale_bounds[0]), params.scale_bounds[1])
    dist = np.array([hit[2] for hit in hits], dtype=np.float64)
    pick_w = np.exp(-0.5 * (dist / radius_m) ** 2)
    pick_w /= pick_w.sum()
    speed = math.hypot(float(vx), float(vy))
    moving = speed >= GPS_SPAWN_MOVE_MPS
    heading = math.atan2(float(vy), float(vx)) if moving else 0.0
    spawned = 0
    for i in order[:n_spawn]:
        edge, s, _dist = hits[int(rng.choice(len(hits), p=pick_w))]
        s_try = min(max(s + _normal(rng, params.init_pos_sigma_m), 0.0), float(graph.length[edge]))
        part = RoadParticle(
            edge, s_try, _spawn_direction(graph, edge, s_try, heading, moving, rng),
            _normal(rng, params.init_yaw_sigma_rad),
            _normal(rng, params.init_heading_rate_sigma_radps), scale)
        part.log_w = best_log
        part.place(graph)
        if math.hypot(part.x - gx, part.y - gy) > radius_m:
            part.s = min(max(float(s), 0.0), float(graph.length[edge]))
            part.direction = _spawn_direction(graph, edge, part.s, heading, moving, rng)
            part.place(graph)
        if math.hypot(part.x - gx, part.y - gy) > radius_m:
            continue
        particles[i] = part
        spawned += 1
    return spawned


def pf_step_road(particles, vx, vy, dt, graph, params, rng, last_xy, turn=None, mag=None, mag_yaw=math.nan,
                 gps_xy=None, gps_radius_m=None, gps_spawn=False, att_age=math.inf):
    for part in particles:
        step_road_particle(part, dt, vx, vy, graph, params, rng, mag, mag_yaw, att_age)
    if turn is not None:
        turn.step(particles, vx, vy, dt, rng)
    n_spawn = 0
    if gps_xy is not None and gps_spawn:
        n_spawn = spawn_gps_particles(
            particles, graph, gps_xy, gps_radius_m, vx, vy, params, rng, last_xy)
    gps_applied = False
    if gps_xy is not None:
        import pf_vec
        gps_applied = pf_vec.weight_gps(particles, gps_xy, gps_radius_m)
    est = estimate_road(particles, last_xy, params)
    particles = maybe_resample_road(particles, rng, graph, params)
    return particles, est, gps_applied, n_spawn


def run_centreline(t, v_map, init_xy, graph, params, rate_hz=None, continuous_noise=False, turn=None,
                   mag=None, mag_yaw=None, observe=None, gps_xy=None, gps_accuracy=None,
                   gps_age=None, gps_interval_s=None, gps_spawn=False, att_age=None):
    """Run the centreline PF end-to-end.
    ``turn`` / ``mag``: None, or TurnJump / MagAid keyword overrides (a dict, {} for its defaults).
    ``mag_yaw``: magnetometer heading per sample, rad (needed with ``mag``).
    ``att_age``: seconds since the last valid heading sample. Missing, or older than 0.5 s, skips the magnetometer weight."""
    import pf_vec
    started = time.time()
    t = np.asarray(t, dtype=np.float64)
    b = pf_vec.step_schedule(t, rate_hz)
    dts, vxs, vys = pf_vec.step_inputs(t, v_map, b, rate_hz)
    particles, rng = init_road_particles(graph, init_xy, params)
    step_prm = copy.copy(params)
    turn_jump = None if turn is None else TurnJump(graph, **turn)
    mag_aid = None if mag is None else MagAid(**mag)

    m = len(b)
    out = {'p_map': np.zeros((m, 2)), 'ess': np.zeros(m), 'conf': np.zeros(m),
           'blocked_frac': np.zeros(m), 'resampled': np.zeros(m, dtype=np.int8),
           'unique_parents': np.zeros(m, dtype=np.int32), 'hb_mean': np.zeros(m),
           'hb_std': np.zeros(m), 'hb_wstd': np.zeros(m)}

    def record(i, est, cloud, resampled):
        hb = np.array([p.heading_bias for p in cloud])
        w = np.exp(np.array([p.log_w for p in cloud]) - max(p.log_w for p in cloud))
        w /= w.sum()
        wm = float(w.dot(hb))
        out['p_map'][i] = est['p']
        out['ess'][i] = est['ess']
        out['conf'][i] = est['conf']
        out['blocked_frac'][i] = float(np.mean([p.blocked_ema for p in cloud]))
        out['resampled'][i] = 1 if resampled else 0
        out['hb_mean'][i] = float(hb.mean())
        out['hb_std'][i] = float(hb.std())
        out['hb_wstd'][i] = math.sqrt(float(w.dot((hb - wm) ** 2)))

    est = estimate_road(particles, (particles[0].x, particles[0].y), params)
    record(0, est, particles, False)
    if observe is not None:
        observe(0, particles)
    last_xy = est['xy']
    gps_interval_s = pf_vec.GPS_INTERVAL_S if gps_interval_s is None else gps_interval_s
    gps = pf_vec.make_gps_schedule(t, gps_xy, gps_accuracy, gps_age, gps_interval_s)
    n_gps = 0
    n_gps_held = 0
    n_gps_spawn = 0
    gps_fixes = []
    for i in range(1, m):
        dt = float(dts[i - 1])
        if continuous_noise:
            r = math.sqrt(dt / pf_vec.DT_REF)
            step_prm.heading_walk_sigma_rad = params.heading_walk_sigma_rad * r
            step_prm.heading_rate_walk_sigma_radps = params.heading_rate_walk_sigma_radps * r
            step_prm.scale_walk_sigma = params.scale_walk_sigma * r
        fix = None
        if gps is not None:
            fix = gps.fix(t[b[i]], b[i], math.hypot(float(vxs[i - 1]), float(vys[i - 1])))
        cloud = particles
        particles, est, gps_applied, n_spawn = pf_step_road(
            particles, float(vxs[i - 1]), float(vys[i - 1]), dt, graph,
            step_prm, rng, last_xy, turn_jump, mag_aid,
            math.nan if mag_aid is None else float(mag_yaw[b[i]]),
            gps_xy=None if fix is None else fix[0], gps_radius_m=None if fix is None else fix[1],
            gps_spawn=gps_spawn,
            att_age=math.inf if att_age is None or mag_aid is None else float(att_age[b[i]]))
        if gps_applied:
            n_gps += 1
            n_gps_held += 0 if fix[2] else 1
            n_gps_spawn += 1 if n_spawn else 0
            gps_fixes.append((float(fix[0][0]), float(fix[0][1]), float(fix[1]), bool(fix[2])))
        record(i, est, cloud, particles is not cloud)
        if observe is not None:
            observe(i, particles)
        last_xy = est['xy']
    out['t_step'] = t[b]
    out['step_idx'] = b
    out['runtime_s'] = time.time() - started
    out['n_gps'] = n_gps
    out['n_gps_held'] = n_gps_held
    out['n_gps_spawn'] = n_gps_spawn
    out['gps_fixes'] = gps_fixes
    if turn_jump is not None:
        out['turn_events'] = np.asarray(turn_jump.events, dtype=np.float64).reshape(-1, 3)
    return out
