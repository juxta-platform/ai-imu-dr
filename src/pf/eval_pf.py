"""ATE, RTE, end-point distance, jumps, heading error, and speed scale.

``metrics(p, p_gt, t)`` returns the four position numbers. No alignment.
Pass ``v`` and ``v_gt`` to also get the median heading error and the speed scale,
on samples where the GPS speed is above 3 m/s. A particle-filter path has no
velocity of its own: ``path_velocity`` builds one from its positions.
"""
import numpy as np
import torch


class Score(tuple):
    """``(ate, rte, end, jumps)`` plus ``heading_deg`` and ``speed_scale``."""

    def __new__(cls, ate, rte, end, jumps, heading_deg, speed_scale):
        score = tuple.__new__(cls, (ate, rte, end, jumps))
        score.heading_deg = heading_deg
        score.speed_scale = speed_scale
        return score


def _arr(value):
    if torch.is_tensor(value):
        return value.detach().cpu().double().numpy()
    return np.asarray(value, dtype=np.float64)


def path_velocity(t, p, window_s=1.0):
    """Velocity from position: central difference over ``window_s`` seconds."""
    t = _arr(t)
    p = _arr(p)
    lo = np.searchsorted(t, t - 0.5 * window_s, side='left')
    hi = np.clip(np.searchsorted(t, t + 0.5 * window_s, side='right') - 1, 0, len(t) - 1)
    span = np.maximum(t[hi] - t[lo], 1e-6)
    return (p[hi] - p[lo]) / span[:, None]


def _heading_and_scale(v, v_gt, finite, moving_speed):
    v = _arr(v)[:, :2]
    vg = _arr(v_gt)[:, :2]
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
    scale = float(np.sum(speed[moving]) / np.sum(speed_gt[moving]))
    return float(np.median(dh)), scale


def metrics(p, p_gt, t, rte_s=60.0, rte_step_s=10.0, jump_m=20.0, v=None, v_gt=None, moving_speed=3.0):
    n = min(len(p), len(p_gt), len(t))
    p = _arr(p)[:n, :2]
    g = _arr(p_gt)[:n, :2]
    t = _arr(t)[:n]
    finite = np.isfinite(p).all(axis=1) & np.isfinite(g).all(axis=1)
    if not np.any(finite):
        return None
    err = np.full(n, np.nan)
    err[finite] = np.linalg.norm(p[finite] - g[finite], axis=1)
    ate = float(np.sqrt(np.nanmean(err ** 2)))
    end = float(err[np.where(finite)[0][-1]])
    step = np.linalg.norm(np.diff(p, axis=0), axis=1)
    jumps = int(np.sum(step > jump_m))
    rte_err = []
    cursor = float(t[0])
    while cursor + rte_s <= float(t[-1]):
        i0 = int(np.searchsorted(t, cursor))
        i1 = int(np.searchsorted(t, cursor + rte_s))
        i0 = min(i0, n - 1)
        i1 = min(i1, n - 1)
        if finite[i0] and finite[i1]:
            rte_err.append(np.linalg.norm((p[i1] - p[i0]) - (g[i1] - g[i0])))
        cursor += rte_step_s
    rte = float(np.sqrt(np.mean(np.square(rte_err)))) if rte_err else float('nan')
    heading, scale = (None, None) if v is None or v_gt is None else _heading_and_scale(
        v, v_gt, finite, moving_speed)
    return Score(ate, rte, end, jumps, heading, scale)
