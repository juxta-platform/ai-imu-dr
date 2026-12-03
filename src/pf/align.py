"""GPS start alignment used before the particle filter on the start-aligned report rows."""
import numpy as np

START_ALIGN_M = 300.0  # m of GPS path used to fit the start alignment
START_ALIGN_SPEED = 5.0  # m/s, the fit window begins when GPS speed first exceeds this


def umeyama(src, dst, with_scale=False):
    """Least-squares similarity transform dst ~ s R src + t (Umeyama 1991). Returns R, t, s."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    U, D, Vt = np.linalg.svd(xd.T.dot(xs) / len(src))
    S = np.eye(src.shape[1])
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[-1, -1] = -1
    R = U.dot(S).dot(Vt)
    s = float(np.trace(np.diag(D).dot(S)) / np.mean(np.sum(xs ** 2, axis=1))) if with_scale else 1.0
    return R, mu_d - s * R.dot(mu_s), s


def start_align(p, p_gt, v_gt, dist_m=START_ALIGN_M, speed=START_ALIGN_SPEED):
    """Rotate + translate the whole 2D estimate so the first ``dist_m`` of driving best fits GPS.

    The window starts at the first sample with GPS speed > ``speed``. Removes the heading error at
    the start of driving (the IEKF is yaw-equivariant, so this equals starting the filter with the
    right heading). Returns (p_aligned (N,2), rotation in degrees, window start index).
    """
    g = p_gt[:, :2]
    i0 = int(np.argmax(np.linalg.norm(v_gt[:, :2], axis=1) > speed))
    along = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(g, axis=0), axis=1))])
    i1 = max(int(np.searchsorted(along, along[i0] + dist_m)) + 1, i0 + 3)
    R, t, _ = umeyama(p[i0:i1, :2], g[i0:i1])
    return p[:, :2].dot(R.T) + t, float(np.degrees(np.arctan2(R[1, 0], R[0, 0]))), i0
