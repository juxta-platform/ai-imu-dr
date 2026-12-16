"""One-sample invariant extended Kalman filter, with a causal stop detector and jolt detector.

No GPS. Each sample needs time, gyro, specific force, and the phone roll and pitch.
"""
import collections
import math

import numpy as np
import scipy.linalg

import config

ID2 = np.eye(2)
ID3 = np.eye(3)
ID6 = np.eye(6)
IDP = np.eye(config.P_DIM)

_Q = np.diag([
    config.COV_OMEGA, config.COV_OMEGA, config.COV_OMEGA,
    config.COV_ACC, config.COV_ACC, config.COV_ACC,
    config.COV_B_OMEGA, config.COV_B_OMEGA, config.COV_B_OMEGA,
    config.COV_B_ACC, config.COV_B_ACC, config.COV_B_ACC,
    config.COV_ROT_C_I, config.COV_ROT_C_I, config.COV_ROT_C_I,
    config.COV_T_C_I, config.COV_T_C_I, config.COV_T_C_I])
_MEAS_COV = np.array([config.MEAS_COV_LAT, config.MEAS_COV_UP])


def skew(x):
    return np.array([[0, -x[2], x[1]],
                     [x[2], 0, -x[0]],
                     [-x[1], x[0], 0]])


def so3exp(phi):
    angle = np.linalg.norm(phi)
    if np.abs(angle) < 1e-8:
        skew_phi = np.array([[0, -phi[2], phi[1]],
                             [phi[2], 0, -phi[0]],
                             [-phi[1], phi[0], 0]])
        return np.identity(3) + skew_phi
    axis = phi / angle
    skew_axis = np.array([[0, -axis[2], axis[1]],
                          [axis[2], 0, -axis[0]],
                          [-axis[1], axis[0], 0]])
    s = np.sin(angle)
    c = np.cos(angle)
    return c * ID3 + (1 - c) * np.outer(axis, axis) + s * skew_axis


def sen3exp(xi):
    phi = xi[:3]
    angle = np.linalg.norm(phi)
    if np.abs(angle) < 1e-8:
        skew_phi = np.array([[0, -phi[2], phi[1]],
                             [phi[2], 0, -phi[0]],
                             [-phi[1], phi[0], 0]])
        J = ID3 + 0.5 * skew_phi
        Rot = ID3 + skew_phi
    else:
        axis = phi / angle
        skew_axis = np.array([[0, -axis[2], axis[1]],
                              [axis[2], 0, -axis[0]],
                              [-axis[1], axis[0], 0]])
        s = np.sin(angle)
        c = np.cos(angle)
        J = (s / angle) * ID3 + (1 - s / angle) * np.outer(axis, axis) + ((1 - c) / angle) * skew_axis
        Rot = c * ID3 + (1 - c) * np.outer(axis, axis) + s * skew_axis
    x = J.dot(xi[3:].reshape(-1, 3).T)
    return Rot, x


def rotx(t):
    c = np.cos(t)
    s = np.sin(t)
    return np.array([[1, 0, 0],
                     [0, c, -s],
                     [0, s, c]])


def roty(t):
    c = np.cos(t)
    s = np.sin(t)
    return np.array([[c, 0, s],
                     [0, 1, 0],
                     [-s, 0, c]])


def rotz(t):
    c = np.cos(t)
    s = np.sin(t)
    return np.array([[c, -s, 0],
                     [s, c, 0],
                     [0, 0, 1]])


def from_rpy(roll, pitch, yaw):
    return rotz(yaw).dot(roty(pitch).dot(rotx(roll)))


def to_rpy(Rot):
    pitch = np.arctan2(-Rot[2, 0], np.sqrt(Rot[0, 0] ** 2 + Rot[1, 0] ** 2))
    if np.isclose(pitch, np.pi / 2.):
        yaw = 0.
        roll = np.arctan2(Rot[0, 1], Rot[1, 1])
    elif np.isclose(pitch, -np.pi / 2.):
        yaw = 0.
        roll = -np.arctan2(Rot[0, 1], Rot[1, 1])
    else:
        sec_pitch = 1. / np.cos(pitch)
        yaw = np.arctan2(Rot[1, 0] * sec_pitch, Rot[0, 0] * sec_pitch)
        roll = np.arctan2(Rot[2, 1] * sec_pitch, Rot[2, 2] * sec_pitch)
    return roll, pitch, yaw


def normalize_rot(Rot):
    U, _, V = np.linalg.svd(Rot, full_matrices=False)
    S = np.eye(3)
    S[2, 2] = np.linalg.det(U) * np.linalg.det(V)
    return U.dot(S).dot(V)


def median_dt(t):
    dt = np.median(np.diff(t)) if len(t) > 1 else 0.01
    if not np.isfinite(dt) or dt <= 0:
        return 0.01
    return float(dt)


class ZUPTWindow:
    """Causal stop detector. False until the average and the variance window are both full."""

    def __init__(self, capacity, smooth_n, g):
        self.capacity = capacity
        self.gyro_thresh = config.ZUPT_GYRO_THRESH
        self.acc_std_thresh = config.ZUPT_ACC_STD_THRESH
        self.gravity_tol = config.ZUPT_GRAVITY_TOL
        self.g = g
        self.smooth_n = int(smooth_n) if smooth_n and smooth_n > 1 else 0
        self._gyro = collections.deque(maxlen=capacity)
        self._ax = collections.deque(maxlen=capacity)
        self._ay = collections.deque(maxlen=capacity)
        self._az = collections.deque(maxlen=capacity)
        self._gyro_sum = 0.0
        self._ax_sum = 0.0
        self._ax_sq = 0.0
        self._ay_sum = 0.0
        self._ay_sq = 0.0
        self._az_sum = 0.0
        self._az_sq = 0.0
        self._anorm_sum = 0.0
        if self.smooth_n:
            self._sax = collections.deque(maxlen=self.smooth_n)
            self._say = collections.deque(maxlen=self.smooth_n)
            self._saz = collections.deque(maxlen=self.smooth_n)
            self._sax_sum = 0.0
            self._say_sum = 0.0
            self._saz_sum = 0.0

    def push(self, gyro_norm, acc):
        ax, ay, az = float(acc[0]), float(acc[1]), float(acc[2])
        if self.smooth_n:
            if len(self._sax) == self.smooth_n:
                self._sax_sum -= self._sax[0]
                self._say_sum -= self._say[0]
                self._saz_sum -= self._saz[0]
            self._sax.append(ax)
            self._say.append(ay)
            self._saz.append(az)
            self._sax_sum += ax
            self._say_sum += ay
            self._saz_sum += az
            if len(self._sax) < self.smooth_n:
                return False
            ax = self._sax_sum / self.smooth_n
            ay = self._say_sum / self.smooth_n
            az = self._saz_sum / self.smooth_n
        return self._push_window(gyro_norm, ax, ay, az)

    def _push_window(self, gyro_norm, ax, ay, az):
        if len(self._gyro) == self.capacity:
            old_g = self._gyro[0]
            self._gyro_sum -= old_g
            old_ax, old_ay, old_az = self._ax[0], self._ay[0], self._az[0]
            self._ax_sum -= old_ax
            self._ax_sq -= old_ax ** 2
            self._ay_sum -= old_ay
            self._ay_sq -= old_ay ** 2
            self._az_sum -= old_az
            self._az_sq -= old_az ** 2
            self._anorm_sum -= math.sqrt(old_ax ** 2 + old_ay ** 2 + old_az ** 2)
        self._gyro.append(gyro_norm)
        self._gyro_sum += gyro_norm
        self._ax.append(ax)
        self._ax_sum += ax
        self._ax_sq += ax ** 2
        self._ay.append(ay)
        self._ay_sum += ay
        self._ay_sq += ay ** 2
        self._az.append(az)
        self._az_sum += az
        self._az_sq += az ** 2
        self._anorm_sum += math.sqrt(ax ** 2 + ay ** 2 + az ** 2)
        n = len(self._gyro)
        if n < self.capacity:
            return False
        gyro_mean = self._gyro_sum / n

        def std(s, sq):
            return math.sqrt(max(sq / n - (s / n) ** 2, 0.0))

        acc_std = max(std(self._ax_sum, self._ax_sq),
                      std(self._ay_sum, self._ay_sq),
                      std(self._az_sum, self._az_sq))
        grav_err = abs(self._anorm_sum / n - self.g)
        return (gyro_mean < self.gyro_thresh and acc_std < self.acc_std_thresh
                and grav_err < self.gravity_tol)


def _shock_hit(u, g):
    gyro = float(np.linalg.norm(u[:3]))
    acc_n = float(np.linalg.norm(u[3:6]))
    return gyro > config.SHOCK_GYRO_THRESH or abs(acc_n - g) > config.SHOCK_ACC_THRESH


class ShockTracker:
    """True from the first sample over threshold until pad_n samples after the last."""

    def __init__(self, pad_n, g):
        self.pad_n = int(pad_n)
        self.g = g
        self._remain = 0

    def push(self, u):
        if _shock_hit(u, self.g):
            self._remain = self.pad_n
            return True
        if self._remain > 0:
            self._remain -= 1
            return True
        return False


class Kalman:
    """Streaming filter. ``observe`` takes sample 0; ``step`` takes every later sample."""

    def __init__(self, roll, pitch, yaw, dt, n_samples):
        self.Rot = from_rpy(roll, pitch, yaw)
        self.v = np.zeros(3)
        self.p = np.zeros(3)
        self.b_omega = np.zeros(3)
        self.b_acc = np.zeros(3)
        self.Rot_c_i = np.eye(3)
        self.t_c_i = np.zeros(3)
        self.P = _init_covariance()
        self._shock_rot = None
        self._leveled = False
        self._prev_zupt = False
        g = float(np.linalg.norm(config.G))
        n = n_samples
        cap = min(max(round(config.ZUPT_WINDOW_S / dt), 1), n)
        smooth_n = min(max(round(config.ZUPT_ACC_SMOOTH_S / dt), 1), n)
        self._zupt = ZUPTWindow(cap, smooth_n, g)
        self._shock = ShockTracker(round(config.SHOCK_PAD_S / dt), g)

    def observe(self, u):
        """Feed sample 0 to the detectors. The state stays at the initial value."""
        stationary, shock = self._flags(u)
        self._prev_zupt = bool(stationary)
        return stationary, shock

    def step(self, u, dt, i, roll, pitch):
        """One sample. ``i`` is the sample index. Returns velocity, position, stop, jolt."""
        stationary, shock = self._flags(u)
        self.Rot, self.v, self.p, self.b_omega, self.b_acc, self.Rot_c_i, self.t_c_i, self.P = \
            self._step_imu(u, dt, i, stationary, shock, roll, pitch)
        return self.v.copy(), self.p.copy(), stationary, shock

    def _flags(self, u):
        gyro_norm = float(np.linalg.norm(u[:3]))
        stationary = self._zupt.push(gyro_norm, u[3:6])
        shock = self._shock.push(u)
        return stationary, shock

    def _step_imu(self, u, dt, i, zupt, shock, roll, pitch):
        Rot_before = self.Rot
        Rot, v, p, b_omega, b_acc, Rot_c_i, t_c_i, P = _propagate(
            self.Rot, self.v, self.p, self.b_omega, self.b_acc, self.Rot_c_i, self.t_c_i, self.P, u, dt)
        if shock:
            if self._shock_rot is None:
                self._shock_rot = Rot_before.copy()
            self._prev_zupt = bool(zupt)
            return Rot, v, p, b_omega, b_acc, Rot_c_i, t_c_i, P
        if self._shock_rot is not None:
            dR = Rot.T.dot(self._shock_rot)
            net = np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1))
            P[15:18, 15:18] += (config.SHOCK_INFLATE * net) ** 2 * ID3
            self._shock_rot = None
        if zupt and (not self._leveled or not self._prev_zupt):
            if not self._leveled:
                P[15:18, 15:18] += np.deg2rad(config.LEVEL_P0_DEG) ** 2 * ID3
                self._leveled = True
            Rot, v, p, b_omega, b_acc, Rot_c_i, t_c_i, P = _level_update(
                Rot, v, p, b_omega, b_acc, Rot_c_i, t_c_i, P)
        Rot, v, p, b_omega, b_acc, Rot_c_i, t_c_i, P = _update(
            Rot, v, p, b_omega, b_acc, Rot_c_i, t_c_i, P, u, i, zupt, roll, pitch)
        if zupt:
            v = np.zeros(3)
            P[3:6, :] = 0.0
            P[:, 3:6] = 0.0
            P[3:6, 3:6] = config.ZUPT_COV * ID3
        if i % config.N_NORMALIZE_ROT == 0:
            Rot = normalize_rot(Rot)
        if i % config.N_NORMALIZE_ROT_C_I == 0:
            Rot_c_i = normalize_rot(Rot_c_i)
        self._prev_zupt = bool(zupt)
        return Rot, v, p, b_omega, b_acc, Rot_c_i, t_c_i, P


def _init_covariance():
    P = np.zeros((config.P_DIM, config.P_DIM))
    P[:3, :3] = config.COV_ROT0 * ID3
    P[3:6, 3:6] = config.COV_V0 * ID3
    P[9:12, 9:12] = config.COV_B_OMEGA0 * ID3
    P[12:15, 12:15] = config.COV_B_ACC0 * ID3
    P[15:18, 15:18] = config.COV_ROT_C_I0 * ID3
    P[18:21, 18:21] = config.COV_T_C_I0 * ID3
    return P


def _propagate(Rot_prev, v_prev, p_prev, b_omega_prev, b_acc_prev, Rot_c_i_prev, t_c_i_prev, P_prev, u, dt):
    acc = Rot_prev.dot(u[3:6] - b_acc_prev) + config.G
    v = v_prev + acc * dt
    p = p_prev + v_prev * dt + 1 / 2 * acc * dt ** 2
    omega = u[:3] - b_omega_prev
    Rot = Rot_prev.dot(so3exp(omega * dt))
    P = _propagate_cov(P_prev, Rot_prev, v_prev, p_prev, u, dt)
    return Rot, v, p, b_omega_prev, b_acc_prev, Rot_c_i_prev, t_c_i_prev, P


def _propagate_cov(P_prev, Rot_prev, v_prev, p_prev, u, dt):
    F = np.zeros((config.P_DIM, config.P_DIM))
    G = np.zeros((config.P_DIM, config.Q_DIM))
    v_skew_rot = skew(v_prev).dot(Rot_prev)
    p_skew_rot = skew(p_prev).dot(Rot_prev)
    F[3:6, :3] = skew(config.G)
    F[6:9, 3:6] = ID3
    G[3:6, 3:6] = Rot_prev
    F[3:6, 12:15] = -Rot_prev
    G[:3, :3] = Rot_prev
    G[3:6, :3] = v_skew_rot
    G[6:9, :3] = p_skew_rot
    F[:3, 9:12] = -Rot_prev
    F[3:6, 9:12] = -v_skew_rot
    F[6:9, 9:12] = -p_skew_rot
    G[9:15, 6:12] = ID6
    G[15:18, 12:15] = ID3
    G[18:21, 15:18] = ID3
    F = F * dt
    G = G * dt
    F_square = F.dot(F)
    F_cube = F_square.dot(F)
    Phi = IDP + F + 1 / 2 * F_square + 1 / 6 * F_cube
    return Phi.dot(P_prev + G.dot(_Q).dot(G.T)).dot(Phi.T)


def _level_update(Rot, v, p, b_omega, b_acc, Rot_c_i, t_c_i, P):
    """Roll and pitch of the car frame are zero. Yaw is not observed."""
    Rot_body = Rot.dot(Rot_c_i)
    dR = from_rpy(0.0, 0.0, to_rpy(Rot_body)[2]).dot(Rot_body.T)
    r = 0.5 * np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0]])
    H = np.zeros((2, config.P_DIM))
    H[:, :2] = ID2
    H[:, 15:18] = Rot[:2]
    R = (np.deg2rad(config.LEVEL_STD_DEG) ** 2) * ID2
    return _state_update(Rot, v, p, b_omega, b_acc, Rot_c_i, t_c_i, P, H, r, R)


def _update(Rot, v, p, b_omega, b_acc, Rot_c_i, t_c_i, P, u, i, zupt, roll, pitch):
    Rot_body = Rot.dot(Rot_c_i)
    v_imu = Rot.T.dot(v)
    v_body = Rot_c_i.T.dot(v_imu)
    v_body = v_body + skew(t_c_i).dot(u[:3] - b_omega)
    Omega = skew(u[:3] - b_omega)
    H_v_imu = Rot_c_i.T.dot(skew(v_imu))
    H_t_c_i = -skew(t_c_i)
    if zupt:
        H = np.zeros((3, config.P_DIM))
        H[:, 3:6] = Rot_body.T
        H[:, 15:18] = H_v_imu
        H[:, 9:12] = H_t_c_i
        H[:, 18:21] = -Omega
        r = -v_body
        R = config.ZUPT_COV * ID3
    else:
        H = np.zeros((2, config.P_DIM))
        H[:, 3:6] = Rot_body.T[1:]
        H[:, 15:18] = H_v_imu[1:]
        H[:, 9:12] = H_t_c_i[1:]
        H[:, 18:21] = -Omega[1:]
        r = -v_body[1:]
        R = np.diag(_MEAS_COV)
    if i % config.GAME_RV_EVERY == 0:
        H, r, R = _tilt_rows(Rot, roll, pitch, H, r, R)
    if zupt:
        H_w = np.zeros((3, config.P_DIM))
        H_w[:, 9:12] = ID3
        H = np.vstack([H, H_w])
        r = np.concatenate([r, u[:3] - b_omega])
        R = scipy.linalg.block_diag(R, config.ZARU_STD ** 2 * ID3)
    return _state_update(Rot, v, p, b_omega, b_acc, Rot_c_i, t_c_i, P, H, r, R)


def _tilt_rows(Rot, roll, pitch, H, r, R):
    """Phone roll and pitch. The measured attitude keeps the filter yaw, so yaw is not observed."""
    yaw = to_rpy(Rot)[2]
    dR = from_rpy(roll, pitch, yaw).dot(Rot.T)
    xi = 0.5 * np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]])
    if np.rad2deg(np.linalg.norm(xi[:2])) < config.TILT_GAP_DEG:
        return H, r, R
    H_att = np.zeros((2, config.P_DIM))
    H_att[:, :2] = ID2
    H = np.vstack([H, H_att])
    r = np.concatenate([r, xi[:2]])
    R = scipy.linalg.block_diag(R, (np.deg2rad(config.GAME_RV_STD_DEG) ** 2) * ID2)
    return H, r, R


def _state_update(Rot, v, p, b_omega, b_acc, Rot_c_i, t_c_i, P, H, r, R):
    S = H.dot(P).dot(H.T) + R
    K = (np.linalg.solve(S, P.dot(H.T).T)).T
    dx = K.dot(r)
    dR, dxi = sen3exp(dx[:9])
    Rot_up = dR.dot(Rot)
    v_up = dR.dot(v) + dxi[:, 0]
    p_up = dR.dot(p) + dxi[:, 1]
    b_omega_up = b_omega + dx[9:12]
    b_acc_up = b_acc + dx[12:15]
    Rot_c_i_up = so3exp(dx[15:18]).dot(Rot_c_i)
    t_c_i_up = t_c_i + dx[18:21]
    I_KH = IDP - K.dot(H)
    P_up = I_KH.dot(P).dot(I_KH.T) + K.dot(R).dot(K.T)
    P_up = (P_up + P_up.T) / 2
    return Rot_up, v_up, p_up, b_omega_up, b_acc_up, Rot_c_i_up, t_c_i_up, P_up
