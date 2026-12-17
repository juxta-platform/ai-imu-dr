import matplotlib.pyplot as plt
import numpy as np
np.set_printoptions(precision=2)
import scipy.linalg
from termcolor import cprint
from utils import *


class NUMPYIEKF:
    Id2 = np.eye(2)
    Id3 = np.eye(3)
    Id6 = np.eye(6)
    IdP = np.eye(21)

    def __init__(self, parameter_class=None):

        # variables to initialize with `filter_parameters`
        self.g = None
        self.cov_omega = None
        self.cov_acc = None
        self.cov_b_omega = None
        self.cov_b_acc = None
        self.cov_Rot_c_i = None
        self.cov_t_c_i = None
        self.cov_lat = None
        self.cov_up = None
        self.cov_b_omega0 = None
        self.cov_b_acc0 = None
        self.cov_Rot0 = None
        self.cov_v0 = None
        self.cov_Rot_c_i0 = None
        self.cov_t_c_i0 = None
        self.Q = None
        self.Q_dim = None
        self.n_normalize_rot = None
        self.n_normalize_rot_c_i = None
        self.P_dim = None
        self.verbose = None

        # set the parameters
        if parameter_class is None:
            filter_parameters = NUMPYIEKF.Parameters()
        else:
            filter_parameters = parameter_class()
        self.filter_parameters = filter_parameters
        self.set_param_attr()
        # IMU-only zero-velocity update. Off unless a caller enables it, so KITTI runs stay unchanged.
        self.zupt = False
        self.zupt_window_s = 1.0
        self.zupt_gyro_thresh = 0.02  # rad/s, mean gyro norm over the window
        self.zupt_acc_std_thresh = 0.10  # m/s^2, max per-axis accel std over the window
        self.zupt_acc_smooth_s = None  # s, trailing average of the accel inside the stop detector only (removes idle buzz)
        self.zupt_gravity_tol = 0.5  # m/s^2, |mean specific-force| vs gravity
        self.zupt_cov = 1e-2  # (m/s)^2
        self.zupt_mask = None
        # Zero angular-rate update: during ZUPT, the gyro reading = gyro bias + noise.
        # Off by default.  Set to e.g. 0.02 (rad/s) to enable.
        self.zaru_std = None
        self.zupt_hard = False  # hard clamp: v=0 and P_v=zupt_cov during ZUPT
        # Shock handling: no measurement update during an IMU burst, then loosen Rot_c_i. None = off.
        self.shock_gyro_thresh = None  # rad/s, gyro norm
        self.shock_acc_thresh = 8.0  # m/s^2, |specific force| minus gravity
        self.shock_pad_s = 0.1  # s added on both sides of a burst
        self.shock_inflate = 1.0  # Rot_c_i std added after a burst = this x net rotation in the burst
        self.shock_mask = None
        # Level-at-stop: at the start of every stop the car frame Rot.Rot_c_i is measured as level. None = off.
        self.level_std_deg = None  # deg, road slope allowed at a stop
        self.level_p0_deg = 5.0  # deg, Rot_c_i std added before the first level update
        # Skip a ZUPT sample when its innovation d^2/dof exceeds this threshold.
        self.zupt_gate_chi2 = None
        self.n_zupt_gated = 0
        # Use game_rv attitude directly instead of gyro integration.
        self.use_game_rv = False
        # game_rv as the attitude input: attitude and gyro bias leave the error state (their P rows
        # stay zero), the gyro is only used for ZUPT detection and the lever-arm term.
        self.game_rv_input = False
        self.game_rv_input_std_deg = 0.5  # game_rv tilt error, enters as accel noise g*sigma
        self.init_yaw_uncertainty = True
        self.init_vz_uncertainty = True
        # game_rv roll/pitch as a Kalman measurement; yaw is left to the filter.
        self.game_rv_meas = False
        self.game_rv_std_deg = 2.0  # per-update roll/pitch noise
        self.game_rv_every = 10  # samples between attitude updates; game_rv errors are time-correlated
        self.game_rv_gap_deg = None  # use the attitude update only when the tilt gap exceeds this, deg
        self._ang_meas = None
        self._shock_rot = None  # rotation at the sample before the current jolt, or None
        self._leveled = False
        self._prev_zupt = False
        # No-reverse constraint: body-x speed may not change sign without a stop.
        self.no_reverse = False
        self.no_reverse_outside = False  # clamp velocity after the update; P is not changed
        self.no_reverse_cov = 1e-2  # (m/s)^2, same as ZUPT
        self.no_reverse_lock_speed = 2.0  # m/s, |body-x| needed to lock the travel direction
        self.no_reverse_lock_s = 2.0  # s above lock speed with one sign before locking
        self.no_reverse_stop_speed = 0.5  # m/s, |body-x| below this counts as stopped
        self.no_reverse_stop_s = 2.0  # s below stop speed that clears the lock without ZUPT
        self.no_reverse_slow_release = True  # False: only ZUPT clears the lock
        self._nr_lock_n = 200
        self._nr_stop_n = 200
        self._nr_direction = 0  # 0=unknown; else sign of body-x travel since last stop
        self._nr_pending_sign = 0
        self._nr_pending_n = 0
        self._nr_slow_n = 0

    class Parameters:
        g = np.array([0, 0, -9.80665])
        """gravity vector"""

        P_dim = 21
        """covariance dimension"""

        Q_dim = 18
        """process noise covariance dimension"""

        # Process noise covariance
        cov_omega = 1e-3
        """gyro covariance"""
        cov_acc = 1e-2
        """accelerometer covariance"""
        cov_b_omega = 6e-9
        """gyro bias covariance"""
        cov_b_acc = 2e-4
        """accelerometer bias covariance"""
        cov_Rot_c_i = 1e-9
        """car to IMU orientation covariance"""
        cov_t_c_i = 1e-9
        """car to IMU translation covariance"""

        cov_lat = 0.2
        """Zero lateral velocity covariance"""
        cov_up = 300
        """Zero lateral velocity covariance"""

        cov_Rot0 = 1e-3
        """initial pitch and roll covariance"""
        cov_b_omega0 = 6e-3
        """initial gyro bias covariance"""
        cov_b_acc0 = 4e-3
        """initial accelerometer bias covariance"""
        cov_v0 = 1e-1
        """initial velocity covariance"""
        cov_Rot_c_i0 = 1e-6
        """initial car to IMU pitch and roll covariance"""
        cov_t_c_i0 = 5e-3
        """initial car to IMU translation covariance"""

        # numerical parameters
        n_normalize_rot = 100
        """timestamp before normalizing orientation"""
        n_normalize_rot_c_i = 1000
        """timestamp before normalizing car to IMU orientation"""

        def __init__(self, **kwargs):
            self.set(**kwargs)

        def set(self, **kwargs):
            for key, value in kwargs.items():
                setattr(self, key, value)

    def set_param_attr(self):

        # get a list of attribute only
        attr_list = [a for a in dir(self.filter_parameters) if not a.startswith('__')
                     and not callable(getattr(self.filter_parameters, a))]
        for attr in attr_list:
            setattr(self, attr, getattr(self.filter_parameters, attr))

        self.Q = np.diag([self.cov_omega, self.cov_omega, self. cov_omega,
                           self.cov_acc, self.cov_acc, self.cov_acc,
                           self.cov_b_omega, self.cov_b_omega, self.cov_b_omega,
                           self.cov_b_acc, self.cov_b_acc, self.cov_b_acc,
                           self.cov_Rot_c_i, self.cov_Rot_c_i, self.cov_Rot_c_i,
                           self.cov_t_c_i, self.cov_t_c_i, self.cov_t_c_i])

    def detect_zupt(self, t, u):
        """Samples whose recent IMU window is still: low gyro, low accel variance, specific force near gravity.

        Uses only u. GPS speed is not an input.
        """
        n = u.shape[0]
        still = np.zeros(n, dtype=bool)
        if n < 3:
            return still
        dt = np.median(np.diff(t))
        if not np.isfinite(dt) or dt <= 0:
            dt = 0.01
        w = int(round(self.zupt_window_s / dt))
        w = min(max(w, 1), n)

        def roll_mean(x, w=w):
            c = np.cumsum(np.concatenate([[0.0], np.asarray(x, dtype=float)]))
            out = (c[w:] - c[:-w]) / w
            return np.pad(out, (w - 1, 0), mode="edge")

        gyro = np.linalg.norm(u[:, :3], axis=1)
        acc = u[:, 3:6]
        if self.zupt_acc_smooth_s:
            ws = min(max(int(round(self.zupt_acc_smooth_s / dt)), 1), n)
            acc = np.stack([roll_mean(acc[:, k], ws) for k in range(3)], axis=1)
        gmean = roll_mean(gyro)
        astd = np.zeros(n)
        for k in range(3):
            mean_k = roll_mean(acc[:, k])
            mean_sq = roll_mean(acc[:, k] ** 2)
            astd = np.maximum(astd, np.sqrt(np.maximum(mean_sq - mean_k ** 2, 0.0)))
        g = np.linalg.norm(self.g) if self.g is not None else 9.80655
        gdev = np.abs(roll_mean(np.linalg.norm(acc, axis=1)) - g)
        still = (gmean < self.zupt_gyro_thresh) & (astd < self.zupt_acc_std_thresh) & (
            gdev < self.zupt_gravity_tol)
        return still

    def detect_shock(self, t, u):
        """Samples inside an IMU burst: gyro norm or |specific force| minus gravity over threshold, padded.

        Uses only u. GPS is not an input.
        """
        g = np.linalg.norm(self.g) if self.g is not None else 9.80655
        hit = (np.linalg.norm(u[:, :3], axis=1) > self.shock_gyro_thresh) | (
            np.abs(np.linalg.norm(u[:, 3:6], axis=1) - g) > self.shock_acc_thresh)
        dt = np.median(np.diff(t))
        if not np.isfinite(dt) or dt <= 0:
            dt = 0.01
        pad = int(round(self.shock_pad_s / dt))
        mask = np.zeros(u.shape[0], dtype=bool)
        for i in np.flatnonzero(hit):
            mask[max(i - pad, 0): i + pad + 1] = True
        return mask

    def run(self, t, u, measurements_covs, v_mes, p_mes, N, ang0, ang_gt=None):
        dt = t[1:] - t[:-1]  # (s)
        if N is None:
            N = u.shape[0]
        self.zupt_mask = None
        if self.zupt:
            self.zupt_mask = self.detect_zupt(t, u)
            print("ZUPT on {:.1f}% of samples".format(100.0 * np.mean(self.zupt_mask)))
        self.shock_mask = None
        if self.shock_gyro_thresh is not None:
            self.shock_mask = self.detect_shock(t, u)
            print("Shock on {} samples".format(int(self.shock_mask.sum())))
        # Precompute game_rv rotations when using direct attitude replacement.
        Rot_gt_all = None
        if self.game_rv_input:
            self.Q = self.Q.copy()
            self.Q[:3, :3] = 0
            self.Q[6:9, 6:9] = 0
        if (self.use_game_rv or self.game_rv_input) and ang_gt is not None:
            Rot_gt_all = np.zeros((N, 3, 3))
            for j in range(N):
                Rot_gt_all[j] = self.from_rpy(ang_gt[j, 0], ang_gt[j, 1], ang_gt[j, 2])
        self._ang_meas = ang_gt if self.game_rv_meas else None
        Rot, v, p, b_omega, b_acc, Rot_c_i, t_c_i, P = self.init_run(dt, u, p_mes, v_mes,
                                       ang0, N)
        self.nr_clamp = np.zeros(N, dtype=bool)
        self.nr_clear = np.zeros(N, dtype=np.int8)
        self.nr_dir = np.zeros(N, dtype=np.int8)

        self.reset_step_state()
        if self.zupt_mask is not None:
            self._prev_zupt = bool(self.zupt_mask[0])

        for i in range(1, N):
            Rot_gt = None if Rot_gt_all is None else Rot_gt_all[i]
            zupt_i = self.zupt_mask is not None and bool(self.zupt_mask[i])
            shock_i = self.shock_mask is not None and bool(self.shock_mask[i])
            Rot[i], v[i], p[i], b_omega[i], b_acc[i], Rot_c_i[i], t_c_i[i], P = \
                self.step_imu(Rot[i-1], v[i-1], p[i-1], b_omega[i-1], b_acc[i-1], Rot_c_i[i-1],
                              t_c_i[i-1], P, u[i], dt[i-1], i, measurements_covs[i], zupt_i, shock_i, Rot_gt)
        return Rot, v, p, b_omega, b_acc, Rot_c_i, t_c_i

    def reset_step_state(self):
        self._shock_rot = None
        self._leveled = False
        self._prev_zupt = False

    def step_imu(self, Rot, v, p, b_omega, b_acc, Rot_c_i, t_c_i, P, u, dt, i, measurement_cov,
                 zupt, shock, Rot_gt=None):
        """One sample: propagate, jolt skip, level update, measurement update, hard stop, normalisation.

        ``zupt`` and ``shock`` are the flags for this sample. Jolt rotation, whether the mount has
        been levelled, and the previous stop flag stay on the object.
        """
        Rot_before = Rot
        Rot, v, p, b_omega, b_acc, Rot_c_i, t_c_i, P = \
            self.propagate(Rot, v, p, b_omega, b_acc, Rot_c_i, t_c_i, P, u, dt)

        # Replace propagated attitude with game_rv directly.
        if Rot_gt is not None:
            Rot = Rot_gt

        if shock:
            # propagate only; the constraints do not hold during a burst
            if self._shock_rot is None:
                self._shock_rot = Rot_before.copy()
            self._prev_zupt = bool(zupt)
            return Rot, v, p, b_omega, b_acc, Rot_c_i, t_c_i, P
        if self._shock_rot is not None:
            # the phone may have moved in its mount: let Rot_c_i be re-learned
            dR = Rot.T.dot(self._shock_rot)
            net = np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1))
            P[15:18, 15:18] += (self.shock_inflate * net) ** 2 * self.Id3
            self._shock_rot = None
        if self.level_std_deg is not None and zupt and (not self._leveled or not self._prev_zupt):
            if not self._leveled:
                P[15:18, 15:18] += np.deg2rad(self.level_p0_deg) ** 2 * self.Id3
                self._leveled = True
            Rot, v, p, b_omega, b_acc, Rot_c_i, t_c_i, P = \
                self.level_update(Rot, v, p, b_omega, b_acc, Rot_c_i, t_c_i, P)
        Rot, v, p, b_omega, b_acc, Rot_c_i, t_c_i, P = \
            self.update(Rot, v, p, b_omega, b_acc, Rot_c_i, t_c_i, P, u, i, measurement_cov, zupt)
        if zupt and self.zupt_hard:
            v = np.zeros(3)
            P[3:6, :] = 0.0
            P[:, 3:6] = 0.0
            P[3:6, 3:6] = self.zupt_cov * self.Id3
        # correct numerical error every second
        if i % self.n_normalize_rot == 0:
            Rot = self.normalize_rot(Rot)
        # correct numerical error every 10 seconds
        if i % self.n_normalize_rot_c_i == 0:
            Rot_c_i = self.normalize_rot(Rot_c_i)
        self._prev_zupt = bool(zupt)
        return Rot, v, p, b_omega, b_acc, Rot_c_i, t_c_i, P

    def init_run(self, dt, u, p_mes, v_mes, ang0, N):
        Rot, v, p, b_omega, b_acc, Rot_c_i, t_c_i = self.init_saved_state(dt, N, ang0)
        Rot[0] = self.from_rpy(ang0[0], ang0[1], ang0[2])
        # v[0] stays at zero; initial velocity uncertainty covers the true range.
        P = self.init_covariance()
        dt_med = np.median(dt) if len(dt) else 0.01
        self._nr_lock_n = max(1, int(round(self.no_reverse_lock_s / dt_med)))
        self._nr_stop_n = max(1, int(round(self.no_reverse_stop_s / dt_med)))
        self._nr_direction = 0
        self._nr_pending_sign = 0
        self._nr_pending_n = 0
        self._nr_slow_n = 0
        return Rot, v, p, b_omega, b_acc, Rot_c_i, t_c_i, P

    def init_covariance(self):
        P = np.zeros((self.P_dim, self.P_dim))
        P[:3, :3] = self.cov_Rot0*self.Id3  # roll, pitch, and yaw uncertainty
        P[3:6, 3:6] = self.cov_v0*self.Id3  # full 3D velocity uncertainty
        if not self.init_yaw_uncertainty:
            P[2, 2] = 0
        if not self.init_vz_uncertainty:
            P[5, 5] = 0
        P[9:12, 9:12] = self.cov_b_omega0*self.Id3
        P[12:15, 12:15] = self.cov_b_acc0*self.Id3
        P[15:18, 15:18] = self.cov_Rot_c_i0*self.Id3
        P[18:21, 18:21] = self.cov_t_c_i0*self.Id3
        if self.game_rv_input:
            P[:3, :3] = 0
            P[9:12, 9:12] = 0
        return P

    def init_saved_state(self, dt, N, ang0):
        Rot = np.zeros((N, 3, 3))
        v = np.zeros((N, 3))
        p = np.zeros((N, 3))
        b_omega = np.zeros((N, 3))
        b_acc = np.zeros((N, 3))
        Rot_c_i = np.zeros((N, 3, 3))
        t_c_i = np.zeros((N, 3))
        Rot_c_i[0] = np.eye(3)
        return Rot, v, p, b_omega, b_acc, Rot_c_i, t_c_i

    def propagate(self, Rot_prev, v_prev, p_prev, b_omega_prev, b_acc_prev, Rot_c_i_prev,
                  t_c_i_prev, P_prev, u, dt):
        acc = Rot_prev.dot(u[3:6] - b_acc_prev) + self.g
        v = v_prev + acc * dt
        p = p_prev + v_prev*dt + 1/2 * acc * dt**2
        omega = u[:3] - b_omega_prev
        Rot = Rot_prev.dot(self.so3exp(omega * dt))
        b_omega = b_omega_prev
        b_acc = b_acc_prev
        Rot_c_i = Rot_c_i_prev
        t_c_i = t_c_i_prev
        P = self.propagate_cov(P_prev, Rot_prev, v_prev, p_prev, b_omega_prev,
                               b_acc_prev, u, dt)
        return Rot, v, p, b_omega, b_acc, Rot_c_i, t_c_i, P

    def propagate_cov(self, P_prev, Rot_prev, v_prev, p_prev, b_omega_prev,
                      b_acc_prev, u, dt):
        F = np.zeros((self.P_dim, self.P_dim))
        G = np.zeros((self.P_dim, self.Q_dim))
        v_skew_rot = self.skew(v_prev).dot(Rot_prev)
        p_skew_rot = self.skew(p_prev).dot(Rot_prev)

        F[3:6, :3] = self.skew(self.g)
        F[6:9, 3:6] = self.Id3
        G[3:6, 3:6] = Rot_prev
        F[3:6, 12:15] = -Rot_prev
        G[:3, :3] = Rot_prev
        G[3:6, :3] = v_skew_rot
        G[6:9, :3] = p_skew_rot
        F[:3, 9:12] = -Rot_prev
        F[3:6, 9:12] = -v_skew_rot
        F[6:9, 9:12] = -p_skew_rot
        G[9:15, 6:12] = self.Id6
        G[15:18, 12:15] = self.Id3
        G[18:21, 15:18] = self.Id3

        F = F * dt
        G = G * dt
        F_square = F.dot(F)
        F_cube = F_square.dot(F)
        Phi = self.IdP + F + 1/2*F_square + 1/6*F_cube
        P = Phi.dot(P_prev + G.dot(self.Q).dot(G.T)).dot(Phi.T)
        if self.game_rv_input:
            sigma_a = np.linalg.norm(self.g) * np.deg2rad(self.game_rv_input_std_deg)
            P[3:6, 3:6] += (sigma_a * dt) ** 2 * self.Id3
        return P

    def level_update(self, Rot, v, p, b_omega, b_acc, Rot_c_i, t_c_i, P):
        """Roll and pitch of the car frame Rot.Rot_c_i are zero (the car stands on a near-level road).
        Errors: Rot_true = exp(xi_R) Rot and Rot_c_i_true = exp(xi_c) Rot_c_i, so the car-frame tilt
        error is xi_R + Rot xi_c. Yaw is not observed."""
        Rot_body = Rot.dot(Rot_c_i)
        dR = self.from_rpy(0.0, 0.0, self.to_rpy(Rot_body)[2]).dot(Rot_body.T)
        r = 0.5 * np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0]])
        H = np.zeros((2, self.P_dim))
        H[:, :2] = self.Id2
        H[:, 15:18] = Rot[:2]
        R = (np.deg2rad(self.level_std_deg) ** 2) * self.Id2
        return self.state_and_cov_update(Rot, v, p, b_omega, b_acc, Rot_c_i, t_c_i, P, H, r, R)

    def update(self, Rot, v, p, b_omega, b_acc, Rot_c_i, t_c_i, P, u, i, measurement_cov, zupt=False):
        # orientation of body frame
        Rot_body = Rot.dot(Rot_c_i)
        # velocity in imu frame
        v_imu = Rot.T.dot(v)
        # velocity in body frame
        v_body = Rot_c_i.T.dot(v_imu)
        # velocity in body frame in the vehicle axis
        v_body += self.skew(t_c_i).dot(u[:3] - b_omega)
        Omega = self.skew(u[:3] - b_omega)

        # Jacobian w.r.t. car frame
        H_v_imu = Rot_c_i.T.dot(self.skew(v_imu))
        H_t_c_i = -self.skew(t_c_i)

        if zupt:
            # Full velocity is zero. Replaces the lateral/vertical constraint for this sample.
            H = np.zeros((3, self.P_dim))
            H[:, 3:6] = Rot_body.T
            H[:, 15:18] = H_v_imu
            H[:, 9:12] = H_t_c_i
            H[:, 18:21] = -Omega
            r = -v_body
            R = self.zupt_cov * self.Id3
        else:
            H = np.zeros((2, self.P_dim))
            H[:, 3:6] = Rot_body.T[1:]
            H[:, 15:18] = H_v_imu[1:]
            H[:, 9:12] = H_t_c_i[1:]
            H[:, 18:21] = -Omega[1:]
            r = - v_body[1:]
            R = np.diag(measurement_cov)
        if self.no_reverse and not self.no_reverse_outside and not zupt and \
                self._nr_direction * v_body[0] < 0:
            H, r, R = self.no_reverse_rows(H, r, R, Rot_body, H_v_imu, H_t_c_i, Omega, v_body, i)
        if self._ang_meas is not None and i % self.game_rv_every == 0:
            H, r, R = self.game_rv_rows(Rot, i, H, r, R)
        if self.zupt_gate_chi2 is not None and zupt:
            S = H.dot(P).dot(H.T) + R
            if float(r.dot(np.linalg.solve(S, r))) / len(r) > self.zupt_gate_chi2:
                self.n_zupt_gated += 1
                if self.no_reverse:
                    self.no_reverse_step(Rot, v, Rot_c_i, zupt, i)
                return Rot, v, p, b_omega, b_acc, Rot_c_i, t_c_i, P
        if self.zaru_std is not None and zupt:
            H_w = np.zeros((3, self.P_dim))
            H_w[:, 9:12] = self.Id3
            H = np.vstack([H, H_w])
            r = np.concatenate([r, u[:3] - b_omega])
            R = scipy.linalg.block_diag(R, self.zaru_std ** 2 * self.Id3)
        Rot_up, v_up, p_up, b_omega_up, b_acc_up, Rot_c_i_up, t_c_i_up, P_up = \
            self.state_and_cov_update(Rot, v, p, b_omega, b_acc, Rot_c_i, t_c_i, P, H, r, R)

        if self.no_reverse:
            self.no_reverse_step(Rot_up, v_up, Rot_c_i_up, zupt, i)

        return Rot_up, v_up, p_up, b_omega_up, b_acc_up, Rot_c_i_up, t_c_i_up, P_up

    def no_reverse_rows(self, H, r, R, Rot_body, H_v_imu, H_t_c_i, Omega, v_body, i):
        """Append body-x speed = 0 (the forward row of ZUPT) when the speed has the wrong sign."""
        if i < len(self.nr_clamp):
            self.nr_clamp[i] = True
        H_x = np.zeros((1, self.P_dim))
        H_x[0, 3:6] = Rot_body.T[0]
        H_x[0, 15:18] = H_v_imu[0]
        H_x[0, 9:12] = H_t_c_i[0]
        H_x[0, 18:21] = -Omega[0]
        H = np.vstack([H, H_x])
        r = np.concatenate([r, [-v_body[0]]])
        R = scipy.linalg.block_diag(R, [[self.no_reverse_cov]])
        return H, r, R

    def game_rv_rows(self, Rot, i, H, r, R):
        """Append game_rv roll/pitch rows. Error is left (nav frame): Rot_true = exp(xi_R) Rot,
        so tilt is xi_R[0:2]. The measured attitude takes the filter's yaw so yaw is not observed."""
        roll, pitch = self._ang_meas[i, 0], self._ang_meas[i, 1]
        yaw = self.to_rpy(Rot)[2]
        dR = self.from_rpy(roll, pitch, yaw).dot(Rot.T)
        xi = 0.5 * np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]])
        if self.game_rv_gap_deg is not None and np.rad2deg(np.linalg.norm(xi[:2])) < self.game_rv_gap_deg:
            return H, r, R
        H_att = np.zeros((2, self.P_dim))
        H_att[:, :2] = self.Id2
        H = np.vstack([H, H_att])
        r = np.concatenate([r, xi[:2]])
        R = scipy.linalg.block_diag(R, (np.deg2rad(self.game_rv_std_deg) ** 2) * self.Id2)
        return H, r, R

    @staticmethod
    def state_and_cov_update(Rot, v, p, b_omega, b_acc, Rot_c_i, t_c_i, P, H, r, R):
        S = H.dot(P).dot(H.T) + R
        K = (np.linalg.solve(S, P.dot(H.T).T)).T
        dx = K.dot(r)

        dR, dxi = NUMPYIEKF.sen3exp(dx[:9])
        dv = dxi[:, 0]
        dp = dxi[:, 1]
        Rot_up = dR.dot(Rot)
        v_up = dR.dot(v) + dv
        p_up = dR.dot(p) + dp

        b_omega_up = b_omega + dx[9:12]
        b_acc_up = b_acc + dx[12:15]

        dR = NUMPYIEKF.so3exp(dx[15:18])
        Rot_c_i_up = dR.dot(Rot_c_i)
        t_c_i_up = t_c_i + dx[18:21]

        I_KH = NUMPYIEKF.IdP - K.dot(H)
        P_up = I_KH.dot(P).dot(I_KH.T) + K.dot(R).dot(K.T)
        P_up = (P_up + P_up.T)/2
        return Rot_up, v_up, p_up, b_omega_up, b_acc_up, Rot_c_i_up, t_c_i_up, P_up

    def no_reverse_step(self, Rot, v, Rot_c_i, zupt, i):
        """Track the travel direction and the stops that release it. Unless no_reverse_outside,
        the constraint itself is applied in the Kalman update by no_reverse_rows."""
        if zupt:
            if self._nr_direction != 0 and i < len(self.nr_clear):
                self.nr_clear[i] = 2
            self._nr_direction = 0
            self._nr_pending_sign = 0
            self._nr_pending_n = 0
            self._nr_slow_n = 0
            return
        if i < len(self.nr_dir):
            self.nr_dir[i] = self._nr_direction
        x_body = Rot.dot(Rot_c_i)[:, 0]
        v_fwd = float(x_body.dot(v))
        if self.no_reverse_outside and self._nr_direction != 0 and self._nr_direction * v_fwd < 0:
            if i < len(self.nr_clamp):
                self.nr_clamp[i] = True
            v -= x_body * v_fwd
            v_fwd = 0.0
        if abs(v_fwd) < self.no_reverse_stop_speed:
            self._nr_slow_n += 1
            if self.no_reverse_slow_release and self._nr_slow_n >= self._nr_stop_n and \
                    self._nr_direction != 0:
                if i < len(self.nr_clear):
                    self.nr_clear[i] = 1
                self._nr_direction = 0
        else:
            self._nr_slow_n = 0
        if self._nr_direction == 0:
            s = int(np.sign(v_fwd)) if abs(v_fwd) > self.no_reverse_lock_speed else 0
            if s != 0 and s == self._nr_pending_sign:
                self._nr_pending_n += 1
                if self._nr_pending_n >= self._nr_lock_n:
                    self._nr_direction = s
                    self._nr_pending_sign = 0
                    self._nr_pending_n = 0
            else:
                self._nr_pending_sign = s
                self._nr_pending_n = 1 if s != 0 else 0

    def output_only_reverse(self, t, Rot, v, p, Rot_c_i):
        """Reverse rule applied to the output only: same state machine, no feedback into the filter."""
        zupt = self.zupt_mask if self.zupt_mask is not None else np.zeros(len(t), dtype=bool)
        n = len(t)
        self.no_reverse_outside = True
        self.nr_clamp = np.zeros(n, dtype=bool)
        self.nr_clear = np.zeros(n, dtype=np.int8)
        self.nr_dir = np.zeros(n, dtype=np.int8)
        self._nr_direction = self._nr_pending_sign = self._nr_pending_n = self._nr_slow_n = 0
        v_out = v.copy()
        for i in range(n):
            self.no_reverse_step(Rot[i], v_out[i], Rot_c_i[i], bool(zupt[i]), i)
        dt = np.diff(t, prepend=t[0])
        p_out = p + np.cumsum((v_out - v) * dt[:, None], axis=0)
        return v_out, p_out

    @staticmethod
    def skew(x):
        X = np.array([[0, -x[2], x[1]],
                      [x[2], 0, -x[0]],
                      [-x[1], x[0], 0]])
        return X

    @staticmethod
    def rot_from_2_vectors(v1, v2):
        v1 = v1/np.linalg.norm(v1)
        v2 = v2/np.linalg.norm(v2)
        v = np.cross(v1, v2)
        cosang = np.dot(v1, v2)
        sinang = np.linalg.norm(v)
        Rot = NUMPYIEKF.Id3 + NUMPYIEKF.skew(v) + \
              NUMPYIEKF.skew(v).dot(NUMPYIEKF.skew(v))*(1-cosang)/(sinang**2)
        Rot = NUMPYIEKF.normalize_rot(Rot)
        return Rot

    @staticmethod
    def sen3exp(xi):
        phi = xi[:3]

        angle = np.linalg.norm(phi)

        # Near |phi|==0, use first order Taylor expansion
        if np.abs(angle) < 1e-8:
            skew_phi = np.array([[0, -phi[2], phi[1]],
                        [phi[2], 0, -phi[0]],
                        [-phi[1], phi[0], 0]])
            J = NUMPYIEKF.Id3 + 0.5 * skew_phi
            Rot = NUMPYIEKF.Id3 + skew_phi
        else:
            axis = phi / angle
            skew_axis = np.array([[0, -axis[2], axis[1]],
                        [axis[2], 0, -axis[0]],
                        [-axis[1], axis[0], 0]])
            s = np.sin(angle)
            c = np.cos(angle)
            J = (s / angle) * NUMPYIEKF.Id3 \
                   + (1 - s / angle) * np.outer(axis, axis) + ((1 - c) / angle) * skew_axis
            Rot = c * NUMPYIEKF.Id3 + (1 - c) * np.outer(axis, axis) + s * skew_axis

        x = J.dot(xi[3:].reshape(-1, 3).T)
        return Rot, x

    @staticmethod
    def so3exp(phi):
        angle = np.linalg.norm(phi)

        # Near phi==0, use first order Taylor expansion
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

        return c * NUMPYIEKF.Id3 + (1 - c) * np.outer(axis, axis) + s * skew_axis

    @staticmethod
    def so3left_jacobian(phi):
        """

        :param phi:
        :return:
        """

        angle = np.linalg.norm(phi)

        # Near |phi|==0, use first order Taylor expansion
        if np.abs(angle) < 1e-8:
            skew_phi = np.array([[0, -phi[2], phi[1]],
                      [phi[2], 0, -phi[0]],
                      [-phi[1], phi[0], 0]])
            return NUMPYIEKF.Id3 + 0.5 * skew_phi

        axis = phi / angle
        skew_axis = np.array([[0, -axis[2], axis[1]],
                      [axis[2], 0, -axis[0]],
                      [-axis[1], axis[0], 0]])
        s = np.sin(angle)
        c = np.cos(angle)

        return (s / angle) * NUMPYIEKF.Id3 \
               + (1 - s / angle) * np.outer(axis, axis) + ((1 - c) / angle) * skew_axis

    @staticmethod
    def normalize_rot(Rot):

        # The SVD is commonly written as a = U S V.H.
        # The v returned by this function is V.H and u = U.
        U, _, V = np.linalg.svd(Rot, full_matrices=False)

        S = np.eye(3)
        S[2, 2] = np.linalg.det(U) * np.linalg.det(V)
        return U.dot(S).dot(V)

    @staticmethod
    def from_rpy(roll, pitch, yaw):
        return NUMPYIEKF.rotz(yaw).dot(NUMPYIEKF.roty(pitch).dot(NUMPYIEKF.rotx(roll)))

    @staticmethod
    def rotx(t):
        c = np.cos(t)
        s = np.sin(t)
        return np.array([[1,  0,  0],
                         [0,  c, -s],
                         [0,  s,  c]])

    @staticmethod
    def roty(t):
        c = np.cos(t)
        s = np.sin(t)
        return np.array([[c,  0,  s],
                         [0,  1,  0],
                         [-s, 0,  c]])

    @staticmethod
    def rotz(t):
        c = np.cos(t)
        s = np.sin(t)
        return np.array([[c, -s,  0],
                         [s,  c,  0],
                         [0,  0,  1]])

    @staticmethod
    def to_rpy(Rot):
        pitch = np.arctan2(-Rot[2, 0], np.sqrt(Rot[0, 0]**2 + Rot[1, 0]**2))

        if np.isclose(pitch, np.pi / 2.):
            yaw = 0.
            roll = np.arctan2(Rot[0, 1], Rot[1, 1])
        elif np.isclose(pitch, -np.pi / 2.):
            yaw = 0.
            roll = -np.arctan2(Rot[0, 1], Rot[1, 1])
        else:
            sec_pitch = 1. / np.cos(pitch)
            yaw = np.arctan2(Rot[1, 0] * sec_pitch,
                             Rot[0, 0] * sec_pitch)
            roll = np.arctan2(Rot[2, 1] * sec_pitch,
                              Rot[2, 2] * sec_pitch)
        return roll, pitch, yaw

    def set_learned_covariance(self, torch_iekf):
        torch_iekf.set_Q()
        self.Q = torch_iekf.Q.cpu().detach().numpy()

        beta = torch_iekf.initprocesscov_net.init_cov(torch_iekf)\
            .detach().cpu().numpy()

        self.cov_Rot0 *= beta[0]
        self.cov_v0 *= beta[1]
        self.cov_b_omega0 *= beta[2]
        self.cov_b_acc0 *= beta[3]
        self.cov_Rot_c_i0 *= beta[4]
        self.cov_t_c_i0 *= beta[5]
