"""Extended Kalman filter for the robot's planar pose [x, y, theta].

Prediction: wheel odometry, body-frame velocities (vx forward, vy left, wz CCW)
    x' = x + (cos(th) vx - sin(th) vy) dt
    y' = y + (sin(th) vx + cos(th) vy) dt
    th' = th + wz dt
with velocity noise that grows with speed (wheel slip).

Correction: overhead tag pose z = [x, y, theta] (measurement matrix = identity).

Delayed measurements: a camera frame is ~50-100 ms old when its pose arrives. The
filter keeps a short history of states and odometry inputs; a measurement is applied
at its own timestamp and the odometry received since is replayed on top. Without this
the estimate would lag 2-3 cm behind a robot moving at 0.3 m/s.

Outliers: a measurement whose Mahalanobis distance exceeds the 99.9% chi-square bound
(3 dof) is rejected, unless several in a row are, which means the filter itself is off.
"""
import collections

import numpy as np

GATE_CHI2 = 16.27            # chi-square, 3 dof, 99.9 %
MAX_REJECTS_IN_ROW = 5       # after this many, accept again (re-sync)


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class PoseEKF:
    def __init__(self, sigma_v=0.01, sigma_w=0.02, slip=0.10, odom_scale_v=1.0, odom_scale_w=1.0,
                 history_s=1.5):
        """sigma_v [m/s], sigma_w [rad/s]: odometry noise at rest, per sqrt(second);
        slip: extra noise as a fraction of speed; odom_scale_*: correction factors."""
        self.sigma_v, self.sigma_w, self.slip = sigma_v, sigma_w, slip
        self.scale_v, self.scale_w = odom_scale_v, odom_scale_w
        self.history_s = history_s
        self.x = self.P = self.t = None
        self.u = np.zeros(3)                      # last odometry input
        self.hist = collections.deque()           # (t, x, P, u): state after applying u up to t
        self.rejected_in_row = 0
        self.stats = {"updates": 0, "rejected": 0, "too_old": 0}

    @property
    def initialized(self):
        return self.x is not None

    # -- model --------------------------------------------------------------------
    def _predict(self, x, P, u, dt):
        if dt <= 0:
            return x, P
        vx, vy, wz = u[0] * self.scale_v, u[1] * self.scale_v, u[2] * self.scale_w
        c, s = np.cos(x[2]), np.sin(x[2])
        x_new = np.array([x[0] + (c * vx - s * vy) * dt, x[1] + (s * vx + c * vy) * dt, wrap(x[2] + wz * dt)])
        F = np.array([[1, 0, (-s * vx - c * vy) * dt], [0, 1, (c * vx - s * vy) * dt], [0, 0, 1]])
        G = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        speed = np.hypot(vx, vy)
        Qu = np.diag([(self.sigma_v + self.slip * speed) ** 2] * 2 + [(self.sigma_w + self.slip * abs(wz)) ** 2])
        return x_new, F @ P @ F.T + G @ Qu @ G.T * dt

    def _update(self, x, P, z, R, force=False):
        y = np.asarray(z, float) - x
        y[2] = wrap(y[2])
        S = P + R
        d2 = float(y @ np.linalg.solve(S, y))
        if d2 > GATE_CHI2 and not force:
            return x, P, False
        K = P @ np.linalg.inv(S)
        x = x + K @ y
        x[2] = wrap(x[2])
        I_KH = np.eye(3) - K
        return x, I_KH @ P @ I_KH.T + K @ R @ K.T, True      # Joseph form: stays symmetric

    # -- inputs -------------------------------------------------------------------
    def add_odometry(self, t, vx, vy, wz):
        """Velocities measured at time t; they are applied from the previous step to t."""
        self.u = np.array([vx, vy, wz], float)
        if not self.initialized:
            return
        if t <= self.t:
            return
        self.x, self.P = self._predict(self.x, self.P, self.u, t - self.t)
        self.t = t
        self.hist.append((t, self.x.copy(), self.P.copy(), self.u.copy()))
        while self.hist and self.hist[0][0] < t - self.history_s:
            self.hist.popleft()

    def add_measurement(self, t, z, R):
        """Tag pose z = [x, y, theta] observed at time t. Returns True if it was used."""
        z = np.asarray(z, float)
        if not self.initialized:
            self.x, self.P, self.t = z.copy(), np.array(R, float).copy(), t
            self.hist.append((t, self.x.copy(), self.P.copy(), self.u.copy()))
            return True

        if t >= self.t:                         # newest data: predict up to it, then correct
            x, P = self._predict(self.x, self.P, self.u, t - self.t)
            replay = []
        else:                                   # delayed: go back to the state just before t
            before = [h for h in self.hist if h[0] <= t]
            if not before:
                self.stats["too_old"] += 1
                return False
            t0, x0, P0, _ = before[-1]
            later = [h for h in self.hist if h[0] > t]
            x, P = self._predict(x0, P0, later[0][3], t - t0)
            replay = later

        x, P, ok = self._update(x, P, z, R, force=self.rejected_in_row >= MAX_REJECTS_IN_ROW)
        if not ok:
            self.rejected_in_row += 1
            self.stats["rejected"] += 1
            return False
        self.rejected_in_row = 0
        self.stats["updates"] += 1

        # re-apply the odometry received after t, rebuilding the history
        while self.hist and self.hist[-1][0] > t:
            self.hist.pop()
        self.hist.append((t, x.copy(), P.copy(), replay[0][3] if replay else self.u.copy()))
        t_cur = t
        for t_i, _, _, u_i in replay:
            x, P = self._predict(x, P, u_i, t_i - t_cur)
            t_cur = t_i
            self.hist.append((t_i, x.copy(), P.copy(), u_i))
        if t_cur > self.t:                       # measurement newer than all odometry
            self.t = t_cur
        else:
            x, P = self._predict(x, P, self.u, self.t - t_cur) if t_cur < self.t else (x, P)
        self.x, self.P = x, P
        return True
