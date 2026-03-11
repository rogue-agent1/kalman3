#!/usr/bin/env python3
"""Extended Kalman Filter — nonlinear state estimation.

Implements both standard (linear) and extended (nonlinear) Kalman filters.
Applications: GPS tracking, robotics SLAM, sensor fusion, spacecraft navigation.

Usage: python kalman3.py [--test]
"""

import sys, math, random

class Matrix:
    """Minimal matrix class for Kalman operations."""
    def __init__(self, data):
        if isinstance(data, list) and isinstance(data[0], list):
            self.data = [row[:] for row in data]
        else:
            self.data = data
        self.rows = len(self.data)
        self.cols = len(self.data[0])

    @staticmethod
    def identity(n):
        return Matrix([[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)])

    @staticmethod
    def zeros(r, c):
        return Matrix([[0.0] * c for _ in range(r)])

    def __add__(self, other):
        return Matrix([[self.data[i][j] + other.data[i][j] for j in range(self.cols)] for i in range(self.rows)])

    def __sub__(self, other):
        return Matrix([[self.data[i][j] - other.data[i][j] for j in range(self.cols)] for i in range(self.rows)])

    def __mul__(self, other):
        if isinstance(other, (int, float)):
            return Matrix([[self.data[i][j] * other for j in range(self.cols)] for i in range(self.rows)])
        r = [[0.0] * other.cols for _ in range(self.rows)]
        for i in range(self.rows):
            for j in range(other.cols):
                s = 0.0
                for k in range(self.cols):
                    s += self.data[i][k] * other.data[k][j]
                r[i][j] = s
        return Matrix(r)

    def T(self):
        return Matrix([[self.data[j][i] for j in range(self.rows)] for i in range(self.cols)])

    def inv(self):
        n = self.rows
        aug = [self.data[i][:] + [1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
        for col in range(n):
            pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
            aug[col], aug[pivot] = aug[pivot], aug[col]
            d = aug[col][col]
            if abs(d) < 1e-15:
                raise ValueError("Singular matrix")
            for k in range(2 * n):
                aug[col][k] /= d
            for row in range(n):
                if row != col:
                    f = aug[row][col]
                    for k in range(2 * n):
                        aug[row][k] -= f * aug[col][k]
        return Matrix([aug[i][n:] for i in range(n)])

    def __repr__(self):
        return f"Matrix({self.data})"


class KalmanFilter:
    """Standard linear Kalman filter."""
    def __init__(self, F, H, Q, R, x0, P0):
        self.F = F  # state transition
        self.H = H  # observation model
        self.Q = Q  # process noise covariance
        self.R = R  # measurement noise covariance
        self.x = x0  # state estimate
        self.P = P0  # error covariance

    def predict(self, u=None, B=None):
        self.x = self.F * self.x
        if u is not None and B is not None:
            self.x = self.x + B * u
        self.P = self.F * self.P * self.F.T() + self.Q

    def update(self, z):
        y = z - self.H * self.x  # innovation
        S = self.H * self.P * self.H.T() + self.R  # innovation covariance
        K = self.P * self.H.T() * S.inv()  # Kalman gain
        self.x = self.x + K * y
        I = Matrix.identity(self.x.rows)
        self.P = (I - K * self.H) * self.P


class ExtendedKalmanFilter:
    """Extended Kalman filter for nonlinear systems."""
    def __init__(self, f, h, F_jac, H_jac, Q, R, x0, P0):
        self.f = f        # nonlinear state transition function
        self.h = h        # nonlinear observation function
        self.F_jac = F_jac  # Jacobian of f
        self.H_jac = H_jac  # Jacobian of h
        self.Q = Q
        self.R = R
        self.x = x0
        self.P = P0

    def predict(self):
        F = self.F_jac(self.x)
        self.x = self.f(self.x)
        self.P = F * self.P * F.T() + self.Q

    def update(self, z):
        H = self.H_jac(self.x)
        y = z - self.h(self.x)
        S = H * self.P * H.T() + self.R
        K = self.P * H.T() * S.inv()
        self.x = self.x + K * y
        I = Matrix.identity(self.x.rows)
        self.P = (I - K * H) * self.P


# --- Tests ---

def test_linear_1d():
    """1D constant velocity tracking."""
    dt = 1.0
    F = Matrix([[1, dt], [0, 1]])
    H = Matrix([[1, 0]])
    Q = Matrix([[0.1, 0], [0, 0.1]])
    R = Matrix([[1.0]])
    x0 = Matrix([[0], [1]])  # pos=0, vel=1
    P0 = Matrix.identity(2) * 10

    kf = KalmanFilter(F, H, Q, R, x0, P0)
    random.seed(42)
    true_pos = 0.0
    true_vel = 1.0
    for t in range(20):
        true_pos += true_vel * dt
        z = Matrix([[true_pos + random.gauss(0, 1)]])
        kf.predict()
        kf.update(z)

    est_pos = kf.x.data[0][0]
    assert abs(est_pos - true_pos) < 2.0, f"Position error too large: {abs(est_pos - true_pos)}"

def test_linear_convergence():
    """Filter should reduce uncertainty over time."""
    dt = 1.0
    F = Matrix([[1, dt], [0, 1]])
    H = Matrix([[1, 0]])
    Q = Matrix([[0.01, 0], [0, 0.01]])
    R = Matrix([[1.0]])
    x0 = Matrix([[0], [0]])
    P0 = Matrix.identity(2) * 100

    kf = KalmanFilter(F, H, Q, R, x0, P0)
    initial_trace = kf.P.data[0][0] + kf.P.data[1][1]
    for t in range(50):
        kf.predict()
        kf.update(Matrix([[float(t)]]))
    final_trace = kf.P.data[0][0] + kf.P.data[1][1]
    assert final_trace < initial_trace * 0.1, "Covariance should decrease"

def test_ekf_nonlinear():
    """EKF tracking object in polar coordinates."""
    # State: [x, y, vx, vy], observation: [range, bearing]
    dt = 0.1

    def f(x):
        return Matrix([
            [x.data[0][0] + x.data[2][0] * dt],
            [x.data[1][0] + x.data[3][0] * dt],
            [x.data[2][0]],
            [x.data[3][0]],
        ])

    def h(x):
        px, py = x.data[0][0], x.data[1][0]
        r = math.sqrt(px**2 + py**2)
        theta = math.atan2(py, px)
        return Matrix([[r], [theta]])

    def F_jac(x):
        return Matrix([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ])

    def H_jac(x):
        px, py = x.data[0][0], x.data[1][0]
        r = math.sqrt(px**2 + py**2) + 1e-10
        return Matrix([
            [px/r, py/r, 0, 0],
            [-py/(r**2), px/(r**2), 0, 0],
        ])

    Q = Matrix.identity(4) * 0.01
    R = Matrix([[0.1, 0], [0, 0.01]])
    x0 = Matrix([[10], [0], [1], [1]])
    P0 = Matrix.identity(4) * 5

    ekf = ExtendedKalmanFilter(f, h, F_jac, H_jac, Q, R, x0, P0)
    random.seed(123)

    # Simulate true trajectory
    true_x, true_y = 10.0, 0.0
    vx, vy = 1.0, 1.0
    for t in range(30):
        true_x += vx * dt
        true_y += vy * dt
        r = math.sqrt(true_x**2 + true_y**2) + random.gauss(0, 0.3)
        theta = math.atan2(true_y, true_x) + random.gauss(0, 0.05)
        ekf.predict()
        ekf.update(Matrix([[r], [theta]]))

    est_x = ekf.x.data[0][0]
    est_y = ekf.x.data[1][0]
    err = math.sqrt((est_x - true_x)**2 + (est_y - true_y)**2)
    assert err < 3.0, f"EKF position error too large: {err}"

def test_matrix_ops():
    A = Matrix([[1, 2], [3, 4]])
    I = Matrix.identity(2)
    assert (A * I).data == A.data
    inv = A.inv()
    prod = A * inv
    for i in range(2):
        for j in range(2):
            expected = 1.0 if i == j else 0.0
            assert abs(prod.data[i][j] - expected) < 1e-9

if __name__ == "__main__":
    if "--test" in sys.argv or len(sys.argv) == 1:
        test_matrix_ops()
        test_linear_1d()
        test_linear_convergence()
        test_ekf_nonlinear()
        print("All tests passed!")
