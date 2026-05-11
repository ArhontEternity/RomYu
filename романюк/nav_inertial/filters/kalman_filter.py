"""
Розширений фільтр Калмана (EKF) для оцінювання орієнтації.

Вектор стану:  x = [q0, q1, q2, q3, bx, by, bz]^T  (розмір 7)
  q = [q0, q1, q2, q3] — кватерніон орієнтації (w, x, y, z)
  b = [bx, by, bz]     — bias (зміщення) гіроскопа, рад/с

Модель процесу (нелінійна):
  q̇ = 0.5 * Ω(ω - b) * q      (де ω — показання гіроскопа)
  ḃ = 0                         (постійний bias + шум процесу)

Модель вимірювань (акселерометр):
  h(x) = R(q)^T * [0, 0, g]   (проєкція гравітації у тілесну СК)
  де R(q) — матриця обертання з кватерніона

Лінеаризація здійснюється аналітично через Якобіан F = ∂f/∂x та H = ∂h/∂x.
"""

import numpy as np

from .base import BaseFilter


class ExtendedKalmanFilter(BaseFilter):
    """
    EKF для оцінювання орієнтації (крен, тангаж, рискання) і bias гіроскопа.

    Параметри:
        dt          : крок дискретизації, с
        gyro_noise  : σ² кутової швидкості (шум процесу гіроскопа), (рад/с)²
        bias_noise  : σ² дрейфу bias (шум процесу bias), (рад/с)²
        accel_noise : σ² акселерометра (шум вимірювань), (м/с²)²
        g           : прискорення вільного падіння, м/с²
    """

    def __init__(
        self,
        dt: float = 0.01,
        q_noise: float = 1e-4,
        bias_noise: float = 1e-5,
        bias_noise_z: float | None = None,
        accel_noise: float = 0.05,
        g: float = 9.81,
    ):
        super().__init__(dt=dt)
        self.g  = g

        # ── Початковий стан ─────────────────────────────────────────────
        self.x = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

        # Початкова коваріація: велика невпевненість у bias (0.1),
        # помірна у кватерніоні — це забезпечує ненульові позадіагональні
        # члени P вже з перших кроків і прискорює збіжність bias-оцінки.
        self.P = np.diag([0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])

        # ── Матриці шумів ──────────────────────────────────────────────
        # Bias по осі Z (yaw) є фундаментально неспостережуваним з
        # акселерометра, тому для нього використовуємо менший process noise,
        # щоб уникнути ганяння за шумом (yaw drift) у тривалих місіях.
        if bias_noise_z is None:
            bias_noise_z = bias_noise * 0.01
        self.bias_noise   = bias_noise
        self.bias_noise_z = bias_noise_z
        self.Q = np.diag([
            q_noise, q_noise, q_noise, q_noise,          # кватерніон
            bias_noise, bias_noise, bias_noise_z,         # drift bias (X,Y,Z)
        ])

        # Матриця шуму вимірювань R (3×3)
        self.R = np.eye(3) * accel_noise

    # ------------------------------------------------------------------
    # Математичні утиліти
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize_quat(q: np.ndarray) -> np.ndarray:
        n = np.linalg.norm(q[:4])
        q_norm = q.copy()
        if n > 1e-10:
            q_norm[:4] /= n
        return q_norm

    @staticmethod
    def _quat_to_rotation(q: np.ndarray) -> np.ndarray:
        """Матриця обертання R з кватерніона [w, x, y, z]."""
        w, x, y, z = q[:4]
        return np.array([
            [1 - 2*(y*y + z*z),  2*(x*y - w*z),      2*(x*z + w*y)    ],
            [2*(x*y + w*z),      1 - 2*(x*x + z*z),  2*(y*z - w*x)    ],
            [2*(x*z - w*y),      2*(y*z + w*x),      1 - 2*(x*x + y*y)],
        ])

    @staticmethod
    def _quat_to_euler(q: np.ndarray) -> np.ndarray:
        """ZYX-Ейлер [roll, pitch, yaw] з кватерніона [w, x, y, z]."""
        w, x, y, z = q[:4]
        roll  = np.arctan2(2*(w*x + y*z), 1 - 2*(x*x + y*y))
        pitch = np.arcsin(np.clip(2*(w*y - z*x), -1.0, 1.0))
        yaw   = np.arctan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))
        return np.array([roll, pitch, yaw])

    @staticmethod
    def _omega_matrix(omega: np.ndarray) -> np.ndarray:
        """
        Матриця Ω(ω) розміром 4×4 для кватерніонного множення:
        q̇ = 0.5 * Ω(ω) * q
        """
        wx, wy, wz = omega
        return np.array([
            [ 0,  -wx, -wy, -wz],
            [ wx,   0,  wz, -wy],
            [ wy, -wz,   0,  wx],
            [ wz,  wy, -wx,   0],
        ])

    # ------------------------------------------------------------------
    # Кроки EKF
    # ------------------------------------------------------------------

    def _predict(self, gyro_meas: np.ndarray, dt: float) -> None:
        """
        Крок прогнозування (prediction step).

        Нелінійна модель процесу:
            x̂ = f(x, u)  де u = gyro_meas
        Лінеаризація:
            F = ∂f/∂x  (Якобіан, розмір 7×7)
        Поширення коваріації:
            P = F @ P @ F^T + Q
        """
        q = self.x[:4]
        b = self.x[4:]

        # Скоригована кутова швидкість (виміряна - bias)
        omega = gyro_meas - b

        # ── Нелінійне оновлення стану ───────────────────────────────────
        Omega = self._omega_matrix(omega)
        q_dot = 0.5 * Omega @ q
        q_new = q + q_dot * dt
        q_new /= np.linalg.norm(q_new)  # нормалізація
        self.x[:4] = q_new
        # bias залишається незмінним (ḃ = 0)

        # ── Якобіан F = ∂f/∂x ──────────────────────────────────────────
        F = np.eye(7)

        # ∂q_new/∂q ≈ I + 0.5 * Ω(ω) * dt
        F[:4, :4] = np.eye(4) + 0.5 * Omega * dt

        # ∂q_new/∂b = ∂q̇/∂b * dt
        # Ω(ω) залежить від ω = gyro - b, тому ∂q̇/∂b = -∂q̇/∂ω.
        # Матриця dqdot_db уже містить мінус від ω → b:
        #   q̇_w = 0.5 * (-wx*qx - wy*qy - wz*qz)   → ∂/∂b = 0.5*[ qx,  qy,  qz]
        #   q̇_x = 0.5 * ( wx*qw + wz*qy - wy*qz)   → ∂/∂b = 0.5*[-qw,  qz, -qy]
        #   q̇_y = 0.5 * ( wy*qw - wz*qx + wx*qz)   → ∂/∂b = 0.5*[-qz, -qw,  qx]
        #   q̇_z = 0.5 * ( wz*qw + wy*qx - wx*qy)   → ∂/∂b = 0.5*[ qy, -qx, -qw]
        qw, qx, qy, qz = q
        dqdot_db = 0.5 * np.array([
            [ qx,  qy,  qz],
            [-qw,  qz, -qy],
            [-qz, -qw,  qx],
            [ qy, -qx, -qw],
        ])
        F[:4, 4:] = dqdot_db * dt  # знак уже врахований у dqdot_db

        # ── Поширення коваріації ─────────────────────────────────────────
        self.P = F @ self.P @ F.T + self.Q

    def _update(self, accel_meas: np.ndarray) -> None:
        """
        Крок оновлення (update step) за показаннями акселерометра.

        Модель вимірювань: h(x) = R(q)^T * [0, 0, g]
        Якобіан:          H = ∂h/∂x  (розмір 3×7)
        Посилення Калмана: K = P @ H^T @ (H @ P @ H^T + R)^{-1}
        Оновлення стану:  x = x + K * (z - h(x))
        Оновлення P:      P = (I - K @ H) @ P
        """
        q = self.x[:4]
        R_mat = self._quat_to_rotation(q)

        # Очікуване вимірювання: проєкція g у тілесну СК
        g_nav = np.array([0.0, 0.0, self.g])
        h = R_mat.T @ g_nav

        # ── Якобіан H = ∂h/∂x (3×7) ─────────────────────────────────────
        # h = R(q)^T * [0,0,g]: h_x=2g(qx*qz-qw*qy), h_y=2g(qy*qz+qw*qx), h_z=g(1-2qx²-2qy²)
        g = self.g
        qw, qx, qy, qz = q
        dh_dq = 2 * np.array([
            [-g*qy,  g*qz, -g*qw,  g*qx],   # ∂h_x/∂[qw,qx,qy,qz]
            [ g*qx,  g*qw,  g*qz,  g*qy],   # ∂h_y
            [    0, -2*g*qx, -2*g*qy,  0],   # ∂h_z
        ])

        H = np.zeros((3, 7))
        H[:, :4] = dh_dq
        # ∂h/∂b = 0 (bias гіроскопа не впливає на акселерометр)

        # ── Калманівське посилення ──────────────────────────────────────
        S = H @ self.P @ H.T + self.R
        K = self.P @ H.T @ np.linalg.inv(S)

        # Bias по осі Z (yaw bias) є фундаментально неспостережуваним з
        # акселерометра: проекція гравітації на тілесні осі не залежить від ψ.
        # Без явної заборони чисельні крос-кореляції в P можуть призвести до
        # хибного оновлення b_z через малі градієнти вимірювань, що накопичує
        # суттєвий drift рискання. Тому занулюємо рядок K[6, :].
        K[6, :] = 0.0

        # ── Нев'язка вимірювань ─────────────────────────────────────────
        # Нормалізуємо вимірювання до одиничного вектора для порівняння
        a_norm = np.linalg.norm(accel_meas)
        if a_norm < 1e-10:
            return  # пропускаємо якщо немає сигналу
        z = accel_meas / a_norm * self.g  # масштаб до g
        innov = z - h

        # ── Оновлення стану та коваріації ──────────────────────────────
        self.x = self.x + K @ innov
        self.x = self._normalize_quat(self.x)

        # Форма Joseph: P = (I − K·H)·P·(I − K·H)^T + K·R·K^T
        # Гарантує симетрію та додатну визначеність P при будь-яких K.
        I = np.eye(7)
        IKH = I - K @ H
        self.P = IKH @ self.P @ IKH.T + K @ self.R @ K.T
        # Симетризація для чисельної стабільності
        self.P = 0.5 * (self.P + self.P.T)
        # Страховка від втрати додатної визначеності внаслідок похибок f64
        eigvals = np.linalg.eigvalsh(self.P)
        min_ev = float(eigvals.min())
        if min_ev < 1e-12:
            self.P += (1e-9 - min_ev) * np.eye(7)

    # ------------------------------------------------------------------
    # Публічний інтерфейс
    # ------------------------------------------------------------------

    def reset(self) -> None:
        self.x = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        self.P = np.diag([0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])

    def update(
        self,
        accel: np.ndarray,
        gyro: np.ndarray,
        dt: float | None = None,
    ) -> np.ndarray:
        """
        Один крок EKF: прогноз → оновлення.

        Аргументи:
            accel : (3,) — прискорення, м/с²
            gyro  : (3,) — кутова швидкість, рад/с
            dt    : крок часу

        Повертає:
            (3,) — оцінка [roll, pitch, yaw] у радіанах
        """
        dt = dt if dt is not None else self.dt
        self._predict(gyro, dt)
        self._update(accel)
        return self._quat_to_euler(self.x[:4])

    def run_with_bias(
        self,
        accel_seq: np.ndarray,
        gyro_seq: np.ndarray,
        dt: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Обробка всієї послідовності з поверненням оцінки bias гіроскопа.

        Повертає:
            euler_est     : (N, 3) — оцінки [roll, pitch, yaw], рад
            bias_history  : (N, 3) — оцінка bias [bx, by, bz] на кожному кроці, рад/с
        """
        self.reset()
        N = len(accel_seq)
        euler_est    = np.zeros((N, 3))
        bias_history = np.zeros((N, 3))
        for i in range(N):
            euler_est[i]    = self.update(accel_seq[i], gyro_seq[i], dt)
            bias_history[i] = self.gyro_bias_estimate
        return euler_est, bias_history

    @property
    def euler(self) -> np.ndarray:
        return self._quat_to_euler(self.x[:4])

    @property
    def quaternion(self) -> np.ndarray:
        """Поточний кватерніон [qw, qx, qy, qz] (копія)."""
        return self.x[:4].copy()

    @property
    def gyro_bias_estimate(self) -> np.ndarray:
        """Поточна оцінка bias гіроскопа [bx, by, bz], рад/с."""
        return self.x[4:].copy()

    @property
    def covariance(self) -> np.ndarray:
        return self.P.copy()
