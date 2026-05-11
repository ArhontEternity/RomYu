"""
Алгоритм Маджвіка для оцінювання орієнтації.

Реалізація за: S.O.H. Madgwick, A.J.L. Harrison, R. Vaidyanathan,
"Estimation of IMU and MARG Orientation Using a Gradient Descent Algorithm",
IEEE ICORR, 2011.

Ключова ідея: мінімізація функціоналу f(q, a) = q* ⊗ g ⊗ q - â,
де â — нормалізоване вимірювання акселерометра, g = [0,0,1] у
навігаційній СК. Градієнт обчислюється аналітично (аналітичний
Якобіан), що робить алгоритм обчислювально легким.

Орієнтація представляється кватерніоном q = [w, x, y, z].
"""

import numpy as np

from .base import BaseFilter


class MadgwickFilter(BaseFilter):
    """
    Фільтр Маджвіка (лише IMU, без магнетометра).

    Параметри:
        beta  : коефіцієнт швидкості сходження алгоритму.
                Типово 0.01–0.1. Більший β → швидше слідує
                акселерометру, більше шуму; менший β → повільніше
                реагує на нахил, але плавніший.
        dt    : крок дискретизації, с.
    """

    def __init__(self, beta: float = 0.033, dt: float = 0.01):
        super().__init__(dt=dt)
        self.beta = beta
        self.q    = np.array([1.0, 0.0, 0.0, 0.0])  # w, x, y, z
        # Попередньо виділений буфер для матриці Якобіана (3×4)
        self._JT = np.zeros((3, 4))

    # ------------------------------------------------------------------
    # Утиліти для кватерніонної математики
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize(v: np.ndarray) -> np.ndarray:
        n = np.linalg.norm(v)
        return v / n if n > 1e-10 else v

    @staticmethod
    def _quat_product(p: np.ndarray, r: np.ndarray) -> np.ndarray:
        """Добуток кватерніонів p ⊗ r, де p,r = [w, x, y, z]."""
        pw, px, py, pz = p
        rw, rx, ry, rz = r
        return np.array([
            pw*rw - px*rx - py*ry - pz*rz,
            pw*rx + px*rw + py*rz - pz*ry,
            pw*ry - px*rz + py*rw + pz*rx,
            pw*rz + px*ry - py*rx + pz*rw,
        ])

    @staticmethod
    def _quat_to_euler(q: np.ndarray) -> np.ndarray:
        """
        Перетворення кватерніона [w, x, y, z] → кути Ейлера [roll, pitch, yaw]
        за ZYX-конвенцією.
        """
        w, x, y, z = q
        roll  = np.arctan2(2*(w*x + y*z), 1 - 2*(x*x + y*y))
        # обмеження аргументу arcsin до [-1, 1]
        sin_pitch = np.clip(2*(w*y - z*x), -1.0, 1.0)
        pitch = np.arcsin(sin_pitch)
        yaw   = np.arctan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))
        return np.array([roll, pitch, yaw])

    # ------------------------------------------------------------------
    # Основний алгоритм
    # ------------------------------------------------------------------

    def reset(self) -> None:
        self.q = np.array([1.0, 0.0, 0.0, 0.0])

    def update(
        self,
        accel: np.ndarray,
        gyro: np.ndarray,
        dt: float | None = None,
    ) -> np.ndarray:
        """
        Один крок алгоритму Маджвіка.

        Аргументи:
            accel : (3,) — прискорення [ax, ay, az], м/с²
            gyro  : (3,) — кутова швидкість [ωx, ωy, ωz], рад/с
            dt    : крок часу

        Повертає:
            (3,) — оцінка [roll, pitch, yaw] у радіанах
        """
        dt = dt if dt is not None else self.dt
        q = self.q
        qw, qx, qy, qz = q

        # ── Крок прогнозу: інтегрування кватерніона за гіроскопом ──────
        # q_dot = 0.5 * q ⊗ [0, ωx, ωy, ωz]
        wx, wy, wz = gyro
        q_gyro_dot = 0.5 * self._quat_product(q, np.array([0.0, wx, wy, wz]))

        # ── Крок корекції: градієнтний спуск за акселерометром ─────────
        a_norm = np.linalg.norm(accel)
        if a_norm > 1e-10:
            ax, ay, az = accel / a_norm  # нормалізоване вимірювання

            # Функціонал f(q, a) = q* ⊗ g ⊗ q - a (g = [0,0,1] у нав. СК)
            # Розкрита аналітична форма:
            f1 = 2*(qx*qz - qw*qy)         - ax
            f2 = 2*(qw*qx + qy*qz)         - ay
            f3 = 2*(0.5 - qx*qx - qy*qy)   - az

            # Заповнюємо попередньо виділений буфер JT (3×4) на місці
            JT = self._JT
            JT[0, 0] = -2*qy; JT[0, 1] =  2*qz; JT[0, 2] = -2*qw; JT[0, 3] =  2*qx
            JT[1, 0] =  2*qx; JT[1, 1] =  2*qw; JT[1, 2] =  2*qz; JT[1, 3] =  2*qy
            JT[2, 0] =     0; JT[2, 1] = -4*qx; JT[2, 2] = -4*qy; JT[2, 3] =     0
            grad = JT.T @ np.array([f1, f2, f3])
            grad = self._normalize(grad)

            # Загальна похідна: прогноз - β * градієнт
            q_dot = q_gyro_dot - self.beta * grad
        else:
            q_dot = q_gyro_dot

        # ── Інтегрування (метод Ейлера) ─────────────────────────────────
        q = q + q_dot * dt
        self.q = self._normalize(q)

        return self._quat_to_euler(self.q)

    # ------------------------------------------------------------------

    @property
    def quaternion(self) -> np.ndarray:
        """Поточний кватерніон [w, x, y, z]."""
        return self.q.copy()

    @property
    def euler(self) -> np.ndarray:
        """Поточна оцінка [roll, pitch, yaw] у радіанах."""
        return self._quat_to_euler(self.q)
