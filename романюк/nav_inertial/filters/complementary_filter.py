"""
Комплементарний фільтр для оцінювання орієнтації.

Ідея: гіроскоп точний у короткостроковій перспективі (немає drift-ефекту
на малих часових інтервалах), а акселерометр — у довгостроковій (не накопичує
похибку). Фільтр об'єднує обидва джерела через параметр α ∈ (0, 1):

    θ_est[k] = α * (θ_est[k-1] + ω_gyro * dt) + (1 - α) * θ_accel[k]

де α ≈ 0.98 надає 98% ваги гіроскопу і 2% акселерометру.

Оцінювання рискання (yaw) — лише за гіроскопом, оскільки
акселерометр не чутливий до обертання навколо осі g.
"""

import numpy as np

from .base import BaseFilter


class ComplementaryFilter(BaseFilter):
    """
    Комплементарний фільтр: крен (roll) і тангаж (pitch) — за
    гіроскопом + акселерометром, рискання (yaw) — тільки за гіроскопом.

    Параметри:
        alpha : вага гіроскопа, [0, 1]. Типово 0.95–0.99.
        dt    : крок дискретизації, с.
    """

    def __init__(self, alpha: float = 0.98, dt: float = 0.01):
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha має бути в (0, 1)")
        super().__init__(dt=dt)
        self.alpha = alpha

        self._roll  = 0.0
        self._pitch = 0.0
        self._yaw   = 0.0
        self._initialized = False

    # ------------------------------------------------------------------

    def reset(self) -> None:
        self._roll  = 0.0
        self._pitch = 0.0
        self._yaw   = 0.0
        self._initialized = False

    # ------------------------------------------------------------------

    def _accel_to_rp(self, ax: float, ay: float, az: float) -> tuple[float, float]:
        """
        Розрахунок крену та тангажу з показань акселерометра.

        Формули — класична тригонометрія для статичного рівновісного стану:
            roll  = atan2(ay, az)
            pitch = atan2(-ax, sqrt(ay² + az²))

        Захист від виродженого випадку, коли акселерометр повертає (0,0,0):
        у такому разі повертаємо попередні значення без оновлення.
        """
        if abs(ay) < 1e-10 and abs(az) < 1e-10 and abs(ax) < 1e-10:
            return self._roll, self._pitch
        roll  = np.arctan2(ay, az)
        pitch = np.arctan2(-ax, np.sqrt(ay**2 + az**2))
        return roll, pitch

    # ------------------------------------------------------------------

    def update(
        self,
        accel: np.ndarray,
        gyro: np.ndarray,
        dt: float | None = None,
    ) -> np.ndarray:
        """
        Один крок оновлення фільтра.

        Аргументи:
            accel : (3,) — прискорення [ax, ay, az], м/с²
            gyro  : (3,) — кутова швидкість [ωx, ωy, ωz], рад/с
            dt    : крок часу (якщо None — використовується self.dt)

        Повертає:
            (3,) — оцінка [roll, pitch, yaw] у радіанах
        """
        dt = dt if dt is not None else self.dt
        ax, ay, az = accel
        wx, wy, wz = gyro

        # Ініціалізація з акселерометра (перший крок)
        if not self._initialized:
            self._roll, self._pitch = self._accel_to_rp(ax, ay, az)
            self._yaw = 0.0
            self._initialized = True
            return np.array([self._roll, self._pitch, self._yaw])

        # ── Крок інтегрування гіроскопа (прогноз) ───────────────────────
        # Перетворення кутової швидкості тіла → похідні кутів Ейлера (W⁻¹):
        #   φ̇ = wx + wy·sin(φ)·tan(θ) + wz·cos(φ)·tan(θ)
        #   θ̇ = wy·cos(φ) − wz·sin(φ)
        #   ψ̇ = (wy·sin(φ) + wz·cos(φ)) / cos(θ)
        sr, cr = np.sin(self._roll), np.cos(self._roll)
        sp, cp = np.sin(self._pitch), np.cos(self._pitch)
        if abs(cp) > 1e-6:
            tp = sp / cp
            d_roll  = wx + wy * sr * tp + wz * cr * tp
            d_pitch = wy * cr - wz * sr
            d_yaw   = (wy * sr + wz * cr) / cp
        else:
            # сингулярність гімбального замка (θ = ±90°) — дегенерована СК
            d_roll, d_pitch, d_yaw = wx, wy * cr - wz * sr, 0.0

        roll_gyro  = self._roll  + d_roll  * dt
        pitch_gyro = self._pitch + d_pitch * dt
        yaw_gyro   = self._yaw   + d_yaw   * dt

        # ── Тангаж і крен із акселерометра (корекція) ───────────────────
        roll_accel, pitch_accel = self._accel_to_rp(ax, ay, az)

        # Злиття: комплементарний фільтр
        self._roll  = self.alpha * roll_gyro  + (1 - self.alpha) * roll_accel
        self._pitch = self.alpha * pitch_gyro + (1 - self.alpha) * pitch_accel
        self._yaw   = yaw_gyro  # рискання — тільки гіроскоп

        return np.array([self._roll, self._pitch, self._yaw])

    # ------------------------------------------------------------------

    @property
    def euler(self) -> np.ndarray:
        """Поточна оцінка [roll, pitch, yaw] у радіанах."""
        return np.array([self._roll, self._pitch, self._yaw])
