"""
Симулятор інерційного вимірювального пристрою (IMU).

Генерує показання акселерометра та гіроскопа для заданої
еталонної траєкторії з реалістичними шумовими моделями MEMS-сенсорів.
"""

import numpy as np


class IMUSimulator:
    """
    Симулює показання тривісного акселерометра і гіроскопа.

    Модель шуму:
        accel  : білий гауссівський шум σ_a  + ненульове зміщення (bias)
        gyro   : білий гауссівський шум σ_g  + дрейф bias (випадкове блукання)

    Параметри відповідають типовим MEMS-сенсорам класу MPU-6050.
    """

    def __init__(
        self,
        dt: float = 0.01,
        gyro_noise_std: float = 0.005,       # рад/с  (σ гіроскопа)
        accel_noise_std: float = 0.05,       # м/с²   (σ акселерометра)
        gyro_bias_std: float = 0.001,        # рад/с  (σ дрейфу bias гіроскопа)
        accel_bias: np.ndarray | None = None,
        gyro_bias_init: np.ndarray | None = None,
        g: float = 9.81,
        seed: int | None = 42,
    ):
        self.dt = dt
        self.gyro_noise_std = gyro_noise_std
        self.accel_noise_std = accel_noise_std
        self.gyro_bias_drift_std = gyro_bias_std * np.sqrt(dt)
        self.g = g

        self._seed = seed
        rng = np.random.default_rng(seed)
        self._rng = rng

        self.accel_bias = accel_bias if accel_bias is not None else rng.normal(0, 0.02, 3)
        self.gyro_bias = gyro_bias_init if gyro_bias_init is not None else rng.normal(0, 0.003, 3)
        # Зберігаємо початковий стан для відтворюваності між викликами generate()
        self._initial_accel_bias = self.accel_bias.copy()
        self._initial_gyro_bias  = self.gyro_bias.copy()

    # ------------------------------------------------------------------
    # Внутрішні утиліти
    # ------------------------------------------------------------------

    @staticmethod
    def _euler_to_rot(roll: float, pitch: float, yaw: float) -> np.ndarray:
        """ZYX-конвенція: R = Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
        cr, sr = np.cos(roll),  np.sin(roll)
        cp, sp = np.cos(pitch), np.sin(pitch)
        cy, sy = np.cos(yaw),   np.sin(yaw)

        return np.array([
            [cy*cp,  cy*sp*sr - sy*cr,  cy*sp*cr + sy*sr],
            [sy*cp,  sy*sp*sr + cy*cr,  sy*sp*cr - cy*sr],
            [-sp,    cp*sr,              cp*cr            ],
        ])

    # ------------------------------------------------------------------
    # Публічний інтерфейс
    # ------------------------------------------------------------------

    def generate(
        self,
        roll_profile: np.ndarray,
        pitch_profile: np.ndarray,
        yaw_profile: np.ndarray,
    ) -> dict:
        """
        Генерує послідовність показань IMU за профілями кутів (рад).

        Аргументи:
            roll_profile  : масив кутів крену  (N,)
            pitch_profile : масив кутів тангажу (N,)
            yaw_profile   : масив кутів рискання (N,)

        Повертає словник з ключами:
            'time'         : (N,)   вектор часу, с
            'accel_meas'   : (N, 3) виміряне прискорення, м/с²
            'gyro_meas'    : (N, 3) виміряна кутова швидкість, рад/с
            'euler_true'   : (N, 3) еталонні кути [roll, pitch, yaw], рад
            'gyro_true'    : (N, 3) справжня кутова швидкість (без шуму), рад/с
            'gyro_bias'    : (N, 3) реальний дрейф bias гіроскопа, рад/с
        """
        N = len(roll_profile)
        time = np.arange(N) * self.dt

        # Скидання стану для відтворюваності повторних запусків
        self._rng = np.random.default_rng(self._seed)
        self.accel_bias = self._initial_accel_bias.copy()
        self.gyro_bias  = self._initial_gyro_bias.copy()

        accel_meas = np.zeros((N, 3))
        gyro_meas  = np.zeros((N, 3))
        gyro_true  = np.zeros((N, 3))
        gyro_bias_hist = np.zeros((N, 3))

        gravity_nav = np.array([0.0, 0.0, self.g])  # вектор g у навігаційній СК

        for i in range(N):
            roll  = roll_profile[i]
            pitch = pitch_profile[i]
            yaw   = yaw_profile[i]

            R = self._euler_to_rot(roll, pitch, yaw)

            # Справжня кутова швидкість — похідна кутів Ейлера (кінцеві різниці).
            # На i=0 застосовуємо forward difference, далі — backward difference.
            if i == 0 and N > 1:
                d_roll  = (roll_profile[1]  - roll_profile[0])  / self.dt
                d_pitch = (pitch_profile[1] - pitch_profile[0]) / self.dt
                d_yaw   = (yaw_profile[1]   - yaw_profile[0])   / self.dt
            elif i == 0:
                d_roll, d_pitch, d_yaw = 0.0, 0.0, 0.0
            else:
                d_roll  = (roll_profile[i]  - roll_profile[i - 1])  / self.dt
                d_pitch = (pitch_profile[i] - pitch_profile[i - 1]) / self.dt
                d_yaw   = (yaw_profile[i]   - yaw_profile[i - 1])   / self.dt

            # Перетворення похідних Ейлера → кутова швидкість у тілесній СК
            sr, cr = np.sin(roll), np.cos(roll)
            sp, cp = np.sin(pitch), np.cos(pitch)
            W = np.array([
                [1,    0,   -sp     ],
                [0,    cr,   cp*sr  ],
                [0,   -sr,   cp*cr  ],
            ])
            omega_true = W @ np.array([d_roll, d_pitch, d_yaw])
            gyro_true[i] = omega_true

            # Дрейф bias (випадкове блукання)
            self.gyro_bias += self._rng.normal(0, self.gyro_bias_drift_std, 3)
            gyro_bias_hist[i] = self.gyro_bias.copy()

            # Виміряна кутова швидкість = справжня + bias + шум
            gyro_meas[i] = (
                omega_true
                + self.gyro_bias
                + self._rng.normal(0, self.gyro_noise_std, 3)
            )

            # Акселерометр вимірює реакцію на гравітацію в тілесній СК (+g вгору)
            accel_true = R.T @ gravity_nav
            accel_meas[i] = (
                accel_true
                + self.accel_bias
                + self._rng.normal(0, self.accel_noise_std, 3)
            )

        euler_true = np.column_stack([roll_profile, pitch_profile, yaw_profile])

        return {
            'time':        time,
            'accel_meas':  accel_meas,
            'gyro_meas':   gyro_meas,
            'euler_true':  euler_true,
            'gyro_true':   gyro_true,
            'gyro_bias':   gyro_bias_hist,
        }

    def simulate(
        self,
        euler_angles: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Зручний alias до generate() — приймає (N, 3) масив кутів Ейлера
        [roll, pitch, yaw] і повертає лише вимірювання сенсорів.

        Аргументи:
            euler_angles : (N, 3) — масив кутів [roll, pitch, yaw], рад

        Повертає:
            (accel_meas, gyro_meas) : кортеж масивів форми (N, 3) кожен
        """
        euler_angles = np.asarray(euler_angles)
        if euler_angles.ndim != 2 or euler_angles.shape[1] != 3:
            raise ValueError("euler_angles повинен мати форму (N, 3)")
        data = self.generate(
            euler_angles[:, 0], euler_angles[:, 1], euler_angles[:, 2],
        )
        return data['accel_meas'], data['gyro_meas']


# ------------------------------------------------------------------
# Генератори траєкторій
# ------------------------------------------------------------------

def trajectory_static(n_steps: int = 1000, dt: float = 0.01) -> tuple:
    """Статичне положення: усі кути = 0. Параметр dt ігнорується."""
    del dt  # уніфікована сигнатура з іншими генераторами
    return (
        np.zeros(n_steps),
        np.zeros(n_steps),
        np.zeros(n_steps),
    )


def trajectory_sinusoidal(n_steps: int = 2000, dt: float = 0.01) -> tuple:
    """
    Плавний синусоїдальний рух:
        крен    0..30° (0.5 Гц)
        тангаж  0..20° (0.3 Гц)
        рискання 0..45° (0.1 Гц)
    """
    t = np.arange(n_steps) * dt
    roll  = np.deg2rad(30) * np.sin(2 * np.pi * 0.5 * t)
    pitch = np.deg2rad(20) * np.sin(2 * np.pi * 0.3 * t)
    yaw   = np.deg2rad(45) * np.sin(2 * np.pi * 0.1 * t)
    return roll, pitch, yaw


def trajectory_step(n_steps: int = 2000, dt: float = 0.01) -> tuple:
    """
    Ступінчаста траєкторія: кут різко змінюється кожні 5 секунд.
    Перевіряє відгук фільтрів на швидкі зміни орієнтації.
    """
    t = np.arange(n_steps) * dt
    roll  = np.deg2rad(20) * np.sign(np.sin(2 * np.pi * 0.2 * t))
    pitch = np.deg2rad(15) * np.sign(np.sin(2 * np.pi * 0.1 * t))
    yaw   = np.deg2rad(30) * (t / t[-1])  # рівномірне наростання
    return roll, pitch, yaw


def trajectory_robot_turn(n_steps: int = 3000, dt: float = 0.01) -> tuple:
    """
    Типовий рух колісного робота: рух прямо → поворот → рух прямо.
    Крен та тангаж — малі коливання (нерівна підлога), рискання — чіткий поворот.

    Фази рискання:
        t < 5 с   : прямо,  yaw = 0°
        5–8 с     : поворот yaw 0° → 90° (рівномірно)
        t > 8 с   : прямо,  yaw = 90°
    """
    t     = np.arange(n_steps) * dt
    roll  = np.deg2rad(2) * np.sin(2 * np.pi * 1.5 * t)
    pitch = np.deg2rad(3) * np.sin(2 * np.pi * 1.0 * t + 0.5)

    # Рискання — три фази через np.piecewise (без Python-циклу)
    yaw = np.piecewise(
        t,
        [t < 5.0,  (t >= 5.0) & (t < 8.0),  t >= 8.0],
        [0.0,      lambda s: np.deg2rad(90) * (s - 5.0) / 3.0,  np.deg2rad(90)],
    )
    return roll, pitch, yaw
