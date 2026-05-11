"""
Юніт-тести для навігаційних фільтрів та симулятора IMU.

Запуск:  python -m pytest nav_inertial/tests/ -v
"""

import sys
from pathlib import Path

import numpy as np
import pytest

# Додаємо батьківський каталог у sys.path для імпорту модулів
sys.path.insert(0, str(Path(__file__).parent.parent))

from filters import (
    BaseFilter,
    ComplementaryFilter,
    MadgwickFilter,
    ExtendedKalmanFilter,
)
from imu_simulator import IMUSimulator, trajectory_static, trajectory_sinusoidal
from visualization import compute_metrics


# ──────────────────────────────────────────────────────────────────────
# Кватерніон ↔ Ейлер round-trip
# ──────────────────────────────────────────────────────────────────────

def _euler_to_quat_zyx(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Перетворення кутів Ейлера (ZYX) у кватерніон [w, x, y, z]."""
    cr, sr = np.cos(roll / 2),  np.sin(roll / 2)
    cp, sp = np.cos(pitch / 2), np.sin(pitch / 2)
    cy, sy = np.cos(yaw / 2),   np.sin(yaw / 2)
    return np.array([
        cr*cp*cy + sr*sp*sy,
        sr*cp*cy - cr*sp*sy,
        cr*sp*cy + sr*cp*sy,
        cr*cp*sy - sr*sp*cy,
    ])


@pytest.mark.parametrize("roll,pitch,yaw", [
    (0.0, 0.0, 0.0),
    (0.3, 0.0, 0.0),
    (0.0, 0.4, 0.0),
    (0.0, 0.0, 0.5),
    (0.2, -0.3, 0.6),
    (-0.4, 0.1, -0.7),
])
def test_quaternion_euler_roundtrip(roll, pitch, yaw):
    """Перевірка: q → Ейлер → q дає вихідний кватерніон (з точністю до знаку)."""
    q_in = _euler_to_quat_zyx(roll, pitch, yaw)
    euler = ExtendedKalmanFilter._quat_to_euler(q_in)
    assert abs(euler[0] - roll)  < 1e-10
    assert abs(euler[1] - pitch) < 1e-10
    assert abs(euler[2] - yaw)   < 1e-10


# ──────────────────────────────────────────────────────────────────────
# Симулятор IMU: відтворюваність та шумова модель
# ──────────────────────────────────────────────────────────────────────

def test_simulator_reproducibility():
    """Два запуски з однаковим seed мають давати ідентичні дані."""
    imu1 = IMUSimulator(dt=0.01, seed=42)
    imu2 = IMUSimulator(dt=0.01, seed=42)
    roll, pitch, yaw = trajectory_static(n_steps=500)
    d1 = imu1.generate(roll, pitch, yaw)
    d2 = imu2.generate(roll, pitch, yaw)
    np.testing.assert_array_equal(d1['accel_meas'], d2['accel_meas'])
    np.testing.assert_array_equal(d1['gyro_meas'],  d2['gyro_meas'])


def test_simulator_state_reset_between_runs():
    """Повторний виклик generate() на одному екземплярі має давати ті ж дані."""
    imu = IMUSimulator(dt=0.01, seed=123)
    roll, pitch, yaw = trajectory_static(n_steps=300)
    d1 = imu.generate(roll, pitch, yaw)
    d2 = imu.generate(roll, pitch, yaw)
    np.testing.assert_array_equal(d1['gyro_meas'], d2['gyro_meas'])
    np.testing.assert_array_equal(d1['accel_meas'], d2['accel_meas'])


def test_simulator_static_noise_level():
    """У статичному сценарії std шуму гіроскопа має бути близьким до σ_g."""
    imu = IMUSimulator(dt=0.01, gyro_noise_std=0.005, seed=7)
    roll, pitch, yaw = trajectory_static(n_steps=3000)
    data = imu.generate(roll, pitch, yaw)
    # Віднімаємо bias drift (центруємо)
    centered = data['gyro_meas'] - data['gyro_bias']
    measured_std = centered.std(axis=0).mean()
    # Допуск ±25% відносно теоретичного значення
    assert 0.005 * 0.75 < measured_std < 0.005 * 1.25


def test_simulator_simulate_alias():
    """Метод simulate(euler_angles) має повертати ті ж дані, що й generate()."""
    imu1 = IMUSimulator(dt=0.01, seed=42)
    imu2 = IMUSimulator(dt=0.01, seed=42)
    roll, pitch, yaw = trajectory_sinusoidal(n_steps=500, dt=0.01)
    euler = np.column_stack([roll, pitch, yaw])
    accel, gyro = imu1.simulate(euler)
    data = imu2.generate(roll, pitch, yaw)
    np.testing.assert_array_equal(accel, data['accel_meas'])
    np.testing.assert_array_equal(gyro,  data['gyro_meas'])


# ──────────────────────────────────────────────────────────────────────
# BaseFilter — наслідування
# ──────────────────────────────────────────────────────────────────────

def test_all_filters_inherit_basefilter():
    """Усі три фільтри мають наслідувати BaseFilter."""
    assert issubclass(ComplementaryFilter, BaseFilter)
    assert issubclass(MadgwickFilter, BaseFilter)
    assert issubclass(ExtendedKalmanFilter, BaseFilter)


# ──────────────────────────────────────────────────────────────────────
# Статичний нахил: збіжність до правильного кута
# ──────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("roll_deg,pitch_deg", [
    (0.0, 0.0),
    (15.0, 0.0),
    (0.0, 10.0),
    (-20.0, 5.0),
])
def test_madgwick_static_tilt_converges(roll_deg, pitch_deg):
    """Маджвік на ідеальному статичному нахилі має сходитись до істинного кута."""
    roll_t  = np.deg2rad(roll_deg)
    pitch_t = np.deg2rad(pitch_deg)
    g = 9.81
    # Ідеальні (без шуму) показники акселерометра
    R = IMUSimulator._euler_to_rot(roll_t, pitch_t, 0.0)
    a = R.T @ np.array([0.0, 0.0, g])
    accel_seq = np.tile(a, (500, 1))
    gyro_seq  = np.zeros((500, 3))

    mf = MadgwickFilter(beta=0.5, dt=0.01)  # підвищене β для швидкої збіжності
    out = mf.run(accel_seq, gyro_seq)
    final = out[-1]
    assert abs(final[0] - roll_t)  < np.deg2rad(2.0)
    assert abs(final[1] - pitch_t) < np.deg2rad(2.0)


@pytest.mark.parametrize("roll_deg,pitch_deg", [
    (0.0, 0.0),
    (10.0, 5.0),
    (-15.0, -8.0),
])
def test_cf_static_tilt_converges(roll_deg, pitch_deg):
    """Комплементарний фільтр на статичному нахилі має давати правильний кут."""
    roll_t  = np.deg2rad(roll_deg)
    pitch_t = np.deg2rad(pitch_deg)
    g = 9.81
    R = IMUSimulator._euler_to_rot(roll_t, pitch_t, 0.0)
    a = R.T @ np.array([0.0, 0.0, g])
    accel_seq = np.tile(a, (200, 1))
    gyro_seq  = np.zeros((200, 3))

    cf = ComplementaryFilter(alpha=0.95, dt=0.01)
    out = cf.run(accel_seq, gyro_seq)
    final = out[-1]
    assert abs(final[0] - roll_t)  < np.deg2rad(0.5)
    assert abs(final[1] - pitch_t) < np.deg2rad(0.5)


def test_ekf_static_orientation():
    """EKF на статичному горизонті повинен давати кути близько до 0."""
    g = 9.81
    accel_seq = np.tile([0.0, 0.0, g], (500, 1))
    gyro_seq  = np.zeros((500, 3))

    ekf = ExtendedKalmanFilter(dt=0.01)
    out = ekf.run(accel_seq, gyro_seq)
    final = out[-1]
    assert abs(final[0]) < np.deg2rad(0.5)
    assert abs(final[1]) < np.deg2rad(0.5)


# ──────────────────────────────────────────────────────────────────────
# EKF: спостережуваність bias
# ──────────────────────────────────────────────────────────────────────

def test_ekf_bias_observability():
    """
    EKF має активно оцінювати bias через розширений вектор стану.
    Перевірка: bias-оцінка значно змінюється від нуля при роботі фільтра.
    """
    dt = 0.01
    N = 3000
    imu = IMUSimulator(dt=dt, seed=42)
    roll, pitch, yaw = trajectory_sinusoidal(n_steps=N, dt=dt)
    data = imu.generate(roll, pitch, yaw)

    ekf = ExtendedKalmanFilter(dt=dt)
    _, bias_hist = ekf.run_with_bias(data['accel_meas'], data['gyro_meas'])
    # Початкова оцінка bias = 0; за 30 с фільтр має зрушити її від нуля
    final_bias_norm = np.linalg.norm(bias_hist[-1])
    assert final_bias_norm > 1e-4, "EKF не оновлює оцінку bias"
    # Знак та порядок мають бути в межах одного σ_b ≈ 0,003 рад/с
    assert final_bias_norm < 0.05, "Оцінка bias невиправдано велика"


def test_ekf_bz_unobservable_K_row_zero():
    """
    Документує фундаментальну неспостережуваність bias_z з акселерометра:
    K[6, :] завжди занулене → b_z не оновлюється від вимірювань.
    """
    dt = 0.01
    N = 200
    g = 9.81
    accel_seq = np.tile([0.0, 0.0, g], (N, 1))
    gyro_seq  = np.zeros((N, 3))
    rng = np.random.default_rng(0)
    accel_seq += rng.normal(0, 0.05, (N, 3))
    gyro_seq  += rng.normal(0, 0.005, (N, 3))

    ekf = ExtendedKalmanFilter(dt=dt)
    ekf.reset()
    initial_bz = ekf.x[6]
    for i in range(N):
        ekf.update(accel_seq[i], gyro_seq[i])
    final_bz = ekf.x[6]
    # B_z не повинно змінюватися від акселерометричних вимірювань
    assert abs(final_bz - initial_bz) < 1e-9, (
        f"b_z має бути фіксованим (K[6,:]=0): "
        f"{initial_bz:.6e} → {final_bz:.6e}"
    )


def test_ekf_bz_noise_default_dampens_drift():
    """
    Перевірка: за замовчуванням bias_noise_z = bias_noise * 0.01,
    що зменшує дрейф рискання у статичному режимі.
    """
    ekf = ExtendedKalmanFilter(dt=0.01)
    # bias_noise за замовчуванням = 1e-5, bias_noise_z автоматично = 1e-7
    assert ekf.Q[6, 6] < ekf.Q[5, 5], (
        "Q[6,6] (bias_z) має бути меншою за Q[5,5] для зменшення дрейфу yaw"
    )


def test_ekf_covariance_positive_definite():
    """Матриця P має лишатися додатно визначеною впродовж усього прогону."""
    dt = 0.01
    N = 1000
    g = 9.81
    accel_seq = np.tile([0.0, 0.0, g], (N, 1))
    gyro_seq  = np.zeros((N, 3))
    rng = np.random.default_rng(0)
    accel_seq += rng.normal(0, 0.05, (N, 3))

    ekf = ExtendedKalmanFilter(dt=dt)
    ekf.reset()
    for i in range(N):
        ekf.update(accel_seq[i], gyro_seq[i])
        eigvals = np.linalg.eigvalsh(ekf.P)
        assert eigvals.min() > -1e-9, f"P втратила PD на кроці {i}"


# ──────────────────────────────────────────────────────────────────────
# Метрики
# ──────────────────────────────────────────────────────────────────────

def test_compute_metrics_zero_error():
    """Нульова похибка → RMSE = MAE = MaxErr = 0."""
    euler = np.zeros((100, 3))
    m = compute_metrics(euler, euler.copy())
    assert all(v == 0 for v in m['rmse'])
    assert all(v == 0 for v in m['mae'])
    assert all(v == 0 for v in m['maxerr'])


def test_compute_metrics_known_values():
    """Перевірка обчислення на синтетичних даних (похибка 1° по roll)."""
    euler_true = np.zeros((100, 3))
    err_rad = np.deg2rad(1.0)
    euler_est = euler_true.copy()
    euler_est[:, 0] = err_rad
    m = compute_metrics(euler_true, euler_est)
    assert abs(m['rmse'][0] - 1.0) < 1e-6
    assert abs(m['mae'][0]  - 1.0) < 1e-6
    assert abs(m['maxerr'][0] - 1.0) < 1e-6


# ──────────────────────────────────────────────────────────────────────
# API: copy/reference
# ──────────────────────────────────────────────────────────────────────

def test_ekf_quaternion_returns_copy():
    """Зміна повернутого quaternion не має ламати внутрішній стан EKF."""
    ekf = ExtendedKalmanFilter()
    q1 = ekf.quaternion
    q1[0] = 999.0
    q2 = ekf.quaternion
    assert q2[0] != 999.0


def test_ekf_gyro_bias_returns_copy():
    """Зміна повернутого bias не має ламати стан EKF."""
    ekf = ExtendedKalmanFilter()
    b1 = ekf.gyro_bias_estimate
    b1[0] = 999.0
    b2 = ekf.gyro_bias_estimate
    assert b2[0] != 999.0
