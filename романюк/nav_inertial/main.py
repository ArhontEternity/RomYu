"""


Реалізовані алгоритми:
  1. Комплементарний фільтр (Complementary Filter)
  2. Алгоритм Маджвіка    (Madgwick Filter)
  3. Розширений фільтр Калмана (Extended Kalman Filter, EKF)

Запуск:
  python main.py [--scenario <назва>] [--save] [--no-plot]

Сценарії траєкторій:
  sinusoidal  — плавний синусоїдальний рух  (за замовчуванням)
  step        — різкі ступінчасті зміни кутів
  robot_turn  — реалістичний рух колісного робота (прямо → поворот → прямо)
  static      — статичне положення (лише шуми сенсорів)
"""

import argparse
import sys
import time as _time
from pathlib import Path

# Force UTF-8 console output on Windows (cp1251 default cannot encode Ukrainian)
if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except (AttributeError, Exception):
        pass

import numpy as np
import matplotlib
import matplotlib.pyplot as plt

from imu_simulator import (
    IMUSimulator,
    trajectory_sinusoidal,
    trajectory_step,
    trajectory_robot_turn,
    trajectory_static,
)
from filters import ComplementaryFilter, MadgwickFilter, ExtendedKalmanFilter
from visualization import (
    plot_euler_comparison,
    plot_errors,
    plot_metrics_bar,
    plot_ekf_bias,
    compute_metrics,
    print_metrics_table,
    LABELS,
)


from config import DT, N_STEPS, SEED, FILTER_CONFIGS, SCENARIOS, DEFAULT_SCENARIO

TRAJECTORIES = {
    'sinusoidal': trajectory_sinusoidal,
    'step':       trajectory_step,
    'robot_turn': trajectory_robot_turn,
    'static':     trajectory_static,
}


# ──────────────────────────────────────────────────────────────────────
# Запуск одного сценарію
# ──────────────────────────────────────────────────────────────────────

def run_scenario(
    scenario: str,
    save: bool = False,
    dt: float = DT,
    n_steps: int = N_STEPS,
    filter_configs: dict = None,
) -> None:
    if filter_configs is None:
        filter_configs = FILTER_CONFIGS
    print(f"\n{'='*65}")
    print(f"  Сценарій: {scenario.upper()}")
    print(f"{'='*65}")

    # ── 1. Генерація траєкторії ────────────────────────────────────
    traj_fn = TRAJECTORIES[scenario]
    roll_true, pitch_true, yaw_true = traj_fn(n_steps=n_steps, dt=dt)

    # ── 2. Симуляція IMU ────────────────────────────────────────────
    print("  Симуляція IMU...")
    imu = IMUSimulator(dt=dt, seed=SEED)
    data = imu.generate(roll_true, pitch_true, yaw_true)

    time        = data['time']
    accel_meas  = data['accel_meas']
    gyro_meas   = data['gyro_meas']
    euler_true  = data['euler_true']
    gyro_bias   = data['gyro_bias']

    # ── 3. Запуск фільтрів ──────────────────────────────────────────
    results  : dict[str, np.ndarray] = {}
    runtimes : dict[str, float]      = {}

    def _run(label: str, filter_obj, accel: np.ndarray, gyro: np.ndarray):
        """Запускає фільтр, вимірює час, зберігає результат."""
        print(f"  {label:<26}", end='', flush=True)
        t0 = _time.perf_counter()
        out = filter_obj.run(accel, gyro)
        elapsed = _time.perf_counter() - t0
        print(f"готово ({elapsed * 1000:.1f} мс)")
        return out, elapsed

    cf = ComplementaryFilter(dt=dt, **filter_configs['complementary'])
    results['complementary'], runtimes['complementary'] = _run(
        "Комплементарний фільтр...", cf, accel_meas, gyro_meas)

    mf = MadgwickFilter(dt=dt, **filter_configs['madgwick'])
    results['madgwick'], runtimes['madgwick'] = _run(
        "Алгоритм Маджвіка...", mf, accel_meas, gyro_meas)

    ekf = ExtendedKalmanFilter(dt=dt, **filter_configs['ekf'])
    print("  EKF...                    ", end='', flush=True)
    t0 = _time.perf_counter()
    results['ekf'], bias_estimated = ekf.run_with_bias(accel_meas, gyro_meas)
    runtimes['ekf'] = _time.perf_counter() - t0
    print(f"готово ({runtimes['ekf'] * 1000:.1f} мс)")

    # ── 4. Метрики ─────────────────────────────────────────────────
    metrics = {}
    for key, est in results.items():
        metrics[key] = compute_metrics(euler_true, est)

    print_metrics_table(metrics)

    # Час виконання на один крок (мкс)
    print("  Час виконання (1 крок, мкс):")
    for key, rt in runtimes.items():
        us = rt / n_steps * 1e6
        print(f"    {LABELS.get(key, key):<22}: {us:7.2f} мкс")

    # ── 5. Візуалізація ─────────────────────────────────────────────
    save_dir = Path('results') / scenario if save else None
    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)

    def sp(name):
        return str(save_dir / name) if save else None

    plot_euler_comparison(
        time, euler_true, results,
        title=f"Порівняння алгоритмів оцінювання орієнтації — {scenario}",
        save_path=sp("euler_comparison.png"),
    )
    plot_errors(
        time, euler_true, results,
        title=f"Абсолютна похибка оцінювання — {scenario}",
        save_path=sp("errors.png"),
    )
    plot_metrics_bar(
        metrics,
        save_path=sp("metrics_bar.png"),
    )
    plot_ekf_bias(
        time, bias_estimated, gyro_bias,
        save_path=sp("ekf_bias.png"),
    )


# ──────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Дослідження алгоритмів інерційної навігації МРС",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        '--scenario', '-s',
        choices=list(TRAJECTORIES.keys()),
        default=DEFAULT_SCENARIO,
        help=f"Траєкторія симуляції (за замовчуванням: {DEFAULT_SCENARIO})",
    )
    parser.add_argument(
        '--all', '-a',
        action='store_true',
        help="Запустити всі сценарії послідовно",
    )
    parser.add_argument(
        '--save',
        action='store_true',
        help="Зберегти графіки у папку results/<scenario>/",
    )
    parser.add_argument(
        '--no-plot',
        action='store_true',
        help="Не відображати графіки (тільки метрики у консоль)",
    )
    # ── Тюнінг фільтрів (None → значення з config.py) ────────────────
    parser.add_argument('--alpha',       type=float, default=None,
                        help="alpha для комплементарного фільтру (типово 0.98)")
    parser.add_argument('--beta',        type=float, default=None,
                        help="beta для алгоритму Маджвіка (типово 0.033)")
    parser.add_argument('--q-noise',     type=float, default=None,
                        help="EKF process noise для кватерніона")
    parser.add_argument('--bias-noise',  type=float, default=None,
                        help="EKF process noise для bias (X, Y осі)")
    parser.add_argument('--bias-noise-z', type=float, default=None,
                        help="EKF process noise для bias_z (None → 0.01·bias_noise)")
    parser.add_argument('--accel-noise', type=float, default=None,
                        help="EKF measurement noise для акселерометра")
    parser.add_argument('--dt',          type=float, default=DT,
                        help=f"Крок дискретизації (за замовчуванням {DT} с)")
    parser.add_argument('--n-steps',     type=int,   default=N_STEPS,
                        help=f"Кількість кроків симуляції (за замовчуванням {N_STEPS})")
    return parser.parse_args()


def apply_cli_overrides(args):
    """Перевизначає FILTER_CONFIGS значеннями з CLI (якщо передано)."""
    cfg = {k: dict(v) for k, v in FILTER_CONFIGS.items()}  # глибока копія
    if args.alpha       is not None: cfg['complementary']['alpha']       = args.alpha
    if args.beta        is not None: cfg['madgwick']['beta']             = args.beta
    if args.q_noise     is not None: cfg['ekf']['q_noise']               = args.q_noise
    if args.bias_noise   is not None: cfg['ekf']['bias_noise']            = args.bias_noise
    if args.bias_noise_z is not None: cfg['ekf']['bias_noise_z']          = args.bias_noise_z
    if args.accel_noise  is not None: cfg['ekf']['accel_noise']           = args.accel_noise
    return cfg


def main() -> None:
    args = parse_args()

    if args.no_plot:
        matplotlib.use('Agg')

    filter_configs = apply_cli_overrides(args)
    scenarios = list(TRAJECTORIES.keys()) if args.all else [args.scenario]

    for sc in scenarios:
        run_scenario(
            sc, save=args.save,
            dt=args.dt, n_steps=args.n_steps,
            filter_configs=filter_configs,
        )

    if not args.no_plot:
        print("\n  Натисніть Enter або закрийте вікна для завершення...")
        plt.show()


if __name__ == '__main__':
    main()

