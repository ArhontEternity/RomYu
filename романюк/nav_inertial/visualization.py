"""
Візуалізація результатів навігаційних алгоритмів.
"""

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec


matplotlib.rcParams.update({
    'font.size': 10,
    'axes.titlesize': 11,
    'axes.labelsize': 10,
    'legend.fontsize': 9,
    'figure.dpi': 110,
})

ANGLE_NAMES = ['Крен (Roll)', 'Тангаж (Pitch)', 'Рискання (Yaw)']
COLORS = {
    'true':          ('#222222', '-',  2.0),
    'complementary': ('#2196F3', '--', 1.5),
    'madgwick':      ('#FF5722', '-',  1.5),
    'ekf':           ('#4CAF50', '-.',  1.5),
}
LABELS = {
    'true':          'Еталон',
    'complementary': 'Компл. фільтр',
    'madgwick':      'Маджвік',
    'ekf':           'EKF',
}


# ------------------------------------------------------------------

def plot_euler_comparison(
    time: np.ndarray,
    euler_true: np.ndarray,
    results: dict[str, np.ndarray],
    title: str = "Порівняння алгоритмів оцінювання орієнтації",
    save_path: str | None = None,
) -> plt.Figure:
    """
    Три графіки (крен/тангаж/рискання) з усіма алгоритмами на одному рисунку.

    Аргументи:
        time       : (N,) вектор часу, с
        euler_true : (N, 3) еталон [roll, pitch, yaw], рад
        results    : {'ekf': (N,3), 'madgwick': (N,3), 'complementary': (N,3)}
        title      : заголовок рисунка
        save_path  : шлях для збереження PNG (якщо None — не зберігати)
    """
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    fig.suptitle(title, fontsize=13, fontweight='bold')

    for i, (ax, name) in enumerate(zip(axes, ANGLE_NAMES)):
        col, ls, lw = COLORS['true']
        ax.plot(time, np.rad2deg(euler_true[:, i]),
                color=col, linestyle=ls, linewidth=lw, label=LABELS['true'], zorder=5)

        for key in ('complementary', 'madgwick', 'ekf'):
            if key in results:
                col, ls, lw = COLORS[key]
                ax.plot(time, np.rad2deg(results[key][:, i]),
                        color=col, linestyle=ls, linewidth=lw, label=LABELS[key])

        ax.set_ylabel(f'{name}, °')
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.35)
        ax.set_xlim(time[0], time[-1])

    axes[-1].set_xlabel('Час, с')
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Збережено: {save_path}")

    return fig


# ------------------------------------------------------------------

def plot_errors(
    time: np.ndarray,
    euler_true: np.ndarray,
    results: dict[str, np.ndarray],
    title: str = "Абсолютна похибка оцінювання",
    save_path: str | None = None,
) -> plt.Figure:
    """Три графіки абсолютних похибок для кожного кута."""
    fig, axes = plt.subplots(3, 1, figsize=(12, 7), sharex=True)
    fig.suptitle(title, fontsize=13, fontweight='bold')

    for i, (ax, name) in enumerate(zip(axes, ANGLE_NAMES)):
        for key in ('complementary', 'madgwick', 'ekf'):
            if key in results:
                err = np.abs(np.rad2deg(results[key][:, i] - euler_true[:, i]))
                col, ls, lw = COLORS[key]
                ax.plot(time, err, color=col, linestyle=ls, linewidth=lw,
                        label=LABELS[key])

        ax.set_ylabel(f'|Δ{name}|, °')
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.35)
        ax.set_xlim(time[0], time[-1])

    axes[-1].set_xlabel('Час, с')
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Збережено: {save_path}")

    return fig


# ------------------------------------------------------------------

def plot_metrics_bar(
    metrics: dict[str, dict],
    save_path: str | None = None,
) -> plt.Figure:
    """
    Гістограма метрик якості (RMSE, MAE, MaxErr) для кожного алгоритму.

    Аргумент metrics має структуру:
        {
          'ekf':           {'rmse': [...], 'mae': [...], 'maxerr': [...]},
          'madgwick':      {'rmse': [...], 'mae': [...], 'maxerr': [...]},
          'complementary': {'rmse': [...], 'mae': [...], 'maxerr': [...]},
        }
    де кожен список містить 3 числа (для roll/pitch/yaw) у градусах.
    """
    angle_labels = ['Roll', 'Pitch', 'Yaw']
    metric_keys  = ['rmse', 'mae', 'maxerr']
    metric_titles = ['RMSE (°)', 'MAE (°)', 'Макс. похибка (°)']

    algs = list(metrics.keys())
    n_alg = len(algs)
    x = np.arange(3)
    width = 0.8 / n_alg

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    fig.suptitle("Метрики якості алгоритмів навігації", fontsize=13, fontweight='bold')

    for ax, mk, mt in zip(axes, metric_keys, metric_titles):
        for j, alg in enumerate(algs):
            vals = metrics[alg].get(mk, [0, 0, 0])
            col = COLORS[alg][0]
            bars = ax.bar(x + j * width - 0.4 + width/2, vals, width,
                          label=LABELS.get(alg, alg), color=col, alpha=0.82)
            for bar, v in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
                        f'{v:.3f}', ha='center', va='bottom', fontsize=7.5)

        ax.set_xticks(x)
        ax.set_xticklabels(angle_labels)
        ax.set_title(mt)
        ax.legend(fontsize=8)
        ax.grid(axis='y', alpha=0.35)
        ax.set_ylim(bottom=0)

    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Збережено: {save_path}")

    return fig


# ------------------------------------------------------------------

def plot_ekf_bias(
    time: np.ndarray,
    bias_estimated: np.ndarray,
    bias_true: np.ndarray,
    save_path: str | None = None,
) -> plt.Figure:
    """Порівняння оціненого bias гіроскопа EKF з реальним."""
    fig, axes = plt.subplots(3, 1, figsize=(12, 6), sharex=True)
    fig.suptitle("EKF: оцінювання bias гіроскопа", fontsize=13, fontweight='bold')
    axis_names = ['X', 'Y', 'Z']

    for i, (ax, an) in enumerate(zip(axes, axis_names)):
        ax.plot(time, np.rad2deg(bias_true[:, i]),
                color='#222', lw=2, label='Реальний bias')
        ax.plot(time, np.rad2deg(bias_estimated[:, i]),
                color='#4CAF50', lw=1.5, ls='--', label='Оцінений bias (EKF)')
        ax.set_ylabel(f'Bias {an}, °/с')
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.35)

    axes[-1].set_xlabel('Час, с')
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Збережено: {save_path}")

    return fig


# ------------------------------------------------------------------

def compute_metrics(
    euler_true: np.ndarray,
    euler_est: np.ndarray,
) -> dict:
    """
    Обчислює метрики якості оцінювання.

    Повертає словник з 'rmse', 'mae', 'maxerr' у градусах для кожного кута.
    """
    err = np.rad2deg(euler_est - euler_true)
    rmse   = np.sqrt(np.mean(err**2, axis=0)).tolist()
    mae    = np.mean(np.abs(err), axis=0).tolist()
    maxerr = np.max(np.abs(err), axis=0).tolist()
    return {'rmse': rmse, 'mae': mae, 'maxerr': maxerr}


def print_metrics_table(metrics: dict[str, dict]) -> None:
    """Виводить таблицю метрик у консоль."""
    header = f"{'Алгоритм':<20} {'RMSE Roll':>10} {'RMSE Pitch':>11} {'RMSE Yaw':>10} " \
             f"{'MAE Roll':>9} {'MAE Pitch':>10} {'MAE Yaw':>9}"
    print("\n" + "=" * len(header))
    print("МЕТРИКИ ЯКОСТІ ОЦІНЮВАННЯ ОРІЄНТАЦІЇ (усі значення у градусах)")
    print("=" * len(header))
    print(header)
    print("-" * len(header))

    for alg, m in metrics.items():
        rmse = m['rmse']
        mae  = m['mae']
        print(
            f"{LABELS.get(alg, alg):<20}"
            f"{rmse[0]:>10.4f}{rmse[1]:>11.4f}{rmse[2]:>10.4f}"
            f"{mae[0]:>9.4f}{mae[1]:>10.4f}{mae[2]:>9.4f}"
        )
    print("=" * len(header) + "\n")
