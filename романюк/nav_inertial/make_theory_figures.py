"""
Генерація схематичних рисунків для теоретичних розділів дипломної (v2).

Створює:
  results/figures/coords_frames.png  — Рис. 2.1: NED + B-frame (чиста 2D-схема)
  results/figures/ekf_flowchart.png  — Рис. 2.2: схема EKF (чисті блоки + стрілки)

Запуск:  python make_theory_figures.py
"""

from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle, Circle, Arc


OUT_DIR = Path(__file__).parent / 'results' / 'figures'
OUT_DIR.mkdir(parents=True, exist_ok=True)

matplotlib.rcParams.update({
    'font.size': 11,
    'font.family': 'DejaVu Sans',  # підтримує кирилицю
    'axes.titlesize': 13,
    'axes.labelsize': 11,
})


# ──────────────────────────────────────────────────────────────────────
# Утиліти
# ──────────────────────────────────────────────────────────────────────

def draw_arrow(ax, p0, p1, color='black', lw=2.2, mut=18, zorder=5):
    a = FancyArrowPatch(p0, p1, arrowstyle='-|>', mutation_scale=mut,
                        lw=lw, color=color, zorder=zorder)
    ax.add_patch(a)


def text_box(ax, x, y, text, *, color='black', bg='white', size=11,
             weight='normal', ha='center', va='center', zorder=10,
             pad=0.25, ec='none'):
    """Текст з білою рамкою — гарантовано не зливається з фоном."""
    ax.text(x, y, text, color=color, fontsize=size, fontweight=weight,
            ha=ha, va=va, zorder=zorder,
            bbox=dict(boxstyle=f'round,pad={pad}', facecolor=bg,
                      edgecolor=ec, linewidth=0.8, alpha=0.95))


# ──────────────────────────────────────────────────────────────────────
# Рис. 2.1 — Системи координат NED та B-frame (чиста 2D)
# ──────────────────────────────────────────────────────────────────────

def make_coords_frames():
    fig, ax = plt.subplots(figsize=(13, 7.5))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 7.5)
    ax.set_aspect('equal')
    ax.axis('off')

    ax.set_title('Системи координат: навігаційна NED та тілесна B-frame',
                 fontsize=14, fontweight='bold', pad=15)

    # ═══════════ ЛІВА ПАНЕЛЬ: NED ═══════════
    nav_c = '#1565C0'

    # Заголовок панелі
    text_box(ax, 3.0, 7.0, 'NED (навігаційна СК — нерухома, прив\'язана до Землі)',
             color=nav_c, weight='bold', size=12,
             bg='#E3F2FD', ec=nav_c, pad=0.4)

    # Площина горизонту (паралелограм для ізометричного виду)
    ground_pts = np.array([
        [0.8, 2.2], [4.8, 2.2], [5.6, 3.4], [1.6, 3.4]
    ])
    ax.fill(ground_pts[:, 0], ground_pts[:, 1],
            facecolor='#E8E8E8', edgecolor='#999', lw=1, zorder=1)
    text_box(ax, 1.3, 2.4, 'площина горизонту', size=9,
             color='#666', bg='#E8E8E8', ec='none', pad=0.15)

    # Початок NED координат
    O = (2.8, 2.8)
    ax.plot(*O, 'o', color=nav_c, ms=7, zorder=5)
    text_box(ax, O[0] - 0.4, O[1] - 0.35, 'O', size=10, color=nav_c,
             weight='bold', bg='white', ec='none', pad=0.05)

    # Осі NED: X_N (Північ — у глиб праворуч), Y_N (Схід — вгору-праворуч), Z_N (Вниз)
    # Ізометрія: X_N → (вправо-вглиб), Y_N → (вправо-вгору), Z_N → (вниз)
    draw_arrow(ax, O, (O[0] + 1.6, O[1] - 0.4), color=nav_c, lw=2.5)  # X_N
    draw_arrow(ax, O, (O[0] + 1.4, O[1] + 1.5), color=nav_c, lw=2.5)  # Y_N
    draw_arrow(ax, O, (O[0], O[1] - 1.2), color=nav_c, lw=2.5)         # Z_N (коротша)

    text_box(ax, O[0] + 1.85, O[1] - 0.55, r'$X_N$', color=nav_c,
             weight='bold', size=12, pad=0.15)
    ax.text(O[0] + 1.95, O[1] - 0.95, 'Північ', color=nav_c,
            fontsize=10, ha='left', style='italic',
            bbox=dict(boxstyle='round,pad=0.1', facecolor='white', ec='none'))

    text_box(ax, O[0] + 1.6, O[1] + 1.7, r'$Y_N$', color=nav_c,
             weight='bold', size=12, pad=0.15)
    ax.text(O[0] + 1.75, O[1] + 1.35, 'Схід', color=nav_c,
            fontsize=10, ha='left', style='italic',
            bbox=dict(boxstyle='round,pad=0.1', facecolor='white', ec='none'))

    # Z_N — підпис праворуч від вістря стрілки
    text_box(ax, O[0] + 0.45, O[1] - 1.3, r'$Z_N$  Вниз', color=nav_c,
             weight='bold', size=11, pad=0.18, bg='white', ec=nav_c)

    # Вектор гравітації (праворуч від NED, не перетинаючи осі)
    g_start = (6.3, 5.8)
    draw_arrow(ax, g_start, (g_start[0], g_start[1] - 2.7),
               color='#5D4037', lw=2.5)
    text_box(ax, g_start[0] + 0.05, g_start[1] - 3.15,
             r'$\vec{g} = [0, 0, g]^T$' + '\nгравітація',
             color='#5D4037', weight='bold', size=10,
             bg='#EFEBE9', ec='#5D4037', pad=0.3)

    # ═══════════ ПРАВА ПАНЕЛЬ: B-frame ═══════════
    body_c = '#D84315'
    rot_c = '#2E7D32'

    text_box(ax, 9.8, 7.0, 'B-frame (тілесна СК — рухається разом з роботом)',
             color=body_c, weight='bold', size=12,
             bg='#FFEBEE', ec=body_c, pad=0.4)

    # Робот — стилізована «коробка на колесах»
    robot_body = Rectangle((8.5, 3.2), 2.4, 1.2,
                           facecolor='#BDBDBD', edgecolor='#424242',
                           linewidth=1.5, zorder=3)
    ax.add_patch(robot_body)
    # Дах робота (трохи світліше)
    robot_top = Rectangle((9.0, 4.0), 1.5, 0.5,
                          facecolor='#E0E0E0', edgecolor='#424242',
                          linewidth=1.2, zorder=4)
    ax.add_patch(robot_top)
    # Колеса
    for wx in [8.8, 10.6]:
        wheel = Circle((wx, 3.1), 0.18, facecolor='#212121',
                       edgecolor='black', zorder=5)
        ax.add_patch(wheel)

    # Центр мас робота — центр B-frame
    B = (9.7, 3.8)
    ax.plot(*B, 'o', color=body_c, ms=7, zorder=10)

    # Осі B-frame: X_B (вперед, праворуч), Y_B (вліво — вниз-ліворуч), Z_B (вгору)
    draw_arrow(ax, B, (B[0] + 1.8, B[1]), color=body_c, lw=2.5)  # X_B
    draw_arrow(ax, B, (B[0] - 0.9, B[1] - 0.7), color=body_c, lw=2.5)  # Y_B
    draw_arrow(ax, B, (B[0], B[1] + 2.0), color=body_c, lw=2.5)  # Z_B

    text_box(ax, B[0] + 2.0, B[1], r'$X_B$', color=body_c,
             weight='bold', size=12, pad=0.15)
    ax.text(B[0] + 1.8, B[1] - 0.35, 'вперед', color=body_c,
            fontsize=10, ha='left', style='italic',
            bbox=dict(boxstyle='round,pad=0.1', facecolor='white', ec='none'))

    text_box(ax, B[0] - 1.1, B[1] - 0.85, r'$Y_B$', color=body_c,
             weight='bold', size=12, pad=0.15)
    ax.text(B[0] - 1.7, B[1] - 1.25, 'вліво', color=body_c,
            fontsize=10, ha='left', style='italic',
            bbox=dict(boxstyle='round,pad=0.1', facecolor='white', ec='none'))

    text_box(ax, B[0], B[1] + 2.25, r'$Z_B$', color=body_c,
             weight='bold', size=12, pad=0.15)
    ax.text(B[0] + 0.15, B[1] + 1.9, 'вгору', color=body_c,
            fontsize=10, ha='left', style='italic',
            bbox=dict(boxstyle='round,pad=0.1', facecolor='white', ec='none'))

    # Дуги обертання — roll, pitch, yaw
    # φ (roll) — обертання навколо X_B
    arc_roll = Arc((B[0] + 0.9, B[1]), 0.7, 0.7, angle=0,
                   theta1=210, theta2=150, color=rot_c, lw=2, zorder=11)
    ax.add_patch(arc_roll)
    text_box(ax, B[0] + 1.3, B[1] + 0.55, r'$\varphi$ (roll)',
             color=rot_c, weight='bold', size=11, pad=0.18,
             bg='#E8F5E9', ec=rot_c)

    # θ (pitch) — обертання навколо Y_B
    arc_pitch = Arc((B[0] - 0.5, B[1] - 0.4), 0.7, 0.7, angle=-30,
                    theta1=20, theta2=320, color=rot_c, lw=2, zorder=11)
    ax.add_patch(arc_pitch)
    text_box(ax, B[0] - 1.0, B[1] - 0.4, r'$\theta$ (pitch)',
             color=rot_c, weight='bold', size=11, pad=0.18,
             bg='#E8F5E9', ec=rot_c)

    # ψ (yaw) — обертання навколо Z_B
    arc_yaw = Arc((B[0], B[1] + 1.3), 0.7, 0.7, angle=0,
                  theta1=210, theta2=510, color=rot_c, lw=2, zorder=11)
    ax.add_patch(arc_yaw)
    text_box(ax, B[0] + 0.85, B[1] + 1.45, r'$\psi$ (yaw)',
             color=rot_c, weight='bold', size=11, pad=0.18,
             bg='#E8F5E9', ec=rot_c)

    # ═══════════ ЗВ'ЯЗОК МІЖ СК (внизу по центру) ═══════════
    text_box(ax, 9.5, 1.1,
             r'$\vec{v}_N = R(\mathbf{q}) \cdot \vec{v}_B$',
             color='#222', weight='bold', size=14,
             bg='#FFF8E1', ec='#FF8F00', pad=0.45)
    ax.text(9.5, 0.45, '(матриця напрямних косинусів DCM)',
            ha='center', fontsize=10, style='italic', color='#666')

    # ═══════════ СТРІЛКА МІЖ ПАНЕЛЯМИ ═══════════
    draw_arrow(ax, (7.4, 3.8), (8.2, 3.8), color='#666', lw=1.5, mut=14)
    ax.text(7.8, 4.15, r'$R(\mathbf{q})$', fontsize=11, color='#444',
            ha='center', style='italic',
            bbox=dict(boxstyle='round,pad=0.15', facecolor='white', ec='#888'))

    out = OUT_DIR / 'coords_frames.png'
    fig.savefig(out, dpi=160, bbox_inches='tight', facecolor='white')
    print(f'  Збережено: {out}')
    plt.close(fig)


# ──────────────────────────────────────────────────────────────────────
# Рис. 2.2 — Схема EKF (чисті блоки + стрілки)
# ──────────────────────────────────────────────────────────────────────

def make_ekf_flowchart():
    fig, ax = plt.subplots(figsize=(14, 9))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 9)
    ax.set_aspect('equal')
    ax.axis('off')

    ax.set_title('Рекурсивний алгоритм EKF: кроки передбачення та оновлення',
                 fontsize=14, fontweight='bold', pad=15)

    # ── Блок-функція ────────────────────────────────────────────────
    def box(x, y, w, h, title, body=None, fc='white', tc='black',
            ec='#333', tw='bold'):
        b = FancyBboxPatch((x, y), w, h,
                           boxstyle='round,pad=0.08,rounding_size=0.20',
                           facecolor=fc, edgecolor=ec, linewidth=1.6,
                           zorder=3)
        ax.add_patch(b)
        # Заголовок
        ax.text(x + w/2, y + h - 0.32, title,
                ha='center', va='center', fontsize=11, fontweight=tw,
                color=tc, zorder=4)
        if body:
            ax.text(x + w/2, y + h/2 - 0.25, body,
                    ha='center', va='center', fontsize=10, zorder=4)

    def arrow(p0, p1, color='#222', lw=1.8, zorder=2):
        a = FancyArrowPatch(p0, p1, arrowstyle='-|>',
                            mutation_scale=20, lw=lw, color=color,
                            zorder=zorder,
                            connectionstyle='arc3,rad=0')
        ax.add_patch(a)

    def label(x, y, text, color='#222', size=9, bg='white'):
        ax.text(x, y, text, ha='center', va='center', fontsize=size,
                color=color, fontweight='bold', zorder=10,
                bbox=dict(boxstyle='round,pad=0.25', facecolor=bg,
                          edgecolor=color, linewidth=0.8, alpha=0.95))

    # ═══════════ ВЕРХНІЙ РЯД: INIT → PREDICT → UPDATE ═══════════
    # INIT
    box(0.3, 6.0, 2.4, 1.8,
        title='ІНІЦІАЛІЗАЦІЯ',
        body=r'$\hat{\mathbf{x}}_0 = [1,0,0,0, 0,0,0]^T$' + '\n' +
             r'$\mathbf{P}_0 = 0{,}1 \cdot I_7$',
        fc='#E1F5FE', tc='#01579B', ec='#01579B')

    # PREDICT
    box(3.7, 5.8, 3.4, 2.0,
        title='PREDICT (передбачення)',
        body=r'$\hat{\mathbf{x}}_{k|k-1} = f(\hat{\mathbf{x}}_{k-1}, \boldsymbol{\omega}_k - \mathbf{b})$' + '\n\n' +
             r'$\mathbf{P}_{k|k-1} = F\,\mathbf{P}\,F^T + Q$',
        fc='#FFE0B2', tc='#E65100', ec='#E65100')

    # UPDATE
    box(8.5, 5.0, 5.2, 2.8,
        title='UPDATE (оновлення)',
        body=r'$\mathbf{S} = H\mathbf{P}H^T + R$' + '\n' +
             r'$\mathbf{K} = \mathbf{P}H^T\mathbf{S}^{-1}$' + '\n' +
             r'$\mathbf{K}[6,:] = 0$  (b_z незалежний)' + '\n' +
             r'$\hat{\mathbf{x}} = \hat{\mathbf{x}} + \mathbf{K}(\mathbf{z} - h(\hat{\mathbf{x}}))$' + '\n' +
             r'$\mathbf{P} = (I - \mathbf{K}H)\mathbf{P}(I - \mathbf{K}H)^T + \mathbf{K}R\mathbf{K}^T$',
        fc='#C8E6C9', tc='#1B5E20', ec='#1B5E20')

    # ═══════════ СЕРЕДНІЙ РЯД: СЕНСОРИ ═══════════
    # Gyroscope
    box(3.7, 3.3, 1.8, 0.9,
        title=r'Гіроскоп  $\boldsymbol{\omega}_k$',
        fc='#FFF9C4', tc='#F57F17', ec='#F57F17')

    # Accelerometer
    box(8.5, 3.3, 2.0, 0.9,
        title=r'Акселерометр  $\mathbf{a}_k$',
        fc='#FFF9C4', tc='#F57F17', ec='#F57F17')

    # ═══════════ НИЖНІЙ РЯД: ВИХІД ═══════════
    box(8.5, 1.0, 5.2, 1.4,
        title='ВИХІД',
        body=r'Орієнтація: $\varphi, \theta, \psi$    Bias: $\mathbf{b}_g$    Коваріація: $\mathbf{P}$',
        fc='#E1BEE7', tc='#4A148C', ec='#4A148C')

    # ═══════════ СТРІЛКИ ПОТОКУ ═══════════
    # Init → Predict
    arrow((2.7, 6.8), (3.7, 6.8))

    # Gyro → Predict
    arrow((4.6, 4.2), (4.6, 5.8))

    # Accel → Update
    arrow((9.5, 4.2), (9.5, 5.0))

    # Predict → Update
    arrow((7.1, 6.8), (8.5, 6.8))
    label(7.8, 7.25, r'$\hat{\mathbf{x}}_{k|k-1}, \mathbf{P}_{k|k-1}$',
          color='#E65100', size=9)

    # Update → Output
    arrow((11.1, 5.0), (11.1, 2.4))

    # ═══════════ ПЕТЛЯ РЕКУРСІЇ (внизу, не перетинаючи інше) ═══════════
    # Update → Recursion path (через нижню частину)
    rec_color = '#C62828'
    arrow((8.5, 5.5), (7.7, 5.5), color=rec_color, lw=2.0)
    arrow((7.7, 5.5), (7.7, 0.4), color=rec_color, lw=2.0)
    arrow((7.7, 0.4), (2.0, 0.4), color=rec_color, lw=2.0)
    arrow((2.0, 0.4), (2.0, 5.8), color=rec_color, lw=2.0)
    arrow((2.0, 5.8), (3.7, 5.8), color=rec_color, lw=2.0)

    label(5.0, 0.65,
          r'Рекурсія: $\hat{\mathbf{x}}_{k|k}, \mathbf{P}_{k|k} \to$ наступний крок',
          color=rec_color, size=10, bg='#FFEBEE')

    # ═══════════ ПІДПИС ВНИЗУ ═══════════
    ax.text(7.0, 8.4,
            'Цикл повторюється з частотою сенсора $f_s = 100$ Гц  ($\Delta t = 0{,}01$ с)',
            ha='center', fontsize=10, style='italic', color='#555')

    out = OUT_DIR / 'ekf_flowchart.png'
    fig.savefig(out, dpi=160, bbox_inches='tight', facecolor='white')
    print(f'  Збережено: {out}')
    plt.close(fig)


# ──────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    print('Генерую теоретичні рисунки (v2 — чиста 2D)...')
    make_coords_frames()
    make_ekf_flowchart()
    print('Готово.')
