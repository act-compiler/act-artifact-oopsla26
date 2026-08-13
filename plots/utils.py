"""Helpers shared by more than one figure script."""

import csv

import matplotlib.patches as mpatches
import matplotlib.ticker as mtick
import numpy as np

CLASSES = ['supported', 'composite', 'not supported']


def load_swlib(path):
    """Speedup per kernel: the baseline's cycles over ACT's, grouped by class."""
    rows = {c: [] for c in CLASSES}
    with open(path) as f:
        for row in csv.DictReader(f):
            speedup = int(row['baseline_cycles']) / int(row['act_cycles'])
            rows[row['class']].append((row['kernel'], speedup))
    # a truncated table must fail, not thin the figure
    for c in CLASSES:
        if not rows[c]:
            raise SystemExit(f"{path}: no '{c}' rows")
    return rows


def load_exo(path):
    """Speedup per GEMM shape: the Exo library's own loop-fission factor
    against the fastest legal factor found for that shape."""
    cycles, exo_cycles = {}, {}
    with open(path) as f:
        for row in csv.DictReader(f):
            shape = row['shape']
            cycles.setdefault(shape, []).append(int(row['cycles']))
            if row['is_exo'] == 'True':
                exo_cycles[shape] = int(row['cycles'])

    # a truncated table must fail, not thin the figure
    if not cycles:
        raise SystemExit(f"{path}: no rows")
    for s in cycles:
        if s not in exo_cycles:
            raise SystemExit(f"{path}: shape {s} has no is_exo row")

    shapes = list(cycles)
    return shapes, [exo_cycles[s] / min(cycles[s]) for s in shapes]


def plot_gemmini_sw(fig, ax, rows):
    color = 'tab:blue'
    labels, speedups = [], []
    for cls in CLASSES:
        for label, value in rows[cls]:
            labels.append(label)
            speedups.append(value)

    bar_width = 0.6
    ax.bar(labels, speedups, color=[color for _ in labels], linewidth=1.5,
          zorder=3, width=bar_width, alpha=0.85)

    ax.set_ylabel('Speedup over Baseline', fontsize=18, fontweight='bold')
    ax.set_xlabel('Gemmini Kernel', fontsize=18, fontweight='bold')
    ax.tick_params(axis='x', rotation=30, labelsize=15)
    ax.tick_params(axis='y', labelsize=15)

    for label in ax.get_xticklabels():
        label.set_horizontalalignment('right')

    ax.axhline(y=1, color='black', linestyle='-', zorder=4, linewidth=2.5)

    n_sup, n_comp, n_new = (len(rows[c]) for c in CLASSES)
    first_separator = n_sup - 0.5
    second_separator = n_sup + n_comp - 0.5
    ax.axvline(x=first_separator, color='black', linestyle='dotted', linewidth=2)
    ax.axvline(x=second_separator, color='black', linestyle='dotted', linewidth=2)

    supported_center = n_sup / 2 - 0.5
    composite_center = n_sup + n_comp / 2 - 0.5
    new_center = n_sup + n_comp + (n_new - 1) / 2 - 0.35

    ax.text(supported_center, 1.8, 'supported', ha='center',
            fontsize=16, fontweight='bold', fontstyle='italic')
    ax.text(composite_center, 1.8, 'composite', ha='center',
            fontsize=16, fontweight='bold', fontstyle='italic')
    ax.text(new_center, 1.8, 'not\nsupported', ha='center',
            fontsize=16, fontweight='bold', fontstyle='italic')

    for i, val in enumerate(speedups):
        if val > 2.2:
            ax.text(i, 2.2 + 0.02, f'{val:.2f}×', ha='center', va='bottom',
                    fontsize=15, fontweight='bold', color='black')
        else:
            ax.text(i, val + 0.03, f'{val:.2f}×', ha='center', va='bottom', fontsize=15)

    gemmini_sw_patch = mpatches.Patch(color=color, label='ACT-Gemmini vs Gemmini SW Library')
    ax.legend(handles=[gemmini_sw_patch], loc='upper left', fontsize=15, framealpha=0.95)

    ax.grid(axis='y', zorder=0, alpha=0.4)
    ax.yaxis.set_minor_locator(mtick.AutoMinorLocator(2))
    ax.tick_params(axis='y', which='minor', length=4)
    ax.grid(which='minor', axis='y', linestyle=':', color='gray', alpha=0.3)

    ax.set_ylim(0, 2.2)
    ax.set_yticks(np.arange(0, 2.1, 0.5))
    ax.set_yticklabels([str(i) for i in np.arange(0, 2.1, 0.5)], fontsize=15)
    ax.set_xlim(-0.5, len(labels) - 0.5)

    return fig
