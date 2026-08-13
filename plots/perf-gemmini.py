"""Plot ACT-Gemmini speedup over the Exo library and the Gemmini SW library
(perf-gemmini.pdf).

Usage: python plots/perf-gemmini.py [--data <dir>] [--output <dir>]
"""

import argparse
import os

import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np

from utils import load_exo, load_swlib, plot_gemmini_sw

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DATA = os.path.join(REPO, 'plots', 'paper_data')


def plot_gemmini_exo(fig, ax, shapes, speedups):
    bar_width = 0.65
    x_pos = np.arange(len(shapes))
    color = 'tab:orange'

    bars = ax.bar(x_pos, speedups, color=color, linewidth=1.5,
                  zorder=3, width=bar_width, alpha=0.85)

    ax.set_ylabel('Speedup over Baseline', fontsize=18, fontweight='bold')
    ax.set_xlabel('Exo GEMM Shape (MxNxK)', fontsize=18, fontweight='bold')
    ax.set_xticks(x_pos)
    ax.set_xticklabels(shapes, fontsize=15, rotation=30, ha='right')
    ax.tick_params(axis='y', labelsize=15)

    ax.axhline(y=1, color='black', linestyle='-', zorder=4, linewidth=2.5)

    for bar, val in zip(bars, speedups):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2., height + 0.03,
                f'{val:.2f}×', ha='center', va='bottom', fontsize=15)

    exo_patch = mpatches.Patch(color=color, label='ACT-Gemmini vs Exo Library')
    ax.legend(handles=[exo_patch], loc='upper left', fontsize=15, framealpha=0.95)

    ax.grid(axis='y', zorder=0, alpha=0.4)
    ax.yaxis.set_minor_locator(mtick.AutoMinorLocator(2))
    ax.tick_params(axis='y', which='minor', length=4)
    ax.grid(which='minor', axis='y', linestyle=':', color='gray', alpha=0.3)

    ax.set_ylim(0, 2.2)
    ax.set_yticks(np.arange(0, 2.1, 0.5))
    ax.set_yticklabels([str(i) for i in np.arange(0, 2.1, 0.5)], fontsize=15)

    return fig


def build_figure(data_dir):
    exo_shapes, exo_speedups = load_exo(os.path.join(data_dir, 'gemmini_exo_perf.csv'))
    swlib_rows = load_swlib(os.path.join(data_dir, 'gemmini_swlib_perf.csv'))

    fig = plt.figure(figsize=(24, 5.5))
    gs = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[8, 16], wspace=0.15)

    plot_gemmini_exo(fig, fig.add_subplot(gs[0]), exo_shapes, exo_speedups)
    plot_gemmini_sw(fig, fig.add_subplot(gs[1]), swlib_rows)

    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', default=DEFAULT_DATA)
    parser.add_argument('--output', default=DEFAULT_DATA)
    args = parser.parse_args()

    fig = build_figure(args.data)
    out = os.path.join(args.output, 'perf-gemmini.pdf')
    fig.savefig(out, dpi=1200, bbox_inches='tight')
    print(f'Wrote {out}')


if __name__ == '__main__':
    main()
