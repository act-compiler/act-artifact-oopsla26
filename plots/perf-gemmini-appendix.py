"""Plot ACT-Gemmini speedup over the Gemmini SW library alongside relative
data movement for the composite kernels (perf-gemmini-appendix.pdf).

Usage: python plots/perf-gemmini-appendix.py [--data <dir>] [--output <dir>]
"""

import argparse
import csv
import os

import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np

from utils import load_swlib, plot_gemmini_sw

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DATA = os.path.join(REPO, 'plots', 'paper_data')


def load_data_movement(path):
    kernels, percentages = [], []
    with open(path) as f:
        for row in csv.DictReader(f):
            kernels.append(row['kernel'])
            percentages.append(
                float(row['act_bytes']) / float(row['baseline_bytes']) * 100)
    return kernels, percentages


def plot_data_movement(fig, ax, kernels, percentages):
    bar_width = 0.65
    x_pos = np.arange(len(kernels))
    color = 'tab:blue'

    bars = ax.bar(x_pos, percentages, color=color, linewidth=1.5,
                  zorder=3, width=bar_width, alpha=0.85)

    ax.set_ylabel('Relative Data Movement', fontsize=18, fontweight='bold')
    ax.set_xlabel('"composite"', fontsize=18, fontweight='bold')
    ax.set_xticks(x_pos)
    ax.set_xticklabels(kernels, fontsize=15, rotation=45, ha='right')
    ax.tick_params(axis='y', labelsize=15)

    ax.axhline(y=100, color='black', linestyle='-', zorder=4, linewidth=2.5)

    for bar, val in zip(bars, percentages):
        height = bar.get_height()
        reduction = 100 - val
        ax.text(bar.get_x() + bar.get_width() / 2., height + 1,
                f'{reduction:.1f}%', ha='center', va='bottom', fontsize=15)

    data_patch = mpatches.Patch(color=color, label='ACT-Gemmini vs Gemmini SW Library')
    ax.legend(handles=[data_patch], loc='upper left', fontsize=15, framealpha=0.95)

    ax.grid(axis='y', zorder=0, alpha=0.4)
    ax.yaxis.set_minor_locator(mtick.AutoMinorLocator(2))
    ax.tick_params(axis='y', which='minor', length=4)
    ax.grid(which='minor', axis='y', linestyle=':', color='gray', alpha=0.3)

    ax.set_ylim(0, 120)
    ax.set_yticks(np.arange(0, 121, 20))
    ax.set_yticklabels([f'{i}%' for i in np.arange(0, 121, 20)], fontsize=15)

    return fig


def build_figure(data_dir):
    swlib_rows = load_swlib(os.path.join(data_dir, 'gemmini_swlib_perf.csv'))
    kernels, percentages = load_data_movement(os.path.join(data_dir, 'gemmini_data_movement.csv'))

    fig = plt.figure(figsize=(26, 6))
    gs = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[16, 10], wspace=0.15)

    plot_gemmini_sw(fig, fig.add_subplot(gs[0]), swlib_rows)
    plot_data_movement(fig, fig.add_subplot(gs[1]), kernels, percentages)

    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', default=DEFAULT_DATA)
    parser.add_argument('--output', default=DEFAULT_DATA)
    args = parser.parse_args()

    fig = build_figure(args.data)
    out = os.path.join(args.output, 'perf-gemmini-appendix.pdf')
    fig.savefig(out, dpi=1200, bbox_inches='tight')
    print(f'Wrote {out}')


if __name__ == '__main__':
    main()
