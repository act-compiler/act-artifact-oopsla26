"""Plot ACT-Gemmini and ACT-NKI compilation time breakdowns (compilation_time.pdf).

Usage: python plots/compilation_time.py [--data <dir>] [--output <dir>]
"""

import argparse
import csv
import os

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import seaborn as sns

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DATA = os.path.join(REPO, 'plots', 'paper_data')

PALETTE = sns.color_palette('tab10')
BAR_COLORS = [PALETTE[0], PALETTE[1], PALETTE[2], PALETTE[6], PALETTE[4]]
TICK_STEP = 5
MODULE_KEYS = ['applier', 'extractor', 'csp_gen', 'csp_solve', 'rest']
MODULE_LABELS = ['Rewrite Applier', 'Graph Extractor', 'CSP Generation', 'CP-SAT Solver', 'Rest']


def load_gemmini_time(path):
    nodes = []
    cols = {k: [] for k in MODULE_KEYS}
    with open(path) as f:
        for row in csv.DictReader(f):
            nodes.append(int(row['nodes']))
            for k in MODULE_KEYS:
                cols[k].append(float(row[k]))
    return nodes, [cols[k] for k in MODULE_KEYS]


def load_nki_time(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    rows.sort(key=lambda row: int(row['nodes']))

    labels = [f"T{i + 1} ({row['nodes']})" for i, row in enumerate(rows)]
    cols = {k: [float(row[k]) for row in rows] for k in MODULE_KEYS}
    return labels, [cols[k] for k in MODULE_KEYS]


def plot_gemmini_time(fig, ax, nodes, series):
    ax.stackplot(nodes, *series, labels=MODULE_LABELS, alpha=0.85, colors=BAR_COLORS)

    # Ticks span the measured sizes; a run's fuzz corpus can outgrow the paper's.
    ticks = np.arange(0, max(nodes) + 2 * TICK_STEP, TICK_STEP)

    ax.set_xlabel('Kernel size (#nodes)', fontsize=15, fontweight='bold')
    ax.set_ylabel('Avg. compilation time (ms)', fontsize=15, fontweight='bold')
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(i) if i % 10 == 0 else '' for i in ticks], fontsize=15)
    ax.tick_params(axis='y', labelsize=15)
    ax.grid(axis='y', zorder=0, alpha=0.4)
    ax.yaxis.set_minor_locator(mtick.AutoMinorLocator(2))
    ax.tick_params(axis='y', which='minor', length=4)
    ax.grid(which='minor', axis='y', linestyle=':', color='gray', alpha=0.3)
    ax.set_ylim(0, 549)
    ax.set_xlim(min(nodes) - 2, max(nodes) + 2)

    return fig


def plot_nki_time(fig, ax, labels, series):
    width = 0.6
    bottom = np.zeros(len(labels))
    for values, label, color in zip(series, MODULE_LABELS, BAR_COLORS):
        ax.bar(labels, values, width, label=label, bottom=bottom,
              color=color, linewidth=1.2, alpha=0.85)
        bottom += np.array(values)

    ax.set_xlabel('TPUGraphs kernel (#nodes)', fontsize=15, fontweight='bold')
    ax.set_ylabel('Avg. compilation time (ms)', fontsize=15, fontweight='bold')
    ax.tick_params(axis='x', labelsize=15)
    ax.tick_params(axis='y', labelsize=15)
    ax.yaxis.set_label_position('right')
    ax.yaxis.tick_right()
    ax.grid(axis='y', zorder=0, alpha=0.4)
    ax.yaxis.set_minor_locator(mtick.AutoMinorLocator(2))
    ax.tick_params(axis='y', which='minor', length=4)
    ax.grid(which='minor', axis='y', linestyle=':', color='gray', alpha=0.3)
    ax.set_ylim(0, 549)

    return fig


def build_figure(gemmini_data, nki_data):
    nodes, gemmini_series = gemmini_data
    labels, nki_series = nki_data

    fig = plt.figure(figsize=(20, 5))
    gs = gridspec.GridSpec(1, 2, width_ratios=[14, 8], wspace=0.05)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    plot_gemmini_time(fig, ax1, nodes, gemmini_series)
    plot_nki_time(fig, ax2, labels, nki_series)

    ax1.text(0.5, -0.2, '(a) Analyzing ACT-Gemmini',
             transform=ax1.transAxes, fontsize=18, fontweight='bold',
             ha='center', va='top')
    ax2.text(0.5, -0.2, '(b) Analyzing ACT-NKI',
             transform=ax2.transAxes, fontsize=18, fontweight='bold',
             ha='center', va='top')

    handles, legend_labels = ax1.get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc='upper center', fontsize=18,
              reverse=False, frameon=True, framealpha=0.6,
              bbox_to_anchor=(0.512, 1.02), ncol=5)

    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', default=DEFAULT_DATA)
    parser.add_argument('--output', default=DEFAULT_DATA)
    args = parser.parse_args()

    gemmini_data = load_gemmini_time(os.path.join(args.data, 'gemmini_fuzz_compile.csv'))
    nki_data = load_nki_time(os.path.join(args.data, 'nki_stress_compile.csv'))

    fig = build_figure(gemmini_data, nki_data)
    out = os.path.join(args.output, 'compilation_time.pdf')
    fig.savefig(out, dpi=1200, bbox_inches='tight')
    print(f'Wrote {out}')


if __name__ == '__main__':
    main()
