"""Plot the paper's performance summary figure (perf-summary.pdf).

Usage: python plots/perf-summary.py [--data <dir>] [--output <dir>]
"""

import argparse
import csv
import os

import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np

from utils import load_exo, load_swlib

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DATA = os.path.join(REPO, 'plots', 'paper_data')

FAMILY_ORDER = [
    'ResNet Variants',
    'Inception Variants',
    'Object Detection',
    'Other Vision Models',
    'BERT Variants',
    'Transformer Variants',
    'Other ML Workloads',
]

# Two-line x-axis labels, one per family in FAMILY_ORDER.
FAMILY_LABELS = {
    'ResNet Variants': 'ResNet\nVariants',
    'Object Detection': 'Object\nDetection',
    'Transformer Variants': 'Transformer\nVariants',
    'Inception Variants': 'Inception\nVariants',
    'BERT Variants': 'BERT\nVariants',
    'Other ML Workloads': 'Other ML\nWorkloads',
    'Other Vision Models': 'Other Vision\nModels',
}


def load_nki_coverage(path):
    neuronx_cc_counts = {f: 0 for f in FAMILY_ORDER}
    act_counts = {f: 0 for f in FAMILY_ORDER}
    speedups = []
    with open(path) as f:
        for row in csv.DictReader(f):
            family = row['family']
            if row['neuronx_cc'] == '1':
                neuronx_cc_counts[family] += 1
            if row['act'] == '1':
                act_counts[family] += 1
            if row['speedup'] != 'NA':
                speedups.append(float(row['speedup']))
    return neuronx_cc_counts, act_counts, speedups


def load_speedups(path):
    speedups = []
    with open(path) as f:
        for row in csv.DictReader(f):
            speedups.append(float(row['speedup']))
    return speedups


def geomean(values):
    return float(np.exp(np.mean(np.log(values))))


def plot_grouped_counts(fig, ax, neuronx_cc_counts, act_counts):
    families = FAMILY_ORDER
    neuronx_cc_vals = [neuronx_cc_counts[f] for f in families]
    act_vals = [act_counts[f] for f in families]

    x = np.arange(len(families))
    width = 0.35

    total_neuronx = sum(neuronx_cc_vals)
    total_act = sum(act_vals)

    ax.bar(x - width / 2, neuronx_cc_vals, width,
          label=f'neuronx-cc ({total_neuronx} kernels)', color='tab:pink', alpha=0.85)
    ax.bar(x + width / 2, act_vals, width,
          label=f'ACT-NKI     ({total_act} kernels)', color='tab:cyan', alpha=0.85)

    ax.set_xlabel('TPUGraphs Workload Category', fontsize=18, fontweight='bold')
    ax.set_ylabel('Number of kernels compiled', fontsize=18, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([FAMILY_LABELS.get(f, f) for f in families],
                       rotation=0, ha='center', fontsize=15)
    ax.set_yticks(np.arange(0, 281, 50))
    ax.set_yticklabels([str(i) for i in np.arange(0, 281, 50)], fontsize=15)
    ax.legend(loc='upper right', fontsize=15, framealpha=0.9)
    ax.grid(axis='y', zorder=0, alpha=0.4)
    ax.yaxis.set_minor_locator(mtick.AutoMinorLocator(2))
    ax.tick_params(axis='y', which='minor', length=4)
    ax.grid(which='minor', axis='y', linestyle=':', color='gray', alpha=0.3)
    ax.set_ylim(0, 280)

    for i, (nc, act_val) in enumerate(zip(neuronx_cc_vals, act_vals)):
        ax.text(i - width / 2, nc + 3, str(nc), ha='center', va='bottom', fontsize=15)
        ax.text(i + width / 2, act_val + 3, str(act_val), ha='center',
                va='bottom', fontsize=15, fontweight='bold')

    return fig


def plot_overall_performance(fig, ax, nki_speedups, amx_speedups, exo_speedups, swlib_speedups):
    values = [
        geomean(nki_speedups),
        geomean(amx_speedups),
        geomean(exo_speedups),
        geomean(swlib_speedups),
    ]

    colors = ['tab:purple', 'tab:green', 'tab:orange', 'tab:blue']

    xlabels = [
        'AWS Trainium\n(neuronx-cc)',
        'Intel AMX\n(oneDNN lib)',
        'Gemmini\n(Exo lib)',
        'Gemmini\n(SW lib)',
    ]

    bar_width = 0.65
    x_pos = np.arange(len(values))

    bars = ax.bar(x_pos, values, color=colors, linewidth=1.5,
                  zorder=3, width=bar_width, alpha=0.85)

    ax.set_xlabel('Accelerator (Baseline)', fontsize=18, fontweight='bold')
    ax.set_ylabel('Geomean Speedup over Baseline', fontsize=18, fontweight='bold')
    ax.set_xticks(x_pos)
    ax.set_xticklabels(xlabels, fontsize=15)
    ax.set_yticks(np.arange(0, 2.1, 0.5))
    ax.set_yticklabels([str(i) for i in np.arange(0, 2.1, 0.5)], fontsize=15)
    ax.tick_params(axis='y', labelsize=15)

    ax.axhline(y=1, color='black', linestyle='-', zorder=4, linewidth=2.5)

    for bar, val in zip(bars, values):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2., height + 0.03,
                f'{val:.2f}×', ha='center', va='bottom', fontsize=15)

    legend_labels = [
        'ACT-NKI vs neuronx-cc',
        'ACT-AMX vs oneDNN Library',
        'ACT-Gemmini vs Exo Library',
        'ACT-Gemmini vs Gemmini SW Library',
    ]
    legend_handles = [mpatches.Patch(color=colors[i], label=legend_labels[i])
                      for i in range(len(colors))]
    ax.legend(handles=legend_handles, loc='upper left', fontsize=15, framealpha=0.95)

    ax.grid(axis='y', zorder=0, alpha=0.4)
    ax.yaxis.set_minor_locator(mtick.AutoMinorLocator(2))
    ax.tick_params(axis='y', which='minor', length=4)
    ax.grid(which='minor', axis='y', linestyle=':', color='gray', alpha=0.3)
    ax.set_ylim(0, 2.2)

    return fig


def build_figure(data_dir):
    neuronx_cc_counts, act_counts, nki_speedups = load_nki_coverage(
        os.path.join(data_dir, 'nki_coverage.csv'))
    amx_speedups = load_speedups(os.path.join(data_dir, 'amx_perf.csv'))
    _, exo_speedups = load_exo(os.path.join(data_dir, 'gemmini_exo_perf.csv'))
    swlib_rows = load_swlib(os.path.join(data_dir, 'gemmini_swlib_perf.csv'))
    swlib_speedups = [v for cls in swlib_rows.values() for _, v in cls]

    fig = plt.figure(figsize=(24, 6))
    gs = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[14, 10], wspace=0.15)

    ax_a = fig.add_subplot(gs[0])
    plot_grouped_counts(fig, ax_a, neuronx_cc_counts, act_counts)
    ax_a.text(0.5, -0.25, '(a) Compilation Coverage Analysis for AWS NKI',
              transform=ax_a.transAxes, fontsize=24, fontweight='bold', ha='center', va='top')

    ax_b = fig.add_subplot(gs[1])
    plot_overall_performance(fig, ax_b, nki_speedups, amx_speedups, exo_speedups, swlib_speedups)
    ax_b.text(0.5, -0.25, '(b) Performance Evaluation of Compiled Code',
              transform=ax_b.transAxes, fontsize=24, fontweight='bold', ha='center', va='top')

    geomeans = {
        'ACT-NKI vs neuronx-cc': geomean(nki_speedups),
        'ACT-AMX vs oneDNN Library': geomean(amx_speedups),
        'ACT-Gemmini vs Exo Library': geomean(exo_speedups),
        'ACT-Gemmini vs Gemmini SW Library': geomean(swlib_speedups),
    }
    coverage = (neuronx_cc_counts, act_counts)
    return fig, geomeans, coverage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', default=DEFAULT_DATA)
    parser.add_argument('--output', default=DEFAULT_DATA)
    args = parser.parse_args()

    fig, geomeans, (neuronx_cc_counts, act_counts) = build_figure(args.data)
    out = os.path.join(args.output, 'perf-summary.pdf')
    fig.savefig(out, dpi=1200, bbox_inches='tight')
    print(f'Wrote {out}')

    print()
    print('Geomean speedups (b):')
    for label, val in geomeans.items():
        print(f'  {label:<38} {val:.2f}x')

    print()
    print('NKI coverage by family (a):')
    for family in FAMILY_ORDER:
        print(f'      {family:<24}neuronx_cc={neuronx_cc_counts[family]:<5} '
              f'act={act_counts[family]}')
    print(f'      {"TOTAL":<24}neuronx_cc={sum(neuronx_cc_counts.values()):<5} '
         f'act={sum(act_counts.values())}')


if __name__ == '__main__':
    main()
