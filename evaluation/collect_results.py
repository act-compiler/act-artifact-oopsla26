"""Fold the measurements of a full.sh run into a copy of the paper's tables.

Usage: python evaluation/collect_results.py --run-dir plots/full_run_<timestamp>
"""
import argparse
import csv
import os
import re
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PHASES = {
    'applier': 'M2_Rewriter',
    'extractor': 'M3_Extractor',
    'csp_gen': 'M5_CSPGen',
    'csp_solve': 'MX_Solver',
}
NODE_BIN = 10

# fixed table set; widths align the "(4.1)" row block regardless of run size
TABLE_NAMES = ['gemmini_swlib_perf.csv', 'gemmini_fuzz_compile.csv',
               'nki_stress_compile.csv', 'nki_coverage.csv']
NAME_WIDTH = max(len(n) for n in TABLE_NAMES)
COUNT_WIDTH = 4


def write_csv(path, header, rows, updated=None):
    """Write one paper table and print its aligned (4.1) row."""
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    if updated is None:
        updated = len(rows)
    name = os.path.basename(path)
    print(f'      {name:<{NAME_WIDTH}} | {len(rows):>{COUNT_WIDTH}} rows | '
          f'{updated:>{COUNT_WIDTH}} updated')
    return 1


def collect_swlib(run_dir, sweep_csv):
    """Verilator cycle counts for the 15 Gemmini kernels."""
    if not os.path.exists(sweep_csv):
        print('      Skipped gemmini_swlib_perf.csv -- no sweep output')
        return 0

    rows = []
    with open(sweep_csv) as f:
        for row in csv.DictReader(f):
            if not row['cycles'] or not row['baseline_cycles']:
                print(f"      Skipped gemmini_swlib_perf.csv -- {row['label']} is incomplete")
                return 0
            rows.append((row['label'], row['class'],
                         int(row['cycles']), int(row['baseline_cycles'])))

    return write_csv(os.path.join(run_dir, 'gemmini_swlib_perf.csv'),
                      ['kernel', 'class', 'act_cycles', 'baseline_cycles'], rows)


def parse_stats_log(path):
    """Per-kernel phase timings in ms, keyed by the kernel name in the header."""
    per_kernel, current = {}, None
    with open(path) as f:
        for line in f:
            header = re.match(r'=== (\S+) ===', line)
            if header:
                current = header.group(1)
                per_kernel[current] = {}
                continue
            stat = re.match(r'\[STATS\] (\w+)=([0-9.]+)(m?s)', line)
            if stat and current is not None:
                ms = float(stat.group(2)) * (1.0 if stat.group(3) == 'ms' else 1000.0)
                per_kernel[current][stat.group(1)] = ms
    return per_kernel


def count_hlo_nodes(path):
    """HLO instruction count: one assignment per line."""
    with open(path) as f:
        return sum(1 for line in f if ' = ' in line)


def collect_stress_time(run_dir, stats_log, hlo_dir):
    """Compilation time per stress kernel, one row each, ordered by size."""
    if not os.path.exists(stats_log):
        print('      Skipped nki_stress_compile.csv -- no stats log')
        return 0

    rows = []
    for kernel, stats in parse_stats_log(stats_log).items():
        hlo = os.path.join(hlo_dir, kernel + '.gen.hlo')
        if 'total_time' not in stats or not os.path.exists(hlo):
            continue
        phases = {name: stats.get(stat, 0.0) for name, stat in PHASES.items()}
        rest = max(stats['total_time'] - sum(phases.values()), 0.0)
        rows.append([kernel, count_hlo_nodes(hlo)]
                    + [round(phases[name], 2) for name in PHASES]
                    + [round(rest, 2)])

    rows.sort(key=lambda row: row[1])
    return write_csv(os.path.join(run_dir, 'nki_stress_compile.csv'),
                      ['kernel', 'nodes'] + list(PHASES) + ['rest'], rows)


def collect_fuzz_time(run_dir, stats_log, summary_csv):
    """Compilation time by kernel size, averaged within node-count buckets."""
    if not os.path.exists(stats_log):
        print('      Skipped gemmini_fuzz_compile.csv -- no stats log')
        return 0

    nodes_of = {}
    with open(summary_csv) as f:
        for row in csv.DictReader(f):
            nodes_of[row['filename'].replace('.gen.hlo', '')] = int(row['total_nodes'])

    buckets = {}
    for kernel, stats in parse_stats_log(stats_log).items():
        if kernel not in nodes_of or 'total_time' not in stats:
            continue
        nodes = nodes_of[kernel]
        buckets.setdefault(nodes // NODE_BIN, []).append((nodes, stats))

    rows = []
    for key in sorted(buckets):
        group = buckets[key]
        mean = {name: sum(s.get(stat, 0.0) for _, s in group) / len(group)
                for name, stat in PHASES.items()}
        total = sum(s['total_time'] for _, s in group) / len(group)
        rest = max(total - sum(mean.values()), 0.0)
        rows.append([round(sum(n for n, _ in group) / len(group))]
                    + [round(mean[name], 2) for name in PHASES]
                    + [round(rest, 2)])

    return write_csv(os.path.join(run_dir, 'gemmini_fuzz_compile.csv'),
                      ['nodes'] + list(PHASES) + ['rest'], rows)


def collect_nki_coverage(run_dir, coverage_log, reran_neuronxcc):
    """Update the compilation status of every kernel this run actually saw."""
    if not os.path.exists(coverage_log):
        print('      Skipped nki_coverage.csv -- no coverage log')
        return 0

    measured = {}
    with open(coverage_log) as f:
        for line in f:
            m = re.match(r'COVERAGE (\S+) act=(\w+) neuronx=(\w+)', line)
            if m:
                measured[m.group(1).replace('.gen.hlo', '')] = (
                    m.group(2) == 'True', m.group(3) == 'True')

    path = os.path.join(run_dir, 'nki_coverage.csv')
    with open(path) as f:
        rows = list(csv.DictReader(f))

    for row in rows:
        if row['kernel'] not in measured:
            continue
        act, neuronx = measured[row['kernel']]
        row['act'] = int(act)
        if reran_neuronxcc:
            row['neuronx_cc'] = int(neuronx)
        row['speedup'] = 1.0 if int(row['act']) and int(row['neuronx_cc']) else 'NA'

    return write_csv(path, ['kernel', 'family', 'neuronx_cc', 'act', 'speedup'],
                      [[r['kernel'], r['family'], r['neuronx_cc'], r['act'], r['speedup']]
                       for r in rows], updated=len(measured))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run-dir', required=True,
                    help='Directory seeded from plots/paper_data/.')
    ap.add_argument('--rerun-neuronxcc', action='store_true',
                    help='The run refreshed the neuronx-cc baseline too.')
    args = ap.parse_args()

    if not os.path.isdir(args.run_dir):
        sys.exit(f'No such run directory: {args.run_dir}')

    start = int(time.time())
    print()
    print('(4.1) Updating the measured rows of the paper tables...')
    written = 0
    written += collect_swlib(args.run_dir,
                              os.path.join(REPO, 'evaluation', 'gemmini', 'results', 'swlib.csv'))
    written += collect_fuzz_time(args.run_dir,
                                  os.path.join(REPO, 'compiled_asm', 'gemmini', 'fuzz', 'stats.log'),
                                  os.path.join(REPO, 'kernels', 'gemmini', 'summary.csv'))
    written += collect_stress_time(args.run_dir,
                                    os.path.join(REPO, 'compiled_asm', 'nki', 'stress', 'stats.log'),
                                    os.path.join(REPO, 'kernels', 'nki', 'stress'))
    written += collect_nki_coverage(args.run_dir,
                                     os.path.join(REPO, 'compiled_asm', 'nki', 'coverage_results.log'),
                                     args.rerun_neuronxcc)

    print(f'Completed collecting results: {written} tables written.')
    rel_run_dir = os.path.relpath(os.path.abspath(args.run_dir), REPO)
    print(f'Tables saved to {rel_run_dir}.')

    end = int(time.time())
    timings = os.environ.get('ACT_RUN_TIMINGS')
    if timings:
        with open(timings, 'a') as f:
            f.write(f'Results\t{start}\t{end}\t{written} tables written\n')


if __name__ == '__main__':
    main()
