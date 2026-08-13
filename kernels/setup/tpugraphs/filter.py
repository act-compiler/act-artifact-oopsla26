"""
Opcode filtering for TPUGraphs npz files.

Filters npz files to only those whose opcodes are all listed in opcode_imp.csv.
"""

import csv
import numpy as np


def load_opcode_dict(opcode_csv_path):
    """Load full opcode number -> name mapping."""
    opcode_dict = {}
    with open(opcode_csv_path, 'r') as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            opcode_dict[int(row[0])] = row[1]
    return opcode_dict


def load_supported_opcodes(opcode_imp_csv_path):
    """Load set of supported opcode numbers from opcode_imp.csv."""
    supported = set()
    with open(opcode_imp_csv_path, 'r') as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            supported.add(int(row[0]))
    return supported


def is_supported(npz_path, supported_opcodes):
    """Check if all opcodes in a npz file are in the supported set."""
    try:
        d = dict(np.load(npz_path))
        opcodes = set(int(x) for x in d['node_opcode'])
        return len(opcodes - supported_opcodes) == 0
    except Exception:
        return False
