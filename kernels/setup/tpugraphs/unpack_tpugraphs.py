"""
Unpack TPUGraphs npz files into HLO format.

Two modes:
  --coverage : Generate HLO for all npz files passing the opcode_imp.csv filter.
               These are the 1055 kernels used for the compilation coverage evaluation.
               Output: kernels/nki/tpugraphs/

  --stress   : Generate HLO for the 3 largest kernels (T1-T3 in the paper).
               These contain tuple nodes and are used for compilation time analysis.
               Output: kernels/nki/stress/

Data is expected at kernels/setup/tpugraphs/data/ (downloaded by setup_tpugraphs.sh).
"""

import os
import argparse

from filter import load_opcode_dict, load_supported_opcodes, is_supported
from tpugraph import TPUGraph
from hlo_emitter import generate_hlo
from validate_hlo import validate_hlo

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "data", "npz", "tile", "xla")
OPCODE_CSV = os.path.join(SCRIPT_DIR, "opcode.csv")
OPCODE_IMP_CSV = os.path.join(SCRIPT_DIR, "opcode_imp.csv")

STRESS_KERNELS = [
    "brax_es_3e1dddbc5c437b26",
    "brax_es_5b1adc97f1b71eda",
    "trax_lsh_attention_-3910965169621fb1",
]


def find_npz(name):
    """Find a npz file by name across train/valid splits."""
    for split in ['train', 'valid']:
        path = os.path.join(DATA_DIR, split, name + '.npz')
        if os.path.exists(path):
            return path
    return None


def run_coverage(output_dir):
    opcode_dict = load_opcode_dict(OPCODE_CSV)
    supported_opcodes = load_supported_opcodes(OPCODE_IMP_CSV)

    total = 0
    generated = 0
    skipped_opcode = 0
    skipped_error = 0

    for split in ['train', 'valid']:
        split_dir = os.path.join(DATA_DIR, split)
        if not os.path.isdir(split_dir):
            print(f"Warning: {split_dir} not found, skipping.")
            continue

        npz_files = sorted([f for f in os.listdir(split_dir) if f.endswith('.npz')])
        print(f"Processing {split}: {len(npz_files)} files...")

        for npz_file in npz_files:
            total += 1
            npz_path = os.path.join(split_dir, npz_file)

            if not is_supported(npz_path, supported_opcodes):
                skipped_opcode += 1
                continue

            try:
                tpugraph = TPUGraph(npz_path)
                name = npz_file.replace('.npz', '')
                output_path = os.path.join(output_dir, f"{name}.gen.hlo")

                if generate_hlo(tpugraph, opcode_dict, output_path):
                    ok, _, err = validate_hlo(output_path)
                    if ok:
                        generated += 1
                    else:
                        os.remove(output_path)
                        skipped_error += 1
                        print(f"  Validation failed: {npz_file}: {err}")
                else:
                    skipped_error += 1
            except Exception as e:
                skipped_error += 1
                print(f"  Error: {npz_file}: {e}")

    print(f"\nCoverage Summary:")
    print(f"  Total npz files: {total}")
    print(f"  Generated HLO: {generated}")
    print(f"  Skipped (unsupported opcodes): {skipped_opcode}")
    print(f"  Skipped (generation errors): {skipped_error}")


def run_stress(output_dir):
    opcode_dict = load_opcode_dict(OPCODE_CSV)

    generated = 0

    for name in STRESS_KERNELS:
        npz_path = find_npz(name)
        if npz_path is None:
            print(f"  Warning: {name}.npz not found in train/valid, skipping.")
            continue

        try:
            tpugraph = TPUGraph(npz_path)
            output_path = os.path.join(output_dir, f"{name}.gen.hlo")

            if generate_hlo(tpugraph, opcode_dict, output_path):
                ok, _, err = validate_hlo(output_path)
                if ok:
                    generated += 1
                    print(f"  Generated: {name}.gen.hlo")
                else:
                    os.remove(output_path)
                    print(f"  Validation failed: {name}: {err}")
            else:
                print(f"  Failed: {name} (no output shape)")
        except Exception as e:
            print(f"  Error: {name}: {e}")

    print(f"\nStress Summary: {generated}/{len(STRESS_KERNELS)} generated")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Unpack TPUGraphs npz into HLO files")
    parser.add_argument("--output_dir", required=True, help="Output directory for .gen.hlo files")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--coverage", action="store_true",
                      help="Generate HLO for all supported kernels (1055)")
    mode.add_argument("--stress", action="store_true",
                      help="Generate HLO for 3 large stress-test kernels")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    if args.coverage:
        rm_count = len([f for f in os.listdir(args.output_dir) if f.endswith('.gen.hlo')])
        if rm_count > 0:
            print(f"Cleaning {rm_count} existing .gen.hlo files in {args.output_dir}")
            for f in os.listdir(args.output_dir):
                if f.endswith('.gen.hlo'):
                    os.remove(os.path.join(args.output_dir, f))
        run_coverage(args.output_dir)
    elif args.stress:
        run_stress(args.output_dir)
