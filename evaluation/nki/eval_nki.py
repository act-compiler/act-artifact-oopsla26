"""NKI coverage evaluation. For each TPUGraphs HLO kernel, validate the
ACT-translated NKI (and optionally the neuronx-cc baseline) against the HLO
oracle (jaxlib.xla_client CPU).

Default: ACT only. Pass --rerun-neuronxcc to also run the neuronx-cc baseline.
"""
import argparse
import importlib.util
import os
import subprocess
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "utils"))
sys.path.insert(0, str(HERE / "act"))

# `neuronx-cc` has a hyphen; load via importlib.
_nx_path = HERE / "neuronx-cc" / "run_neuronx.py"
_spec = importlib.util.spec_from_file_location("run_neuronx", _nx_path)
_run_neuronx_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_run_neuronx_mod)
run_neuronx = _run_neuronx_mod.run_neuronx

from asm_to_nki import emit_nki
from validate_nki_lib import (
    compare,
    materialize_constants,
    parse_hlo_header,
    randomize_inputs_for,
    run_hlo,
    run_nki,
)


REPO_DEFAULT = HERE.parents[1]

# backend exit code -> failure mode; 2-6 are no-lowering, 7 is bad asm
COMPILE_FAIL_MODES = {2: "compile_no_candidates", 3: "compile_no_instructions",
                       4: "compile_inplace_invalid", 5: "compile_csp_infeasible",
                       6: "compile_emit_failed", 7: "compile_unparseable_asm"}


def compile_act_asm(backend: Path, hlo: Path, asm_dir: Path):
    """Run the ACT NKI backend on `hlo` to produce an asm.py."""
    asm_dir.mkdir(parents=True, exist_ok=True)
    asm = asm_dir / hlo.name.replace(".hlo", ".asm.py")
    try:
        proc = subprocess.run(
            [str(backend), "--input", str(hlo), "--output", str(asm), "--stats"],
            capture_output=True, text=True, timeout=10,
        )
    except subprocess.TimeoutExpired:
        return None, "compile_timeout", None
    rc = proc.returncode
    if rc == 0 and asm.exists():
        return asm, None, 0
    out = proc.stdout + proc.stderr
    if rc < 0 or rc == 101 or "panicked" in out or "Aborted" in out or "Assertion" in out:
        # negative rc is a signal kill; report the shell-style 128+signum
        shell_rc = 128 - rc if rc < 0 else rc
        return None, "compile_crash", shell_rc
    if rc in COMPILE_FAIL_MODES:
        return None, COMPILE_FAIL_MODES[rc], rc
    return None, f"compile_error_rc{rc}", rc


def run_act(backend: Path, hlo: Path, asm_dir: Path, nki_out_dir: Path,
            out_specs, inputs):
    asm, err, rc = compile_act_asm(backend, hlo, asm_dir)
    if err is not None:
        return False, err, rc
    nki_out = nki_out_dir / asm.name.replace(".asm.py", ".nki.py")
    nki_out.parent.mkdir(parents=True, exist_ok=True)
    try:
        emit_nki(asm, nki_out)
    except Exception as e:
        return False, f"translate_error:{type(e).__name__}", 0
    try:
        consts = materialize_constants(str(asm))
    except Exception as e:
        return False, f"const_error:{type(e).__name__}", 0
    try:
        cand = run_nki(str(nki_out), inputs, out_specs, consts)
    except Exception as e:
        return False, f"sim_error:{type(e).__name__}", 0
    return cand, None, 0


def strip_name(filename: str) -> str:
    """Strip the .gen.hlo corpus suffix from a kernel filename."""
    return filename[: -len(".gen.hlo")] if filename.endswith(".gen.hlo") else filename


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rerun-neuronxcc", action="store_true",
                    help="Also run the neuronx-cc baseline (roughly doubles runtime).")
    ap.add_argument("--limit", type=int, default=None,
                    help="Only run the first N kernels.")
    ap.add_argument("--start", type=int, default=0,
                    help="Resume from kernel index N (appends to existing log).")
    ap.add_argument("--backend", type=Path,
                    default=REPO_DEFAULT / "accelerators" / "backends" / "NKI",
                    help="Path to the ACT NKI backend binary.")
    ap.add_argument("--hlo-dir", type=Path,
                    default=REPO_DEFAULT / "kernels" / "nki" / "tpugraphs",
                    help="Directory of HLO kernels to evaluate.")
    ap.add_argument("--out-dir", type=Path,
                    default=REPO_DEFAULT / "compiled_asm" / "nki",
                    help="Output directory for asm.py, translated NKI, and logs.")
    ap.add_argument("--log", type=Path, default=None,
                    help="Per-kernel results log (default: <out_dir>/coverage_results.log).")
    args = ap.parse_args()

    do_nxc = args.rerun_neuronxcc

    asm_dir = args.out_dir / "tpugraphs"
    nki_out_dir = args.out_dir / "translated"
    neuronx_out_dir = args.out_dir / "neuronx_baseline"
    log_path = args.log
    if log_path is None:
        env = os.environ.get("COVERAGE_RESULTS_LOG")
        log_path = Path(env) if env else (args.out_dir / "coverage_results.log")

    hlos = sorted(args.hlo_dir.glob("*.hlo"))
    if args.start:
        hlos = hlos[args.start:]
    if args.limit:
        hlos = hlos[: args.limit]

    log_path.parent.mkdir(parents=True, exist_ok=True)
    counts = {"act": 0, "nxc": 0, "both": 0, "neither": 0}
    total = len(hlos)
    counter_width = len(str(total))
    name_width = max((len(strip_name(h.name)) for h in hlos), default=0)

    mode = "a" if args.start else "w"
    with open(log_path, mode) as logf:
        if mode == "w":
            logf.write(f"# coverage_eval total={total} rerun_neuronxcc={do_nxc}\n")
            logf.flush()
        for i, hlo in enumerate(hlos):
            in_specs, out_specs = parse_hlo_header(str(hlo))
            inputs = randomize_inputs_for(str(hlo), in_specs)
            ref = run_hlo(str(hlo), inputs)

            act_cand, act_err, _act_rc = run_act(
                args.backend, hlo, asm_dir, nki_out_dir, out_specs, inputs)
            act_msg = act_err or ""
            act_ok = False
            if act_err is None:
                act_ok, act_msg = compare(ref, act_cand)

            nx_ok, nx_msg = (False, "skipped")
            if do_nxc:
                nx_cand, nx_err = run_neuronx(
                    hlo, neuronx_out_dir / hlo.stem, out_specs, inputs)
                nx_msg = nx_err or ""
                if nx_err is None:
                    nx_ok, nx_msg = compare(ref, nx_cand)

            if do_nxc:
                key = ("both" if act_ok and nx_ok
                       else "act" if act_ok
                       else "nxc" if nx_ok
                       else "neither")
            else:
                key = "act" if act_ok else "neither"
            counts[key] += 1

            done = i + 1

            logf.write(
                f"COVERAGE {hlo.name} act={act_ok} neuronx={nx_ok} "
                f"act_msg={act_msg!r} nx_msg={nx_msg!r}\n"
            )
            logf.flush()

            name = f"{strip_name(hlo.name):<{name_width}}"
            counter = f"[{done:>{counter_width}}/{total}]"
            act_tok = "ACT-NKI OK" if act_ok else "ACT-NKI FAIL"
            if do_nxc:
                nxc_tok = "nxc OK" if nx_ok else "nxc FAIL"
                line = f"{counter} {name} | {act_tok} | {nxc_tok}"
            else:
                line = f"{counter} {name} | {act_tok}"
            print(line, flush=True)

        summary = (
            f"\nSUMMARY total={total} "
            f"act_correct={counts['act'] + counts['both']} "
            f"neuronx_correct={counts['nxc'] + counts['both']} "
            f"both={counts['both']} act_only={counts['act']} "
            f"neuronx_only={counts['nxc']} neither={counts['neither']}"
        )
        logf.write(summary + "\n")

    act_correct = counts["act"] + counts["both"]
    rel_log = os.path.relpath(str(log_path), str(REPO_DEFAULT))
    if do_nxc:
        nxc_correct = counts["nxc"] + counts["both"]
        ratio = (act_correct / nxc_correct) if nxc_correct else float("inf")
        print(f"Completed the NKI coverage kernels: ACT {act_correct}/{total} validated | "
              f"neuronx-cc {nxc_correct}/{total} | ratio {ratio:.2f}x.")
    else:
        print(f"Completed the NKI coverage kernels: {act_correct}/{total} validated.")
    print(f"Per-kernel results saved to {rel_log}.")


if __name__ == "__main__":
    main()
