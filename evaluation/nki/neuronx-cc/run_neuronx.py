"""neuronx-cc baseline: compile an HLO via neuronx-cc, run the resulting NKI
through nki.simulate_kernel, and return the candidate output."""
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utils"))
from validate_nki_lib import run_nki


def run_neuronx(hlo: Path, out_dir: Path, out_specs, inputs):
    # neuronx-cc misbehaves with leftover build artifacts; wipe per invocation.
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    pb = out_dir / "kernel.pb"
    from jaxlib import xla_client
    text = hlo.read_text()
    mod = xla_client._xla.hlo_module_from_text(text)
    pb.write_bytes(mod.as_serialized_hlo_module_proto())
    cmd = [
        "neuronx-cc", "compile", str(pb),
        "--framework", "XLA", "--target", "trn1",
        "--model-type", "generic", "--verbose", "error",
        "--pipeline", "compile", "SaveTemps",
        "--tensorizer-options=--print-nki --nki-dl",
        "--output", "kern.neff",
    ]
    try:
        subprocess.run(cmd, cwd=out_dir, capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired:
        return False, "neuronx_timeout"
    nki_path = out_dir / "nki.py"
    if not nki_path.exists():
        return False, "no_nki_output"
    if nki_path.stat().st_size < 200:
        return False, "empty_nki"
    try:
        cand = run_nki(str(nki_path), inputs, out_specs)
    except Exception as e:
        return False, f"sim_error:{type(e).__name__}"
    return cand, None
