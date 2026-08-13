"""Shared helpers for the coverage driver: parse HLO header, randomize inputs,
run HLO via xla_client, run NKI via simulate_kernel, compare with tolerance.
"""
import importlib.util
import os
import re
import sys
import warnings
import numpy as np


_DTYPE_MAP = {
    "f16": np.float16,
    "f32": np.float32,
    "bf16": np.float16,
    "u8": np.uint8,
    "u16": np.uint16,
    "u32": np.uint32,
    "s8": np.int8,
    "s16": np.int16,
    "s32": np.int32,
    "s64": np.int64,
    "pred": np.bool_,
}


def parse_hlo_header(hlo_path: str):
    with open(hlo_path) as f:
        header = f.readline()
    layout = re.search(r"\{(.*?)\}", header).group(1)
    in_str, out_str = layout.split("->", 1)
    in_specs = re.findall(r"\w+\[[^\]]*\]", re.search(r"\((.*?)\)", in_str).group(1))
    out_specs = re.findall(r"\w+\[[^\]]*\]", out_str)

    def split(spec):
        m = re.match(r"(\w+)\[(.*?)\]", spec)
        dtype = _DTYPE_MAP[m.group(1)]
        shape_parts = [s.strip() for s in m.group(2).split(",") if s.strip()]
        shape = tuple(int(s) for s in shape_parts)
        return dtype, shape

    return [split(s) for s in in_specs], [split(s) for s in out_specs]


def randomize_inputs_for(hlo_path: str, in_specs, seed=0):
    text = open(hlo_path).read()
    # exp overflows f32 on the default 1..4 range; narrow to 0..1
    if "exponential(" in text:
        return randomize_inputs(in_specs, seed=seed, float_lo=0.0, float_hi=1.0)
    # shift chains outgrow the f32-exact range; keep the inputs small
    if "shift-right" in text:
        return randomize_inputs(in_specs, seed=seed, int_hi=4)
    return randomize_inputs(in_specs, seed=seed)


def randomize_inputs(in_specs, seed=0, float_lo=1.0, float_hi=4.0, int_hi=16):
    rng = np.random.default_rng(seed)
    out = []
    for dtype, shape in in_specs:
        if dtype == np.bool_:
            arr = rng.integers(0, 2, shape).astype(np.bool_)
        elif np.issubdtype(dtype, np.integer):
            arr = rng.integers(0, int_hi, shape).astype(dtype)
        else:
            arr = (rng.random(shape) * (float_hi - float_lo) + float_lo).astype(dtype)
        out.append(arr)
    return out


def run_hlo(hlo_path: str, inputs):
    from jaxlib import xla_client
    with open(hlo_path) as f:
        text = f.read()
    mod = xla_client._xla.hlo_module_from_text(text)
    backend = xla_client.make_cpu_client()
    proto = mod.as_serialized_hlo_module_proto()
    comp = xla_client.XlaComputation(proto)
    mlir = xla_client._xla.mlir.xla_computation_to_mlir_module(comp)
    exe = backend.compile(mlir, compile_options=xla_client.CompileOptions())
    res = xla_client.execute_with_python_values(exe, inputs, backend)
    if isinstance(res, (list, tuple)) and len(res) == 1:
        res = res[0]
    return res


def import_kernel(nki_path: str, name_hint=("kernel", "sg")):
    spec = importlib.util.spec_from_file_location("_nki_mod", nki_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_nki_mod"] = mod
    devnull = open(os.devnull, "w")
    old = sys.stdout
    sys.stdout = devnull
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.stdout = old
        devnull.close()
    for n in dir(mod):
        if any(n.startswith(h) for h in name_hint):
            f = getattr(mod, n)
            if callable(f):
                return f
    raise ValueError(f"no kernel function in {nki_path}")


def parse_nki_specialize(nki_path: str):
    """Extract per-arg (dtype, shape) from `cu = sg0000.specialize(...)`.
    Returns None if absent (ACT-translated NKI uses no specialize block)."""
    src = open(nki_path).read()
    specs = []
    for sm in re.finditer(r"nt\.tensor\[\(([^)]*)\)\s*,\s*np\.(\w+)\]", src):
        shape_str, dtype_name = sm.group(1), sm.group(2)
        shape = tuple(int(s.strip()) for s in shape_str.split(",") if s.strip())
        specs.append((getattr(np, dtype_name), shape))
    return specs or None


def _conform(arr: np.ndarray, target_shape: tuple) -> np.ndarray:
    """Reshape `arr` to `target_shape` if its element count matches; else raise."""
    if arr.shape == target_shape:
        return arr
    if int(np.prod(arr.shape)) != int(np.prod(target_shape) or 1):
        raise ValueError(f"cannot conform {arr.shape} to {target_shape}")
    return arr.reshape(target_shape)


def run_nki(nki_path: str, inputs, out_specs, constants=()):
    import neuronxcc.nki as nki
    fn = import_kernel(nki_path)

    # neuronx-cc-emitted NKI may squeeze leading-1 dims in its specialize() so
    # input/output shapes don't match HLO's. Conform our buffers if so.
    spec = parse_nki_specialize(nki_path)
    n_in, n_const, n_out = len(inputs), len(constants), len(out_specs)
    if spec is not None and len(spec) == n_in + n_const + n_out:
        in_shapes = [s for _, s in spec[:n_in]]
        out_shapes = [s for _, s in spec[n_in + n_const:]]
        inputs = [_conform(a, sh) for a, sh in zip(inputs, in_shapes)]
        outs = [np.zeros(sh, dtype=dt) for (dt, _), sh in zip(out_specs, out_shapes)]
    else:
        outs = [np.zeros(shape, dtype=dt) for dt, shape in out_specs]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        nki.simulate_kernel(fn, *inputs, *constants, *outs)
    if spec is not None and len(spec) == n_in + n_const + n_out:
        outs = [a.reshape(orig_shape) for a, (_, orig_shape) in zip(outs, out_specs)]
    return outs[0] if len(outs) == 1 else outs


def materialize_constants(asm_path: str):
    """Evaluate each @kernel(...) constant entry's `value` jnp expression and
    reinterpret the resulting bytes as the dtype/shape the kernel body loads
    them with (per `runtime_const_shapes()`). Raises if a constant does not
    materialize: substituting zeros would compare the oracle against a kernel
    the accelerator never runs."""
    from asm_to_nki import parse_kernel_metadata, runtime_const_shapes
    import jax.numpy as jnp
    with open(asm_path) as f:
        src = f.read()
    meta = parse_kernel_metadata(src)
    rt_shapes = runtime_const_shapes(src, meta)
    out = []
    for c, (shape, dtype) in zip(meta["constant"], rt_shapes):
        if not c.get("value"):
            raise ValueError(f"constant at addr {c.get('addr')} carries no value")
        bytes_arr = np.asarray(eval(c["value"], {"jnp": jnp})).view(np.uint8)
        expected_bytes = int(np.prod(shape) * np.dtype(dtype).itemsize)
        if bytes_arr.size != expected_bytes:
            raise ValueError(
                f"constant at addr {c.get('addr')} materialized {bytes_arr.size} "
                f"bytes, expected {expected_bytes}")
        out.append(bytes_arr.view(dtype).reshape(shape))
    return out


def compare(ref, cand, atol=1e-6, rtol=1e-5):
    ref_a = np.asarray(ref)
    cand_a = np.asarray(cand)
    if ref_a.shape != cand_a.shape:
        return False, f"shape mismatch {ref_a.shape} vs {cand_a.shape}"
    # integer and boolean results carry no rounding error, so they must match exactly
    if ref_a.dtype.kind in "biu":
        bad = int(np.count_nonzero(ref_a != cand_a))
        if bad:
            return False, f"exact mismatch {bad}/{ref_a.size}"
        return True, ""
    ref_f = ref_a.astype(np.float64)
    diff = np.abs(ref_f - cand_a.astype(np.float64))
    # within either bound: the relative term scales by the tensor rather than the
    # element, since a value that cancels to zero still carries the rounding error of
    # the terms that produced it, and atol keeps an all-zero reference from failing
    scale = float(np.max(np.abs(ref_f))) if ref_f.size else 0.0
    tol = max(atol, rtol * scale)
    if np.all(diff <= tol):
        return True, ""
    return False, f"max_diff={np.max(diff):.3e} mismatched={int(np.count_nonzero(diff > tol))}/{ref_a.size}"
