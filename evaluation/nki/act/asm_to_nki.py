"""Translate an ACT-generated *.asm.py (pseudo-NKI api.* calls) to a real NKI
Python file runnable through nki.simulate_kernel.

Usage:
    python evaluation/nki/act/asm_to_nki.py <input.asm.py> <output.nki.py>
"""
import argparse
import ast
from pathlib import Path
from textwrap import dedent


# Per-instruction lowering for binary/unary elementwise f32 ops.
BINARY_F32 = {
    "add_f32": "nl.add",
    "multiply_f32": "nl.multiply",
    "subtract_f32": "nl.subtract",
    "maximum_f32": "nl.maximum",
    "minimum_f32": "nl.minimum",
    "divide_f32": "nl.divide",
    "power_f32": "nl.power",
}
UNARY_F32 = {
    "negate_f32": "nl.negative",
    "abs_f32": "nl.abs",
    "tanh_f32": "nl.tanh",
    "convert_f32": "nl.copy",
    "copy_f32": "nl.copy",
}
ACTIVATION_F32 = {
    "exponential_f32": "nl.exp",
    "logistic_f32": "nl.sigmoid",
}

# Tile dtype per typed movement instruction; pred tiles ride in u8 (0/1).
MOVE_DTYPE = {
    "f32": "np.float32",
    "u32": "np.uint32",
    "s32": "np.int32",
    "u16": "np.uint16",
    "u8": "np.uint8",
    "pred": "np.uint8",
}
LOAD_SBUF = {f"load_sbuf_{s}": d for s, d in MOVE_DTYPE.items()}
BROADCAST_LOAD = {f"broadcast_load_{s}": d for s, d in MOVE_DTYPE.items()}
STORE_SBUF = {f"store_sbuf_{s}": d for s, d in MOVE_DTYPE.items()}
STORE_1D = {f"store_1d_{s}": d for s, d in MOVE_DTYPE.items()}

# Typed binary elementwise ops: op -> (nki call, result dtype).
# Compare direction is fixed LT in the current ACT emitter.
BINARY_TYPED = {
    "and_u32": ("nl.bitwise_and", "np.uint32"),
    "or_u32": ("nl.bitwise_or", "np.uint32"),
    "xor_u32": ("nl.bitwise_xor", "np.uint32"),
    "and_s32": ("nl.bitwise_and", "np.int32"),
    "and_pred": ("nl.logical_and", "np.uint8"),
    "add_u32": ("nl.add", "np.uint32"),
    "add_s32": ("nl.add", "np.int32"),
    "multiply_u32": ("nl.multiply", "np.uint32"),
    "compare_f32": ("nl.less", "np.float32"),
    "compare_f32_pred": ("nl.less", "np.uint8"),
    "compare_s32": ("nl.less", "np.uint8"),
    "compare_u32": ("nl.less", "np.uint8"),
}
# Typed copies and converts: op -> (nki call, result dtype).
UNARY_TYPED = {
    "copy_u32": ("nl.copy", "np.uint32"),
    "copy_s32": ("nl.copy", "np.int32"),
    "copy_pred": ("nl.copy", "np.uint8"),
    "convert_pred_u32": ("nl.copy", "np.uint32"),
    "convert_u16_u32": ("nl.copy", "np.uint32"),
    "convert_u8_u32": ("nl.copy", "np.uint32"),
    "convert_u32_u16": ("nl.copy", "np.uint16"),
    "convert_u32_u8": ("nl.copy", "np.uint8"),
    "convert_pred_f32": ("nl.copy", "np.float32"),
    "convert_u32_f32": ("nl.copy", "np.float32"),
    "convert_s32_f32": ("nl.copy", "np.float32"),
    "convert_f32_u32": ("nl.copy", "np.uint32"),
    "convert_f32_s32": ("nl.copy", "np.int32"),
}
# Free-axis reductions: op -> (numpy reduce op, result dtype).
REDUCE_TYPED = {
    "reduce_add_f32": ("np.add", "np.float32"),
    "reduce_max_f32": ("np.maximum", "np.float32"),
    "reduce_add_s32": ("np.add", "np.int32"),
    "reduce_or_u16": ("np.bitwise_or", "np.uint16"),
    "reduce_or_u8": ("np.bitwise_or", "np.uint8"),
    "reduce_and_pred": ("np.bitwise_and", "np.uint8"),
}
# Both selects pick between f32 operands; only the predicate's dtype differs.
SELECT_DTYPE = {"select_f32": "np.float32", "select_pred": "np.float32"}
# Absorbed literal slices of a [128,256] tile: op -> (free-dim offset, dtype).
# iota_dimension=0: the value is the partition index, held across the free dim.
IOTA_TYPED = {"iota_u32": "np.uint32", "iota_s32": "np.int32"}

SLICE_COPY = {
    "slice_copy_f32": (0, "np.float32"),
    "slice_copy_f32_hi": (128, "np.float32"),
    "slice_copy_u32": (0, "np.uint32"),
    "slice_copy_u32_hi": (128, "np.uint32"),
}


def parse_kernel_metadata(asm_src: str):
    """Extract the @kernel(...) decorator's hbm/input/constant/output fields."""
    tree = ast.parse(asm_src)
    deco = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.decorator_list:
            for d in node.decorator_list:
                if isinstance(d, ast.Call) and isinstance(d.func, ast.Name) and d.func.id == "kernel":
                    deco = d
                    break
            if deco is not None:
                break
    if deco is None:
        raise ValueError("could not find @kernel(...) decorator")

    meta = {"hbm": None, "input": [], "constant": [], "output": []}
    for kw in deco.keywords:
        if kw.arg == "hbm":
            meta["hbm"] = ast.literal_eval(kw.value)
        elif kw.arg in ("input", "constant", "output"):
            entries = []
            for elt in kw.value.elts:
                entry = {}
                for k, v in zip(elt.keys, elt.values):
                    key = k.value if isinstance(k, ast.Constant) else None
                    if key in ("addr", "shape"):
                        entry[key] = ast.literal_eval(v)
                    elif key == "dtype":
                        entry[key] = ast.unparse(v)
                    elif key == "value":
                        entry[key] = ast.unparse(v)
                entries.append(entry)
            meta[kw.arg] = entries
    return meta


def parse_body_calls(asm_src: str):
    """Walk the inner xla_computation_unknown_ body and yield (op_name, kwargs)."""
    tree = ast.parse(asm_src)
    inner = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name.endswith("_") and node.name.startswith("xla"):
            inner = node
            break
    if inner is None:
        raise ValueError("could not find inner xla_computation_unknown_ body")
    calls = []
    for stmt in inner.body:
        if not isinstance(stmt, ast.Expr) or not isinstance(stmt.value, ast.Call):
            continue
        call = stmt.value
        if not (isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name) and call.func.value.id == "api"):
            continue
        op_name = call.func.attr
        kwargs = {kw.arg: ast.literal_eval(kw.value) for kw in call.keywords}
        calls.append((op_name, kwargs))
    return calls


_DTYPE_MAP = {
    "jnp.float32": "np.float32",
    "jnp.uint8": "np.uint8",
    "jnp.int32": "np.int32",
    "jnp.bool_": "np.bool_",
    "jnp.uint32": "np.uint32",
    "jnp.uint16": "np.uint16",
}


def jnp_dtype_to_np(s: str) -> str:
    return _DTYPE_MAP.get(s, "np.float32")


def runtime_const_shapes(src: str, meta=None):
    """For each constant in the @kernel decorator, return (shape, np_dtype)
    that matches the body's first load at that address. The asm.py declares
    constants as raw u8 byte arrays, but the kernel body reads them as typed 2D
    tiles, so the kernel arg must match the read shape and dtype."""
    import numpy as np
    if meta is None:
        meta = parse_kernel_metadata(src)
    calls = parse_body_calls(src)
    consts = meta["constant"]
    out = []
    for c in consts:
        addr = c["addr"]
        shape, dtype = None, None
        for op, kw in calls:
            if "hbm_addr" not in kw or kw["hbm_addr"] != addr:
                continue
            n = kw.get("n", 128)
            if op in LOAD_SBUF:
                shape, dtype = (128, n), eval(LOAD_SBUF[op], {"np": np})
                break
            if op in BROADCAST_LOAD:
                shape, dtype = (1, n), eval(BROADCAST_LOAD[op], {"np": np})
                break
        if shape is None:
            decl_shape = c["shape"] if isinstance(c["shape"], tuple) else (c["shape"],)
            np_dt = eval(jnp_dtype_to_np(c["dtype"]), {"np": np})
            shape, dtype = decl_shape, np_dt
        out.append((shape, dtype))
    return out


def emit_nki(asm_path: Path, out_path: Path) -> None:
    src = asm_path.read_text()
    meta = parse_kernel_metadata(src)
    calls = parse_body_calls(src)

    # Argument list: inputs then constants then outputs, each becomes one ndarray.
    args = []
    arg_specs = []  # [(name, shape, dtype, role, addr)]
    for i, e in enumerate(meta["input"]):
        n = f"in{i}"
        args.append(n)
        arg_specs.append((n, e["shape"], jnp_dtype_to_np(e["dtype"]), "input", e["addr"]))
    for i, e in enumerate(meta["constant"]):
        n = f"const{i}"
        args.append(n)
        arg_specs.append((n, e["shape"], jnp_dtype_to_np(e["dtype"]), "constant", e["addr"]))
    for i, e in enumerate(meta["output"]):
        n = f"out{i}"
        args.append(n)
        arg_specs.append((n, e["shape"], jnp_dtype_to_np(e["dtype"]), "output", e["addr"]))

    # Map each HBM byte address to its kernel arg name. Inputs and constants
    # win over outputs at the same address: outputs are write-only, but
    # load_sbuf_* reads use that address to fetch the constant bytes.
    addr_to_arg = {}
    for name, _, _, role, addr in arg_specs:
        if addr in addr_to_arg and role == "output":
            continue
        addr_to_arg[addr] = name
    addr_to_arg_out = {
        addr: name for (name, _, _, role, addr) in arg_specs if role == "output"
    }

    # Track SBUF allocations: byte_addr -> var_name; we (re)allocate on every write.
    # ACT may reuse the same sbuf_addr for different tensors at different liveness
    # ranges, so we issue a fresh ndarray per write target. Each ndarray pins to
    # ACT's chosen byte offset via nl.sbuf.allocate(0, sbuf_addr * 4).
    sbuf_var_at_addr = {}  # current live var name at this sbuf_addr (most recent write)
    psum_var_at_addr = {}  # same, per psum_addr (Tensor Engine results)
    next_id = [0]

    def fresh(addr_in_f32_elems: int, partition_dim: int = 128, n: int = 128, dtype: str = "np.float32") -> str:
        name = f"v{next_id[0]}"
        next_id[0] += 1
        sbuf_var_at_addr[addr_in_f32_elems] = (name, partition_dim, n, dtype)
        return name

    def cur(addr_in_f32_elems: int):
        return sbuf_var_at_addr[addr_in_f32_elems]

    def fresh_psum(addr_in_f32_elems: int, partition_dim: int, n: int, dtype: str = "np.float32") -> str:
        name = f"v{next_id[0]}"
        next_id[0] += 1
        psum_var_at_addr[addr_in_f32_elems] = (name, partition_dim, n, dtype)
        return name

    def cur_psum(addr_in_f32_elems: int):
        return psum_var_at_addr[addr_in_f32_elems]

    def idx2d(par: int, n: int) -> str:
        return f"nl.arange({par})[:, None], nl.arange({n})[None, :]"

    body_lines = []
    decl_lines = []

    def alloc(addr_f32: int, par: int, n: int, dtype: str = "np.float32") -> str:
        name = fresh(addr_f32, par, n, dtype)
        byte_addr = addr_f32 * 4
        decl_lines.append(
            f"  {name} = nl.ndarray((par_dim({par}), {n}), dtype={dtype}, "
            f"buffer=nl.sbuf.allocate(0, {byte_addr}))"
        )
        return name

    def alloc_psum(addr_f32: int, par: int, n: int, dtype: str = "np.float32") -> str:
        name = fresh_psum(addr_f32, par, n, dtype)
        byte_addr = addr_f32 * 4
        decl_lines.append(
            f"  {name} = nl.ndarray((par_dim({par}), {n}), dtype={dtype}, "
            f"buffer=nl.psum.allocate(0, {byte_addr}))"
        )
        return name

    def hbm_arg_for(addr: int, role: str = "read") -> str:
        table = addr_to_arg_out if role == "write" and addr in addr_to_arg_out else addr_to_arg
        if addr in table:
            return table[addr]
        candidates = [a for a in table if a <= addr]
        if not candidates:
            raise ValueError(f"no HBM arg covers addr {addr}")
        return table[max(candidates)]

    for op, kw in calls:
        n = kw.get("n", 128)
        if op in LOAD_SBUF:
            dt = LOAD_SBUF[op]
            arg = hbm_arg_for(kw["hbm_addr"])
            v = alloc(kw["sbuf_addr"], 128, n, dt)
            body_lines.append(
                f"  {v}[{idx2d(128, n)}] = nl.load({arg}[{idx2d(128, n)}], dtype={dt})"
            )
        elif op in BROADCAST_LOAD:
            dt = BROADCAST_LOAD[op]
            arg = hbm_arg_for(kw["hbm_addr"])
            v = alloc(kw["sbuf_out"], 128, n, dt)
            body_lines.append(
                f"  {v}[{idx2d(128, n)}] = nl.load({arg}[0, nl.arange({n})[None, :]], dtype={dt})"
            )
        elif op in STORE_SBUF:
            arg = hbm_arg_for(kw["hbm_addr"], role="write")
            base = kw["sbuf_addr"]
            srcname, par, width, _ = cur(base)
            if n <= width:
                body_lines.append(
                    f"  nl.store({arg}[{idx2d(par, n)}], value={srcname}[{idx2d(par, n)}])"
                )
            else:
                # A store wider than its tile spans the adjacent tiles a concatenate
                # was placed in. NKI reads one declared tile at a time, so move each.
                off = 0
                while off < n:
                    if base + off not in sbuf_var_at_addr:
                        raise ValueError(f"no sbuf tile at {base + off} for a {n}-wide store")
                    piece, ppar, pwidth, _ = cur(base + off)
                    cols = min(pwidth, n - off)
                    dst = (f"nl.arange({cols})[None, :]" if off == 0
                           else f"{off} + nl.arange({cols})[None, :]")
                    body_lines.append(
                        f"  nl.store({arg}[nl.arange({ppar})[:, None], {dst}], "
                        f"value={piece}[{idx2d(ppar, cols)}])"
                    )
                    off += cols
        elif op in BINARY_F32:
            a_name, a_par, _, _ = cur(kw["sbuf_a"])
            b_name, b_par, _, _ = cur(kw["sbuf_b"])
            par = max(a_par, b_par)
            v = alloc(kw["sbuf_out"], par, n)
            body_lines.append(
                f"  {v}[{idx2d(par, n)}] = {BINARY_F32[op]}("
                f"{a_name}[{idx2d(a_par, n)}], {b_name}[{idx2d(b_par, n)}])"
            )
        elif op in UNARY_F32:
            in_name, in_par, _, _ = cur(kw["sbuf_in"])
            v = alloc(kw["sbuf_out"], in_par, n)
            body_lines.append(
                f"  {v}[{idx2d(in_par, n)}] = {UNARY_F32[op]}({in_name}[{idx2d(in_par, n)}])"
            )
        elif op in ACTIVATION_F32:
            in_name, in_par, _, _ = cur(kw["sbuf_in"])
            v = alloc(kw["sbuf_out"], in_par, n)
            body_lines.append(
                f"  {v}[{idx2d(in_par, n)}] = nisa.activation(op={ACTIVATION_F32[op]}, "
                f"data={in_name}[{idx2d(in_par, n)}])"
            )
        elif op == "log_plus_one_f32":
            # HLO log-plus-one is log1p; the engine's log needs the +1 folded in.
            in_name, in_par, _, _ = cur(kw["sbuf_in"])
            v = alloc(kw["sbuf_out"], in_par, n)
            body_lines.append(
                f"  {v}[{idx2d(in_par, n)}] = nisa.activation(op=nl.log, "
                f"data=nl.add({in_name}[{idx2d(in_par, n)}], np.float32(1.0)))"
            )
        elif op in REDUCE_TYPED:
            np_op, dt = REDUCE_TYPED[op]
            in_name, in_par, _, _ = cur(kw["sbuf_in"])
            v = alloc(kw["sbuf_out"], in_par, 1, dt)
            body_lines.append(
                f"  {v}[nl.arange({in_par})[:, None], 0] = nisa.tensor_reduce("
                f"{np_op}, data={in_name}[{idx2d(in_par, n)}], axis=[1], dtype={dt})"
            )
        elif op in STORE_1D:
            arg = hbm_arg_for(kw["hbm_addr"], role="write")
            srcname, par, _, _ = cur(kw["sbuf_addr"])
            body_lines.append(
                f"  nl.store({arg}[nl.arange({par})[:, None]], "
                f"value={srcname}[nl.arange({par})[:, None], 0])"
            )
        elif op in BINARY_TYPED:
            call, dt = BINARY_TYPED[op]
            a_name, a_par, _, _ = cur(kw["sbuf_a"])
            b_name, b_par, _, _ = cur(kw["sbuf_b"])
            par = max(a_par, b_par)
            v = alloc(kw["sbuf_out"], par, n, dt)
            body_lines.append(
                f"  {v}[{idx2d(par, n)}] = {call}("
                f"{a_name}[{idx2d(a_par, n)}], {b_name}[{idx2d(b_par, n)}], dtype={dt})"
            )
        elif op in UNARY_TYPED:
            call, dt = UNARY_TYPED[op]
            in_name, in_par, _, _ = cur(kw["sbuf_in"])
            v = alloc(kw["sbuf_out"], in_par, n, dt)
            body_lines.append(
                f"  {v}[{idx2d(in_par, n)}] = {call}("
                f"{in_name}[{idx2d(in_par, n)}], dtype={dt})"
            )
        elif op == "convert_u32_pred":
            # Pred conversion is value != 0, not a truncating cast.
            in_name, in_par, _, _ = cur(kw["sbuf_in"])
            v = alloc(kw["sbuf_out"], in_par, n, "np.uint8")
            body_lines.append(
                f"  {v}[{idx2d(in_par, n)}] = nl.not_equal("
                f"{in_name}[{idx2d(in_par, n)}], np.dtype(np.uint32).type(0), dtype=np.uint8)"
            )
        elif op in IOTA_TYPED:
            dt = IOTA_TYPED[op]
            v = alloc(kw["sbuf_out"], 128, n, dt)
            body_lines.append(
                f"  {v}[{idx2d(128, n)}] = nisa.iota("
                f"nl.arange(128)[:, None] + nl.arange({n})[None, :] * 0, dtype={dt})"
            )
        elif op in SLICE_COPY:
            # Absorbed literal slice: copy one 128-column half of a [128,256] tile.
            off, dt = SLICE_COPY[op]
            in_name, _, _, _ = cur(kw["sbuf_in"])
            v = alloc(kw["sbuf_out"], 128, 128, dt)
            cols = "nl.arange(128)[None, :]" if off == 0 else f"{off} + nl.arange(128)[None, :]"
            body_lines.append(
                f"  {v}[{idx2d(128, 128)}] = nl.copy("
                f"{in_name}[nl.arange(128)[:, None], {cols}], dtype={dt})"
            )
        elif op in SELECT_DTYPE:
            dt = SELECT_DTYPE[op]
            p_name, p_par, _, _ = cur(kw["sbuf_pred"])
            t_name, t_par, _, _ = cur(kw["sbuf_true"])
            f_name, f_par, _, _ = cur(kw["sbuf_false"])
            par = max(p_par, t_par, f_par)
            v = alloc(kw["sbuf_out"], par, n, dt)
            body_lines.append(
                f"  {v}[{idx2d(par, n)}] = nl.where("
                f"{p_name}[{idx2d(p_par, n)}].astype(np.bool_), "
                f"{t_name}[{idx2d(t_par, n)}], {f_name}[{idx2d(f_par, n)}], dtype={dt})"
            )
        elif op == "nc_matmul":
            # Tensor Engine: stationary^T @ moving, both SBUF, result f32 in PSUM.
            m = kw["m"]
            s_name, _, _, _ = cur(kw["sbuf_stat"])
            mv_name, _, _, _ = cur(kw["sbuf_mov"])
            v = alloc_psum(kw["psum_out"], m, n)
            body_lines.append(
                f"  {v}[{idx2d(m, n)}] = nisa.nc_matmul("
                f"{s_name}[{idx2d(128, m)}], {mv_name}[{idx2d(128, n)}])"
            )
        elif op == "nc_transpose":
            # Tensor Engine PF-transpose: SBUF in, PSUM out.
            in_name, _, _, _ = cur(kw["sbuf_in"])
            v = alloc_psum(kw["psum_out"], n, 128)
            body_lines.append(
                f"  {v}[{idx2d(n, 128)}] = nisa.nc_transpose({in_name}[{idx2d(128, n)}])"
            )
        elif op == "copy_psum_sbuf":
            # Vector Engine drain of a PSUM tile back into SBUF.
            in_name, in_par, _, _ = cur_psum(kw["psum_in"])
            v = alloc(kw["sbuf_out"], in_par, n)
            body_lines.append(
                f"  {v}[{idx2d(in_par, n)}] = nl.copy("
                f"{in_name}[{idx2d(in_par, n)}], dtype=np.float32)"
            )
        else:
            raise NotImplementedError(f"unsupported op: {op}")

    arglist = ", ".join(args)
    header = dedent(f"""\
    import numpy as np
    import neuronxcc.nki as nki
    import neuronxcc.nki.language as nl
    import neuronxcc.nki.isa as nisa
    from neuronxcc.nki.language import par_dim


    def kernel({arglist}):
    """)
    parts = [header]
    parts.extend(decl_lines)
    parts.append("")
    parts.extend(body_lines)
    parts.append("")
    out_path.write_text("\n".join(parts) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    emit_nki(args.input, args.output)
