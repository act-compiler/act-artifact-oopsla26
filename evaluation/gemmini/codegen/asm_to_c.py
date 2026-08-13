"""Fill each kernel template with the assembly ACT compiled for it.

Reads evaluation/gemmini/templates/swlib/<K>.c, replaces its /* ACT_INSTRUCTIONS */
placeholder with ACT's assembly lowered to RoCC calls, and writes
evaluation/gemmini/tests/<K>.c.
"""

import os
import sys

from gemmini_rocc import (ACC_ACCUMULATE_BIT, ACC_BIT, ACC_FULL_WIDTH_BIT, GARBAGE_ADDR,
                          lower_asm)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
ASM_DIR = os.path.join(ROOT, "compiled_asm", "gemmini", "swlib")
TEMPLATE_DIR = os.path.join(ROOT, "evaluation", "gemmini", "templates", "swlib")
OUT_DIR = os.path.join(ROOT, "evaluation", "gemmini", "tests")
MARKER = "/* ACT_INSTRUCTIONS */"

# Which template buffer each of ACT's dram roles refers to. Inputs are A, B, C, D in
# order and the output is OUT, except where a template names them otherwise.
ROLES = {"input0": "A", "input1": "B", "input2": "C", "input3": "D", "output0": "OUT"}
PER_KERNEL = {
    "AxB_plus_C": {"input2": "D"},
    "broadcast": {"constant0": "ones"},
    "reduce": {"constant0": "ones"},
    "reverse": {"constant0": "anti"},
}

KERNELS = ["A_plus_B", "A_plus_B_plus_C", "A_plus_B_plus_C_plus_D", "AxB", "AxB_plus_AxC",
           "AxB_plus_C", "AxB_plus_C_plus_D", "AxBxC", "AxBxC_plus_A", "AxBxC_plus_D",
           "AxBxCxA", "AxBxCxD", "broadcast", "reduce", "reverse"]


# --- RoCC instruction stream -> C statements ----------------------------------

def _raw_local(addr):
    if addr.space == "garbage":
        return GARBAGE_ADDR
    if addr.space == "acc":
        v = addr.index | ACC_BIT
        if addr.accumulate:
            v |= ACC_ACCUMULATE_BIT
        if addr.full_width:
            v |= ACC_FULL_WIDTH_BIT
        return v
    return addr.index


def emit_instructions(instrs, ref):
    """Translate ACT's RoCC stream to gemmini_extended_* statements, addressed by the
    template's own buffer names and ACT's own raw scratchpad/accumulator numbers.

    mvin/mvout are asynchronous DMA: a kernel that round-trips a value through DRAM (mvout it,
    then mvin it back, as AxB_plus_C_plus_D does instead of fusing into the accumulator) needs
    an explicit fence between the two or the read can race the write. Inserted here, once, only
    when a later mvin/mvin2 actually reads the same dram role an earlier mvout wrote.
    """
    lines = []
    pending_writes = set()
    for instr in instrs:
        op = instr.op
        if op in ("mvin", "mvin2"):
            dram, local = instr.operands
            cols, rows = instr.shape
            if dram.index in pending_writes:
                lines.append("  gemmini_fence();")
                pending_writes.clear()
            func = "gemmini_extended_mvin" if op == "mvin" else "gemmini_extended_mvin2"
            lines.append(f"  {func}({ref[dram.index]}, {_raw_local(local)}u, {cols}, {rows});")
        elif op == "mvout":
            dram, local = instr.operands
            cols, rows = instr.shape
            lines.append(f"  gemmini_extended_mvout({ref[dram.index]}, {_raw_local(local)}u, "
                         f"{cols}, {rows});")
            pending_writes.add(dram.index)
        elif op == "preload":
            bd, c = instr.operands
            bd_cols, bd_rows, c_cols, c_rows = instr.shape
            lines.append(f"  gemmini_extended_preload({_raw_local(bd)}u, {_raw_local(c)}u, "
                         f"{bd_cols}, {bd_rows}, {c_cols}, {c_rows});")
        elif op == "compute_preloaded":
            a, bd = instr.operands
            a_cols, a_rows, bd_cols, bd_rows = instr.shape
            lines.append(f"  gemmini_extended_compute_preloaded({_raw_local(a)}u, "
                         f"{_raw_local(bd)}u, {a_cols}, {a_rows}, {bd_cols}, {bd_rows});")
        else:
            raise ValueError(f"no C emission for RoCC op {op}")
    return lines


# --- driver --------------------------------------------------------------

def generate(kernel):
    template = os.path.join(TEMPLATE_DIR, f"{kernel}.c")
    text = open(template).read()
    if MARKER not in text:
        raise ValueError(f"{template}: no {MARKER} placeholder")

    program = lower_asm(os.path.join(ASM_DIR, f"{kernel}.asm.py"))
    try:
        lines = emit_instructions(program.instrs, dict(ROLES, **PER_KERNEL.get(kernel, {})))
    except KeyError as e:
        raise ValueError(f"{kernel}: dram role {e} has no buffer in the template") from e

    indent = " " * (text.index(MARKER) - text.rfind("\n", 0, text.index(MARKER)) - 1)
    body = ("\n" + indent).join(line.strip() for line in lines)

    text = f"// Generated from templates/swlib/{kernel}.c. Do not edit.\n\n" + text

    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, f"{kernel}.c")
    with open(out_path, "w") as f:
        f.write(text.replace(MARKER, body, 1))
    return out_path


def main():
    """Stage every kernel's C file quietly; return how many were staged."""
    names = sys.argv[1:] or KERNELS
    staged = 0
    for name in names:
        asm_path = os.path.join(ASM_DIR, f"{name}.asm.py")
        if not os.path.exists(asm_path):
            # compiled_asm/gemmini/swlib is rebuilt by the ACT backend, out of this
            # script's control -- a kernel can be renamed or merged away between runs.
            print(f"      skipped {name}: no {os.path.relpath(asm_path, ROOT)}")
            continue
        generate(name)
        staged += 1
    return staged


if __name__ == "__main__":
    main()
