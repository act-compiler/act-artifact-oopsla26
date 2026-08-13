"""NKI (AWS Trainium) Accelerator ISA Definition"""

from act.taidl import Accelerator
from act.generator import generate_backend

nki = Accelerator("NKI")

# SBUF as f32: partition_dim=128, free_dim=22528 f32 elements (=90112 bytes)
nki.add_data_model("sbuf", [128, 22528], [], "f32")


# --- Load / Store (f32) ---

# (1) load_sbuf_f32: HBM (d0) -> SBUF, converting u8 to f32
instr = nki.add_instruction("load_sbuf_f32", ["n"], ["hbm_addr", "sbuf_addr"])
instr.set_inputs([["d0", ["@a.hbm_addr"], ["@c.n * 512"]]])
instr.set_outputs([["sbuf", [0, "@a.sbuf_addr"], [128, "@c.n"]]])
instr.add_semantics("""
ENTRY load_sbuf_f32 {
    %In1 = u8[`@c.n * 512`] parameter(0);
    %r1 = u8[128, `@c.n`, 4] reshape(%In1);
    ROOT %Out0 = f32[128, `@c.n`] bitcast_convert(%r1);
}
""")

# (2) store_sbuf_f32: SBUF -> HBM (d0), converting f32 to u8
instr = nki.add_instruction("store_sbuf_f32", ["n"], ["hbm_addr", "sbuf_addr"])
instr.set_inputs([["sbuf", [0, "@a.sbuf_addr"], [128, "@c.n"]]])
instr.set_outputs([["d0", ["@a.hbm_addr"], ["@c.n * 512"]]])
instr.add_semantics("""
ENTRY store_sbuf_f32 {
    %In1 = f32[128, `@c.n`] parameter(0);
    %r1 = u8[128, `@c.n`, 4] bitcast_convert(%In1);
    ROOT %Out0 = u8[`@c.n * 512`] reshape(%r1);
}
""")


# --- Load / Store (typed, non-f32) ---
# SBUF tiles carry the dtype of the producing instruction's ROOT; the data
# model's f32 declaration is capacity accounting only.

# (3) load_sbuf_u32: HBM (d0) -> SBUF as u32
instr = nki.add_instruction("load_sbuf_u32", ["n"], ["hbm_addr", "sbuf_addr"])
instr.set_inputs([["d0", ["@a.hbm_addr"], ["@c.n * 512"]]])
instr.set_outputs([["sbuf", [0, "@a.sbuf_addr"], [128, "@c.n"]]])
instr.add_semantics("""
ENTRY load_sbuf_u32 {
    %In1 = u8[`@c.n * 512`] parameter(0);
    %r1 = u8[128, `@c.n`, 4] reshape(%In1);
    ROOT %Out0 = u32[128, `@c.n`] bitcast_convert(%r1);
}
""")

# (4) store_sbuf_u32: SBUF u32 -> HBM (d0)
instr = nki.add_instruction("store_sbuf_u32", ["n"], ["hbm_addr", "sbuf_addr"])
instr.set_inputs([["sbuf", [0, "@a.sbuf_addr"], [128, "@c.n"]]])
instr.set_outputs([["d0", ["@a.hbm_addr"], ["@c.n * 512"]]])
instr.add_semantics("""
ENTRY store_sbuf_u32 {
    %In1 = u32[128, `@c.n`] parameter(0);
    %r1 = u8[128, `@c.n`, 4] bitcast_convert(%In1);
    ROOT %Out0 = u8[`@c.n * 512`] reshape(%r1);
}
""")


# --- Elementwise f32 ---

# (5) add_f32: elementwise f32 add
instr = nki.add_instruction("add_f32", ["n"], ["sbuf_a", "sbuf_b", "sbuf_out"])
instr.set_inputs([["sbuf", [0, "@a.sbuf_a"], [128, "@c.n"]],
                  ["sbuf", [0, "@a.sbuf_b"], [128, "@c.n"]]])
instr.set_outputs([["sbuf", [0, "@a.sbuf_out"], [128, "@c.n"]]])
instr.add_semantics("""
ENTRY add_f32 {
    %In1 = f32[128, `@c.n`] parameter(0);
    %In2 = f32[128, `@c.n`] parameter(1);
    ROOT %Out0 = f32[128, `@c.n`] add(%In1, %In2);
}
""")

# (6) multiply_f32: elementwise f32 multiply
instr = nki.add_instruction("multiply_f32", ["n"], ["sbuf_a", "sbuf_b", "sbuf_out"])
instr.set_inputs([["sbuf", [0, "@a.sbuf_a"], [128, "@c.n"]],
                  ["sbuf", [0, "@a.sbuf_b"], [128, "@c.n"]]])
instr.set_outputs([["sbuf", [0, "@a.sbuf_out"], [128, "@c.n"]]])
instr.add_semantics("""
ENTRY multiply_f32 {
    %In1 = f32[128, `@c.n`] parameter(0);
    %In2 = f32[128, `@c.n`] parameter(1);
    ROOT %Out0 = f32[128, `@c.n`] multiply(%In1, %In2);
}
""")

# (7) subtract_f32: elementwise f32 subtract
instr = nki.add_instruction("subtract_f32", ["n"], ["sbuf_a", "sbuf_b", "sbuf_out"])
instr.set_inputs([["sbuf", [0, "@a.sbuf_a"], [128, "@c.n"]],
                  ["sbuf", [0, "@a.sbuf_b"], [128, "@c.n"]]])
instr.set_outputs([["sbuf", [0, "@a.sbuf_out"], [128, "@c.n"]]])
instr.add_semantics("""
ENTRY subtract_f32 {
    %In1 = f32[128, `@c.n`] parameter(0);
    %In2 = f32[128, `@c.n`] parameter(1);
    ROOT %Out0 = f32[128, `@c.n`] subtract(%In1, %In2);
}
""")


# --- Copy ---

# (8) copy_f32: copy f32 data within sbuf
instr = nki.add_instruction("copy_f32", ["n"], ["sbuf_in", "sbuf_out"])
instr.set_inputs([["sbuf", [0, "@a.sbuf_in"], [128, "@c.n"]]])
instr.set_outputs([["sbuf", [0, "@a.sbuf_out"], [128, "@c.n"]]])
instr.add_semantics("""
ENTRY copy_f32 {
    %In1 = f32[128, `@c.n`] parameter(0);
    ROOT %Out0 = f32[128, `@c.n`] copy(%In1);
}
""")

# (9) copy_u32: copy u32 data within sbuf
instr = nki.add_instruction("copy_u32", ["n"], ["sbuf_in", "sbuf_out"])
instr.set_inputs([["sbuf", [0, "@a.sbuf_in"], [128, "@c.n"]]])
instr.set_outputs([["sbuf", [0, "@a.sbuf_out"], [128, "@c.n"]]])
instr.add_semantics("""
ENTRY copy_u32 {
    %In1 = u32[128, `@c.n`] parameter(0);
    ROOT %Out0 = u32[128, `@c.n`] copy(%In1);
}
""")


# --- Broadcast load ---

# (10) broadcast_load_f32: load f32[1,n] from HBM, broadcast to f32[128,n] in sbuf
# In NKI this maps to nl.load() with broadcast along par_dim
instr = nki.add_instruction("broadcast_load_f32", ["n"], ["hbm_addr", "sbuf_out"])
instr.set_inputs([["d0", ["@a.hbm_addr"], ["@c.n * 4"]]])
instr.set_outputs([["sbuf", [0, "@a.sbuf_out"], [128, "@c.n"]]])
instr.add_semantics("""
ENTRY broadcast_load_f32 {
    %In1 = u8[`@c.n * 4`] parameter(0);
    %r1 = u8[1, `@c.n`, 4] reshape(%In1);
    %a = f32[1, `@c.n`] bitcast_convert(%r1);
    ROOT %Out0 = f32[128, `@c.n`] broadcast(%a), dimensions={0,1};
}
""")

# --- More binary f32 ops ---

# (11) maximum_f32
instr = nki.add_instruction("maximum_f32", ["n"], ["sbuf_a", "sbuf_b", "sbuf_out"])
instr.set_inputs([["sbuf", [0, "@a.sbuf_a"], [128, "@c.n"]],
                  ["sbuf", [0, "@a.sbuf_b"], [128, "@c.n"]]])
instr.set_outputs([["sbuf", [0, "@a.sbuf_out"], [128, "@c.n"]]])
instr.add_semantics("""
ENTRY maximum_f32 {
    %In1 = f32[128, `@c.n`] parameter(0);
    %In2 = f32[128, `@c.n`] parameter(1);
    ROOT %Out0 = f32[128, `@c.n`] maximum(%In1, %In2);
}
""")

# (12) minimum_f32
instr = nki.add_instruction("minimum_f32", ["n"], ["sbuf_a", "sbuf_b", "sbuf_out"])
instr.set_inputs([["sbuf", [0, "@a.sbuf_a"], [128, "@c.n"]],
                  ["sbuf", [0, "@a.sbuf_b"], [128, "@c.n"]]])
instr.set_outputs([["sbuf", [0, "@a.sbuf_out"], [128, "@c.n"]]])
instr.add_semantics("""
ENTRY minimum_f32 {
    %In1 = f32[128, `@c.n`] parameter(0);
    %In2 = f32[128, `@c.n`] parameter(1);
    ROOT %Out0 = f32[128, `@c.n`] minimum(%In1, %In2);
}
""")

# (13) divide_f32
instr = nki.add_instruction("divide_f32", ["n"], ["sbuf_a", "sbuf_b", "sbuf_out"])
instr.set_inputs([["sbuf", [0, "@a.sbuf_a"], [128, "@c.n"]],
                  ["sbuf", [0, "@a.sbuf_b"], [128, "@c.n"]]])
instr.set_outputs([["sbuf", [0, "@a.sbuf_out"], [128, "@c.n"]]])
instr.add_semantics("""
ENTRY divide_f32 {
    %In1 = f32[128, `@c.n`] parameter(0);
    %In2 = f32[128, `@c.n`] parameter(1);
    ROOT %Out0 = f32[128, `@c.n`] divide(%In1, %In2);
}
""")

# (14) power_f32
instr = nki.add_instruction("power_f32", ["n"], ["sbuf_a", "sbuf_b", "sbuf_out"])
instr.set_inputs([["sbuf", [0, "@a.sbuf_a"], [128, "@c.n"]],
                  ["sbuf", [0, "@a.sbuf_b"], [128, "@c.n"]]])
instr.set_outputs([["sbuf", [0, "@a.sbuf_out"], [128, "@c.n"]]])
instr.add_semantics("""
ENTRY power_f32 {
    %In1 = f32[128, `@c.n`] parameter(0);
    %In2 = f32[128, `@c.n`] parameter(1);
    ROOT %Out0 = f32[128, `@c.n`] power(%In1, %In2);
}
""")


# --- Unary f32 ops ---

# (15) negate_f32
instr = nki.add_instruction("negate_f32", ["n"], ["sbuf_in", "sbuf_out"])
instr.set_inputs([["sbuf", [0, "@a.sbuf_in"], [128, "@c.n"]]])
instr.set_outputs([["sbuf", [0, "@a.sbuf_out"], [128, "@c.n"]]])
instr.add_semantics("""
ENTRY negate_f32 {
    %In1 = f32[128, `@c.n`] parameter(0);
    ROOT %Out0 = f32[128, `@c.n`] negate(%In1);
}
""")

# (16) exponential_f32
instr = nki.add_instruction("exponential_f32", ["n"], ["sbuf_in", "sbuf_out"])
instr.set_inputs([["sbuf", [0, "@a.sbuf_in"], [128, "@c.n"]]])
instr.set_outputs([["sbuf", [0, "@a.sbuf_out"], [128, "@c.n"]]])
instr.add_semantics("""
ENTRY exponential_f32 {
    %In1 = f32[128, `@c.n`] parameter(0);
    ROOT %Out0 = f32[128, `@c.n`] exponential(%In1);
}
""")

# (17) logistic_f32
instr = nki.add_instruction("logistic_f32", ["n"], ["sbuf_in", "sbuf_out"])
instr.set_inputs([["sbuf", [0, "@a.sbuf_in"], [128, "@c.n"]]])
instr.set_outputs([["sbuf", [0, "@a.sbuf_out"], [128, "@c.n"]]])
instr.add_semantics("""
ENTRY logistic_f32 {
    %In1 = f32[128, `@c.n`] parameter(0);
    ROOT %Out0 = f32[128, `@c.n`] logistic(%In1);
}
""")

# (18) tanh_f32
instr = nki.add_instruction("tanh_f32", ["n"], ["sbuf_in", "sbuf_out"])
instr.set_inputs([["sbuf", [0, "@a.sbuf_in"], [128, "@c.n"]]])
instr.set_outputs([["sbuf", [0, "@a.sbuf_out"], [128, "@c.n"]]])
instr.add_semantics("""
ENTRY tanh_f32 {
    %In1 = f32[128, `@c.n`] parameter(0);
    ROOT %Out0 = f32[128, `@c.n`] tanh(%In1);
}
""")

# (19) log_plus_one_f32
instr = nki.add_instruction("log_plus_one_f32", ["n"], ["sbuf_in", "sbuf_out"])
instr.set_inputs([["sbuf", [0, "@a.sbuf_in"], [128, "@c.n"]]])
instr.set_outputs([["sbuf", [0, "@a.sbuf_out"], [128, "@c.n"]]])
instr.add_semantics("""
ENTRY log_plus_one_f32 {
    %In1 = f32[128, `@c.n`] parameter(0);
    ROOT %Out0 = f32[128, `@c.n`] log-plus-one(%In1);
}
""")

# (20) abs_f32
instr = nki.add_instruction("abs_f32", ["n"], ["sbuf_in", "sbuf_out"])
instr.set_inputs([["sbuf", [0, "@a.sbuf_in"], [128, "@c.n"]]])
instr.set_outputs([["sbuf", [0, "@a.sbuf_out"], [128, "@c.n"]]])
instr.add_semantics("""
ENTRY abs_f32 {
    %In1 = f32[128, `@c.n`] parameter(0);
    ROOT %Out0 = f32[128, `@c.n`] abs(%In1);
}
""")

# (21) convert_f32
instr = nki.add_instruction("convert_f32", ["n"], ["sbuf_in", "sbuf_out"])
instr.set_inputs([["sbuf", [0, "@a.sbuf_in"], [128, "@c.n"]]])
instr.set_outputs([["sbuf", [0, "@a.sbuf_out"], [128, "@c.n"]]])
instr.add_semantics("""
ENTRY convert_f32 {
    %In1 = f32[128, `@c.n`] parameter(0);
    ROOT %Out0 = f32[128, `@c.n`] convert(%In1);
}
""")


# --- Reduction ---

# (22) reduce_add_f32: reduce along free dimension (dim 1)
# In NKI this maps to nisa.tensor_reduce(op=np.add, axis=[1])
instr = nki.add_instruction("reduce_add_f32", ["n"], ["sbuf_in", "sbuf_out"])
instr.set_inputs([["sbuf", [0, "@a.sbuf_in"], [128, "@c.n"]]])
instr.set_outputs([["sbuf", [0, "@a.sbuf_out"], [128, 1]]])
instr.add_semantics("""
ENTRY reduce_add_f32 {
    %In1 = f32[128, `@c.n`] parameter(0);
    ROOT %Out0 = f32[128] reduce_add(%In1), dimensions={1};
}
""")

# (22b) reduce_max_f32: reduce-max along free dimension (dim 1)
# In NKI this maps to nisa.tensor_reduce(op=np.maximum, axis=[1])
instr = nki.add_instruction("reduce_max_f32", ["n"], ["sbuf_in", "sbuf_out"])
instr.set_inputs([["sbuf", [0, "@a.sbuf_in"], [128, "@c.n"]]])
instr.set_outputs([["sbuf", [0, "@a.sbuf_out"], [128, 1]]])
instr.add_semantics("""
ENTRY reduce_max_f32 {
    %In1 = f32[128, `@c.n`] parameter(0);
    ROOT %Out0 = f32[128] reduce_max(%In1), dimensions={1};
}
""")


# --- Ternary ---

# (23) select_f32: select with f32 pred (converts back to pred internally)
# In NKI this maps to nl.where()
# Pattern: (select (convert_? ?a) ?b ?c) -- the convert goes f32 -> pred
instr = nki.add_instruction("select_f32", ["n"], ["sbuf_pred", "sbuf_true", "sbuf_false", "sbuf_out"])
instr.set_inputs([["sbuf", [0, "@a.sbuf_pred"], [128, "@c.n"]],
                  ["sbuf", [0, "@a.sbuf_true"], [128, "@c.n"]],
                  ["sbuf", [0, "@a.sbuf_false"], [128, "@c.n"]]])
instr.set_outputs([["sbuf", [0, "@a.sbuf_out"], [128, "@c.n"]]])
instr.add_semantics("""
ENTRY select_f32 {
    %In1 = f32[128, `@c.n`] parameter(0);
    %pred = pred[128, `@c.n`] convert(%In1);
    %In2 = f32[128, `@c.n`] parameter(1);
    %In3 = f32[128, `@c.n`] parameter(2);
    ROOT %Out0 = f32[128, `@c.n`] select(%pred, %In2, %In3);
}
""")


# --- Compare ---

# (24) compare_f32: compare two f32 tensors, output f32 (via convert of pred)
# In NKI this maps to nl.less() with a convert to f32
# Pattern: (convert_? (compare_? ?a ?b)) -- matches after ir2ir rule 19 introduces convert
instr = nki.add_instruction("compare_f32", ["n"], ["sbuf_a", "sbuf_b", "sbuf_out"])
instr.set_inputs([["sbuf", [0, "@a.sbuf_a"], [128, "@c.n"]],
                  ["sbuf", [0, "@a.sbuf_b"], [128, "@c.n"]]])
instr.set_outputs([["sbuf", [0, "@a.sbuf_out"], [128, "@c.n"]]])
instr.add_semantics("""
ENTRY compare_f32 {
    %In1 = f32[128, `@c.n`] parameter(0);
    %In2 = f32[128, `@c.n`] parameter(1);
    %cmp = pred[128, `@c.n`] compare(%In1, %In2);
    ROOT %Out0 = f32[128, `@c.n`] convert(%cmp);
}
""")


# (26) store_1d_f32: store 1D f32[128] result to HBM
# In NKI this maps to nl.store() of a 1D tensor (e.g. reduce output)
instr = nki.add_instruction("store_1d_f32", [], ["hbm_addr", "sbuf_addr"])
instr.set_inputs([["sbuf", [0, "@a.sbuf_addr"], [128, 1]]])
instr.set_outputs([["d0", ["@a.hbm_addr"], ["512"]]])
instr.add_semantics("""
ENTRY store_1d_f32 {
    %In1 = f32[128] parameter(0);
    %r1 = u8[128, 4] bitcast_convert(%In1);
    ROOT %Out0 = u8[512] reshape(%r1);
}
""")


# --- Typed movement families (s32/u16/u8/pred; u32 above) ---
# SBUF tiles carry the ROOT dtype of the producing instruction; one f32 SBUF
# cell is accounted per element regardless of width.
# In NKI these map to nl.load / nl.store / nl.copy with typed tiles.

TYPED = [("s32", 4), ("u16", 2), ("u8", 1), ("pred", 1)]

# The initializer's byte view omits the trailing size dim for 1-byte dtypes.
def _bview(dims, sz):
    return f"{dims}, {sz}" if sz != 1 else dims

for _t, _sz in TYPED:
    instr = nki.add_instruction(f"load_sbuf_{_t}", ["n"], ["hbm_addr", "sbuf_addr"])
    instr.set_inputs([["d0", ["@a.hbm_addr"], [f"@c.n * {128 * _sz}"]]])
    instr.set_outputs([["sbuf", [0, "@a.sbuf_addr"], [128, "@c.n"]]])
    instr.add_semantics(f"""
ENTRY load_sbuf_{_t} {{
    %In1 = u8[`@c.n * {128 * _sz}`] parameter(0);
    %r1 = u8[{_bview("128, `@c.n`", _sz)}] reshape(%In1);
    ROOT %Out0 = {_t}[128, `@c.n`] bitcast_convert(%r1);
}}
""")

    instr = nki.add_instruction(f"store_sbuf_{_t}", ["n"], ["hbm_addr", "sbuf_addr"])
    instr.set_inputs([["sbuf", [0, "@a.sbuf_addr"], [128, "@c.n"]]])
    instr.set_outputs([["d0", ["@a.hbm_addr"], [f"@c.n * {128 * _sz}"]]])
    instr.add_semantics(f"""
ENTRY store_sbuf_{_t} {{
    %In1 = {_t}[128, `@c.n`] parameter(0);
    %r1 = u8[{_bview("128, `@c.n`", _sz)}] bitcast_convert(%In1);
    ROOT %Out0 = u8[`@c.n * {128 * _sz}`] reshape(%r1);
}}
""")

    instr = nki.add_instruction(f"store_1d_{_t}", [], ["hbm_addr", "sbuf_addr"])
    instr.set_inputs([["sbuf", [0, "@a.sbuf_addr"], [128, 1]]])
    instr.set_outputs([["d0", ["@a.hbm_addr"], [f"{128 * _sz}"]]])
    instr.add_semantics(f"""
ENTRY store_1d_{_t} {{
    %In1 = {_t}[128] parameter(0);
    %r1 = u8[{_bview("128", _sz)}] bitcast_convert(%In1);
    ROOT %Out0 = u8[{128 * _sz}] reshape(%r1);
}}
""")

# store_1d_u32: 1D u32[128] result to HBM
instr = nki.add_instruction("store_1d_u32", [], ["hbm_addr", "sbuf_addr"])
instr.set_inputs([["sbuf", [0, "@a.sbuf_addr"], [128, 1]]])
instr.set_outputs([["d0", ["@a.hbm_addr"], ["512"]]])
instr.add_semantics("""
ENTRY store_1d_u32 {
    %In1 = u32[128] parameter(0);
    %r1 = u8[128, 4] bitcast_convert(%In1);
    ROOT %Out0 = u8[512] reshape(%r1);
}
""")

# broadcast_load_<t>: load [1,n] from HBM, broadcast to [128,n] in sbuf
# In NKI this maps to nl.load() with broadcast along par_dim
for _t, _sz in [("u32", 4), ("s32", 4), ("u16", 2), ("u8", 1), ("pred", 1)]:
    _bytes = f"@c.n * {_sz}" if _sz > 1 else "@c.n"
    instr = nki.add_instruction(f"broadcast_load_{_t}", ["n"], ["hbm_addr", "sbuf_out"])
    instr.set_inputs([["d0", ["@a.hbm_addr"], [_bytes]]])
    instr.set_outputs([["sbuf", [0, "@a.sbuf_out"], [128, "@c.n"]]])
    instr.add_semantics(f"""
ENTRY broadcast_load_{_t} {{
    %In1 = u8[`{_bytes}`] parameter(0);
    %r1 = u8[{_bview("1, `@c.n`", _sz)}] reshape(%In1);
    %a = {_t}[1, `@c.n`] bitcast_convert(%r1);
    ROOT %Out0 = {_t}[128, `@c.n`] broadcast(%a), dimensions={{0,1}};
}}
""")

# copy_<t>: copy typed data within sbuf
for _t in ["s32", "pred"]:
    instr = nki.add_instruction(f"copy_{_t}", ["n"], ["sbuf_in", "sbuf_out"])
    instr.set_inputs([["sbuf", [0, "@a.sbuf_in"], [128, "@c.n"]]])
    instr.set_outputs([["sbuf", [0, "@a.sbuf_out"], [128, "@c.n"]]])
    instr.add_semantics(f"""
ENTRY copy_{_t} {{
    %In1 = {_t}[128, `@c.n`] parameter(0);
    ROOT %Out0 = {_t}[128, `@c.n`] copy(%In1);
}}
""")


# --- Typed elementwise ---
# In NKI: nl.bitwise_and/or/xor (bitvec, exact), nl.logical_and for pred,
# nl.add / nl.multiply with integer dtypes.

for _name, _op, _t in [
    ("and_u32", "and", "u32"), ("or_u32", "or", "u32"), ("xor_u32", "xor", "u32"),
    ("and_s32", "and", "s32"), ("and_pred", "and", "pred"),
    ("add_u32", "add", "u32"), ("add_s32", "add", "s32"),
    ("multiply_u32", "multiply", "u32"),
]:
    instr = nki.add_instruction(_name, ["n"], ["sbuf_a", "sbuf_b", "sbuf_out"])
    instr.set_inputs([["sbuf", [0, "@a.sbuf_a"], [128, "@c.n"]],
                      ["sbuf", [0, "@a.sbuf_b"], [128, "@c.n"]]])
    instr.set_outputs([["sbuf", [0, "@a.sbuf_out"], [128, "@c.n"]]])
    instr.add_semantics(f"""
ENTRY {_name} {{
    %In1 = {_t}[128, `@c.n`] parameter(0);
    %In2 = {_t}[128, `@c.n`] parameter(1);
    ROOT %Out0 = {_t}[128, `@c.n`] {_op}(%In1, %In2);
}}
""")



# --- Iota ---
# nisa.iota writes the index pattern straight to SBUF, where folding it to an HBM
# constant would spend a load instead.

for _t in ["u32", "s32"]:
    instr = nki.add_instruction(f"iota_{_t}", ["n"], ["sbuf_out"])
    instr.set_inputs([])
    instr.set_outputs([["sbuf", [0, "@a.sbuf_out"], [128, "@c.n"]]])
    instr.add_semantics(f"""
ENTRY iota_{_t} {{
    ROOT %Out0 = {_t}[128, `@c.n`] iota(), iota_dimension=0;
}}
""")


# --- Typed compare (LT) and select ---
# In NKI: nl.less with typed operands; nl.where with a bool tile.

for _t in ["s32", "u32", "f32"]:
    _name = f"compare_{_t}_pred" if _t == "f32" else f"compare_{_t}"
    instr = nki.add_instruction(_name, ["n"], ["sbuf_a", "sbuf_b", "sbuf_out"])
    instr.set_inputs([["sbuf", [0, "@a.sbuf_a"], [128, "@c.n"]],
                      ["sbuf", [0, "@a.sbuf_b"], [128, "@c.n"]]])
    instr.set_outputs([["sbuf", [0, "@a.sbuf_out"], [128, "@c.n"]]])
    instr.add_semantics(f"""
ENTRY {_name} {{
    %In1 = {_t}[128, `@c.n`] parameter(0);
    %In2 = {_t}[128, `@c.n`] parameter(1);
    ROOT %Out0 = pred[128, `@c.n`] compare(%In1, %In2);
}}
""")

# select_pred: select with a native pred condition
instr = nki.add_instruction("select_pred", ["n"], ["sbuf_pred", "sbuf_true", "sbuf_false", "sbuf_out"])
instr.set_inputs([["sbuf", [0, "@a.sbuf_pred"], [128, "@c.n"]],
                  ["sbuf", [0, "@a.sbuf_true"], [128, "@c.n"]],
                  ["sbuf", [0, "@a.sbuf_false"], [128, "@c.n"]]])
instr.set_outputs([["sbuf", [0, "@a.sbuf_out"], [128, "@c.n"]]])
instr.add_semantics("""
ENTRY select_pred {
    %In1 = pred[128, `@c.n`] parameter(0);
    %In2 = f32[128, `@c.n`] parameter(1);
    %In3 = f32[128, `@c.n`] parameter(2);
    ROOT %Out0 = f32[128, `@c.n`] select(%In1, %In2, %In3);
}
""")


# --- Typed reductions (free dim) ---
# In NKI: nisa.tensor_reduce(op=np.bitwise_or/np.bitwise_and/np.add, axis=[1]).

for _name, _op, _t in [
    ("reduce_or_u16", "reduce_or", "u16"), ("reduce_or_u8", "reduce_or", "u8"),
    ("reduce_and_pred", "reduce_and", "pred"), ("reduce_add_s32", "reduce_add", "s32"),
]:
    instr = nki.add_instruction(_name, ["n"], ["sbuf_in", "sbuf_out"])
    instr.set_inputs([["sbuf", [0, "@a.sbuf_in"], [128, "@c.n"]]])
    instr.set_outputs([["sbuf", [0, "@a.sbuf_out"], [128, 1]]])
    instr.add_semantics(f"""
ENTRY {_name} {{
    %In1 = {_t}[128, `@c.n`] parameter(0);
    ROOT %Out0 = {_t}[128] {_op}(%In1), dimensions={{1}};
}}
""")


# --- Typed converts ---
# In NKI: nl.copy(dtype=...) casts; pred results via nl.not_equal against 0.
# The int<->f32 pairs are what make ir2ir rules 20-22 (shift-as-pow) selectable.

for _src, _dst in [
    ("pred", "u32"), ("u32", "pred"), ("u32", "u16"), ("u16", "u32"),
    ("u32", "u8"), ("u8", "u32"), ("pred", "f32"),
    ("u32", "f32"), ("f32", "u32"), ("s32", "f32"), ("f32", "s32"),
]:
    instr = nki.add_instruction(f"convert_{_src}_{_dst}", ["n"], ["sbuf_in", "sbuf_out"])
    instr.set_inputs([["sbuf", [0, "@a.sbuf_in"], [128, "@c.n"]]])
    instr.set_outputs([["sbuf", [0, "@a.sbuf_out"], [128, "@c.n"]]])
    instr.add_semantics(f"""
ENTRY convert_{_src}_{_dst} {{
    %In1 = {_src}[128, `@c.n`] parameter(0);
    ROOT %Out0 = {_dst}[128, `@c.n`] convert(%In1);
}}
""")


# --- Slice ---
# Halve a [128,256] tile along the free dim: `_hi` takes columns 128..255.
# In NKI these map to nl.copy of a sliced tile view.
# The bounds are literal, so each rule only matches its own offset.

for _t in ["f32", "u32"]:
    for _suffix, _cols in [("", "0:128"), ("_hi", "128:256")]:
        instr = nki.add_instruction(f"slice_copy_{_t}{_suffix}", [], ["sbuf_in", "sbuf_out"])
        instr.set_inputs([["sbuf", [0, "@a.sbuf_in"], [128, 256]]])
        instr.set_outputs([["sbuf", [0, "@a.sbuf_out"], [128, 128]]])
        instr.add_semantics(f"""
ENTRY slice_copy_{_t}{_suffix} {{
    %In1 = {_t}[128, 256] parameter(0);
    ROOT %Out0 = {_t}[128, 128] slice(%In1), slice={{[0:128:1], [{_cols}:1]}};
}}
""")


# --- Tensor Engine (PSUM) ---
# PSUM as f32: partition_dim=128, free_dim=4096 f32 elements (=16384 bytes).
# The Tensor Engine reads both matmul operands from SBUF and writes PSUM only;
# its accumulation and results are always f32.

nki.add_data_model("psum", [128, 4096], [], "f32")

# nc_matmul: stationary^T @ moving on the 128x128 systolic array, SBUF -> PSUM
# In NKI this maps to nisa.nc_matmul(stationary, moving); the contraction
# (partition) axis is <=128, the stationary free axis <=128, the moving <=512.
instr = nki.add_instruction("nc_matmul", ["m", "n"], ["sbuf_stat", "sbuf_mov", "psum_out"])
instr.set_inputs([["sbuf", [0, "@a.sbuf_stat"], [128, "@c.m"]],
                  ["sbuf", [0, "@a.sbuf_mov"], [128, "@c.n"]]])
instr.set_outputs([["psum", [0, "@a.psum_out"], ["@c.m", "@c.n"]]])
instr.add_semantics("""
ENTRY nc_matmul {
    %In1 = f32[128, `@c.m`] parameter(0);
    %In2 = f32[128, `@c.n`] parameter(1);
    %t = f32[`@c.m`, 128] transpose(%In1), dimensions={1,0};
    ROOT %Out0 = f32[`@c.m`, `@c.n`] dot(%t, %In2);
}
""")

# nc_transpose: partition/free transpose on the Tensor Engine, SBUF -> PSUM
# In NKI this maps to nisa.nc_transpose(data), a matmul against the identity.
instr = nki.add_instruction("nc_transpose", ["n"], ["sbuf_in", "psum_out"])
instr.set_inputs([["sbuf", [0, "@a.sbuf_in"], [128, "@c.n"]]])
instr.set_outputs([["psum", [0, "@a.psum_out"], ["@c.n", 128]]])
instr.add_semantics("""
ENTRY nc_transpose {
    %In1 = f32[128, `@c.n`] parameter(0);
    ROOT %Out0 = f32[`@c.n`, 128] transpose(%In1), dimensions={1,0};
}
""")

# copy_psum_sbuf: drain a PSUM tile back into SBUF
# In NKI this maps to nl.copy(); the Vector Engine can read PSUM.
instr = nki.add_instruction("copy_psum_sbuf", ["n"], ["psum_in", "sbuf_out"])
instr.set_inputs([["psum", [0, "@a.psum_in"], [128, "@c.n"]]])
instr.set_outputs([["sbuf", [0, "@a.sbuf_out"], [128, "@c.n"]]])
instr.add_semantics("""
ENTRY copy_psum_sbuf {
    %In1 = f32[128, `@c.n`] parameter(0);
    ROOT %Out0 = f32[128, `@c.n`] copy(%In1);
}
""")


generate_backend(nki)
