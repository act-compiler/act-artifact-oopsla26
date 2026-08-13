# Getting Started with ACT

ACT generates a complete compiler backend for a tensor accelerator from its ISA description written in TAIDL.
The generated backend is a standalone binary that takes tiled XLA-HLO kernels as input and emits accelerator assembly, and no part of the compilation algorithm is specific to the accelerators evaluated in the paper.

This guide uses the QKV running example, whose ISA description is `accelerators/qkv.py` and whose kernel is `kernels/qkv/qkv.hlo`.
It is the same specification that `./scripts/kick-tires.sh` compiles end to end, so every command below can be run after Step 0 of `README.md`.

All commands below run inside the ACT Docker image, with this repository mounted at `/act`:

```bash
docker run --rm -it -v "$(pwd):/act" -w /act -e PYTHONPATH=/act \
    devanshdvj/act-oopsla26-artifact:amd64 bash
```

On arm64, use the `arm64` tag instead.

## Writing Custom ISAs in TAIDL

#### 1. Define the Data Models

An accelerator is an `act.taidl.Accelerator`, and each of its memories is a data model.
The off-chip memory `d0` is added automatically as a flat `u8` buffer, so only the on-chip memories are declared.

```python
# accelerators/qkv.py
from act.taidl import Accelerator
from act.generator import generate_backend

qkv = Accelerator("QKV")

# d1: 128 rows x 64 columns of bf16
qkv.add_data_model("d1", [128], [64], "bf16")

# d2: 64 rows x 64 columns of bf16
qkv.add_data_model("d2", [64], [64], "bf16")
```

The second argument is the addressable dimensions of the memory and the third is the unit dimensions held at each address, so `d1` holds 128 addressable vectors of 64 `bf16` elements.
A memory that is addressed along every dimension declares them all as addressable, as the Gemmini scratchpad and accumulator do:

```python
# accelerators/gemmini.py
gemmini.add_data_model("spad", [1024 * 16, 16], [], "s8")
gemmini.add_data_model("acc", [64 * 16, 16], [], "s32")
```

#### 2. Define the Instructions

Each instruction declares two kinds of attributes: computational attributes, which change what the instruction computes, and addressing attributes, which only select where its operands live.
`set_inputs` and `set_outputs` describe the operands as `[data model, [address], [shape]]`, and `add_semantics` gives the exact semantics of the instruction as an XLA-HLO computation.

```python
# (1) load_rm: Loads data from HBM (d0) in row-major format to d1
instr = qkv.add_instruction("load_rm", ["n"], ["addr_in", "addr_out"])
instr.set_inputs([["d0", ["@a.addr_in"], ["@c.n * 128"]]])  # u8[@c.n * 128]
instr.set_outputs([["d1", ["@a.addr_out"], ["@c.n"]]])  # bf16[@c.n, 64]
instr.add_semantics("""
ENTRY load_rm {
    %In1 = u8[`@c.n * 128`] parameter(0);
    %a = u8[`@c.n`,64,2] reshape(%In1);
    ROOT %Out0 = bf16[`@c.n`,64] bitcast_convert(%a);
}
""")
```

`@c.<name>` refers to a computational attribute and `@a.<name>` to an addressing attribute, and expressions over them are written between backticks.
Inside the semantics, `%In1`, `%In2`, ... are the inputs in the order they were declared, and the root of the computation is the output `%Out0`.
The search that ACT performs is driven entirely by these semantics, which is what makes the generated backend sound and complete for the ISA as described.

An instruction that overwrites one of its operands marks that operand as in-place, which lets the backend reuse the same address for the result:

```python
# accelerators/gemmini.py
instr = gemmini.add_instruction("mvin_acc_low_add", ["rows", "cols", "scale"], ["hbm_addr", "acc_addr"])
instr.set_inputs([["acc", ["@a.acc_addr", 0], ["@c.rows", "@c.cols"]],
                  ["d0", ["@a.hbm_addr"], ["@c.rows * @c.cols"]]])
instr.set_outputs([["acc", ["@a.acc_addr", 0], ["@c.rows", "@c.cols"]]])
instr.set_inplace([True, False])
```

#### 3. Generate the Compiler Backend

A specification ends with `generate_backend(qkv)`, so running it generates and builds the backend:

```bash
python accelerators/qkv.py
```

This emits the backend sources under `accelerators/targets/QKV/`, builds them with `cargo build --release`, and installs the binary at `accelerators/backends/QKV`:

```
      ACT-QKV built | 15s
```

#### 4. Write Kernels

Input kernels are tiled XLA-HLO modules whose tile shapes match the data models of the accelerator.

```
// kernels/qkv/qkv.hlo
HloModule qkv_attention, entry_computation_layout={(bf16[64,64]{1,0}, bf16[64,64]{1,0}, bf16[64,64]{1,0})->bf16[64,64]{1,0}}

// Helper function for reduce_sum
%reduce_add (x: bf16[], y: bf16[]) -> bf16[] {
  %x = bf16[] parameter(0)
  %y = bf16[] parameter(1)
  ROOT %sum = bf16[] add(%x, %y)
}

ENTRY main {
  // Input tensors
  %q = bf16[64,64] parameter(0)
  %k = bf16[64,64] parameter(1)
  %v = bf16[64,64] parameter(2)

  // Step 1: Compute attention scores S = Q × K^T
  %k_transpose = bf16[64,64] transpose(%k), dimensions={1,0}
  %scores = bf16[64,64] dot(%q, %k_transpose), lhs_contracting_dims={1}, rhs_contracting_dims={0}

  // Step 2: Apply softmax normalization
  %scores_exp = bf16[64,64] exponential(%scores)

  %zero = bf16[] constant(0)
  %sum = bf16[64] reduce(%scores_exp, %zero), dimensions={1}, to_apply=%reduce_add

  %sum_broadcast = bf16[64,64] broadcast(%sum), dimensions={0}
  %probs = bf16[64,64] divide(%scores_exp, %sum_broadcast)

  // Step 3: Compute weighted sum O = P × V
  ROOT %output = bf16[64,64] dot(%probs, %v), lhs_contracting_dims={1}, rhs_contracting_dims={0}
}
```

#### 5. Compile the Kernels

The generated backend takes one kernel and writes one assembly file:

```bash
./accelerators/backends/QKV --input kernels/qkv/qkv.hlo --output compiled_asm/qkv/qkv.asm.py
```

The emitted assembly is a `@kernel`-decorated function.
The decorator records the HBM footprint and the input, constant and output tensors of the kernel, and each `api.<instruction>` call is one instruction of the ISA with its attributes bound:

```python
# compiled_asm/qkv/qkv.asm.py
def qkv_attention(kernel, api):
    @kernel(hbm=32768,
            input=[
                {'addr': 0, 'shape': (64, 64), 'dtype': jnp.bfloat16},
                {'addr': 8192, 'shape': (64, 64), 'dtype': jnp.bfloat16},
                {'addr': 16384, 'shape': (64, 64), 'dtype': jnp.bfloat16},
            ],
            constant=[],
            output=[
                {'addr': 24576, 'shape': (64, 64), 'dtype': jnp.bfloat16},
            ]
            )
    def qkv_attention_():
        api.load_rm(n = 64, addr_in = 0, addr_out = 64)
        api.load_cm(n = 64, addr_in = 8192, addr_out = 0)
        api.gemm(addr_1 = 64, addr_2 = 0, addr_out = 0)
        api.softmax(n = 64, addr = 0)
        api.mov(n = 64, addr_in = 0, addr_out = 64)
        api.load_rm(n = 64, addr_in = 16384, addr_out = 0)
        api.gemm(addr_1 = 64, addr_2 = 0, addr_out = 0)
        api.mov(n = 64, addr_in = 0, addr_out = 0)
        api.store_rm(n = 64, addr_in = 0, addr_out = 24576)

    return qkv_attention_
```

#### 6. Inspect a Compilation

`--stats` reports the search statistics and the per-phase timings of the two compilation phases on stdout:

```
[STATS] total_time=21.83ms
[STATS] rewrite_iterations=3
[STATS] egraph_nodes=118
[STATS] candidates_generated=15
[STATS] best_cost=32
[STATS] best_found_at=10.71ms
[STATS] M1_Initializer=0.067ms (1 calls)
[STATS] M2_Rewriter=0.205ms (3 calls)
[STATS] M3_Extractor=1.388ms (9 calls)
[STATS] M4_TopoSort=0.649ms (15 calls)
[STATS] M5_CSPGen=1.017ms (15 calls)
[STATS] MX_Solver=1.364ms (15 calls)
[STATS] M6_Emitter=1.701ms (15 calls)
[STATS] MC_CostModel=0.379ms (15 calls)
```

`--log <dir>` keeps the intermediates of the compilation in `<dir>` instead of a temporary directory: `log.txt`, a `metadata.json` with the input and output specification of the kernel, and a numbered `.pii` and `.py` pair per candidate, holding the instruction sequence the extractor found and the assembly emitted from it.
`--stop-at-first` returns the first valid assembly instead of searching for the cheapest one.

The exit code of the backend is the compilation result:

| Exit code | Meaning                                            |
| --------- | -------------------------------------------------- |
| 0         | assembly written to `--output`                     |
| 1         | usage or internal error                            |
| 2         | the extractor produced no candidates               |
| 3         | the candidates had no ISA instructions             |
| 4         | in-place validation rejected every candidate       |
| 5         | the allocation CSP was infeasible for every candidate |
| 6         | assembly emission failed                           |
| 7         | the emitted assembly was not parseable             |

On exits 2 to 7 the backend prints a single `Error:` line to stderr naming the input file and the stage that failed.

## TAIDL API Reference

### `Accelerator`

- `Accelerator(name)` - a new accelerator; the off-chip memory `d0` is added automatically as a flat `u8` buffer.
- `add_data_model(name, addressable_dims, unit_dims, dtype)` - add an on-chip memory.
- `add_instruction(name, computational_attrs, addressing_attrs)` - add an instruction and return it.

### `Instruction`

- `set_inputs([[data_model, [address], [shape]], ...])` - the operands read by the instruction.
- `set_outputs([[data_model, [address], [shape]], ...])` - the operands written by the instruction.
- `set_inplace([bool, ...])` - mark which inputs the instruction overwrites; one flag per input.
- `add_semantics(hlo)` - the XLA-HLO semantics of the instruction, parsed immediately.

### Data Types

`s8`, `s16`, `s32`, `u8`, `u16`, `u32`, `f16`, `f32`, `bf16`, `pred`.

### Operations in ISA Semantics

**Element-wise:** `add`, `subtract`, `multiply`, `divide`, `power`, `maximum`, `minimum`, `negate`, `abs`, `exp`, `exponential`, `logistic`, `tanh`, `log-plus-one`, `and`, `or`, `xor`, `shift-left`, `shift-right-logical`, `shift-right-arithmetic`.

**Shape and layout:** `reshape`, `transpose`, `slice`, `concatenate`, `broadcast`, `dynamic_update_slice`, `copy`.

**Type:** `convert`, `bitcast_convert`.

**Linear algebra and reductions:** `dot`, `reduce`, `reduce_add`, `reduce_max`, `reduce_and`, `reduce_or`.

**Selection and constants:** `compare`, `select`, `select_lt`, `select_eq_var`, `constant`, `iota`, `parameter`.

### Operations in Input Kernels

The HLO parser of the generated backend accepts `parameter`, `constant`, `iota`, `broadcast`, `reshape`, `transpose`, `slice`, `dynamic-slice`, `dynamic-update-slice`, `concatenate`, `reverse`, `convert`, `copy`, `negate`, `abs`, `exponential`, `logistic`, `tanh`, `clamp`, `compare`, `select`, `reduce`, `dot`, and the element-wise binary operations `add`, `subtract`, `multiply`, `divide`, `power`, `maximum`, `minimum`, `and`, `or`, `xor`, `shift-left`, `shift-right-logical`, `shift-right-arithmetic`.

## Further Reference

The public ACT repository at [https://github.com/act-compiler/act](https://github.com/act-compiler/act) hosts the maintained releases of ACT and TAIDL, along with tutorials that go further than this guide.
