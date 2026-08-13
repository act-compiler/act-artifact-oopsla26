"""Abstract Gemmini RoCC instruction stream, and front ends for ACT asm.py and hand-written C.

Both front ends lower to the same vocabulary -- the RoCC instructions the mesh actually
executes -- so an ACT kernel and its hand-written C counterpart can be compared directly.

Encodings follow ``gemmini-rocc-tests/include/gemmini.h``:

  gemmini_extended_mvin (funct 2) / mvin2 (funct 1) / mvin3 (funct 14)
      (dram_addr, spad_addr, cols, rows)
  gemmini_extended_mvout (funct 3)
      (dram_addr, spad_addr, cols, rows)
  gemmini_extended_preload (funct 6)
      (BD, C, BD_cols, BD_rows, C_cols, C_rows)
  gemmini_extended_compute_preloaded (funct 4) / _accumulated (funct 5)
      (A, BD, A_cols, A_rows, BD_cols, BD_rows)

The short forms default every shape argument to DIM; the upstream kernels write the same
operation both ways, e.g. matrix_ABC.c:125 ``gemmini_extended_mvout(OUT, OUT_sp_addr, DIM, DIM)``
against matrix_ABC+A.c:113 ``gemmini_mvout(OUT, OUT_sp_addr)``.

The accumulator is addressed by tagging the top bits of a scratchpad address: bit ADDR_LEN-1
selects the accumulator, bit ADDR_LEN-2 additionally selects accumulate-on-write, and an
all-ones address is the discard operand GARBAGE_ADDR.
"""

import ast
import re
from collections import Counter
from dataclasses import dataclass

DIM = 16
ADDR_LEN = 32

ACC_BIT = 1 << (ADDR_LEN - 1)
ACC_ACCUMULATE_BIT = 1 << (ADDR_LEN - 2)
# Reads the accumulator at its own s32 width; without it the readout narrows to elem_t.
ACC_FULL_WIDTH_BIT = 1 << (ADDR_LEN - 3)
GARBAGE_ADDR = (1 << ADDR_LEN) - 1


# --- addresses ---------------------------------------------------------------


@dataclass(frozen=True)
class Addr:
    """A RoCC address operand: a dram buffer, a scratchpad row, or an accumulator row."""

    space: str  # "dram" | "spad" | "acc" | "garbage"
    index: object = None
    accumulate: bool = False
    full_width: bool = False

    def __str__(self):
        if self.space == "garbage":
            return "garbage"
        if self.space == "acc":
            width = ":s32" if self.full_width else ""
            return f"acc[{self.index}]{'+' if self.accumulate else ''}{width}"
        return f"{self.space}[{self.index}]"


def decode_local(value):
    """Split a raw RoCC scratchpad operand into its spad / accumulator / garbage meaning."""
    value &= (1 << ADDR_LEN) - 1
    if value == GARBAGE_ADDR:
        return Addr("garbage")
    if value & ACC_BIT:
        return Addr("acc", value & ~(ACC_BIT | ACC_ACCUMULATE_BIT | ACC_FULL_WIDTH_BIT),
                    bool(value & ACC_ACCUMULATE_BIT), bool(value & ACC_FULL_WIDTH_BIT))
    return Addr("spad", value)


@dataclass(frozen=True)
class Instr:
    op: str
    operands: tuple
    shape: tuple

    def key(self):
        """Opcode plus shape -- what the mesh spends cycles on, independent of allocation."""
        return (self.op, self.shape)

    def __str__(self):
        ops = ", ".join(str(o) for o in self.operands)
        shape = ", ".join(str(s) for s in self.shape)
        return f"{self.op}({ops}; {shape})"


@dataclass
class Program:
    """A straight-line RoCC stream plus the configuration prologue it runs under."""

    name: str
    instrs: list
    config: list

    def mix(self):
        return Counter(i.key() for i in self.instrs)

    def order(self):
        return [i.key() for i in self.instrs]


# --- ACT asm.py front end ----------------------------------------------------

_API_CALL = re.compile(r"^\s*api\.(\w+)\((.*)\)\s*$")
_KWARG = re.compile(r"(\w+)\s*=\s*(-?\d+)")
_BUFFER_ADDR = re.compile(r"'addr'\s*:\s*(\d+)")
_BUFFER_LIST = re.compile(r"(input|constant|output)\s*=\s*\[(.*?)\]\s*,?\s*\n", re.S)


def _acc(addr, accumulate=False, full_width=False):
    return Addr("acc", addr, accumulate, full_width)


def _spad(addr):
    return Addr("spad", addr)


def _mv(op, dram, local, cols, rows):
    return Instr(op, (dram, local), (cols, rows))


def _matmul(c_dst, a_src, b_src, d_src, i, j, k):
    """One ACT matmul/mac becomes the preload + compute pair the hardware executes."""
    bd = d_src if d_src is not None else Addr("garbage")
    return [
        Instr("preload", (b_src, c_dst), (j, k, j, i)),
        Instr("compute_preloaded", (a_src, bd), (k, i, j, i)),
    ]


def lower_asm(path):
    """Read an ACT-generated asm.py and lower its api.* calls to a RoCC stream."""
    text = open(path).read()

    roles = {}
    for kind, body in _BUFFER_LIST.findall(text):
        for n, addr in enumerate(_BUFFER_ADDR.findall(body)):
            roles.setdefault((kind, int(addr)), f"{kind}{n}")

    def dram(addr, write=False):
        kind = "output" if write else "input"
        role = roles.get((kind, addr)) or roles.get(("constant", addr))
        if role is None:
            role = roles.get(("output", addr)) or roles.get(("input", addr))
        return Addr("dram", role if role else f"hbm{addr}")

    instrs = []
    for line in text.splitlines():
        m = _API_CALL.match(line)
        if not m:
            continue
        op, args = m.group(1), dict((k, int(v)) for k, v in _KWARG.findall(m.group(2)))
        rows, cols = args.get("rows"), args.get("cols")
        hbm, sp, acc = args.get("hbm_addr"), args.get("sp_addr"), args.get("acc_addr")

        if op == "mvin_spad":
            instrs.append(_mv("mvin", dram(hbm), _spad(sp), cols, rows))
        elif op == "mvin_acc":
            instrs.append(_mv("mvin", dram(hbm), _acc(acc, full_width=True), cols, rows))
        elif op == "mvin_acc_low":
            instrs.append(_mv("mvin2", dram(hbm), _acc(acc), cols, rows))
        elif op == "mvin_acc_low_add":
            instrs.append(_mv("mvin2", dram(hbm), _acc(acc, True), cols, rows))
        elif op in ("mvout_spad", "mvout_spad_relu"):
            instrs.append(_mv("mvout", dram(hbm, True), _spad(sp), cols, rows))
        elif op in ("mvout_acc", "mvout_acc_relu"):
            instrs.append(_mv("mvout", dram(hbm, True), _acc(acc, full_width=True), cols, rows))
        elif op in ("mvout_acc_low", "mvout_acc_low_relu"):
            instrs.append(_mv("mvout", dram(hbm, True), _acc(acc), cols, rows))
        elif op in ("matmul8", "mac8", "matmul32", "mac32"):
            to_acc = op.endswith("32")
            dst = _acc(args["C_dst"]) if to_acc else _spad(args["C_dst"])
            d = args.get("D_src")
            if d is None:
                d_addr = None
            elif op == "mac32":
                d_addr = _acc(d)
            else:
                d_addr = _spad(d)
            instrs.extend(_matmul(dst, _spad(args["A_src"]), _spad(args["B_src"]), d_addr,
                                  args["DIM_I"], args["DIM_J"], args["DIM_K"]))
        else:
            raise ValueError(f"{path}: no RoCC lowering for api.{op}")

    return Program(path, instrs, config=[])


# --- hand-written C front end ------------------------------------------------

_CALL = re.compile(r"\b(gemmini_\w+)\s*\(")
_DEFINE = re.compile(r"^\s*#\s*define\s+(\w+)\s+(.+?)\s*$", re.M)
# Some kernels hold an address in a local instead of a #define, e.g. reduce_i32.c's
# "uint32_t out_sp_addr = (1 << (ADDR_LEN-1)) | (1 << (ADDR_LEN-3));".
_CONST_DECL = re.compile(r"^\s*(?:const\s+)?u?int\d*_t\s+(\w+)\s*=\s*([^;]+);", re.M)
_CAST = re.compile(r"\(\s*(?:unsigned\s+|signed\s+)?\w+_t\s*\**\s*\)|\(\s*(?:unsigned|signed|int|char|void)\s*\**\s*\)")
_SIZEOF = re.compile(r"sizeof\s*\(\s*\w+\s*\)")
_IDENT = re.compile(r"^[A-Za-z_]\w*$")

_ENV = {
    "DIM": DIM,
    "ADDR_LEN": ADDR_LEN,
    "GARBAGE_ADDR": GARBAGE_ADDR,
    "MVIN_SCALE_IDENTITY": 1,
    "ACC_SCALE_IDENTITY": 1,
    "NO_ACTIVATION": 0,
    "RELU": 1,
    "OUTPUT_STATIONARY": 0,
    "WEIGHT_STATIONARY": 1,
    "OS": 0,
    "WS": 1,
    "false": 0,
    "true": 1,
}

# Short forms default every shape argument to DIM; see the module docstring.
_C_FORMS = {
    "gemmini_mvin": ("mvin", "{0}, {1}, DIM, DIM"),
    "gemmini_extended_mvin": ("mvin", None),
    "gemmini_extended_mvin2": ("mvin2", None),
    "gemmini_extended_mvin3": ("mvin3", None),
    "gemmini_mvout": ("mvout", "{0}, {1}, DIM, DIM"),
    "gemmini_extended_mvout": ("mvout", None),
    "gemmini_preload": ("preload", "{0}, {1}, DIM, DIM, DIM, DIM"),
    "gemmini_preload_zeros": ("preload", "GARBAGE_ADDR, {0}, DIM, DIM, DIM, DIM"),
    "gemmini_extended_preload": ("preload", None),
    "gemmini_compute_preloaded": ("compute_preloaded", "{0}, {1}, DIM, DIM, DIM, DIM"),
    "gemmini_extended_compute_preloaded": ("compute_preloaded", None),
    "gemmini_compute_accumulated": ("compute_accumulated", "{0}, {1}, DIM, DIM, DIM, DIM"),
    "gemmini_extended_compute_accumulated": ("compute_accumulated", None),
}


def _split_args(text):
    """Split a call's argument list on commas that are not nested in parentheses."""
    args, depth, start = [], 0, 0
    for n, ch in enumerate(text):
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        elif ch == "," and depth == 0:
            args.append(text[start:n])
            start = n + 1
    args.append(text[start:])
    return [a.strip() for a in args]


def _call_at(text, pos):
    """Return (args, end) for the call whose opening paren is at pos."""
    depth = 0
    for n in range(pos, len(text)):
        if text[n] == "(":
            depth += 1
        elif text[n] == ")":
            depth -= 1
            if depth == 0:
                return _split_args(text[pos + 1:n]), n + 1
    raise ValueError("unbalanced call")


class _Evaluator:
    """Evaluates the integer address expressions the upstream kernels write inline."""

    def __init__(self, defines):
        self.env = dict(_ENV)
        for name, body in defines.items():
            try:
                self.env[name] = self.value(body)
            except ValueError:
                continue

    def value(self, expr):
        expr = _SIZEOF.sub("1", _CAST.sub("", expr)).replace("&", "").strip()
        # Strip a redundant outer pair only when the leading "(" is closed by the
        # trailing ")". Counting parens instead would mangle "((a)|(b))" into "a)|(b".
        while expr.startswith("(") and expr.endswith(")"):
            depth = 0
            for n, ch in enumerate(expr):
                depth += (ch == "(") - (ch == ")")
                if depth == 0 and n != len(expr) - 1:
                    break
            else:
                expr = expr[1:-1].strip()
                continue
            break
        try:
            node = ast.parse(expr, mode="eval")
        except SyntaxError:
            raise ValueError(expr)
        return self._eval(node.body)

    def _eval(self, node):
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return node.value
        if isinstance(node, ast.Name):
            if node.id not in self.env:
                raise ValueError(node.id)
            return self.env[node.id]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -self._eval(node.operand)
        if isinstance(node, ast.BinOp):
            lhs, rhs = self._eval(node.left), self._eval(node.right)
            for kind, fn in ((ast.Add, lambda a, b: a + b), (ast.Sub, lambda a, b: a - b),
                             (ast.Mult, lambda a, b: a * b), (ast.LShift, lambda a, b: a << b),
                             (ast.RShift, lambda a, b: a >> b), (ast.BitOr, lambda a, b: a | b)):
                if isinstance(node.op, kind):
                    return fn(lhs, rhs)
        raise ValueError(ast.dump(node))


def _dram_name(expr):
    """The dram buffer an mvin/mvout argument names, stripped of casts, & and indexing."""
    expr = _CAST.sub("", expr).strip().lstrip("&").strip()
    expr = re.split(r"[\[\(]", expr, 1)[0].strip()
    if not _IDENT.match(expr):
        raise ValueError(f"cannot name dram buffer from {expr!r}")
    return expr


def _timed_region(text):
    """The straight-line span between the read_cycles() calls that bracket the gemmini work."""
    marks = [m.start() for m in re.finditer(r"\bread_cycles\s*\(", text)]
    calls = [m.start() for m in _CALL.finditer(text)
             if not re.match(r"gemmini_(config|extended\d*_config|flush|fence)",
                             _CALL.match(text, m.start()).group(1))]
    calls = [c for c in calls if _CALL.match(text, c).group(1) in _C_FORMS]
    if not calls:
        raise ValueError("no gemmini instruction calls found")
    start = max([m for m in marks if m < calls[0]], default=0)
    end = min([m for m in marks if m > calls[-1]], default=len(text))
    if any(m for m in marks if calls[0] < m < calls[-1]):
        raise ValueError("more than one timed region")
    return text[start:end]


def parse_c(path, dram_roles=None):
    """Read a hand-written Gemmini kernel and lift its timed region to a RoCC stream."""
    text = open(path).read()
    names = dict(_DEFINE.findall(text))
    names.update(_CONST_DECL.findall(text))
    evaluator = _Evaluator(names)
    region = _timed_region(text)
    roles = dict(dram_roles or {})

    def dram(expr):
        name = _dram_name(expr)
        if name not in roles:
            # Matches the "constant<n>" role lower_asm() takes from the @kernel decorator.
            roles[name] = f"constant{sum(1 for v in roles.values() if v.startswith('constant'))}"
        return Addr("dram", roles[name])

    instrs, config, pos = [], [], 0
    while True:
        m = _CALL.search(region, pos)
        if not m:
            break
        name = m.group(1)
        args, pos = _call_at(region, m.end() - 1)
        if name not in _C_FORMS:
            config.append(f"{name}({', '.join(args)})")
            continue
        op, template = _C_FORMS[name]
        if template is not None:
            args = _split_args(template.format(*args))
        values = [evaluator.value(a) for a in args[1:]] if op.startswith("mv") else \
                 [evaluator.value(a) for a in args]
        if op.startswith("mvin") or op == "mvout":
            local, cols, rows = values
            instrs.append(_mv(op, dram(args[0]), decode_local(local), cols, rows))
        else:
            first, second = decode_local(values[0]), decode_local(values[1])
            instrs.append(Instr(op, (first, second), tuple(values[2:])))

    return Program(path, instrs, config)


# --- value numbering ---------------------------------------------------------


def value_trace(program):
    """Symbolically execute a RoCC stream, naming every value by how it was computed.

    Returns (annotated instructions, {dram role: expression}). Addresses drop out, so a
    kernel that reuses one scratchpad row compares equal to one that spreads across many.
    """
    slots, dram, pending = {}, {}, None
    annotated, outputs = [], {}

    def read(addr):
        if addr.space == "dram":
            return dram.setdefault(addr.index, addr.index)
        if addr.space == "garbage":
            return "garbage"
        return slots.get((addr.space, addr.index), f"undef({addr})")

    for instr in program.instrs:
        # Operands are read before the write lands: a kernel that reuses one row for both
        # an input and the result would otherwise record the result as its own operand.
        if instr.op.startswith("mvin"):
            src, dst = instr.operands
            value = source = read(src)
            if dst.accumulate:
                value = f"add({read(Addr(dst.space, dst.index))}, {value})"
            annotated.append((instr, (source,)))
            slots[(dst.space, dst.index)] = value
        elif instr.op == "mvout":
            target, src = instr.operands
            value = read(src)
            dram[target.index] = value
            outputs[target.index] = value
            annotated.append((instr, (value,)))
        elif instr.op == "preload":
            bd, c = instr.operands
            pending = (read(bd), c)
            annotated.append((instr, (pending[0],)))
        else:
            a, bd = instr.operands
            weight, dst = pending
            left, bias = read(a), read(bd)
            value = f"mm({left}, {weight})"
            if bd.space != "garbage":
                value = f"add({value}, {bias})"
            if dst.accumulate:
                value = f"add({read(Addr(dst.space, dst.index))}, {value})"
            annotated.append((instr, (left, bias)))
            slots[(dst.space, dst.index)] = value
            pending = None

    return annotated, outputs


def flow_mix(annotated):
    return Counter((i.op, i.shape, values) for i, values in annotated)
