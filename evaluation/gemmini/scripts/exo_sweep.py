"""Loop-fission factor sweep for the Exo GEMM kernels.

Every kernel in templates/exo/ has its tiling set by five #defines: io/jo are
the outer tiling, i/j the tile sizes moved through the scratchpad, ko the
partial sums iterated in the accumulator. `generate` writes into tests/ one
variant per factor combination that fits Gemmini's accumulator and scratchpad;
`report` turns the Verilator logs those variants produce into one table per
GEMM shape.

Usage: exo_sweep.py generate | list | report
"""

import argparse
import csv
import itertools
import os
import re
from pathlib import Path

HARNESS = Path(__file__).resolve().parent.parent
TEMPLATES = HARNESS / "templates" / "exo"
TESTS = HARNESS / "tests"
RESULTS = HARNESS / "results"
EXO_RESULTS = RESULTS / "exo"
LOGS = RESULTS / "exo-logs"

GEMMINI = Path(os.environ.get("GEMMINI", "/gemmini/chipyard/generators/gemmini"))
PARAMS = GEMMINI / "software/gemmini-rocc-tests/include/gemmini_params.h"

# Exo's own factors (io, i, jo, j), off the trailing comments its loop headers
# carry: `for (io ...) { // 4`. matmul512 splits i into 2 and a commented-out 8.
# matmul4 has no such comments; its factors are the literals its defines were
# first written with, `#define io_max (4 * 196)` and `#define i_max (196 / 196)`.
EXO_FACTORS = {
    "matmul512_exofunc": (2, 16, 2, 4),
    "matmul27_exofunc": (7, 7, 2, 8),
    "matmul4_exofunc": (4, 196, 1, 4),
    "matmul6_exofunc": (98, 8, 1, 1),
    "matmul14_exofunc": (4, 49, 1, 8),
    "matmul16_exofunc": (14, 14, 1, 2),
}

FACTORS = ("io_max", "i_max", "jo_max", "j_max", "ko_max")
ROWS = ("res_rows", "a_rows", "b_rows")


def limits():
    """Accumulator and scratchpad row counts of the elaborated mesh."""
    src = PARAMS.read_text()
    val = lambda name: int(re.search(rf"^#define {name} (\d+)$", src, re.M).group(1))
    return val("ACC_ROWS"), val("BANK_NUM") * val("BANK_ROWS")


def templates():
    """The kernels to sweep, in the order EXO_FACTORS records their factors."""
    names = [p.stem for p in TEMPLATES.glob("*.c")]
    return sorted(names, key=list(EXO_FACTORS).index)


class Template:
    def __init__(self, name):
        self.name = name
        self.src = (TEMPLATES / f"{name}.c").read_text()
        define = lambda k: int(re.search(
            rf"^\s*#define\s+{k}\b\s+(\d+)\s*$", self.src, re.M).group(1))
        self.rows = {k: re.search(rf"^\s*int\s+{k}\s*=\s*([^;]+);", self.src, re.M).group(1)
                     for k in ROWS}
        m, n, k = re.search(r"tiled_matmul_auto\((\d+), (\d+), (\d+),", self.src).groups()
        self.shape = f"{m}x{n}x{k}"
        self.ko = define("ko_max")
        self.i_product = define("io_max") * define("i_max")
        self.j_product = define("jo_max") * define("j_max")

    def rows_used(self, i, j):
        env = {"i_max": i, "j_max": j, "ko_max": self.ko}
        used = {k: eval(expr, {"__builtins__": {}}, env) for k, expr in self.rows.items()}
        return used["res_rows"], used["a_rows"] + used["b_rows"]

    def variants(self):
        """Every (io, i, jo, j) whose accumulator and scratchpad use fits."""
        acc_rows, sp_rows = limits()
        pairs = lambda n: [(a, n // a) for a in range(1, n + 1) if n % a == 0]
        out = []
        for (i, io), (j, jo) in itertools.product(pairs(self.i_product),
                                                  pairs(self.j_product)):
            acc, sp = self.rows_used(i, j)
            if acc <= acc_rows and sp <= sp_rows:
                out.append((io, i, jo, j, acc, sp))
        return out

    def variant_src(self, io, i, jo, j):
        # CHECK_RESULT off: its rand() fill costs two orders of magnitude more
        # simulated cycles than the timed region, and the mesh's timing does not
        # depend on the data.
        src = self.src
        for key, val in (("io_max", io), ("i_max", i), ("jo_max", jo), ("j_max", j),
                         ("CHECK_RESULT", 0)):
            src = re.sub(rf"^(\s*#define\s+{key}\b)\s+\d+\s*$", rf"\g<1> {val}",
                         src, count=1, flags=re.M)
        return src


def variant_name(base, io, i, jo, j):
    return f"{base}_io_{io}_i_{i}_jo_{jo}_j_{j}"


def all_variants():
    for name in templates():
        t = Template(name)
        for io, i, jo, j, acc, sp in t.variants():
            yield t, variant_name(name, io, i, jo, j), (io, i, jo, j, acc, sp)


def generate():
    TESTS.mkdir(exist_ok=True)
    for stale in TESTS.glob("matmul*_exofunc_io_*.c"):
        stale.unlink()
    count = 0
    for t, name, (io, i, jo, j, _, _) in all_variants():
        (TESTS / f"{name}.c").write_text(t.variant_src(io, i, jo, j))
        count += 1
    print(f"Wrote {count} variants to {TESTS}")


def read_log(name):
    """Cycle count and the accumulator/scratchpad rows the binary itself reports."""
    path = LOGS / f"{name}.log"
    if not path.is_file():
        return None
    text = path.read_text()
    cycles = re.findall(r"Cycles taken: (\d+)", text)
    reported = re.search(r"ACC: (\d+), SP: (\d+)", text)
    return {
        "cycles": int(cycles[-1]) if cycles else None,
        "acc": int(reported.group(1)) if reported else None,
        "sp": int(reported.group(2)) if reported else None,
    }


def report():
    rows = []
    for t, name, (io, i, jo, j, acc, sp) in all_variants():
        log = read_log(name)
        rows.append({
            "shape": t.shape, "kernel": name, "io": io, "i": i, "jo": jo,
            "j": j, "ko": t.ko, "acc": acc, "sp": sp,
            "cycles": log["cycles"] if log else None,
            "is_exo": (io, i, jo, j) == EXO_FACTORS[t.name],
            "mismatch": bool(log and log["acc"] is not None
                             and (log["acc"], log["sp"]) != (acc, sp)),
        })

    EXO_RESULTS.mkdir(parents=True, exist_ok=True)
    fields = ["io", "i", "jo", "j", "ko", "acc", "sp", "cycles", "speedup",
              "is_exo", "is_best", "kernel", "mismatch"]
    for shape in dict.fromkeys(r["shape"] for r in rows):
        table = sorted((r for r in rows if r["shape"] == shape),
                       key=lambda r: (-r["sp"], r["cycles"] or 0))
        measured = [r for r in table if r["cycles"]]
        exo = next((r for r in table if r["is_exo"]), None)
        best = min(measured, key=lambda r: r["cycles"]) if measured else None
        for r in table:
            r["speedup"] = (exo["cycles"] / r["cycles"]
                            if exo and exo["cycles"] and r["cycles"] else None)
            r["is_best"] = r is best

        print(f"\n{shape}  ({table[0]['kernel'].split('_io_')[0]})")
        print(f"{'io':>5} {'i':>5} {'jo':>4} {'j':>4} {'ko':>4} {'ACC':>6} {'SP':>7} "
              f"{'Cycles':>10} {'Speedup':>8}  ")
        for r in table:
            mark = "".join(["*" if r["is_best"] else " ", "E" if r["is_exo"] else " "])
            cycles = r["cycles"] if r["cycles"] else "-"
            speedup = f"{r['speedup']:.2f}" if r["speedup"] else "-"
            note = "" if r["cycles"] else "  NO RESULT"
            if r["mismatch"]:
                note += "  ROWS MISMATCH"
            print(f"{r['io']:>5} {r['i']:>5} {r['jo']:>4} {r['j']:>4} {r['ko']:>4} "
                  f"{r['acc']:>6} {r['sp']:>7} {cycles:>10} {speedup:>8} {mark}{note}")
        if best and exo:
            print(f"  best {best['kernel']}  vs exo {exo['kernel']}  "
                  f"{exo['cycles'] / best['cycles']:.2f}x")

        with open(EXO_RESULTS / f"{shape}.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(table)

    print(f"\nWrote one table per shape in {EXO_RESULTS}  (* best, E Exo's own factors)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["generate", "list", "report"])
    args = parser.parse_args()
    if args.command == "generate":
        generate()
    elif args.command == "list":
        print("\n".join(name for _, name, _ in all_variants()))
    else:
        report()


if __name__ == "__main__":
    main()
