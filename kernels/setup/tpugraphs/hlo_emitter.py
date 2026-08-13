"""
HLO emitter for TPUGraphs kernels.

Emits XLA-HLO IR from a TPUGraph object.
Types are per-node (from npz). Shapes are (128, 128) with scalar (1, 1) for indices.
Tuple nodes are replaced with concatenation chains.
"""

# Unary ops: take exactly 1 operand
UNARY_OPS = {
    1,   # abs
    25,  # convert
    27,  # copy
    37,  # exponential
    51,  # log-plus-one
    60,  # negate
    96,  # tanh
    107, # logistic
}

# Reduce-region body opcodes -> (HLO op name, identity init value)
REDUCE_BODY_OPS = {
    2:  ("add",     "0"),
    52: ("and",     "1"),
    54: ("or",      "0"),
    57: ("maximum", "-inf"),
}


def fmt_tensor(t, shape):
    """Format a typed tensor string like 'f32[128,128]' or 'f32[]'."""
    if shape == (1, 1):
        return f"{t}[]"
    if len(shape) == 1:
        return f"{t}[{shape[0]}]"
    return f"{t}[{shape[0]},{shape[1]}]"


def generate_hlo_module(inputs, output):
    """Generate the HloModule header with entry computation layout.

    Args:
        inputs: list of (type, shape) tuples for each input parameter
        output: (type, shape) tuple for the output
    """
    input_tensors = [fmt_tensor(t, s) for t, s in inputs]
    output_tensor = fmt_tensor(*output)
    input_layout = ",".join(input_tensors)
    return f"HloModule xla_computation_unknown, entry_computation_layout={{({input_layout})->{output_tensor}}}"


def generate_hlo(tpugraph, opcode_dict, output_path):
    """
    Generate XLA-HLO IR from a TPUGraph object and write to output_path.

    Returns True on success, False if the graph cannot produce valid HLO.

    ========= NODE HANDLING =========
    - constant (24): value depends on shape
    - parameter (63): input tensor
    - broadcast (13): (1, TILE) -> (TILE, TILE)
    - slice (92): (2*TILE, TILE) -> (TILE, TILE), first or second half
    - iota (48): generates index sequence
    - tuple (100): replaced with chain of concatenates to form output
    - reduce (70): needs to_apply region
    - select (83): pred-typed first operand
    - clamp (17): ternary (min, operand, max)
    - compare (20): output is pred type
    - dynamic-slice (35): input + scalar start indices
    - dynamic-update-slice (36): input + update + scalar start indices
    - unary ops: single operand
    - binary ops: two operands
    """
    producers = tpugraph.producers
    order = tpugraph.order
    shapes = tpugraph.shapes
    nodes = tpugraph.nodes
    types = tpugraph.types
    slice_halves = tpugraph.slice_halves

    def node_name(n):
        if nodes[n] == 63:
            return f"Arg_0.{n}"
        return f"{opcode_dict[nodes[n]]}.{n}"

    # Reduce-region detection: TPUGraphs encodes reduce(data) with 3 producers
    # [body_op, data, init_constant], where body_op is the to_apply region's
    # binary op (add/or/and/maximum) and its two producers are scalar lhs/rhs
    # parameters used nowhere else. Identify those nodes so we can skip
    # emitting them, pick the right data producer, and emit the correct
    # to_apply region for each (body_op, type) combination seen.
    reduce_skip = set()
    reduce_data_dep = {}
    reduce_region = {}        # reduce node id -> region name (e.g. "reduce_add_f32")
    region_definitions = {}   # region name -> (hlo_op_name, type)
    for n, op in enumerate(nodes):
        if op != 70:
            continue
        deps_n = producers[n]
        if len(deps_n) != 3:
            raise ValueError(f"reduce node {n}: expected 3 producers, got {deps_n}")
        body_dep = init_dep = data_dep = None
        for d in deps_n:
            op_d = nodes[d]
            deps_d = producers[d]
            if (op_d in REDUCE_BODY_OPS and len(deps_d) == 2
                    and all(nodes[x] == 63 for x in deps_d)):
                body_dep = d
            elif op_d == 24:
                init_dep = d
            else:
                data_dep = d
        if body_dep is None or init_dep is None or data_dep is None:
            raise ValueError(
                f"reduce node {n}: could not classify producers as "
                f"(body, init_constant, data); got deps={deps_n} "
                f"ops={[nodes[d] for d in deps_n]}")
        reduce_skip.add(body_dep)
        reduce_skip.update(producers[body_dep])
        reduce_data_dep[n] = data_dep
        hlo_op, init_val = REDUCE_BODY_OPS[nodes[body_dep]]
        region_name = f"reduce_{hlo_op}_{types[n]}"
        reduce_region[n] = (region_name, init_val)
        region_definitions[region_name] = (hlo_op, types[n])

    hlo = {}
    input_idx = 0
    inputs = []   # list of (type, shape) for each parameter
    output = None  # (type, shape) for output
    hlo_txt = []

    for node in order:
        if node in reduce_skip:
            continue
        op = nodes[node]
        op_name = opcode_dict[op]
        deps = producers[node]
        dep_names = [node_name(d) for d in deps]

        if op == 24:  # constant
            s = shapes[node]
            if s == (1, 1):
                hlo[node] = f"{op_name}.{node} = {types[node]}[] constant(0)"
            elif s[0] == 1:  # (1, TILE)
                hlo[node] = f"{op_name}.{node} = {types[node]}[{s[0]},{s[1]}] constant(4)"
            else:  # (TILE, TILE)
                hlo[node] = f"{op_name}.{node} = {types[node]}[{s[0]},{s[1]}] constant(2)"

        elif op == 63:  # parameter
            hlo[node] = f"Arg_0.{node} = {fmt_tensor(types[node], shapes[node])} parameter({input_idx})"
            inputs.append((types[node], shapes[node]))
            input_idx += 1

        elif op == 13:  # broadcast: (1, TILE) -> (TILE, TILE)
            hlo[node] = f"{op_name}.{node} = {fmt_tensor(types[node], shapes[node])} broadcast({dep_names[0]}), dimensions={{0,1}}"

        elif op == 92:  # slice: first or second half based on slice_halves
            # Slice along second dimension (free dim) to keep partition dim = 128
            in_shape = shapes[deps[0]]
            half = in_shape[1] // 2
            h = slice_halves[node]
            if h == 0:
                hlo[node] = f"{op_name}.{node} = {fmt_tensor(types[node], shapes[node])} slice({dep_names[0]}), slice={{[0:{in_shape[0]}:1], [0:{half}:1]}}"
            else:
                hlo[node] = f"{op_name}.{node} = {fmt_tensor(types[node], shapes[node])} slice({dep_names[0]}), slice={{[0:{in_shape[0]}:1], [{half}:{in_shape[1]}:1]}}"

        elif op == 48:  # iota
            hlo[node] = f"{op_name}.{node} = {fmt_tensor(types[node], shapes[node])} iota(), iota_dimension=0"

        elif op == 100:  # tuple => chain of concatenates along dim 1 (free dim)
            if not deps:
                raise ValueError(f"Tuple node {node} has no dependencies.")

            dep_type = types[deps[0]]
            shape = shapes[deps[0]]
            concat_result = dep_names[0]
            temp_idx = 0

            for i in range(1, len(dep_names)):
                temp_node = f"concat_tmp_{node}_{temp_idx}"
                tensor_shape = f"{dep_type}[{shape[0]},{shape[1] * (i+1)}]"
                if i == len(dep_names) - 1:
                    hlo[temp_node] = f"ROOT {temp_node} = {tensor_shape} concatenate({concat_result}, {dep_names[i]}), dimensions={{1}}"
                else:
                    hlo[temp_node] = f"{temp_node} = {tensor_shape} concatenate({concat_result}, {dep_names[i]}), dimensions={{1}}"
                    hlo_txt.append(hlo[temp_node])
                concat_result = temp_node
                temp_idx += 1

            hlo[node] = hlo[temp_node]
            output = (dep_type, (shape[0], shape[1] * len(dep_names)))

        elif op == 70:  # reduce: needs to_apply region and scalar init
            data_dep = reduce_data_dep[node]
            data_name = node_name(data_dep)
            region_name, init_val = reduce_region[node]
            reduce_init = f"reduce_init_{node}"
            hlo[reduce_init] = f"{reduce_init} = {types[node]}[] constant({init_val})"
            hlo_txt.append(hlo[reduce_init])
            in_shape = shapes[data_dep]
            hlo[node] = f"{op_name}.{node} = {types[node]}[{in_shape[0]}] reduce({data_name}, {reduce_init}), dimensions={{1}}, to_apply={region_name}"
            shapes[node] = (in_shape[0],)

        elif op == 83:  # select(pred, on_true, on_false)
            pred_idx = None
            for di, d in enumerate(deps):
                if types[d] == "pred":
                    pred_idx = di
                    break
            if pred_idx is not None and len(deps) >= 3:
                others = [dep_names[i] for i in range(len(deps)) if i != pred_idx]
                hlo[node] = f"{op_name}.{node} = {fmt_tensor(types[node], shapes[node])} select({dep_names[pred_idx]}, {others[0]}, {others[1]})"
            elif len(deps) >= 3:
                hlo[node] = f"{op_name}.{node} = {fmt_tensor(types[node], shapes[node])} select({dep_names[0]}, {dep_names[1]}, {dep_names[2]})"
            elif len(deps) == 2:
                hlo[node] = f"{op_name}.{node} = {fmt_tensor(types[node], shapes[node])} select({dep_names[0]}, {dep_names[1]}, {dep_names[1]})"

        elif op == 17:  # clamp(min, operand, max)
            if len(deps) >= 3:
                hlo[node] = f"{op_name}.{node} = {fmt_tensor(types[node], shapes[node])} clamp({dep_names[0]}, {dep_names[1]}, {dep_names[2]})"
            elif len(deps) == 2:
                hlo[node] = f"{op_name}.{node} = {fmt_tensor(types[node], shapes[node])} clamp({dep_names[0]}, {dep_names[1]}, {dep_names[0]})"

        elif op == 20:  # compare: output is always pred type
            s = shapes[node]
            pred_shape = f"pred[{s[0]},{s[1]}]" if s != (1, 1) else "pred[]"
            hlo[node] = f"{op_name}.{node} = {pred_shape} compare({dep_names[0]}, {dep_names[1]}), direction=LT"

        elif op == 35:  # dynamic-slice; non-constant starts forced to constant(0)
            operand = dep_names[0]
            s = shapes[node]
            start_deps = deps[1:]
            const_starts = []
            for d in start_deps:
                if nodes[d] == 24:  # constant node
                    const_starts.append(node_name(d))
                else:
                    const_name = f"dslice_zero_{node}_{len(const_starts)}"
                    hlo[const_name] = f"{const_name} = {types[d]}[] constant(0)"
                    hlo_txt.append(hlo[const_name])
                    const_starts.append(const_name)
            starts = ", ".join(const_starts)
            hlo[node] = f"{op_name}.{node} = {fmt_tensor(types[node], shapes[node])} dynamic-slice({operand}, {starts}), dynamic_slice_sizes={{{','.join(str(x) for x in s)}}}"

        elif op == 36:  # dynamic-update-slice; non-constant starts forced to constant(0)
            operand = dep_names[0]
            update = dep_names[1]
            start_deps = deps[2:]
            const_starts = []
            for d in start_deps:
                if nodes[d] == 24:  # constant node
                    const_starts.append(node_name(d))
                else:
                    const_name = f"duslice_zero_{node}_{len(const_starts)}"
                    hlo[const_name] = f"{const_name} = {types[d]}[] constant(0)"
                    hlo_txt.append(hlo[const_name])
                    const_starts.append(const_name)
            starts = ", ".join(const_starts)
            hlo[node] = f"{op_name}.{node} = {fmt_tensor(types[node], shapes[node])} dynamic-update-slice({operand}, {update}, {starts})"

        elif op in UNARY_OPS:
            hlo[node] = f"{op_name}.{node} = {fmt_tensor(types[node], shapes[node])} {op_name}({dep_names[0]})"

        else:  # binary ops
            if len(deps) >= 2:
                hlo[node] = f"{op_name}.{node} = {fmt_tensor(types[node], shapes[node])} {op_name}({dep_names[0]}, {dep_names[1]})"
            elif len(deps) == 1:
                hlo[node] = f"{op_name}.{node} = {fmt_tensor(types[node], shapes[node])} {op_name}({dep_names[0]}, {dep_names[0]})"

        if node in hlo:
            hlo_txt.append(hlo[node])

    # If no tuple node set the output, find the leaf node and mark as ROOT
    if output is None:
        all_deps = set()
        for n in producers:
            all_deps.update(producers[n])
        leaves = [n for n in order if n not in all_deps
                  and nodes[n] not in (63, 24)
                  and n in hlo]
        if not leaves:
            return False
        root_node = leaves[-1]
        output = (types[root_node], shapes[root_node])
        for i in range(len(hlo_txt) - 1, -1, -1):
            if hlo_txt[i].startswith(f"{opcode_dict[nodes[root_node]]}.{root_node} ="):
                hlo_txt[i] = "ROOT " + hlo_txt[i]
                break

    for i in range(len(hlo_txt)):
        hlo_txt[i] = '  ' + hlo_txt[i] + '\n'

    header_lines = [generate_hlo_module(inputs, output) + '\n']
    for region_name, (hlo_op, rt) in region_definitions.items():
        header_lines.append('\n')
        header_lines.append(f'{region_name} {{\n')
        header_lines.append(f'  lhs = {rt}[] parameter(0)\n')
        header_lines.append(f'  rhs = {rt}[] parameter(1)\n')
        header_lines.append(f'  ROOT sum = {rt}[] {hlo_op}(lhs, rhs)\n')
        header_lines.append('}\n')

    header_lines.append('\n')
    header_lines.append("ENTRY main.1 {\n")

    all_lines = header_lines + hlo_txt + ["}\n"]

    with open(output_path, 'w') as f:
        f.writelines(all_lines)

    return True
