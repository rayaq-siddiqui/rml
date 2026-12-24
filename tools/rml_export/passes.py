"""Graph clean-up run before a Builder is written.

Constant folding happens as the graph is built (Builder.op). These passes
remove what lowering leaves behind: identity reshapes and transposes,
chains of reshapes or transposes that collapse to one, transposes that cancel,
and values nothing reads. Transposes are first sunk below elementwise ops, so
the NHWC <-> NCHW pairs around a TensorFlow conv, bias and relu meet and
cancel. Explicit broadcasts that only feed broadcasting binary ops are dropped
(StableHLO spells every broadcast out), constants folded from a broadcast
shrink back to the slice they repeat, repeated subexpressions merge, and
written-out means, softmaxes, layer norms and GELUs become those ops, an
unrolled loop's per-step input projections become one product, and its stacked
output becomes one concat.
"""

import numpy as np

from common import REFERENCE

_ELEMENTWISE_UNARY = {"neg", "abs", "exp", "log", "sqrt", "rsqrt", "tanh", "sigmoid", "relu", "silu", "erf", "gelu", "pow", "clamp"}
_ELEMENTWISE_BINARY = {"add", "sub", "mul", "div", "maximum", "minimum"}
_REDUCTIONS = {"reduce_sum", "reduce_mean", "reduce_max", "reduce_min"}
_BROADCASTING = _ELEMENTWISE_BINARY | {"where", "greater", "greater_equal", "less", "less_equal", "equal"}


def _readers(b):
    count = {}
    for n in b.nodes:
        for i in n["inputs"]:
            count[i] = count.get(i, 0) + 1
    for o in b.outputs:
        count[o] = count.get(o, 0) + 1
    return count


def _replace_uses(b, old, new):
    for n in b.nodes:
        n["inputs"] = [new if i == old else i for i in n["inputs"]]
    b.outputs = [new if o == old else o for o in b.outputs]


def simplify_shape_ops(b):
    """Folds identity and stacked reshape / transpose nodes. Returns True if it changed anything."""
    producer = {o: n for n in b.nodes for o in n["outputs"]}
    readers = _readers(b)
    changed = False
    for n in list(b.nodes):
        if n not in b.nodes or n["op"] not in ("reshape", "transpose"):
            continue
        x = n["inputs"][0]
        out = n["outputs"][0]
        identity = (n["op"] == "reshape" and b.shape(x) == b.shape(out)) or (
            n["op"] == "transpose" and n["attrs"]["perm"] == list(range(len(n["attrs"]["perm"])))
        )
        if identity and out not in b.outputs:
            _replace_uses(b, out, x)
            b.nodes.remove(n)
            changed = True
            continue
        parent = producer.get(x)
        if (n["op"] == "reshape" and parent is not None and parent["op"] in _REDUCTIONS
                and not parent["attrs"].get("keep_dims") and readers.get(x, 0) == 1 and x not in b.outputs):
            src = b.shape(parent["inputs"][0])
            axes = [a % len(src) for a in parent["attrs"]["axes"]]
            if b.shape(out) == tuple(1 if i in axes else d for i, d in enumerate(src)):
                # reshape(reduce(y)) back to y's rank is the reduction with keep_dims.
                parent["attrs"] = {**parent["attrs"], "keep_dims": True}
                parent["outputs"] = [out]
                b.nodes.remove(n)
                return True
        if parent is None or parent["op"] != n["op"]:
            continue
        # reshape(reshape(y)) = reshape(y); transpose(transpose(y, p), q) = transpose(y, p[q]).
        if n["op"] == "reshape":
            n["inputs"] = [parent["inputs"][0]]
        else:
            p = parent["attrs"]["perm"]
            n["attrs"] = {"perm": [p[q] for q in n["attrs"]["perm"]]}
            n["inputs"] = [parent["inputs"][0]]
        changed = True
    return changed


def sink_transposes(b):
    """Rewrites f(transpose(x)) as transpose(f(x)) for elementwise f.

    For a binary op the other operand must be a constant, which is permuted
    to match. Only transposes with a single reader move, so nothing is
    duplicated. Returns True if it changed anything.
    """
    producer = {o: n for n in b.nodes for o in n["outputs"]}
    readers = _readers(b)
    for n in b.nodes:
        if n["op"] in _ELEMENTWISE_UNARY:
            slots = [0]
        elif n["op"] in _ELEMENTWISE_BINARY:
            slots = [i for i in (0, 1) if not b.is_const(n["inputs"][i]) and b.is_const(n["inputs"][1 - i])]
        else:
            continue
        for slot in slots:
            t = producer.get(n["inputs"][slot])
            if t is None or t["op"] != "transpose" or readers[t["outputs"][0]] != 1:
                continue
            out = n["outputs"][0]
            if b.shape(out) != b.shape(t["outputs"][0]):
                continue  # The op broadcasts its transposed input; leave it.
            perm = t["attrs"]["perm"]
            inverse = list(np.argsort(perm))
            inputs = list(n["inputs"])
            inputs[slot] = t["inputs"][0]
            if len(inputs) == 2:
                c = b.example(inputs[1 - slot])
                c = c.reshape((1,) * (len(perm) - c.ndim) + c.shape)
                inputs[1 - slot] = b.const(np.transpose(c, inverse))
            # The elementwise op now produces the untransposed value under a new id,
            # and the transpose moves below it, keeping `out` as the final value.
            pre = b._new(np.transpose(b.example(out), inverse))
            t_index = b.nodes.index(t)
            n_index = b.nodes.index(n)
            b.nodes[n_index] = {"op": n["op"], "inputs": inputs, "outputs": [pre], "attrs": n["attrs"]}
            b.nodes.insert(n_index + 1, {"op": "transpose", "inputs": [pre], "outputs": [out], "attrs": {"perm": perm}})
            del b.nodes[t_index]
            return True
    return False


def _adds_leading_ones(src, dst):
    return len(dst) >= len(src) and tuple(dst[len(dst) - len(src):]) == tuple(src) and all(
        d == 1 for d in dst[: len(dst) - len(src)])


def drop_implicit_broadcasts(b):
    """Removes broadcast_to, and reshapes that only prepend size-1 axes, read only by ops that broadcast anyway.

    Returns True if it changed anything.
    """
    readers = {}
    for n in b.nodes:
        for i in n["inputs"]:
            readers.setdefault(i, []).append(n)
    changed = False
    for n in b.nodes:
        if n["op"] not in ("broadcast_to", "reshape"):
            continue
        x, out = n["inputs"][0], n["outputs"][0]
        if out in b.outputs or not readers.get(out):
            continue
        if n["op"] == "reshape" and not _adds_leading_ones(b.shape(x), b.shape(out)):
            continue
        ok = True
        for r in readers[out]:
            if r["op"] not in _BROADCASTING:
                ok = False
                break
            shapes = [b.shape(x) if i == out else b.shape(i) for i in r["inputs"]]
            if tuple(np.broadcast_shapes(*shapes)) != b.shape(r["outputs"][0]):
                ok = False
                break
        if ok:
            for r in readers[out]:
                r["inputs"] = [x if i == out else i for i in r["inputs"]]
            changed = True
    return changed


def shrink_broadcast_constants(b):
    """Replaces a constant that repeats along some axes, read only by broadcasting ops, with one slice of it.

    Folding a broadcast of a scalar leaves a full-size constant; this takes it
    back to the scalar. Returns True if it changed anything.
    """
    readers = {}
    for n in b.nodes:
        for i in n["inputs"]:
            readers.setdefault(i, []).append(n)
    changed = False
    for v, (a, name) in list(b.constants.items()):
        if name is not None or a.ndim == 0 or v in b.outputs or not readers.get(v):
            continue
        small = a
        for axis in range(a.ndim):
            first = np.take(small, [0], axis=axis)
            if small.shape[axis] > 1 and np.array_equal(small, np.broadcast_to(first, small.shape)):
                small = first
        while small.ndim and small.shape[0] == 1:
            small = small.reshape(small.shape[1:])
        if small.size == a.size:
            continue
        ok = all(
            r["op"] in _BROADCASTING
            and tuple(np.broadcast_shapes(*[small.shape if i == v else b.shape(i) for i in r["inputs"]]))
            == b.shape(r["outputs"][0])
            for r in readers[v]
        )
        if ok:
            w = b.const(small)
            for r in readers[v]:
                r["inputs"] = [w if i == v else i for i in r["inputs"]]
            changed = True
    return changed


def unbatch_matmul_weights(b):
    """Replaces a constant matmul operand B of rank > 2 whose batch slices are all equal with one slice.

    Folding a broadcast weight (as PyTorch's LSTM lowers its input
    projection) leaves one copy of the weight per batch entry; with a 2-D B
    the executor runs the whole batch as one matrix product. Returns True if
    it changed anything.
    """
    for n in b.nodes:
        if n["op"] != "matmul" or len(n["inputs"]) != 2:
            continue
        a, w = n["inputs"]
        if not b.is_const(w):
            continue
        weight = b.example(w)
        if weight.ndim <= 2 or len(b.shape(a)) < 2:
            continue
        flat = weight.reshape((-1,) + weight.shape[-2:])
        if not all(np.array_equal(flat[0], s) for s in flat[1:]):
            continue
        # Without B's batch axes the output's must all come from A.
        if b.shape(n["outputs"][0])[:-2] != b.shape(a)[:-2]:
            continue
        n["inputs"] = [a, b.const(np.ascontiguousarray(flat[0]))]
        return True
    return False


def _step_slice(b, producer, v):
    """(X, axis, t) if `v` is reshape(slice(X, axis, [t, t+1])) with that unit axis dropped, else None."""
    r = producer.get(v)
    if r is None or r["op"] != "reshape":
        return None
    s = producer.get(r["inputs"][0])
    if s is None or s["op"] != "slice" or any(step != 1 for step in s["attrs"]["steps"]):
        return None
    x = s["inputs"][0]
    shape = b.shape(x)
    # TensorFlow also lists the axes it keeps whole.
    cut = [(a % len(shape), start, end) for a, start, end in zip(s["attrs"]["axes"], s["attrs"]["starts"],
                                                                  s["attrs"]["ends"]) if (start, end) != (0, shape[a])]
    if len(cut) != 1:
        return None
    axis, start, end = cut[0]
    if end != start + 1 or axis == len(shape) - 1 or b.shape(v) != shape[:axis] + shape[axis + 1:]:
        return None
    return x, axis, start


def hoist_step_projections(b):
    """Rewrites per-step products slice(X, axis, t) @ W of an unrolled loop as slices of one X @ W.

    JAX and TensorFlow lower an RNN's input projection inside the loop, so
    each time step multiplies one small row block by the same weight;
    PyTorch's export already hoists it. One large product keeps the weight in
    cache once and lets the executor read each step's rows in place. Returns
    True if it changed anything.
    """
    producer = {o: n for n in b.nodes for o in n["outputs"]}
    groups = {}
    for n in b.nodes:
        if n["op"] != "matmul" or len(n["inputs"]) != 2 or not b.is_const(n["inputs"][1]):
            continue
        w = n["inputs"][1]
        if b.example(w).ndim != 2:
            continue
        step = _step_slice(b, producer, n["inputs"][0])
        if step is not None:
            groups.setdefault((step[0], step[1], w), []).append((n, step[2]))
    for (x, axis, w), steps in groups.items():
        if len(steps) < 2:
            continue
        first = min(b.nodes.index(n) for n, _ in steps)
        y = b._new(REFERENCE["matmul"](b.example(x), b.example(w)))
        b.nodes.insert(first, {"op": "matmul", "inputs": [x, w], "outputs": [y], "attrs": {}})
        for n, t in steps:
            out = n["outputs"][0]
            piece = b._new(REFERENCE["slice"](b.example(y), [axis], [t], [t + 1], [1]))
            index = b.nodes.index(n)
            b.nodes[index:index + 1] = [
                {"op": "slice", "inputs": [y], "outputs": [piece],
                 "attrs": {"axes": [axis], "starts": [t], "ends": [t + 1], "steps": [1]}},
                {"op": "reshape", "inputs": [piece], "outputs": [out], "attrs": {"shape": list(b.shape(out))}},
            ]
        return True
    return False


def flatten_slice_concats(b):
    """Rewrites a concat of slices of concats as one concat of the original values.

    A JAX scan stores step t's result with dynamic_update_slice, which lowers
    to concat(y[:t], new, y[t+1:]): every step copies the whole stacked
    output. Tracing each piece back to the value it came from shows that the
    last concat just stacks the steps' results, and the copies before it die.
    Only concats whose pieces are all whole values are rewritten. Returns True
    if it changed anything.
    """
    pieces = {}  # value -> (axis, [(source, start, end)]) for concats and the slices of them.
    changed = False

    def of(v, axis):
        known = pieces.get(v)
        return known[1] if known is not None and known[0] == axis else [(v, 0, b.shape(v)[axis])]

    for n in b.nodes:
        out = n["outputs"][0]
        if n["op"] == "slice" and n["inputs"][0] in pieces:
            axis, parts = pieces[n["inputs"][0]]
            shape = b.shape(n["inputs"][0])
            a = n["attrs"]
            cut = [(ax % len(shape), start, end, step)
                   for ax, start, end, step in zip(a["axes"], a["starts"], a["ends"], a["steps"])
                   if (start, end, step) != (0, shape[ax], 1)]
            if len(cut) != 1 or cut[0][0] != axis or cut[0][3] != 1 or not 0 <= cut[0][1] < cut[0][2] <= shape[axis]:
                continue
            _, start, end, _ = cut[0]
            kept, at = [], 0
            for source, lo, hi in parts:
                first, last = max(start, at), min(end, at + hi - lo)
                if first < last:
                    kept.append((source, lo + first - at, lo + last - at))
                at += hi - lo
            pieces[out] = (axis, kept)
        elif n["op"] == "concat":
            axis = n["attrs"]["axis"] % len(b.shape(out))
            parts = [p for v in n["inputs"] for p in of(v, axis)]
            pieces[out] = (axis, parts)
            sources = [source for source, _, _ in parts]
            if sources != n["inputs"] and all((lo, hi) == (0, b.shape(v)[axis]) for v, lo, hi in parts):
                n["inputs"] = sources
                changed = True
    return changed


def _through_unit_reshapes(b, producer, v):
    """The value `v` is a reshape or broadcast of, skipping reshapes that only add or drop size-1 axes."""
    while v in producer and producer[v]["op"] == "reshape":
        src = producer[v]["inputs"][0]
        if [d for d in b.shape(src) if d != 1] != [d for d in b.shape(v) if d != 1]:
            break
        v = src
    return v


def _single_axis(b, node):
    axes = node["attrs"].get("axes", [])
    rank = len(b.shape(node["inputs"][0]))
    return axes[0] % rank if len(axes) == 1 else None


def fuse_reductions(b):
    """Rewrites reduce_sum(x) / N as reduce_mean(x), and exp(x - max x) / sum exp(x - max x) as softmax(x).

    The reductions must run over the same single axis for a softmax. Returns
    True if it changed anything.
    """
    producer = {o: n for n in b.nodes for o in n["outputs"]}
    for n in b.nodes:
        if n["op"] != "div":
            continue
        num, den = n["inputs"]
        out = n["outputs"][0]
        s = producer.get(_through_unit_reshapes(b, producer, num))
        if s is not None and s["op"] == "reduce_sum" and b.is_const(den) and b.example(den).size == 1:
            x, axes = s["inputs"][0], s["attrs"]["axes"]
            count = int(np.prod([b.shape(x)[a] for a in axes]))
            kept = tuple(1 if i in [a % len(b.shape(x)) for a in axes] else d for i, d in enumerate(b.shape(x)))
            dropped = tuple(d for i, d in enumerate(b.shape(x)) if kept[i] != 1 or d == 1 and i not in axes)
            keep_dims = {kept: True, dropped: False}.get(b.shape(out))
            if float(b.example(den).reshape(())) == count and keep_dims is not None:
                n.update(op="reduce_mean", inputs=[x], attrs={"axes": axes, "keep_dims": keep_dims})
                return True
        e = producer.get(num)
        total = producer.get(_through_unit_reshapes(b, producer, den))
        if e is None or e["op"] != "exp" or total is None or total["op"] != "reduce_sum" or total["inputs"] != [num]:
            continue
        shifted = producer.get(e["inputs"][0])
        if shifted is None or shifted["op"] != "sub":
            continue
        x = shifted["inputs"][0]
        peak = producer.get(_through_unit_reshapes(b, producer, shifted["inputs"][1]))
        axis = _single_axis(b, total)
        if (peak is None or peak["op"] != "reduce_max" or peak["inputs"] != [x] or axis is None
                or _single_axis(b, peak) != axis or b.shape(out) != b.shape(x)):
            continue
        n.update(op="softmax", inputs=[x], attrs={"axis": axis})
        return True
    return False


def eliminate_common_subexpressions(b):
    """Merges nodes that apply the same op with the same attributes to the same inputs.

    Returns True if it changed anything.
    """
    seen = {}
    for n in list(b.nodes):
        key = (n["op"], tuple(n["inputs"]), repr(sorted(n["attrs"].items())), len(n["outputs"]))
        if key not in seen:
            seen[key] = n
            continue
        kept = seen[key]
        if any(o in b.outputs for o in n["outputs"]):
            continue
        for old, new in zip(n["outputs"], kept["outputs"]):
            _replace_uses(b, old, new)
        b.nodes.remove(n)
        return True
    return False


def _scalar(b, v):
    """The value of a one-element constant, or None."""
    if b.is_const(v) and b.example(v).size == 1:
        return float(b.example(v).reshape(()))
    return None


def _close(value, want):
    return value is not None and abs(value - want) <= 1e-6 * max(1.0, abs(want))


def _operands(producer, v, op):
    """The two inputs of the `op` node producing v, or None."""
    n = producer.get(v)
    return n["inputs"] if n is not None and n["op"] == op and len(n["inputs"]) == 2 else None


def _scaled_by(b, producer, v, factor):
    """x when v is factor * x (either order), else None."""
    pair = _operands(producer, v, "mul")
    if pair is None:
        return None
    for i in (0, 1):
        if _close(_scalar(b, pair[i]), factor):
            return pair[1 - i]
    return None


def _squared(b, producer, v):
    """x when v is x * x or x ** 2, else None."""
    n = producer.get(v)
    if n is None:
        return None
    if n["op"] == "pow" and n["attrs"].get("exponent") == 2.0:
        return n["inputs"][0]
    if n["op"] == "mul" and n["inputs"][0] == n["inputs"][1]:
        return n["inputs"][0]
    return None


def _cubed(b, producer, v):
    """x when v is x ** 3, x * x * x or x * (x * x), else None."""
    n = producer.get(v)
    if n is None:
        return None
    if n["op"] == "pow" and n["attrs"].get("exponent") == 3.0:
        return n["inputs"][0]
    if n["op"] == "mul":
        for i in (0, 1):
            if _squared(b, producer, n["inputs"][1 - i]) == n["inputs"][i]:
                return n["inputs"][i]
    return None


def _last_axis_mean(b, producer, v):
    """x when v is reduce_mean(x) over x's last axis with keep_dims, else None."""
    n = producer.get(v)
    if n is None or n["op"] != "reduce_mean" or not n["attrs"].get("keep_dims"):
        return None
    x = n["inputs"][0]
    rank = len(b.shape(x))
    return x if [a % rank for a in n["attrs"]["axes"]] == [rank - 1] else None


def fuse_layer_norm(b):
    """Rewrites (x - mean x) * rsqrt(mean (x - mean x)^2 + eps), over the last axis, as layer_norm.

    A following * weight + bias with constant [n] vectors folds in too. Returns
    True if it changed anything.
    """
    producer = {o: n for n in b.nodes for o in n["outputs"]}
    for n in b.nodes:
        if n["op"] != "mul":
            continue
        for i in (0, 1):
            centered, scale = n["inputs"][i], n["inputs"][1 - i]
            pair = _operands(producer, centered, "sub")
            if pair is None or _last_axis_mean(b, producer, pair[1]) != pair[0]:
                continue
            x = pair[0]
            r = producer.get(scale)
            if r is None or r["op"] != "rsqrt":
                continue
            plus = _operands(producer, r["inputs"][0], "add")
            if plus is None:
                continue
            for j in (0, 1):
                eps = _scalar(b, plus[j])
                var = _last_axis_mean(b, producer, plus[1 - j])
                if eps is None or var is None or _squared(b, producer, var) != centered:
                    continue
                if b.shape(n["outputs"][0]) != b.shape(x):
                    continue
                inputs = [x]
                out = n["outputs"][0]
                affine = _fold_affine(b, out, b.shape(x)[-1])
                if affine is not None:
                    weight, bias, out_node = affine
                    inputs = [x, weight, bias]
                    out_node.update(op="layer_norm", inputs=inputs, attrs={"num_axes": 1, "eps": eps})
                else:
                    n.update(op="layer_norm", inputs=inputs, attrs={"num_axes": 1, "eps": eps})
                return True
    return False


def _fold_affine(b, v, width):
    """(weight, bias, add node) when v's only reader is * weight then + bias, both constant [width] vectors."""
    readers = [n for n in b.nodes if v in n["inputs"]]
    if len(readers) != 1 or v in b.outputs or readers[0]["op"] != "mul":
        return None
    m = readers[0]
    weight = m["inputs"][1] if m["inputs"][0] == v else m["inputs"][0]
    w_out = m["outputs"][0]
    adds = [n for n in b.nodes if w_out in n["inputs"]]
    if len(adds) != 1 or w_out in b.outputs or adds[0]["op"] != "add":
        return None
    a = adds[0]
    bias = a["inputs"][1] if a["inputs"][0] == w_out else a["inputs"][0]
    for c in (weight, bias):
        if not b.is_const(c) or b.example(c).size != width or b.shape(c)[-1:] != (width,):
            return None
    if b.shape(a["outputs"][0]) != b.shape(v):
        return None
    vec = lambda c: b.const(b.example(c).reshape(width))  # noqa: E731
    return vec(weight), vec(bias), a


_SQRT_2_OVER_PI = 0.7978845608028654
_SQRT_HALF = 0.7071067811865476


def _gelu_inner(b, producer, s):
    """(x, approximate) when s is 1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)) or 1 + erf(x / sqrt 2), else None."""
    pair = _operands(producer, s, "add")
    if pair is None:
        return None
    for i in (0, 1):
        if not _close(_scalar(b, pair[i]), 1.0):
            continue
        f = producer.get(pair[1 - i])
        if f is None:
            return None
        if f["op"] == "erf":
            x = _scaled_by(b, producer, f["inputs"][0], _SQRT_HALF)
            return (x, "none") if x is not None else None
        if f["op"] != "tanh":
            return None
        inner = _scaled_by(b, producer, f["inputs"][0], _SQRT_2_OVER_PI)
        terms = _operands(producer, inner, "add") if inner is not None else None
        if terms is None:
            return None
        for j in (0, 1):
            cube = _scaled_by(b, producer, terms[1 - j], 0.044715)
            if cube is not None and _cubed(b, producer, cube) == terms[j]:
                return terms[j], "tanh"
        return None
    return None


def fuse_gelu(b):
    """Rewrites 0.5 x (1 + tanh(...)) and 0.5 x (1 + erf(...)), multiplied in any order, as gelu.

    Returns True if it changed anything.
    """
    producer = {o: n for n in b.nodes for o in n["outputs"]}
    for n in b.nodes:
        if n["op"] != "mul":
            continue
        a, c = n["inputs"]
        for half_x, other in ((a, c), (c, a)):
            # One factor carries the 0.5: either 0.5 x times s, or x times 0.5 s.
            for x_side, s_side in ((_scaled_by(b, producer, half_x, 0.5), other), (half_x, _scaled_by(b, producer, other, 0.5))):
                if x_side is None or s_side is None:
                    continue
                inner = _gelu_inner(b, producer, s_side)
                if inner is not None and inner[0] == x_side and b.shape(n["outputs"][0]) == b.shape(x_side):
                    n.update(op="gelu", inputs=[x_side], attrs={"approximate": inner[1]})
                    return True
    return False


def share_identical_constants(b):
    """Points every reader of a constant at one copy of each distinct array.

    Unrolled loops fold the same weight once per step (PyTorch's LSTM gets
    one copy of its recurrent weight per time step), and sharing keeps it in
    cache across steps. A named constant is kept in preference to an unnamed
    one. Returns True if it changed anything.
    """
    first = {}
    changed = False
    for v in sorted(b.constants, key=lambda v: b.constants[v][1] is None):
        a = b.constants[v][0]
        key = (a.dtype.str, a.shape, a.tobytes())
        if key not in first:
            first[key] = v
            continue
        if v in b.outputs:
            continue
        _replace_uses(b, v, first[key])
        changed = True
    return changed


def eliminate_dead_code(b):
    """Drops nodes and constants whose outputs nothing reads."""
    changed = True
    while changed:
        readers = _readers(b)
        keep = [n for n in b.nodes if any(readers.get(o, 0) > 0 for o in n["outputs"])]
        changed = len(keep) != len(b.nodes)
        b.nodes = keep
    readers = _readers(b)
    for v in list(b.constants):
        if readers.get(v, 0) == 0:
            del b.constants[v]


def run_passes(b):
    while (simplify_shape_ops(b) or sink_transposes(b) or drop_implicit_broadcasts(b) or shrink_broadcast_constants(b)
           or fuse_reductions(b) or eliminate_common_subexpressions(b) or fuse_layer_norm(b) or fuse_gelu(b)
           or unbatch_matmul_weights(b) or hoist_step_projections(b) or flatten_slice_concats(b)
           or share_identical_constants(b)):
        eliminate_dead_code(b)
    eliminate_dead_code(b)
