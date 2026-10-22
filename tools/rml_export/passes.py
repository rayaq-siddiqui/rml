"""Graph clean-up run before a Builder is written.

Constant folding happens as the graph is built (Builder.op). These passes
remove what lowering leaves behind: identity reshapes and transposes,
chains of reshapes or transposes that collapse to one, transposes that cancel,
and values nothing reads. Transposes are first sunk below elementwise ops, so
the NHWC <-> NCHW pairs around a TensorFlow conv, bias and relu meet and
cancel. Explicit broadcasts that only feed broadcasting binary ops are dropped
(StableHLO spells every broadcast out), constants folded from a broadcast
shrink back to the slice they repeat, and a reduction followed by the
arithmetic that makes it a mean or a softmax becomes that op.
"""

import numpy as np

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
           or fuse_reductions(b)):
        eliminate_dead_code(b)
    eliminate_dead_code(b)
