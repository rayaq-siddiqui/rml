"""Graph clean-up run before a Builder is written.

Constant folding happens as the graph is built (Builder.op). These passes
remove what lowering leaves behind: identity reshapes and transposes,
chains of reshapes or transposes that collapse to one, transposes that cancel,
and values nothing reads. Transposes are first sunk below elementwise ops, so
the NHWC <-> NCHW pairs around a TensorFlow conv, bias and relu meet and
cancel.
"""

import numpy as np

_ELEMENTWISE_UNARY = {"neg", "abs", "exp", "log", "sqrt", "rsqrt", "tanh", "sigmoid", "relu", "silu", "erf", "gelu", "pow", "clamp"}
_ELEMENTWISE_BINARY = {"add", "sub", "mul", "div", "maximum", "minimum"}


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
    while simplify_shape_ops(b) or sink_transposes(b):
        eliminate_dead_code(b)
    eliminate_dead_code(b)
