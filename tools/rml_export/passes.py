"""Graph clean-up run before a Builder is written.

Constant folding happens as the graph is built (Builder.op). These passes
remove what lowering leaves behind: identity reshapes and transposes,
chains of reshapes or transposes that collapse to one, transposes that cancel,
and values nothing reads.
"""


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
    producer = {n["outputs"][0]: n for n in b.nodes}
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


def eliminate_dead_code(b):
    """Drops nodes and constants whose outputs nothing reads."""
    changed = True
    while changed:
        readers = _readers(b)
        keep = [n for n in b.nodes if readers.get(n["outputs"][0], 0) > 0]
        changed = len(keep) != len(b.nodes)
        b.nodes = keep
    readers = _readers(b)
    for v in list(b.constants):
        if readers.get(v, 0) == 0:
            del b.constants[v]


def run_passes(b):
    while simplify_shape_ops(b):
        eliminate_dead_code(b)
    eliminate_dead_code(b)
