"""Exports a JAX function to rml-graph through its jaxpr.

jax.make_jaxpr traces fn(params, *inputs) into primitives. Nested calls
(jit, pjit, custom_jvp_call, custom_vjp_call) are inlined, and each primitive
is lowered onto the IR. dot_general becomes transpose + reshape + matmul, and
conv_general_dilated and reduce_window are mapped onto NCHW conv2d and pools.
Any other primitive raises ExportError naming it.
"""

import math

import jax
import numpy as np
from jax.extend import core as jcore

from common import Builder, ExportError, canonical

_UNARY = {
    "neg": "neg", "abs": "abs", "exp": "exp", "log": "log", "sqrt": "sqrt", "rsqrt": "rsqrt",
    "tanh": "tanh", "logistic": "sigmoid", "erf": "erf", "sin": "sin", "cos": "cos",
}
_BINARY = {
    "add": "add", "sub": "sub", "mul": "mul", "div": "div", "max": "maximum", "min": "minimum",
    "gt": "greater", "ge": "greater_equal", "lt": "less", "le": "less_equal", "eq": "equal",
}
_REDUCE = {"reduce_sum": "reduce_sum", "reduce_max": "reduce_max", "reduce_min": "reduce_min"}
_IDENTITY = {"stop_gradient", "copy", "copy_p", "optimization_barrier"}
_CALLS = {"jit", "pjit", "closed_call", "core_call", "custom_jvp_call", "custom_vjp_call", "remat", "checkpoint"}


def _sub_jaxpr(eqn):
    for key in ("jaxpr", "call_jaxpr", "fun_jaxpr"):
        if key in eqn.params:
            j = eqn.params[key]
            return (j.jaxpr, j.consts) if hasattr(j, "consts") else (j, [])
    raise ExportError(f"cannot find the body of jax primitive {eqn.primitive.name}")


class _Lowering:
    def __init__(self, b):
        self.b = b

    def f32(self, v):
        return v if self.b.dtype(v) == "f32" else self.b.op("convert", [v], dtype="f32")

    def reshape(self, v, shape):
        return self.b.op("reshape", [v], shape=[int(d) for d in shape])

    def transpose(self, v, perm):
        return self.b.op("transpose", [v], perm=[int(p) for p in perm])

    def broadcast_in_dim(self, v, shape, dims):
        src = self.b.shape(v)
        expanded = [1] * len(shape)
        for i, d in enumerate(dims):
            expanded[d] = src[i]
        v = self.reshape(v, expanded)
        if tuple(expanded) != tuple(shape):
            v = self.b.op("broadcast_to", [v], shape=[int(d) for d in shape])
        return v

    def dot_general(self, lhs, rhs, dimension_numbers):
        (lc, rc), (lb, rb) = dimension_numbers
        ls, rs = self.b.shape(lhs), self.b.shape(rhs)
        lf = [i for i in range(len(ls)) if i not in lc and i not in lb]
        rf = [i for i in range(len(rs)) if i not in rc and i not in rb]
        batch = [ls[i] for i in lb]
        m = math.prod(ls[i] for i in lf)
        k = math.prod(ls[i] for i in lc)
        n = math.prod(rs[i] for i in rf)
        a = self.reshape(self.transpose(lhs, list(lb) + lf + list(lc)), batch + [m, k])
        c = self.reshape(self.transpose(rhs, list(rb) + list(rc) + rf), batch + [k, n])
        y = self.b.op("matmul", [a, c])
        return self.reshape(y, batch + [ls[i] for i in lf] + [rs[i] for i in rf])

    def conv(self, x, w, p):
        if any(d != 1 for d in p["lhs_dilation"]) or any(d != 1 for d in p["rhs_dilation"]):
            raise ExportError("conv_general_dilated with dilation")
        if p["feature_group_count"] != 1 or p["batch_group_count"] != 1:
            raise ExportError("conv_general_dilated with grouped features")
        dn = p["dimension_numbers"]
        if len(dn.lhs_spec) != 4:
            raise ExportError("conv_general_dilated other than 2-D")
        strides = set(p["window_strides"])
        pads = {tuple(pad) for pad in p["padding"]}
        if len(strides) != 1 or len(pads) != 1 or len(set(next(iter(pads)))) != 1:
            raise ExportError("conv_general_dilated with unequal or asymmetric stride / padding")
        x = self.transpose(x, dn.lhs_spec)
        w = self.transpose(w, dn.rhs_spec)
        y = self.b.op("conv2d", [x, w], stride=int(next(iter(strides))), padding=int(next(iter(pads))[0]))
        # out_spec[i] is the output axis holding NCHW axis i.
        inverse = [0] * 4
        for i, axis in enumerate(dn.out_spec):
            inverse[axis] = i
        return self.transpose(y, inverse)

    def pool(self, x, p, op):
        window, strides = p["window_dimensions"], p["window_strides"]
        if any(tuple(pad) != (0, 0) for pad in p["padding"]):
            raise ExportError(f"{op} with padding")
        if any(d != 1 for d in p.get("base_dilation", ())) or any(d != 1 for d in p.get("window_dilation", ())):
            raise ExportError(f"{op} with dilation")
        rank = len(window)
        spatial = [i for i in range(rank) if window[i] != 1 or strides[i] != 1]
        if rank != 4 or spatial not in ([2, 3], []) or window[2] != window[3] or strides[2] != strides[3]:
            raise ExportError(f"{op} other than square NCHW windows")
        if not spatial:
            return x
        kind = "max_pool2d" if op == "reduce_window_max" else "avg_pool2d"
        y = self.b.op(kind, [x], kernel=int(window[2]), stride=int(strides[2]))
        if op == "reduce_window_sum":
            y = self.b.op("mul", [y, self.b.scalar(float(window[2] * window[3]))])
        return y


def _lower(low, eqn, ins):
    b = low.b
    name = eqn.primitive.name
    p = eqn.params
    out_aval = eqn.outvars[0].aval
    if name in _UNARY:
        return b.op(_UNARY[name], [low.f32(ins[0])])
    if name in _BINARY:
        a, c = ins
        if b.is_const(a) and b.is_const(c):
            return b.op(_BINARY[name], [a, c])
        return b.op(_BINARY[name], [low.f32(a), low.f32(c)])
    if name == "ne":
        return b.op("sub", [b.scalar(1.0), b.op("equal", [low.f32(ins[0]), low.f32(ins[1])])])
    if name == "and":
        return b.op("mul", [low.f32(ins[0]), low.f32(ins[1])])
    if name == "or":
        return b.op("maximum", [low.f32(ins[0]), low.f32(ins[1])])
    if name == "not":
        return b.op("sub", [b.scalar(1.0), low.f32(ins[0])])
    if name == "integer_pow":
        return b.op("pow", [ins[0]], exponent=float(p["y"]))
    if name == "square":
        return b.op("pow", [ins[0]], exponent=2.0)
    if name == "pow" and b.is_const(ins[1]) and b.example(ins[1]).size == 1:
        return b.op("pow", [ins[0]], exponent=float(b.example(ins[1]).reshape(())))
    if name == "log1p":
        return b.op("log", [b.op("add", [ins[0], b.scalar(1.0)])])
    if name == "expm1":
        return b.op("sub", [b.op("exp", [ins[0]]), b.scalar(1.0)])
    if name == "clamp":
        lo, x, hi = ins
        return b.op("minimum", [b.op("maximum", [x, lo]), hi])
    if name == "select_n":
        if len(ins) != 3:
            raise ExportError("select_n with other than two cases")
        pred, false_case, true_case = ins
        return b.op("where", [low.f32(pred), low.f32(true_case), low.f32(false_case)])
    if name in _IDENTITY:
        return ins[0]
    if name == "convert_element_type":
        want = "i32" if np.issubdtype(np.dtype(p["new_dtype"]), np.integer) else "f32"
        if np.dtype(p["new_dtype"]) == np.bool_:
            return b.op("sub", [b.scalar(1.0), b.op("equal", [low.f32(ins[0]), b.scalar(0.0)])])
        return ins[0] if b.dtype(ins[0]) == want else b.op("convert", [ins[0]], dtype=want)
    if name == "iota":
        if len(p["shape"]) == 0:
            raise ExportError("iota of rank 0")
        dtype = "i32" if np.issubdtype(np.dtype(p["dtype"]), np.integer) else "f32"
        return b.op("iota", [], shape=list(p["shape"]), axis=int(p["dimension"]), dtype=dtype)
    if name == "broadcast_in_dim":
        return low.broadcast_in_dim(ins[0], p["shape"], p["broadcast_dimensions"])
    if name == "reshape":
        if p.get("dimensions") is not None:
            raise ExportError("reshape with dimensions")
        return low.reshape(ins[0], p["new_sizes"])
    if name == "squeeze":
        return low.reshape(ins[0], out_aval.shape)
    if name == "expand_dims":
        return low.reshape(ins[0], out_aval.shape)
    if name == "transpose":
        return low.transpose(ins[0], p["permutation"])
    if name == "slice":
        rank = len(p["start_indices"])
        steps = p["strides"] or (1,) * rank
        return b.op("slice", [ins[0]], axes=list(range(rank)), starts=[int(s) for s in p["start_indices"]],
                    ends=[int(e) for e in p["limit_indices"]], steps=[int(s) for s in steps])
    if name == "split":
        axis, start, parts = int(p["axis"]), 0, []
        for size in p["sizes"]:
            parts.append(b.op("slice", [ins[0]], axes=[axis], starts=[start], ends=[start + int(size)], steps=[1]))
            start += int(size)
        return tuple(parts)
    if name == "concatenate":
        return b.op("concat", list(ins), axis=int(p["dimension"]))
    if name == "dot_general":
        if p.get("preferred_element_type") not in (None, np.float32) and np.dtype(p["preferred_element_type"]) != np.float32:
            raise ExportError(f"dot_general accumulating in {p['preferred_element_type']}")
        return low.dot_general(ins[0], ins[1], p["dimension_numbers"])
    if name in _REDUCE:
        return b.op(_REDUCE[name], [low.f32(ins[0])], axes=[int(a) for a in p["axes"]], keep_dims=False)
    if name == "argmax":
        if len(p["axes"]) != 1:
            raise ExportError("argmax over several axes")
        return b.op("argmax", [ins[0]], axis=int(p["axes"][0]), keep_dims=False)
    if name == "conv_general_dilated":
        return low.conv(ins[0], ins[1], p)
    if name in ("reduce_window_max", "reduce_window_sum"):
        return low.pool(ins[0], p, name)
    if name == "top_k":
        if p.get("axis", -1) not in (-1, len(b.shape(ins[0])) - 1):
            raise ExportError("top_k other than along the last axis")
        return tuple(b.op_multi("top_k", [ins[0]], 2, k=int(p["k"])))
    if name == "gather":
        return _gather(low, ins, p)
    raise ExportError(f"no rml-graph lowering for jax primitive {name}")


def _gather(low, ins, p):
    """jnp.take(x, i, axis=0) and table[i]: the embedding-lookup form of gather."""
    b = low.b
    x, index = ins
    dn = p["dimension_numbers"]
    xs = b.shape(x)
    if (
        tuple(dn.collapsed_slice_dims) != (0,)
        or tuple(dn.start_index_map) != (0,)
        or tuple(p["slice_sizes"]) != (1,) + tuple(xs[1:])
        or b.shape(index)[-1] != 1
    ):
        raise ExportError("jax gather other than a lookup along axis 0")
    index = index if b.dtype(index) == "i32" else b.op("convert", [index], dtype="i32")
    index = low.reshape(index, b.shape(index)[:-1])
    return b.op("gather", [x, index], axis=0)


def _run(low, jaxpr, consts, args, env_names=None):
    b = low.b
    env = {}

    def read(v):
        if isinstance(v, jcore.Literal):
            return b.const(np.asarray(v.val, dtype=v.aval.dtype))
        return env[v]

    for var, c in zip(jaxpr.constvars, consts):
        env[var] = b.const(np.asarray(c))
    for var, a in zip(jaxpr.invars, args):
        env[var] = a
    for eqn in jaxpr.eqns:
        ins = [read(v) for v in eqn.invars]
        if eqn.primitive.name in _CALLS:
            sub, sub_consts = _sub_jaxpr(eqn)
            outs = _run(low, sub, sub_consts, ins[len(ins) - len(sub.invars):])
        elif eqn.primitive.name == "scan":
            outs = _unroll_scan(low, eqn, ins)
        else:
            out = _lower(low, eqn, ins)
            outs = out if isinstance(out, tuple) else (out,)
        if len(outs) != len(eqn.outvars):
            raise ExportError(f"{eqn.primitive.name}: lowered {len(outs)} outputs, jax has {len(eqn.outvars)}")
        for var, v in zip(eqn.outvars, outs):
            if tuple(b.shape(v)) != tuple(var.aval.shape):
                raise ExportError(f"{eqn.primitive.name}: lowered to shape {b.shape(v)}, jax has {var.aval.shape}")
            env[var] = v
    return [read(v) for v in jaxpr.outvars]


def _unroll_scan(low, eqn, ins):
    """Inlines a scan's body once per step: the graph has static shapes, so the trip count is known."""
    b = low.b
    p = eqn.params
    body, body_consts = p["jaxpr"].jaxpr, p["jaxpr"].consts
    length = p["length"]
    if "num_consts" in p:
        n_consts, n_carry = p["num_consts"], p["num_carry"]
    else:
        # Newer jax groups the operands as a FlatTree of (consts, carry, xs).
        n_consts, n_carry = (len(group) for group in p["ft_in"].elts[:2])
    consts, carry, xs = ins[:n_consts], list(ins[n_consts : n_consts + n_carry]), ins[n_consts + n_carry :]
    steps = range(length - 1, -1, -1) if p["reverse"] else range(length)
    ys = []
    for t in steps:
        x_t = []
        for x in xs:
            rest = list(b.shape(x)[1:])
            step = b.op("slice", [x], axes=[0], starts=[t], ends=[t + 1], steps=[1])
            x_t.append(low.reshape(step, rest))
        out = _run(low, body, body_consts, list(consts) + carry + x_t)
        carry = out[:n_carry]
        ys.append(out[n_carry:])
    if p["reverse"]:
        ys.reverse()
    stacked = []
    for i in range(len(eqn.outvars) - n_carry):
        parts = [low.reshape(y[i], [1] + list(b.shape(y[i]))) for y in ys]
        stacked.append(b.op("concat", parts, axis=0) if len(parts) > 1 else parts[0])
    return carry + stacked


def _key_name(path):
    parts = []
    for k in path:
        parts.append(str(getattr(k, "key", getattr(k, "idx", getattr(k, "name", k)))))
    return ".".join(parts)


def export(fn, params, inputs, producer=None):
    """Lowers fn(params, *inputs) to a Builder; params become stored constants."""
    closed = jax.make_jaxpr(fn)(params, *inputs)
    b = Builder(producer or f"jax {jax.__version__}")
    low = _Lowering(b)
    leaves = jax.tree_util.tree_flatten_with_path(params)[0]
    args = [b.const(np.asarray(leaf), _key_name(path)) for path, leaf in leaves]
    args += [b.input(canonical(np.asarray(x)), f"input{i}") for i, x in enumerate(inputs)]
    for v in _run(low, closed.jaxpr, closed.consts, args):
        b.output(v)
    return b


def run(fn, params, inputs):
    out = fn(params, *inputs)
    outs = out if isinstance(out, (tuple, list)) else (out,)
    return [canonical(np.asarray(o)) for o in outs]
