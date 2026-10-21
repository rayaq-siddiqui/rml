"""Exports a TensorFlow callable to rml-graph through a frozen GraphDef.

tf.function traces the callable at fixed input shapes, and
convert_variables_to_constants_v2 freezes its variables into Const ops. Each
TF op is then lowered onto the IR. TensorFlow's NHWC convolutions and pools
become transpose + NCHW op + transpose, and passes.py sinks those transposes
through elementwise ops so that pairs which undo each other cancel. Any op
without a lowering raises ExportError naming it.
"""

import numpy as np
import tensorflow as tf
from tensorflow.python.framework import tensor_util
from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2

from common import INLINE_LIMIT, Builder, ExportError, canonical, upsample_nearest

_UNARY = {
    "Neg": "neg", "Abs": "abs", "Exp": "exp", "Log": "log", "Sqrt": "sqrt", "Rsqrt": "rsqrt",
    "Tanh": "tanh", "Sigmoid": "sigmoid", "Relu": "relu", "Erf": "erf", "Sin": "sin", "Cos": "cos",
}
_BINARY = {
    "Add": "add", "AddV2": "add", "Sub": "sub", "Mul": "mul", "RealDiv": "div", "Div": "div",
    "Maximum": "maximum", "Minimum": "minimum", "Greater": "greater", "GreaterEqual": "greater_equal",
    "Less": "less", "LessEqual": "less_equal", "Equal": "equal",
}
_REDUCE = {"Sum": "reduce_sum", "Mean": "reduce_mean", "Max": "reduce_max", "Min": "reduce_min"}
_IDENTITY = {"Identity", "StopGradient", "Snapshot", "PreventGradient", "EnsureShape"}

_TO_NCHW = [0, 3, 1, 2]
_TO_NHWC = [0, 2, 3, 1]


def _attr(op, name, default=None):
    try:
        value = op.get_attr(name)
    except ValueError:
        return default
    return value.decode() if isinstance(value, bytes) else value


class _Lowering:
    def __init__(self, b):
        self.b = b

    def f32(self, v):
        return v if self.b.dtype(v) == "f32" else self.b.op("convert", [v], dtype="f32")

    def const_value(self, v, what):
        if not self.b.is_const(v):
            raise ExportError(f"{what} must be a constant")
        return self.b.example(v)

    def transpose(self, v, perm):
        return self.b.op("transpose", [v], perm=list(perm))

    def same_padding(self, size, kernel, stride, what):
        out = -(-size // stride)
        total = max((out - 1) * stride + kernel - size, 0)
        if total % 2:
            raise ExportError(f"{what} with SAME padding that is not symmetric")
        return total // 2

    def nhwc(self, op, what):
        fmt = _attr(op, "data_format", "NHWC")
        if fmt != "NHWC":
            raise ExportError(f"{what} with data_format {fmt}")

    def conv(self, op, x, w):
        self.nhwc(op, "Conv2D")
        strides = _attr(op, "strides")
        dilations = _attr(op, "dilations", [1, 1, 1, 1])
        if strides[0] != 1 or strides[3] != 1 or strides[1] != strides[2] or list(dilations) != [1, 1, 1, 1]:
            raise ExportError("Conv2D with unequal strides or dilation")
        kh, kw, cin, _ = self.b.shape(w)
        h = self.b.shape(x)[1]
        if kh != kw or cin != self.b.shape(x)[3]:
            raise ExportError("Conv2D with a non-square or grouped kernel")
        padding = _attr(op, "padding")
        if padding == "VALID":
            pad = 0
        elif padding == "SAME":
            pad = self.same_padding(h, kh, strides[1], "Conv2D")
            if pad != self.same_padding(self.b.shape(x)[2], kw, strides[2], "Conv2D"):
                raise ExportError("Conv2D with different SAME padding per axis")
        elif padding == "EXPLICIT":
            pads = list(_attr(op, "explicit_paddings"))
            if pads[:2] != [0, 0] or pads[6:] != [0, 0] or len(set(pads[2:6])) != 1:
                raise ExportError("Conv2D with explicit padding that is not equal on every side")
            pad = pads[2]
        else:
            raise ExportError(f"Conv2D with padding {padding}")
        y = self.b.op("conv2d", [self.transpose(x, _TO_NCHW), self.transpose(w, [3, 2, 0, 1])], stride=int(strides[1]), padding=pad)
        return self.transpose(y, _TO_NHWC)

    def pool(self, op, x, kind):
        self.nhwc(op, op.type)
        k, s = _attr(op, "ksize"), _attr(op, "strides")
        if k[0] != 1 or k[3] != 1 or s[0] != 1 or s[3] != 1 or k[1] != k[2] or s[1] != s[2]:
            raise ExportError(f"{op.type} other than square spatial windows")
        if _attr(op, "padding") != "VALID":
            raise ExportError(f"{op.type} with padding {_attr(op, 'padding')}")
        y = self.b.op(kind, [self.transpose(x, _TO_NCHW)], kernel=int(k[1]), stride=int(s[1]))
        return self.transpose(y, _TO_NHWC)


def _lower(low, op, ins):
    b = low.b
    t = op.type
    out_shape = [int(d) for d in op.outputs[0].shape] if op.outputs and op.outputs[0].shape.rank is not None else None
    if t in _UNARY:
        return b.op(_UNARY[t], [low.f32(ins[0])])
    if t in _BINARY:
        if all(b.is_const(v) for v in ins):
            return b.op(_BINARY[t], ins)
        return b.op(_BINARY[t], [low.f32(ins[0]), low.f32(ins[1])])
    if t == "SquaredDifference":
        return b.op("pow", [b.op("sub", ins)], exponent=2.0)
    if t == "Square":
        return b.op("pow", [ins[0]], exponent=2.0)
    if t == "Pow":
        exponent = low.const_value(ins[1], "Pow exponent")
        if exponent.size != 1:
            raise ExportError("Pow with a tensor exponent")
        return b.op("pow", [ins[0]], exponent=float(exponent.reshape(())))
    if t in ("SelectV2", "Select"):
        return b.op("where", [low.f32(ins[0]), low.f32(ins[1]), low.f32(ins[2])])
    if t == "LogicalNot":
        return b.op("sub", [b.scalar(1.0), ins[0]])
    if t == "LogicalAnd":
        return b.op("mul", ins)
    if t in _IDENTITY:
        return ins[0]
    if t == "Cast":
        dst = _attr(op, "DstT")
        if dst == tf.bool:
            return b.op("sub", [b.scalar(1.0), b.op("equal", [low.f32(ins[0]), b.scalar(0.0)])])
        want = "i32" if dst.is_integer else "f32"
        return ins[0] if b.dtype(ins[0]) == want else b.op("convert", [ins[0]], dtype=want)
    if t == "Fill":
        dims = low.const_value(ins[0], "Fill dims")
        return b.op("broadcast_to", [ins[1]], shape=[int(d) for d in dims])
    if t == "BroadcastTo":
        return b.op("broadcast_to", [ins[0]], shape=[int(d) for d in low.const_value(ins[1], "BroadcastTo shape")])
    if t == "Shape":
        return b.const(np.array(b.shape(ins[0]), dtype=np.int32))
    if t in ("Reshape", "ExpandDims", "Squeeze"):
        return b.op("reshape", [ins[0]], shape=out_shape)
    if t == "Transpose":
        return low.transpose(ins[0], [int(p) for p in low.const_value(ins[1], "Transpose perm")])
    if t == "MatMul" or t in ("BatchMatMul", "BatchMatMulV2", "BatchMatMulV3"):
        a, c = ins
        ta = _attr(op, "transpose_a", False) or _attr(op, "adj_x", False)
        tb = _attr(op, "transpose_b", False) or _attr(op, "adj_y", False)
        swap = lambda v: low.transpose(v, list(range(len(b.shape(v)) - 2)) + [len(b.shape(v)) - 1, len(b.shape(v)) - 2])  # noqa: E731
        return b.op("matmul", [swap(a) if ta else a, swap(c) if tb else c])
    if t == "BiasAdd":
        low.nhwc(op, "BiasAdd")
        return b.op("add", ins)
    if t in _REDUCE:
        axes = low.const_value(ins[1], f"{t} axes").reshape(-1)
        rank = len(b.shape(ins[0]))
        return b.op(_REDUCE[t], [low.f32(ins[0])], axes=sorted({int(a) % rank for a in axes}), keep_dims=bool(_attr(op, "keep_dims", False)))
    if t == "ArgMax":
        axis = int(low.const_value(ins[1], "ArgMax axis"))
        return b.op("argmax", [ins[0]], axis=axis % len(b.shape(ins[0])), keep_dims=False)
    if t == "Softmax":
        return b.op("softmax", [ins[0]], axis=len(b.shape(ins[0])) - 1)
    if t == "LogSoftmax":
        return b.op("log_softmax", [ins[0]], axis=len(b.shape(ins[0])) - 1)
    if t == "Split":
        axis = int(low.const_value(ins[0], "Split axis")) % len(b.shape(ins[1]))
        n = _attr(op, "num_split")
        size = b.shape(ins[1])[axis] // n
        return tuple(
            b.op("slice", [ins[1]], axes=[axis], starts=[i * size], ends=[(i + 1) * size], steps=[1]) for i in range(n)
        )
    if t == "SplitV":
        sizes = [int(s) for s in low.const_value(ins[1], "SplitV sizes")]
        axis = int(low.const_value(ins[2], "SplitV axis")) % len(b.shape(ins[0]))
        if -1 in sizes:
            sizes[sizes.index(-1)] = b.shape(ins[0])[axis] - (sum(sizes) + 1)
        parts, start = [], 0
        for s in sizes:
            parts.append(b.op("slice", [ins[0]], axes=[axis], starts=[start], ends=[start + s], steps=[1]))
            start += s
        return tuple(parts)
    if t == "StridedSlice":
        begin, end, strides = (low.const_value(v, "StridedSlice bounds").reshape(-1) for v in ins[1:4])
        shape = b.shape(ins[0])
        bm, em, sm, nm, el = (
            _attr(op, m, 0) for m in ("begin_mask", "end_mask", "shrink_axis_mask", "new_axis_mask", "ellipsis_mask")
        )
        if bin(el).count("1") > 1:
            raise ExportError("StridedSlice with several ellipses")
        consumed = sum(1 for i in range(len(begin)) if not (nm >> i & 1) and not (el >> i & 1))
        axes, starts, ends, steps = [], [], [], []
        dim = 0  # The input axis the next spec entry applies to; new axes consume none.
        for i in range(len(begin)):
            if el >> i & 1:
                dim += len(shape) - consumed  # The ellipsis keeps these axes whole.
                continue
            if nm >> i & 1:
                continue
            if strides[i] < 1:
                raise ExportError("StridedSlice with a non-positive stride")
            start = 0 if bm >> i & 1 else int(begin[i])
            stop = shape[dim] if em >> i & 1 else int(end[i])
            if sm >> i & 1:
                start = start % shape[dim]
                stop = start + 1
            axes.append(dim)
            starts.append(start)
            ends.append(stop)
            steps.append(int(strides[i]))
            dim += 1
        y = b.op("slice", [ins[0]], axes=axes, starts=starts, ends=ends, steps=steps) if axes else ins[0]
        return b.op("reshape", [y], shape=out_shape)
    if t == "ResizeNearestNeighbor":
        size = [int(v) for v in low.const_value(ins[1], "ResizeNearestNeighbor size")]
        _, h, w, _ = b.shape(ins[0])
        if size[0] % h or size[1] % w or size[0] // h != size[1] // w or _attr(op, "align_corners", False):
            raise ExportError("ResizeNearestNeighbor other than one integer scale without align_corners")
        y = upsample_nearest(b, low.transpose(ins[0], _TO_NCHW), size[0] // h)
        return low.transpose(y, _TO_NHWC)
    if t == "Range":
        start, limit, delta = (low.const_value(v, "Range bounds").reshape(()) for v in ins)
        return b.const(np.arange(start, limit, delta).astype(_attr(op, "Tidx").as_numpy_dtype))
    if t == "TopKV2":
        if not _attr(op, "sorted", True):
            raise ExportError("TopKV2 with sorted=False")
        k = int(low.const_value(ins[1], "TopKV2 k"))
        return tuple(b.op_multi("top_k", [ins[0]], 2, k=k))
    if t == "Pack":
        axis = _attr(op, "axis", 0) % (len(b.shape(ins[0])) + 1)
        parts = [b.op("unsqueeze", [v], axis=axis) for v in ins]
        return b.op("concat", parts, axis=axis) if len(parts) > 1 else parts[0]
    if t == "Unpack":
        axis = _attr(op, "axis", 0) % len(b.shape(ins[0]))
        return tuple(
            b.op("squeeze", [b.op("slice", [ins[0]], axes=[axis], starts=[i], ends=[i + 1], steps=[1])], axis=axis)
            for i in range(b.shape(ins[0])[axis])
        )
    if t in ("ZerosLike", "OnesLike"):
        return b.op("broadcast_to", [b.scalar(0.0 if t == "ZerosLike" else 1.0, ins[0])], shape=list(b.shape(ins[0])))
    if t == "ConcatV2":
        axis = int(low.const_value(ins[-1], "ConcatV2 axis"))
        return b.op("concat", list(ins[:-1]), axis=axis % len(b.shape(ins[0])))
    if t == "Conv2D":
        return low.conv(op, ins[0], ins[1])
    if t == "MaxPool":
        return low.pool(op, ins[0], "max_pool2d")
    if t == "AvgPool":
        return low.pool(op, ins[0], "avg_pool2d")
    if t in ("GatherV2", "ResourceGather"):
        axis = int(low.const_value(ins[2], "GatherV2 axis")) if len(ins) > 2 else 0
        if _attr(op, "batch_dims", 0):
            raise ExportError("GatherV2 with batch_dims")
        index = ins[1] if b.dtype(ins[1]) == "i32" else b.op("convert", [ins[1]], dtype="i32")
        return b.op("gather", [ins[0], index], axis=axis % len(b.shape(ins[0])))
    raise ExportError(f"no rml-graph lowering for TensorFlow op {t}")


def _topological(ops):
    order, seen = [], set()

    def visit(op):
        if op.name in seen:
            return
        seen.add(op.name)
        for x in op.inputs:
            visit(x.op)
        order.append(op)

    for op in ops:
        visit(op)
    return order


def export(fn, input_examples, producer=None):
    """Lowers fn(*inputs) traced at the shapes of `input_examples` to a Builder."""
    specs = [tf.TensorSpec(np.shape(x), tf.as_dtype(np.asarray(x).dtype)) for x in input_examples]
    concrete = tf.function(fn).get_concrete_function(*specs)
    frozen = convert_variables_to_constants_v2(concrete)
    b = Builder(producer or f"tensorflow {tf.__version__}")
    low = _Lowering(b)
    env = {}
    placeholders = iter(enumerate(input_examples))
    outputs = {t.name for t in frozen.outputs}
    for op in _topological(frozen.graph.get_operations()):
        if op.type == "NoOp":
            continue
        if op.type == "Placeholder":
            i, example = next(placeholders)
            env[op.outputs[0].name] = b.input(canonical(np.asarray(example)), f"input{i}")
            continue
        if op.type == "Const":
            value = tensor_util.MakeNdarray(op.get_attr("value"))
            env[op.outputs[0].name] = b.const(value, op.name if value.size > INLINE_LIMIT else None)
            continue
        ins = [env[x.name] for x in op.inputs]
        out = _lower(low, op, ins)
        outs = out if isinstance(out, tuple) else (out,)
        for tensor, v in zip(op.outputs, outs):
            if tensor.shape.rank is not None and tuple(b.shape(v)) != tuple(tensor.shape):
                raise ExportError(f"{op.name} ({op.type}): lowered to shape {b.shape(v)}, TF has {tuple(tensor.shape)}")
            env[tensor.name] = v
    for t in frozen.outputs:
        if t.name not in outputs:
            raise ExportError(f"missing output {t.name}")
        b.output(env[t.name])
    return b


def run(fn, inputs):
    out = fn(*[tf.constant(x) for x in inputs])
    outs = out if isinstance(out, (tuple, list)) else (out,)
    return [canonical(o.numpy()) for o in outs]
