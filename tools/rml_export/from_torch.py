"""Exports a torch.nn.Module to rml-graph through torch.export.

torch.export traces the module into an ExportedProgram, and the default
decompositions lower it to core ATen. Scaled dot-product attention is kept
whole, so it maps onto rml's sdpa op instead of a long masked-softmax chain.
Each ATen op is then lowered onto the IR; any op without a lowering raises
ExportError naming it.
"""

import numpy as np
import torch

from common import Builder, ExportError, canonical, upsample_nearest

aten = torch.ops.aten

_KEEP = [aten.scaled_dot_product_attention.default, aten.upsample_nearest2d.vec]


class Value(int):
    """A graph value id, kept apart from the plain ints torch passes as arguments."""


def _np(t):
    return t.detach().cpu().numpy()


def _dim_list(dims, rank):
    if dims is None:
        return list(range(rank))
    if isinstance(dims, int):
        dims = [dims]
    return [d % rank if rank else 0 for d in dims]


class _Lowering:
    def __init__(self, b):
        self.b = b

    def tensor_or_scalar(self, x, like=None):
        if isinstance(x, Value):
            return x
        if isinstance(x, (int, float, bool)):
            return self.b.scalar(x, like)
        raise ExportError(f"unexpected argument {x!r}")

    def binary(self, op, a, c):
        if not isinstance(a, Value):
            a, c = self.tensor_or_scalar(a, c), c
        c = self.tensor_or_scalar(c, a)
        return self.b.op(op, [self.f32(a), self.f32(c)])

    def f32(self, v):
        return v if self.b.dtype(v) == "f32" else self.b.op("convert", [v], dtype="f32")

    def reshape(self, x, shape):
        return self.b.op("reshape", [x], shape=[int(d) for d in shape])

    def linear(self, x, w_t, bias=None):
        y = self.b.op("matmul", [x, w_t])
        return y if bias is None else self.b.op("add", [y, bias])


def _lower(low, node, args, kwargs):
    """Returns the IR value (or a tuple of them) for one ATen call."""
    b = low.b
    a = args
    target = node.target
    out_meta = node.meta.get("val")
    rank = lambda v: len(b.shape(v))  # noqa: E731

    unary = {
        aten.neg.default: "neg", aten.abs.default: "abs", aten.exp.default: "exp",
        aten.log.default: "log", aten.sqrt.default: "sqrt", aten.rsqrt.default: "rsqrt",
        aten.tanh.default: "tanh", aten.sigmoid.default: "sigmoid", aten.relu.default: "relu",
        aten.silu.default: "silu", aten.erf.default: "erf", aten.sin.default: "sin",
        aten.cos.default: "cos",
    }
    if target in unary:
        return b.op(unary[target], [low.f32(a[0])])
    binary = {
        aten.add.Tensor: "add", aten.add.Scalar: "add", aten.sub.Tensor: "sub", aten.sub.Scalar: "sub",
        aten.mul.Tensor: "mul", aten.mul.Scalar: "mul", aten.div.Tensor: "div", aten.div.Scalar: "div",
        aten.maximum.default: "maximum", aten.minimum.default: "minimum",
        aten.gt.Tensor: "greater", aten.gt.Scalar: "greater", aten.ge.Tensor: "greater_equal",
        aten.ge.Scalar: "greater_equal", aten.lt.Tensor: "less", aten.lt.Scalar: "less",
        aten.le.Tensor: "less_equal", aten.le.Scalar: "less_equal", aten.eq.Tensor: "equal",
        aten.eq.Scalar: "equal",
    }
    if target in binary:
        if kwargs.get("alpha", 1) != 1 or (len(a) > 2 and a[2] != 1):
            raise ExportError(f"{target} with alpha != 1")
        if kwargs.get("rounding_mode") is not None:
            raise ExportError(f"{target} with rounding_mode")
        return low.binary(binary[target], a[0], a[1])
    if target == aten.rsub.Scalar:
        return low.binary("sub", a[1], a[0])
    if target in (aten.pow.Tensor_Scalar,):
        return b.op("pow", [a[0]], exponent=float(a[1]))
    if target in (aten.clamp.default, aten.hardtanh.default):
        lo = a[1] if len(a) > 1 else kwargs.get("min")
        hi = a[2] if len(a) > 2 else kwargs.get("max")
        attrs = {}
        if lo is not None:
            attrs["min"] = float(lo)
        if hi is not None:
            attrs["max"] = float(hi)
        return b.op("clamp", [a[0]], **attrs)
    if target == aten.gelu.default:
        return b.op("gelu", [a[0]], approximate=kwargs.get("approximate", "none"))
    if target == aten.where.self:
        return b.op("where", [low.f32(a[0]), low.f32(a[1]), low.f32(a[2])])

    if target in (aten.view.default, aten._unsafe_view.default, aten.reshape.default):
        return low.reshape(a[0], out_meta.shape)
    if target == aten.permute.default:
        return b.op("transpose", [a[0]], perm=_dim_list(a[1], rank(a[0])))
    if target == aten.t.default:
        return b.op("transpose", [a[0]], perm=[1, 0]) if rank(a[0]) == 2 else a[0]
    if target == aten.transpose.int:
        perm = list(range(rank(a[0])))
        i, j = a[1] % rank(a[0]), a[2] % rank(a[0])
        perm[i], perm[j] = perm[j], perm[i]
        return b.op("transpose", [a[0]], perm=perm)
    if target == aten.expand.default:
        return b.op("broadcast_to", [a[0]], shape=[int(d) for d in out_meta.shape])
    if target in (aten.clone.default, aten.alias.default, aten.detach.default, aten.contiguous.default):
        return a[0]
    if target == aten.unsqueeze.default:
        return b.op("unsqueeze", [a[0]], axis=a[1] % (rank(a[0]) + 1))
    if target in (aten.squeeze.dim, aten.squeeze.dims, aten.squeeze.default):
        return low.reshape(a[0], out_meta.shape)
    if target == aten.slice.Tensor:
        dim = (a[1] if len(a) > 1 else 0) % rank(a[0])
        start = a[2] if len(a) > 2 and a[2] is not None else 0
        end = a[3] if len(a) > 3 and a[3] is not None else b.shape(a[0])[dim]
        step = a[4] if len(a) > 4 else 1
        return b.op("slice", [a[0]], axes=[dim], starts=[int(start)], ends=[int(min(end, 2**62))], steps=[int(step)])
    if target == aten.select.int:
        dim = a[1] % rank(a[0])
        index = a[2] % b.shape(a[0])[dim]
        s = b.op("slice", [a[0]], axes=[dim], starts=[index], ends=[index + 1], steps=[1])
        return b.op("squeeze", [s], axis=dim)
    if target in (aten.split_with_sizes.default, aten.split.Tensor):
        dim = (a[2] if len(a) > 2 else 0) % rank(a[0])
        n = b.shape(a[0])[dim]
        sizes = a[1] if isinstance(a[1], (list, tuple)) else [a[1]] * ((n + a[1] - 1) // a[1])
        parts, start = [], 0
        for s in sizes:
            end = min(start + s, n)
            parts.append(b.op("slice", [a[0]], axes=[dim], starts=[start], ends=[end], steps=[1]))
            start = end
        return tuple(parts)
    if target == aten.upsample_nearest2d.vec:
        x, size, scales = a[0], a[1], a[2] if len(a) > 2 else None
        h, w = b.shape(x)[2:]
        if size is not None:
            scales = [size[0] / h, size[1] / w]
        if scales is None or scales[0] != scales[1] or scales[0] != int(scales[0]):
            raise ExportError("upsample_nearest2d other than one integer scale")
        return upsample_nearest(b, x, int(scales[0]))
    if target == aten._assert_tensor_metadata.default:
        return None  # A trace-time check with no output.
    if target == aten.topk.default:
        k = a[1]
        dim = (a[2] if len(a) > 2 else -1) % rank(a[0])
        largest = a[3] if len(a) > 3 else True
        if dim != rank(a[0]) - 1 or not largest:
            raise ExportError("topk other than the largest k along the last axis")
        values, index = b.op_multi("top_k", [a[0]], 2, k=int(k))
        return (values, index)
    if target == aten.full_like.default:
        # Only the shape of the input matters, so this is a broadcast constant.
        value = b.scalar(float(a[1])) if kwargs.get("dtype") in (None, torch.float32) else b.scalar(int(a[1]), a[0])
        return b.op("broadcast_to", [value], shape=list(b.shape(a[0])))
    if target == aten.cat.default:
        dim = a[1] if len(a) > 1 else 0
        return b.op("concat", list(a[0]), axis=dim % rank(a[0][0]))

    if target in (aten.mm.default, aten.bmm.default, aten.matmul.default):
        return b.op("matmul", [a[0], a[1]])
    if target == aten.addmm.default:
        if kwargs.get("beta", 1) != 1 or kwargs.get("alpha", 1) != 1:
            raise ExportError("addmm with alpha or beta != 1")
        return low.linear(a[1], a[2], a[0])
    if target == aten.linear.default:
        return low.linear(a[0], b.op("transpose", [a[1]], perm=[1, 0]), a[2] if len(a) > 2 else None)

    reduce = {aten.sum.dim_IntList: "reduce_sum", aten.mean.dim: "reduce_mean", aten.amax.default: "reduce_max",
              aten.amin.default: "reduce_min"}
    if target in reduce:
        dims = _dim_list(a[1] if len(a) > 1 else None, rank(a[0]))
        keep = bool(a[2]) if len(a) > 2 else bool(kwargs.get("keepdim", False))
        if kwargs.get("dtype") not in (None, torch.float32):
            raise ExportError(f"{target} with dtype {kwargs['dtype']}")
        return b.op(reduce[target], [low.f32(a[0])], axes=dims, keep_dims=keep)
    if target in (aten.sum.default, aten.mean.default):
        op = "reduce_sum" if target == aten.sum.default else "reduce_mean"
        return b.op(op, [a[0]], axes=list(range(rank(a[0]))), keep_dims=False)
    if target == aten.argmax.default:
        if len(a) < 2 or a[1] is None:
            flat = low.reshape(a[0], [int(np.prod(b.shape(a[0])))])
            return b.op("argmax", [flat], axis=0, keep_dims=False)
        return b.op("argmax", [a[0]], axis=a[1] % rank(a[0]), keep_dims=bool(a[2]) if len(a) > 2 else False)
    if target in (aten._softmax.default, aten.softmax.int):
        return b.op("softmax", [a[0]], axis=a[1] % rank(a[0]))
    if target in (aten._log_softmax.default, aten.log_softmax.int):
        return b.op("log_softmax", [a[0]], axis=a[1] % rank(a[0]))

    if target == aten.native_layer_norm.default:
        x, shape, w, bias, eps = a
        inputs = [x] + ([w, bias] if w is not None and bias is not None else [])
        if (w is None) != (bias is None):
            raise ExportError("layer_norm with only one of weight and bias")
        y = b.op("layer_norm", inputs, num_axes=len(shape), eps=float(eps))
        return (y, None, None)
    if target == aten.convolution.default:
        x, w, bias, stride, padding, dilation, transposed, _, groups = a
        if len(stride) != 2 or transposed or groups != 1 or list(dilation) != [1, 1]:
            raise ExportError("convolution other than plain 2-D, groups=1, dilation=1")
        if stride[0] != stride[1] or padding[0] != padding[1]:
            raise ExportError("convolution with unequal stride or padding per axis")
        inputs = [x, w] + ([bias] if bias is not None else [])
        return b.op("conv2d", inputs, stride=int(stride[0]), padding=int(padding[0]))
    if target in (aten.max_pool2d_with_indices.default, aten.max_pool2d.default, aten.avg_pool2d.default):
        x, kernel = a[0], a[1]
        stride = a[2] if len(a) > 2 and a[2] else kernel
        padding = a[3] if len(a) > 3 else [0, 0]
        if len(set(kernel)) != 1 or len(set(stride)) != 1 or any(padding):
            raise ExportError(f"{target} other than square, unpadded windows")
        if target == aten.avg_pool2d.default and len(a) > 4 and a[4]:
            raise ExportError("avg_pool2d with ceil_mode")
        op = "avg_pool2d" if target == aten.avg_pool2d.default else "max_pool2d"
        y = b.op(op, [x], kernel=int(kernel[0]), stride=int(stride[0]))
        return (y, None) if target == aten.max_pool2d_with_indices.default else y
    if target == aten.embedding.default:
        index = a[1] if b.dtype(a[1]) == "i32" else b.op("convert", [a[1]], dtype="i32")
        return b.op("gather", [a[0], index], axis=0)
    if target == aten.scaled_dot_product_attention.default:
        q, k, v = a[:3]
        mask = a[3] if len(a) > 3 else kwargs.get("attn_mask")
        dropout = a[4] if len(a) > 4 else kwargs.get("dropout_p", 0.0)
        causal = a[5] if len(a) > 5 else kwargs.get("is_causal", False)
        scale = kwargs.get("scale", a[6] if len(a) > 6 else None)
        if dropout:
            raise ExportError("scaled_dot_product_attention with dropout")
        if kwargs.get("enable_gqa"):
            raise ExportError("scaled_dot_product_attention with enable_gqa")
        attrs = {"causal": bool(causal)}
        if scale is not None:
            attrs["scale"] = float(scale)
        inputs = [q, k, v]
        if mask is not None:
            mask_node = node.args[3] if len(node.args) > 3 else node.kwargs["attn_mask"]
            if mask_node.meta["val"].dtype == torch.bool:
                # True means attend; rml's mask is additive.
                mask = b.op("where", [mask, b.scalar(0.0), b.scalar(float("-inf"))])
            inputs.append(mask)
        return b.op("sdpa", inputs, **attrs)
    if target == aten._to_copy.default:
        dtype = kwargs.get("dtype")
        if dtype in (torch.float32, None):
            return low.f32(a[0])
        if dtype in (torch.int32, torch.int64):
            return a[0] if b.dtype(a[0]) == "i32" else b.op("convert", [a[0]], dtype="i32")
        raise ExportError(f"_to_copy to {dtype}")
    raise ExportError(f"no rml-graph lowering for torch op {target}")


def _wrap(x):
    if x is None:
        return None
    if isinstance(x, tuple):
        return tuple(_wrap(y) for y in x)
    return Value(x)


def _fold(b, node, args, kwargs):
    """Runs a node whose inputs are all constants with torch itself (masks, aranges, folded weights)."""

    def concrete(x):
        if isinstance(x, Value):
            return torch.from_numpy(np.array(b.example(x)))
        if isinstance(x, (list, tuple)):
            return type(x)(concrete(y) for y in x)
        return x

    out = node.target(*concrete(args), **{k: concrete(v) for k, v in kwargs.items()})
    if isinstance(out, (tuple, list)):
        return tuple(b.const(_np(o)) if isinstance(o, torch.Tensor) else None for o in out)
    return b.const(_np(out))


def _values(x):
    if isinstance(x, Value):
        yield x
    elif isinstance(x, (list, tuple)):
        for y in x:
            yield from _values(y)
    elif isinstance(x, dict):
        for y in x.values():
            yield from _values(y)


def _check(b, node, value):
    """Checks a lowering's example value against the shape torch recorded."""
    meta = node.meta.get("val")
    if isinstance(value, tuple):
        value, meta = value[0], meta[0] if isinstance(meta, (tuple, list)) else meta
    if value is None or meta is None or not hasattr(meta, "shape"):
        return
    if tuple(b.shape(value)) != tuple(meta.shape):
        raise ExportError(
            f"{node.name} ({node.target}): lowered to shape {b.shape(value)}, torch has {tuple(meta.shape)}"
        )


def export(module, example_args, producer=None):
    """Lowers `module` called on `example_args` (a tuple of tensors) to a Builder."""
    module = module.eval()
    with torch.no_grad():
        ep = torch.export.export(module, tuple(example_args))
    table = torch.export.default_decompositions()
    for op in _KEEP:
        table.pop(op, None)
    ep = ep.run_decompositions(table)
    b = Builder(producer or f"torch {torch.__version__.split('+')[0]}")
    low = _Lowering(b)
    params = {**ep.state_dict, **ep.constants}
    specs = {spec.arg.name: spec for spec in ep.graph_signature.input_specs}
    user_inputs = iter(example_args)
    env = {}
    for node in ep.graph.nodes:
        if node.op == "placeholder":
            spec = specs[node.name]
            if spec.kind == torch.export.graph_signature.InputKind.USER_INPUT:
                env[node.name] = Value(b.input(_np(next(user_inputs)), node.name))
            else:
                env[node.name] = Value(b.const(_np(params[spec.target]), spec.target))
        elif node.op == "call_function":
            args = torch.fx.node.map_arg(node.args, lambda n: env[n.name])
            kwargs = torch.fx.node.map_arg(node.kwargs, lambda n: env[n.name])
            if getattr(node.target, "__name__", "") == "getitem":
                env[node.name] = args[0][args[1]]
                if env[node.name] is None:
                    raise ExportError(f"{node.name} reads an output rml-graph does not compute")
                continue
            inputs = list(_values((args, kwargs)))
            if all(b.is_const(v) for v in inputs):
                value = _fold(b, node, args, kwargs)
            else:
                value = _lower(low, node, args, kwargs)
            _check(b, node, value)
            env[node.name] = _wrap(value)
        elif node.op == "output":
            for o in node.args[0]:
                b.output(env[o.name])
    return b


def run(module, example_args):
    """The module's own outputs on `example_args`, as IR-dtype arrays."""
    with torch.no_grad():
        out = module.eval()(*example_args)
    outs = out if isinstance(out, (tuple, list)) else (out,)
    return [canonical(_np(o)) for o in outs]
