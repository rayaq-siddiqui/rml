"""Imports a StableHLO module into rml-graph.

StableHLO is the MLIR dialect that JAX (jax.export), TensorFlow
(tf.function(jit_compile=True).experimental_get_compiler_ir, stage
"stablehlo") and PyTorch (torch_mlir.fx.export_and_import, output_type
"stablehlo") all lower to, so one importer serves the three frameworks. The
module's text is parsed with the MLIR Python bindings that ship in jaxlib, and
func.func @main is walked op by op. func.call is inlined, and stablehlo.while
is unrolled: the loop counter and the condition fold to constants in the
builder, so each trip's body is inlined until the condition is false. The
contraction, convolution and pooling lowerings are the JAX exporter's, since
StableHLO's ops carry the same dimension numbers as jax's primitives. Any
other op raises ExportError naming it.
"""

import collections
import pathlib
import re
import subprocess
import sys
import tempfile
import types

import numpy as np

from common import Builder, ExportError, canonical

# jaxlib's MLIR bindings, loaded by parse(). Importing them up front would load
# jaxlib's LLVM before PyTorch's triton, which then crashes when torch.export
# imports it.
ir = stablehlo = None

MAX_LOOP_TRIPS = 4096

_UNARY = {
    "stablehlo.negate": "neg", "stablehlo.abs": "abs", "stablehlo.exponential": "exp", "stablehlo.log": "log",
    "stablehlo.sqrt": "sqrt", "stablehlo.rsqrt": "rsqrt", "stablehlo.tanh": "tanh", "stablehlo.logistic": "sigmoid",
    "stablehlo.sine": "sin", "stablehlo.cosine": "cos", "chlo.erf": "erf",
}
_BINARY = {
    "stablehlo.add": "add", "stablehlo.subtract": "sub", "stablehlo.multiply": "mul", "stablehlo.divide": "div",
    "stablehlo.maximum": "maximum", "stablehlo.minimum": "minimum",
}
_COMPARE = {"GT": "greater", "GE": "greater_equal", "LT": "less", "LE": "less_equal", "EQ": "equal"}
_REDUCE = {
    "stablehlo.add": "reduce_sum", "stablehlo.maximum": "reduce_max", "stablehlo.minimum": "reduce_min",
    # Booleans are 0 / 1 masks in the IR, so "any" is a max and "all" a min.
    "stablehlo.or": "reduce_max", "stablehlo.and": "reduce_min",
}
# Ops rml-graph lacks that exporters still emit on constants, e.g. TensorFlow's
# nearest-neighbour resize computes its source indices with floor.
_FOLD_ONLY = {
    "stablehlo.floor": np.floor, "stablehlo.ceil": np.ceil, "stablehlo.round_nearest_even": np.rint,
    "stablehlo.sign": np.sign, "stablehlo.remainder": np.fmod,
}
_IDENTITY_CALLS = {"Sharding", "SPMDFullToShardShape", "SPMDShardToFullShape"}


def _ints(attr):
    """A dense integer attribute (array or elements) as nested Python ints."""
    for cls in (ir.DenseI64ArrayAttr, ir.DenseI32ArrayAttr, ir.DenseBoolArrayAttr):
        if isinstance(attr, cls):
            return [int(x) for x in cls(attr)]
    return _dense(attr).astype(np.int64).tolist()


def _int(attr):
    return int(ir.IntegerAttr(attr).value)


def _np_dtype(element_type):
    name = str(element_type)
    if name == "i1":
        return np.bool_
    if name.startswith(("i", "ui", "si")):
        return np.int64
    return np.float32


_RESOURCE = re.compile(r'([\w.$-]+): "0x([0-9A-Fa-f]*)"')


def _inline_resources(text):
    """Rewrites dense_resource<name> constants (torch-mlir's weights) as hex dense literals.

    A resource blob is a 4-byte alignment and then the raw data, which is the
    form a dense<"0x..."> literal takes. Inlining avoids resource names, which
    MLIR may rename when the module is parsed again.
    """
    start = text.find("{-#")
    if start < 0:
        return text
    blobs = {name: blob[8:] for name, blob in _RESOURCE.findall(text[start:])}

    def literal(m):
        if m[1] not in blobs:
            raise ExportError(f"stablehlo constant refers to missing resource {m[1]}")
        return f'dense<"0x{blobs[m[1]]}">'

    return re.sub(r"dense_resource<([^>]+)>", literal, text[:start])


_PACKED_BOOLS = re.compile(r'dense<"0x([0-9A-Fa-f]+)">(\s*:\s*tensor<((?:\d+x)*)i1>)')


def _unpack_bools(text):
    """Rewrites bit-packed i1 hex literals (TensorFlow prints them so) with one byte per element.

    MLIR's parser in jaxlib reads i1 hex data as one byte per element; a
    literal with exactly one bit per element is the packed form, lowest bit
    first.
    """

    def unpack(m):
        numel = int(np.prod([int(d) for d in m[3].split("x") if d])) if m[3] else 1
        data = bytes.fromhex(m[1])
        if len(data) == numel or len(data) * 8 < numel or numel == 1:
            return m[0]
        bits = np.unpackbits(np.frombuffer(data, np.uint8), bitorder="little")[:numel]
        return f'dense<"0x{bits.astype(np.uint8).tobytes().hex().upper()}">{m[2]}'

    return _PACKED_BOOLS.sub(unpack, text)


def _dense(attr):
    a = ir.DenseElementsAttr(attr)
    t = ir.ShapedType(a.type)
    dtype = _np_dtype(t.element_type)
    if a.is_splat:
        v = a.get_splat_value()
        if isinstance(v, ir.FloatAttr):
            value = ir.FloatAttr(v).value
        elif isinstance(v, ir.BoolAttr):
            value = ir.BoolAttr(v).value
        else:
            value = ir.IntegerAttr(v).value
            value = bool(value) if dtype == np.bool_ else value
        return np.full(t.shape, value, dtype=dtype)
    return np.array(a).astype(dtype).reshape(t.shape)


def _shape(value):
    return tuple(ir.RankedTensorType(value.type).shape)


def _element(value):
    return str(ir.RankedTensorType(value.type).element_type)


def _body_ops(region):
    """The ops of a single-block region, without its terminator."""
    return [op for op in region.blocks[0].operations][:-1]


def _reducer(op):
    """The binary op a reduce or reduce_window body applies, e.g. "stablehlo.add"."""
    body = _body_ops(op.regions[0])
    if len(body) != 1 or body[0].operation.name not in _REDUCE:
        names = [b.operation.name for b in body]
        raise ExportError(f"{op.operation.name} with body {names}")
    return body[0].operation.name


_IDENTITIES = {
    "stablehlo.add": 0.0, "stablehlo.maximum": -np.inf, "stablehlo.minimum": np.inf, "stablehlo.or": 0.0,
    "stablehlo.and": 1.0,
}


class _Importer:
    def __init__(self, module, b):
        from from_jax import Lowering  # noqa: PLC0415

        self.b = b
        self.low = Lowering(b)
        self.funcs = {}
        for op in module.body.operations:
            if op.operation.name == "func.func":
                self.funcs[ir.StringAttr(op.attributes["sym_name"]).value] = op

    def f32(self, v):
        return self.low.f32(v)

    def bool_of(self, v, element):
        """A value as the IR's 0 / 1 f32 mask, from i1 or a number."""
        if element == "i1":
            return v
        return self.b.op("sub", [self.b.scalar(1.0), self.b.op("equal", [self.f32(v), self.b.scalar(0.0)])])

    def run_func(self, name, args):
        func = self.funcs.get(name)
        if func is None:
            raise ExportError(f"stablehlo module has no function @{name}")
        block = func.regions[0].blocks[0]
        return self.run_block(block, args)

    def run_block(self, block, args, outer=None):
        """Runs `block` on `args`; its ops may also read values of the enclosing block, `outer`."""
        env = collections.ChainMap({}, outer if outer is not None else {})
        for arg, v in zip(block.arguments, args):
            env[arg] = v
        for op in block.operations:
            name = op.operation.name
            ins = [env[x] for x in op.operands]
            if name in ("func.return", "stablehlo.return"):
                return ins
            outs = self.lower(op, ins, env)
            outs = outs if isinstance(outs, (tuple, list)) else (outs,)
            if len(outs) != len(op.results):
                raise ExportError(f"{name}: lowered {len(outs)} outputs, stablehlo has {len(op.results)}")
            for result, v in zip(op.results, outs):
                if tuple(self.b.shape(v)) != _shape(result):
                    raise ExportError(f"{name}: lowered to shape {self.b.shape(v)}, stablehlo has {_shape(result)}")
                env[result] = v
        raise ExportError("stablehlo block without a terminator")

    def lower(self, op, ins, env):
        b, low = self.b, self.low
        name = op.operation.name
        attrs = op.attributes
        out_shape = _shape(op.results[0]) if len(op.results) else ()
        if name in _UNARY:
            return b.op(_UNARY[name], [self.f32(ins[0])])
        if name in _BINARY:
            if all(b.is_const(v) for v in ins):
                return b.op(_BINARY[name], ins)
            return b.op(_BINARY[name], [self.f32(v) for v in ins])
        if name in _FOLD_ONLY:
            if not all(b.is_const(v) for v in ins):
                raise ExportError(f"no rml-graph lowering for {name} on values computed at run time")
            want = _np_dtype(_element(op.results[0]))
            return b.const(_FOLD_ONLY[name](*[b.example(v) for v in ins]).astype(want))
        if name == "stablehlo.set_dimension_size":
            size = self.constant_index(ins[1], name)
            if size != b.shape(ins[0])[_int(attrs["dimension"])]:
                raise ExportError(f"{name} to a dynamic size")
            return ins[0]
        if name == "stablehlo.sort":
            return self.sort(op, ins)
        if name in ("stablehlo.constant", "arith.constant"):
            return b.const(_dense(attrs["value"]))
        if name == "stablehlo.compare":
            direction = stablehlo.ComparisonDirectionAttr(attrs["comparison_direction"]).value
            a, c = ins if all(b.is_const(v) for v in ins) else [self.f32(v) for v in ins]
            if direction == "NE":
                return b.op("sub", [b.scalar(1.0), b.op("equal", [a, c])])
            return b.op(_COMPARE[direction], [a, c])
        if name == "stablehlo.select":
            pred, on_true, on_false = ins
            return b.op("where", [self.f32(pred), self.f32(on_true), self.f32(on_false)])
        if name == "stablehlo.clamp":
            lo, x, hi = ins
            return b.op("minimum", [b.op("maximum", [x, lo]), hi])
        if name in ("stablehlo.and", "stablehlo.or", "stablehlo.not"):
            if any(_element(x) != "i1" for x in op.operands):
                raise ExportError(f"{name} on integers (bitwise)")
            if name == "stablehlo.not":
                return b.op("sub", [b.scalar(1.0), ins[0]])
            return b.op("mul" if name == "stablehlo.and" else "maximum", ins)
        if name == "stablehlo.power":
            exponent = b.example(ins[1])
            if b.is_const(ins[1]) and np.all(exponent == exponent.reshape(-1)[0]):
                return b.op("pow", [ins[0]], exponent=float(exponent.reshape(-1)[0]))
            raise ExportError("stablehlo.power with a non-constant exponent")
        if name == "stablehlo.log_plus_one":
            return b.op("log", [b.op("add", [ins[0], b.scalar(1.0)])])
        if name == "stablehlo.exponential_minus_one":
            return b.op("sub", [b.op("exp", [ins[0]]), b.scalar(1.0)])
        if name == "stablehlo.convert":
            target = _element(op.results[0])
            if target == "i1":
                return self.bool_of(ins[0], _element(op.operands[0]))
            want = "f32" if _np_dtype(target) == np.float32 else "i32"
            return ins[0] if b.dtype(ins[0]) == want else b.op("convert", [ins[0]], dtype=want)
        if name == "stablehlo.dynamic_iota":
            if not b.is_const(ins[0]) or tuple(b.example(ins[0]).tolist()) != out_shape:
                raise ExportError(f"{name} of a shape not known at export time")
            name = "stablehlo.iota"
        if name == "stablehlo.iota":
            dtype = "f32" if _np_dtype(_element(op.results[0])) == np.float32 else "i32"
            return b.op("iota", [], shape=list(out_shape), axis=_int(attrs["iota_dimension"]), dtype=dtype)
        if name == "stablehlo.broadcast_in_dim":
            return low.broadcast_in_dim(ins[0], out_shape, _ints(attrs["broadcast_dimensions"]))
        if name == "stablehlo.reshape":
            return low.reshape(ins[0], out_shape)
        if name == "stablehlo.transpose":
            return low.transpose(ins[0], _ints(attrs["permutation"]))
        if name == "stablehlo.slice":
            starts = _ints(attrs["start_indices"])
            return b.op("slice", [ins[0]], axes=list(range(len(starts))), starts=starts,
                        ends=_ints(attrs["limit_indices"]), steps=_ints(attrs["strides"]))
        if name == "stablehlo.dynamic_slice":
            return self.dynamic_slice(ins, _ints(attrs["slice_sizes"]))
        if name == "stablehlo.dynamic_update_slice":
            return self.dynamic_update_slice(ins)
        if name == "stablehlo.concatenate":
            return b.op("concat", list(ins), axis=_int(attrs["dimension"]))
        if name == "stablehlo.dot_general":
            dn = stablehlo.DotDimensionNumbers(attrs["dot_dimension_numbers"])
            return low.dot_general(ins[0], ins[1], (
                (list(dn.lhs_contracting_dimensions), list(dn.rhs_contracting_dimensions)),
                (list(dn.lhs_batching_dimensions), list(dn.rhs_batching_dimensions)),
            ))
        if name == "stablehlo.dot":
            return b.op("matmul", list(ins))
        if name == "stablehlo.convolution":
            return self.convolution(op, ins)
        if name == "stablehlo.reduce":
            return self.reduce(op, ins)
        if name == "stablehlo.reduce_window":
            return self.reduce_window(op, ins)
        if name == "stablehlo.gather":
            return self.gather(op, ins)
        if name == "chlo.top_k":
            return tuple(b.op_multi("top_k", [ins[0]], 2, k=_int(attrs["k"])))
        if name == "stablehlo.composite":
            return self.composite(op, ins)
        if name == "stablehlo.optimization_barrier":
            return tuple(ins)
        if name == "stablehlo.custom_call":
            target = ir.StringAttr(attrs["call_target_name"]).value
            if target in _IDENTITY_CALLS:
                return ins[0]
            raise ExportError(f"stablehlo.custom_call @{target}")
        if name == "func.call":
            return tuple(self.run_func(ir.FlatSymbolRefAttr(attrs["callee"]).value, ins))
        if name == "stablehlo.while":
            return tuple(self.unroll_while(op, ins, env))
        raise ExportError(f"no rml-graph lowering for {name}")

    def composite(self, op, ins):
        """A named op with its decomposition: lowered directly when rml-graph has it, else inlined."""
        name = ir.StringAttr(op.attributes["name"]).value
        if name == "chlo.top_k":
            k = _int(ir.DictAttr(op.attributes["composite_attributes"])["k"])
            return tuple(self.b.op_multi("top_k", [ins[0]], 2, k=k))
        return tuple(self.run_func(ir.FlatSymbolRefAttr(op.attributes["decomposition"]).value, ins))

    def constant_index(self, v, what):
        if not self.b.is_const(v):
            raise ExportError(f"{what} with an index that is not known at export time")
        return int(self.b.example(v).reshape(()))

    def dynamic_slice(self, ins, sizes):
        x, starts = ins[0], ins[1:]
        shape = self.b.shape(x)
        # StableHLO clamps each start so the slice stays inside the operand.
        begin = [min(max(self.constant_index(s, "dynamic_slice"), 0), shape[i] - sizes[i]) for i, s in enumerate(starts)]
        return self.b.op("slice", [x], axes=list(range(len(shape))), starts=begin,
                         ends=[s + n for s, n in zip(begin, sizes)], steps=[1] * len(shape))

    def dynamic_update_slice(self, ins):
        b = self.b
        x, update, starts = ins[0], ins[1], ins[2:]
        shape, ushape = b.shape(x), b.shape(update)
        begin = [min(max(self.constant_index(s, "dynamic_update_slice"), 0), shape[i] - ushape[i])
                 for i, s in enumerate(starts)]
        axes = [i for i in range(len(shape)) if ushape[i] != shape[i]]
        if not axes:
            return update
        if len(axes) != 1:
            raise ExportError("dynamic_update_slice of a block narrower than the operand in several axes")
        axis, start = axes[0], begin[axes[0]]
        parts = []
        if start > 0:
            parts.append(b.op("slice", [x], axes=[axis], starts=[0], ends=[start], steps=[1]))
        parts.append(update)
        if start + ushape[axis] < shape[axis]:
            parts.append(b.op("slice", [x], axes=[axis], starts=[start + ushape[axis]], ends=[shape[axis]], steps=[1]))
        return b.op("concat", parts, axis=axis) if len(parts) > 1 else parts[0]

    def unroll_while(self, op, ins, env):
        cond, body = op.regions[0].blocks[0], op.regions[1].blocks[0]
        carry = list(ins)
        for _ in range(MAX_LOOP_TRIPS):
            (go,) = self.run_block(cond, carry, env)
            if not self.b.is_const(go):
                raise ExportError("stablehlo.while whose trip count is not known at export time")
            if not bool(self.b.example(go).reshape(())):
                return carry
            carry = self.run_block(body, carry, env)
        raise ExportError(f"stablehlo.while running more than {MAX_LOOP_TRIPS} trips")

    def convolution(self, op, ins):
        attrs = op.attributes
        dn = stablehlo.ConvDimensionNumbers(attrs["dimension_numbers"])
        rank = len(self.b.shape(ins[0]))
        spatial = rank - 2

        def ints_or(key, default):
            return _ints(attrs[key]) if key in attrs else default

        p = {
            "dimension_numbers": types.SimpleNamespace(
                lhs_spec=[dn.input_batch_dimension, dn.input_feature_dimension, *dn.input_spatial_dimensions],
                rhs_spec=[dn.kernel_output_feature_dimension, dn.kernel_input_feature_dimension,
                          *dn.kernel_spatial_dimensions],
                out_spec=[dn.output_batch_dimension, dn.output_feature_dimension, *dn.output_spatial_dimensions],
            ),
            "window_strides": ints_or("window_strides", [1] * spatial),
            "padding": ints_or("padding", [[0, 0]] * spatial),
            "lhs_dilation": ints_or("lhs_dilation", [1] * spatial),
            "rhs_dilation": ints_or("rhs_dilation", [1] * spatial),
            "feature_group_count": _int(attrs["feature_group_count"]),
            "batch_group_count": _int(attrs["batch_group_count"]),
        }
        return self.low.conv(ins[0], ins[1], p)

    def check_init(self, reducer, init):
        if not self.b.is_const(init) or float(self.b.example(init).reshape(())) != _IDENTITIES[reducer]:
            raise ExportError(f"reduction by {reducer} with a non-identity initial value")

    def reduce(self, op, ins):
        b = self.b
        dims = _ints(op.attributes["dimensions"])
        if len(ins) == 4:
            return self.arg_reduce(op, ins, dims)
        if len(ins) != 2:
            raise ExportError(f"stablehlo.reduce of {len(ins) // 2} operands")
        reducer = _reducer(op)
        self.check_init(reducer, ins[1])
        if not dims:
            return ins[0]
        return b.op(_REDUCE[reducer], [self.f32(ins[0])], axes=dims, keep_dims=False)

    def arg_reduce(self, op, ins, dims):
        """The (value, index) reduce jax.numpy.argmax lowers to: an argmax when the index operand is an iota."""
        b = self.b
        x, index = ins[0], ins[1]
        body = _body_ops(op.regions[0])
        directions = {stablehlo.ComparisonDirectionAttr(o.attributes["comparison_direction"]).value
                      for o in body if o.operation.name == "stablehlo.compare"}
        if len(dims) != 1 or not ({"GT"} <= directions) or "LT" in directions:
            raise ExportError("stablehlo.reduce over (value, index) pairs other than an argmax")
        iota = b.example(index)
        expected = np.broadcast_to(
            np.arange(iota.shape[dims[0]]).reshape([-1 if i == dims[0] else 1 for i in range(iota.ndim)]), iota.shape)
        if not b.is_const(index) or not np.array_equal(iota, expected):
            raise ExportError("stablehlo.reduce over (value, index) pairs other than an argmax")
        argmax = b.op("argmax", [self.f32(x)], axis=dims[0], keep_dims=False)
        return b.op("reduce_max", [self.f32(x)], axes=dims, keep_dims=False), argmax

    def is_iota(self, v, axis):
        if not self.b.is_const(v):
            return False
        a = self.b.example(v)
        want = np.arange(a.shape[axis]).reshape([-1 if i == axis else 1 for i in range(a.ndim)])
        return np.array_equal(a, np.broadcast_to(want, a.shape))

    def sort(self, op, ins):
        """A descending sort along the last axis, optionally carrying an iota: top_k of every element.

        top_k puts tied values in index order, which is the stable order and one
        an unstable sort may also produce.
        """
        b = self.b
        axis = _int(op.attributes["dimension"])
        rank = len(b.shape(ins[0]))
        body = _body_ops(op.regions[0])
        block = op.regions[0].blocks[0]
        descending = (
            len(body) == 1 and body[0].operation.name == "stablehlo.compare"
            and stablehlo.ComparisonDirectionAttr(body[0].attributes["comparison_direction"]).value == "GT"
            and list(body[0].operands) == [block.arguments[0], block.arguments[1]]
        )
        if not descending or axis not in (-1, rank - 1) or len(ins) > 2 or (
            len(ins) == 2 and not self.is_iota(ins[1], axis)
        ):
            raise ExportError("stablehlo.sort other than a descending sort along the last axis")
        values, indices = b.op_multi("top_k", [self.f32(ins[0])], 2, k=int(b.shape(ins[0])[axis]))
        return (values, indices) if len(ins) == 2 else values

    def reduce_window(self, op, ins):
        attrs = op.attributes
        if len(ins) != 2:
            raise ExportError("stablehlo.reduce_window of several operands")
        reducer = _reducer(op)
        self.check_init(reducer, ins[1])
        if reducer not in ("stablehlo.add", "stablehlo.maximum"):
            raise ExportError(f"stablehlo.reduce_window by {reducer}")
        rank = len(self.b.shape(ins[0]))

        def ints_or(key, default):
            return _ints(attrs[key]) if key in attrs else default

        p = {
            "window_dimensions": _ints(attrs["window_dimensions"]),
            "window_strides": ints_or("window_strides", [1] * rank),
            "padding": ints_or("padding", [[0, 0]] * rank),
            "base_dilation": ints_or("base_dilations", [1] * rank),
            "window_dilation": ints_or("window_dilations", [1] * rank),
        }
        kind = "reduce_window_max" if reducer == "stablehlo.maximum" else "reduce_window_sum"
        window, strides = p["window_dimensions"], p["window_strides"]
        if rank == 4 and window[3] == 1 and strides[3] == 1 and (window[1] != 1 or strides[1] != 1):
            # NHWC, as TensorFlow pools: pool the NCHW transpose.
            nchw = {key: [v[0], v[3], v[1], v[2]] for key, v in p.items()}
            y = self.low.pool(self.low.transpose(ins[0], [0, 3, 1, 2]), nchw, kind)
            return self.low.transpose(y, [0, 2, 3, 1])
        return self.low.pool(ins[0], p, kind)

    def gather(self, op, ins):
        """Gathers whole slices along the indexed axes: flattened into one axis, then one rml-graph gather.

        The indexed axes must be adjacent and in order. Indices known at export
        time are clamped as StableHLO specifies; run-time indices (an embedding
        lookup) index one axis and must be in range.
        """
        b, low = self.b, self.low
        attrs = op.attributes
        dn = stablehlo.GatherDimensionNumbers(attrs["dimension_numbers"])
        x, index = ins
        xs, ishape = list(b.shape(x)), list(b.shape(index))
        axes = list(dn.start_index_map)
        sizes = _ints(attrs["slice_sizes"])
        collapsed = set(dn.collapsed_slice_dims)
        if list(dn.operand_batching_dims) or axes != list(range(axes[0], axes[0] + len(axes))) or any(
            sizes[a] != (1 if a in axes else xs[a]) for a in range(len(xs))
        ) or not collapsed <= set(axes):
            raise ExportError("stablehlo.gather other than of whole slices along adjacent axes")
        if dn.index_vector_dim == len(ishape):
            ishape.append(1)
            index = low.reshape(index, ishape)
        elif dn.index_vector_dim != len(ishape) - 1:
            raise ExportError("stablehlo.gather with the index vector in a middle axis")
        batch = ishape[:-1]
        if b.is_const(index):
            starts = b.example(index).astype(np.int64)
            linear = np.zeros(batch, dtype=np.int64)
            for k, a in enumerate(axes):
                linear = linear * xs[a] + np.clip(starts[..., k], 0, xs[a] - 1)
            flat_index = b.const(linear.astype(np.int32))
        elif len(axes) == 1:
            flat_index = low.reshape(index if b.dtype(index) == "i32" else b.op("convert", [index], dtype="i32"), batch)
        else:
            raise ExportError("stablehlo.gather over several axes with indices computed at run time")
        rest = [a for a in range(len(xs)) if a not in axes]
        flat = low.reshape(low.transpose(x, axes + rest), [int(np.prod([xs[a] for a in axes]))] + [xs[a] for a in rest])
        y = b.op("gather", [flat, flat_index], axis=0)  # [batch..., rest...]
        slice_dims = [sizes[a] for a in range(len(xs)) if a not in collapsed]
        y = low.reshape(y, batch + slice_dims)
        out_rank = len(batch) + len(slice_dims)
        offsets = list(dn.offset_dims)
        perm, next_batch = [], 0
        for position in range(out_rank):
            if position in offsets:
                perm.append(len(batch) + offsets.index(position))
            else:
                perm.append(next_batch)
                next_batch += 1
        return y if perm == list(range(out_rank)) else low.transpose(y, perm)


def parse(text):
    """Parses StableHLO text (pretty or generic form) into an MLIR module."""
    global ir, stablehlo  # noqa: PLW0603
    from jax._src.interpreters import mlir as jax_mlir  # noqa: PLC0415
    from jaxlib.mlir import ir  # noqa: PLC0415
    from jaxlib.mlir.dialects import stablehlo  # noqa: PLC0415

    context = jax_mlir.make_ir_context()
    context.allow_unregistered_dialects = True
    with context:
        return ir.Module.parse(text), context


def export(text, constants, inputs, producer):
    """Lowers @main of the StableHLO module `text` to a Builder.

    @main's leading arguments are `constants` (arrays stored as weights) and the
    rest are graph inputs, with `inputs` as their example values.
    """
    module, context = parse(_unpack_bools(_inline_resources(text)))
    b = Builder(producer)
    with context:
        imp = _Importer(module, b)
        args = [b.const(np.asarray(c), name) for name, c in constants]
        args += [b.input(canonical(np.asarray(x)), f"input{i}") for i, x in enumerate(inputs)]
        main = imp.funcs.get("main")
        if main is None:
            raise ExportError("stablehlo module has no @main")
        if len(main.regions[0].blocks[0].arguments) != len(args):
            raise ExportError(f"@main takes {len(main.regions[0].blocks[0].arguments)} arguments, given {len(args)}")
        for v in imp.run_func("main", args):
            b.output(v)
    return b


# --- Producers: each framework's model as StableHLO text ----------------------


def jax_module(fn, params, inputs):
    """fn(params, *inputs) through jax.export. Returns (text, named constants)."""
    import jax  # noqa: PLC0415

    from from_jax import key_name  # noqa: PLC0415

    exported = jax.export.export(jax.jit(fn))(params, *inputs)
    leaves = jax.tree_util.tree_flatten_with_path(params)[0]
    n = len(leaves)
    kept = list(exported.module_kept_var_idx)
    if any(i >= n for i in kept) and len([i for i in kept if i >= n]) != len(inputs):
        raise ExportError("jax.export dropped an unused model input")
    constants = [(key_name(leaves[i][0]), np.asarray(leaves[i][1])) for i in kept if i < n]
    return exported.mlir_module(), constants


def tf_module(fn, inputs):
    """fn(*inputs) with its variables frozen, through XLA's StableHLO stage."""
    import tensorflow as tf  # noqa: PLC0415
    from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2  # noqa: PLC0415

    specs = [tf.TensorSpec(np.shape(x), tf.as_dtype(np.asarray(x).dtype)) for x in inputs]
    frozen = convert_variables_to_constants_v2(tf.function(fn).get_concrete_function(*specs))
    jitted = tf.function(lambda *xs: frozen(*xs), jit_compile=True)
    text = jitted.experimental_get_compiler_ir(*[tf.constant(x) for x in inputs])(stage="stablehlo")
    return text, []


def torch_module(module, args):
    """module(*args) through torch-mlir's FX importer, parameters inlined as constants.

    torch.export runs here, with the ATen decompositions torch-mlir needs
    (it cannot lower upsample_nearest2d with a float scale itself). torch-mlir
    then runs in a subprocess, because its MLIR runtime and the ones in jaxlib
    and TensorFlow crash when loaded into one process.
    """
    import torch  # noqa: PLC0415

    table = torch.export.default_decompositions()
    table.update(torch._decomp.get_decompositions([torch.ops.aten.upsample_nearest2d]))
    with torch.no_grad():
        program = torch.export.export(module.eval(), tuple(args)).run_decompositions(table)
    with tempfile.TemporaryDirectory() as tmp:
        path = pathlib.Path(tmp) / "program.pt2"
        torch.export.save(program, path)
        script = (
            "import sys, torch\n"
            "from torch_mlir import fx\n"
            "program = torch.export.load(sys.argv[1])\n"
            "sys.stdout.write(str(fx.export_and_import(program, output_type='stablehlo')))\n"
        )
        done = subprocess.run([sys.executable, "-c", script, str(path)], capture_output=True, text=True)
    if done.returncode != 0:
        raise ExportError(f"torch-mlir failed: {done.stderr.strip().splitlines()[-1] if done.stderr.strip() else done.returncode}")
    return done.stdout, []
