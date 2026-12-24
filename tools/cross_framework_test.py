#!/usr/bin/env python3
"""Strict PyTorch / JAX / TensorFlow agreement tests for every zoo model.

Each model in tools/rml_export/zoo is defined separately in PyTorch, JAX and
TensorFlow over one set of seeded weights. For every model, and for several
inputs (seeds, batch sizes, scaled-up values), this test:

  1. runs the model in all three frameworks on the same input,
  2. lowers each framework's version to an rml-graph twice, directly from the
     framework's graph and through StableHLO (torch-mlir, jax.export, XLA's
     StableHLO stage), and runs each graph in rml
     (examples/graph_run:rml-graph-run, no Python in the loop),
  3. asserts that all nine results (3 frameworks, 6 rml runs) agree pairwise
     to |a - b| <= ATOL + RTOL |b|, with equal shapes and no NaNs.

Cases per model: batch 1, 2, 5 and 7, inputs scaled by 4 and 10, all-zero
inputs, the smallest and largest token ids for token models, and a check that
rml is bit-for-bit repeatable on one thread and agrees across thread counts.
UnsupportedOpTest checks that an op rml-graph lacks fails the export by name
in every framework. It uses only the standard library's unittest. Build the runner, then run from
the repo root in the export virtualenv:

    bazel build --config=opt //examples/graph_run:rml-graph-run
    ~/.venvs/rml-export/bin/python tools/cross_framework_test.py            # tiny models
    RML_CROSS_BENCH=1 ~/.venvs/rml-export/bin/python tools/cross_framework_test.py  # also bench sizes
"""

import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest
import warnings

warnings.filterwarnings("ignore")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "tools/rml_export"), str(ROOT / "tools/rml_export/zoo")]

import numpy as np  # noqa: E402

from common import read_safetensors, rml_graph_run_binary, write_safetensors  # noqa: E402
from weights import CONFIGS, MODELS, TOKEN_MODELS, example_inputs  # noqa: E402

RML_GRAPH_RUN = None  # Resolved by rml_graph_run_binary() at run time: the opt build.
ATOL = 1e-5
RTOL = 1e-5

# (name, size, batch, seed, input scale). Scaled inputs push activations into
# saturation and large logits, where numerically careless kernels diverge.
CASES = [
    ("b1", "tiny", 1, 11, 1.0),
    ("b2", "tiny", 2, 12, 1.0),
    ("b5", "tiny", 5, 13, 1.0),
    ("b7", "tiny", 7, 15, 1.0),
    ("x4", "tiny", 3, 14, 4.0),
    ("x10", "tiny", 2, 16, 10.0),
    ("zeros", "tiny", 2, 17, 0.0),
    ("token_min", "tiny", 2, 18, 1.0),
    ("token_max", "tiny", 2, 19, 1.0),
]
BENCH_CASES = [("bench_b2", "bench", 2, 21, 1.0)]
# Results a framework itself leaves unspecified, excluded from the comparison
# with the reason. Everything else in the case, including rml run on that
# framework's export, must still agree.
KNOWN_DIVERGENCE = {
    # All-zero input makes every router probability equal, so all experts tie
    # in top-k. torch.topk on CPU does not specify which tied index wins (it
    # returns 2, 4 for five ties); JAX, TensorFlow and rml take the lowest.
    ("moe", "zeros"): {"PyTorch"},
}
# Bench-size models accumulate over thousands of terms, so rounding differences grow.
BENCH_ATOL = 1e-4
BENCH_RTOL = 1e-4


def inputs_for(model, size, batch, seed, scale, name=""):
    """Float inputs scaled by `scale`. The token_min / token_max cases set every token id to 0 / vocab - 1."""
    xs = example_inputs(model, size, batch, seed=seed)
    out = []
    for x in xs:
        if x.dtype == np.int32 and name in ("token_min", "token_max"):
            x = np.full_like(x, 0 if name == "token_min" else CONFIGS[model][size]["vocab"] - 1)
        elif x.dtype == np.float32 and not (model == "gcn" and x.ndim == 3 and x.shape[1] == x.shape[2]):
            x = x * np.float32(scale)  # The GCN adjacency stays a valid normalized adjacency.
        out.append(x)
    return out


def torch_version(model, size, xs):
    import torch  # noqa: PLC0415

    import from_torch  # noqa: PLC0415
    import torch_zoo  # noqa: PLC0415

    module = torch_zoo.build(model, size)
    args = tuple(torch.from_numpy(x) for x in xs)
    return from_torch.export(module, args), from_torch.run(module, args)


def jax_version(model, size, xs):
    import from_jax  # noqa: PLC0415
    import jax_zoo  # noqa: PLC0415

    fn, params = jax_zoo.build(model, size)
    return from_jax.export(fn, params, xs), from_jax.run(fn, params, xs)


def tf_version(model, size, xs):
    import from_tf  # noqa: PLC0415
    import tf_zoo  # noqa: PLC0415

    module = tf_zoo.build(model, size)
    return from_tf.export(module, xs), from_tf.run(module, xs)


def torch_stablehlo(model, size, xs):
    import torch  # noqa: PLC0415

    import from_stablehlo  # noqa: PLC0415
    import torch_zoo  # noqa: PLC0415

    module = torch_zoo.build(model, size)
    text, constants = from_stablehlo.torch_module(module, tuple(torch.from_numpy(x) for x in xs))
    return from_stablehlo.export(text, constants, xs, "torch stablehlo")


def jax_stablehlo(model, size, xs):
    import from_stablehlo  # noqa: PLC0415
    import jax_zoo  # noqa: PLC0415

    fn, params = jax_zoo.build(model, size)
    return from_stablehlo.export(*from_stablehlo.jax_module(fn, params, xs), xs, "jax stablehlo")


def tf_stablehlo(model, size, xs):
    import from_stablehlo  # noqa: PLC0415
    import tf_zoo  # noqa: PLC0415

    module = tf_zoo.build(model, size)
    return from_stablehlo.export(*from_stablehlo.tf_module(module, xs), xs, "tensorflow stablehlo")


# PyTorch first: torch.export loads triton, which crashes if TensorFlow's or
# jaxlib's LLVM was loaded before it.
FRAMEWORKS = {"PyTorch": torch_version, "JAX": jax_version, "TensorFlow": tf_version}
STABLEHLO = {"PyTorch": torch_stablehlo, "JAX": jax_stablehlo, "TensorFlow": tf_stablehlo}


def run_in_rml(builder, xs, workdir, name, threads=None, write=True):
    stem = workdir / name
    if write:
        builder.write(stem)
    inputs = workdir / f"{name}.in.safetensors"
    outputs = workdir / f"{name}.out.{threads}.safetensors"
    write_safetensors(inputs, [(f"input.{i}", x) for i, x in enumerate(xs)])
    cmd = [str(RML_GRAPH_RUN), str(stem), "--inputs", str(inputs), "--outputs", str(outputs)]
    if threads:
        cmd += ["--threads", str(threads)]
    report = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, text=True).stdout
    json.loads(report)
    out = read_safetensors(outputs)
    return [out[f"output.{i}"] for i in range(len(out))]


class CrossFrameworkTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global RML_GRAPH_RUN  # noqa: PLW0603
        RML_GRAPH_RUN = rml_graph_run_binary(ROOT)
        if not RML_GRAPH_RUN.exists():
            raise unittest.SkipTest(f"build {RML_GRAPH_RUN} first: bazel build --config=opt //examples/graph_run:rml-graph-run")
        cls.tmp = tempfile.TemporaryDirectory()
        cls.workdir = pathlib.Path(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def check(self, model, case, atol, rtol):
        name, size, batch, seed, scale = case
        xs = inputs_for(model, size, batch, seed, scale, name)
        results = {}
        for framework, version in FRAMEWORKS.items():
            builder, want = version(model, size, [x.copy() for x in xs])
            got = run_in_rml(builder, xs, self.workdir, f"{framework}_{model}_{name}")
            results[framework] = want
            results[f"rml <- {framework}"] = got
            builder = STABLEHLO[framework](model, size, [x.copy() for x in xs])
            results[f"rml <- {framework} StableHLO"] = run_in_rml(
                builder, xs, self.workdir, f"{framework}_stablehlo_{model}_{name}")
        names = [n for n in results if n not in KNOWN_DIVERGENCE.get((model, name), set())]
        for a in names:
            for b in names:
                if a >= b:
                    continue
                self.assertEqual(len(results[a]), len(results[b]), f"{a} vs {b}: output count")
                for i, (x, y) in enumerate(zip(results[a], results[b])):
                    self.assertEqual(x.shape, y.shape, f"{model} {name} output {i}: {a} vs {b} shape")
                    self.assertFalse(np.isnan(x).any(), f"{model} {name} output {i}: {a} has NaN")
                    x64, y64 = x.astype(np.float64), y.astype(np.float64)
                    err = np.abs(x64 - y64)
                    bound = atol + rtol * np.abs(y64)
                    self.assertTrue(
                        np.all(err <= bound),
                        f"{model} {name} output {i}: {a} vs {b} differ by {err.max():.3g} (allowed {atol:g} + {rtol:g}|x|)",
                    )


    def check_rml_determinism(self, model):
        """rml repeats itself bit for bit at a fixed thread count, and agrees across thread counts."""
        xs = inputs_for(model, "tiny", 4, 31, 1.0)
        builder, _ = torch_version(model, "tiny", [x.copy() for x in xs])
        name = f"determinism_{model}"
        one = run_in_rml(builder, xs, self.workdir, name, threads=1)
        again = run_in_rml(builder, xs, self.workdir, name, threads=1, write=False)
        four = run_in_rml(builder, xs, self.workdir, name, threads=4, write=False)
        for i, (a, b, c) in enumerate(zip(one, again, four)):
            self.assertTrue(np.array_equal(a, b), f"{model} output {i}: two 1-thread runs differ")
            self.assertTrue(np.allclose(a, c, rtol=RTOL, atol=ATOL), f"{model} output {i}: 1 vs 4 threads")


class UnsupportedOpTest(unittest.TestCase):
    """An op rml-graph cannot express must fail the export and name the op, in every framework."""

    def test_pytorch(self):
        import torch  # noqa: PLC0415

        import from_torch  # noqa: PLC0415
        from common import ExportError  # noqa: PLC0415

        class Cumsum(torch.nn.Module):
            def forward(self, x):
                return torch.cumsum(x, dim=-1)

        with self.assertRaisesRegex(ExportError, "cumsum"):
            from_torch.export(Cumsum(), (torch.ones(2, 3),))

    def test_jax(self):
        import jax.numpy as jnp  # noqa: PLC0415

        import from_jax  # noqa: PLC0415
        from common import ExportError  # noqa: PLC0415

        with self.assertRaisesRegex(ExportError, "cumsum"):
            from_jax.export(lambda p, x: jnp.cumsum(x, axis=-1), {}, [np.ones((2, 3), np.float32)])

    def test_tensorflow(self):
        import tensorflow as tf  # noqa: PLC0415

        import from_tf  # noqa: PLC0415
        from common import ExportError  # noqa: PLC0415

        with self.assertRaisesRegex(ExportError, "Cumsum"):
            from_tf.export(lambda x: tf.math.cumsum(x, axis=-1), [np.ones((2, 3), np.float32)])

    def test_stablehlo(self):
        import jax.numpy as jnp  # noqa: PLC0415

        import from_stablehlo  # noqa: PLC0415
        from common import ExportError  # noqa: PLC0415

        xs = [np.ones((2, 3), np.float32)]
        text, constants = from_stablehlo.jax_module(lambda p, x: jnp.round(x), {}, xs)
        with self.assertRaisesRegex(ExportError, "stablehlo.round_nearest_even"):
            from_stablehlo.export(text, constants, xs, "jax stablehlo")


class HoistStepProjectionsTest(unittest.TestCase):
    """JAX and TensorFlow lower an RNN's input projection once per step; the passes hoist it to one product."""

    def check(self, version, model):
        from passes import run_passes  # noqa: PLC0415

        xs = inputs_for(model, "tiny", 2, 31, 1.0)
        b, _ = version(model, "tiny", xs)
        steps = CONFIGS[model]["tiny"]["seq"]
        before = b.evaluate(xs)
        run_passes(b)
        self.assertEqual(sum(n["op"] == "matmul" for n in b.nodes), steps + 1)
        for got, want in zip(b.evaluate(xs), before):
            np.testing.assert_array_equal(got, want)

    def test_jax(self):
        for model in ("rnn", "lstm"):
            with self.subTest(model=model):
                self.check(jax_version, model)

    def test_tensorflow(self):
        for model in ("rnn", "lstm"):
            with self.subTest(model=model):
                self.check(tf_version, model)


class FlattenSliceConcatsTest(unittest.TestCase):
    """A scan that stores its steps with dynamic_update_slice exports as one concat of the steps."""

    def test_jax_stablehlo_ssm(self):
        from passes import run_passes  # noqa: PLC0415

        xs = inputs_for("ssm", "tiny", 2, 31, 1.0)
        b = jax_stablehlo("ssm", "tiny", xs)
        steps = CONFIGS["ssm"]["tiny"]["seq"]
        before = b.evaluate(xs)
        run_passes(b)
        self.assertEqual([len(n["inputs"]) for n in b.nodes if n["op"] == "concat"], [steps])
        for got, want in zip(b.evaluate(xs), before):
            np.testing.assert_array_equal(got, want)


def _add_tests():
    cases = CASES + (BENCH_CASES if os.environ.get("RML_CROSS_BENCH") else [])
    for model in MODELS:

        def determinism(self, model=model):
            self.check_rml_determinism(model)

        setattr(CrossFrameworkTest, f"test_{model}_rml_determinism", determinism)
        for case in cases:
            if case[0].startswith("token_") and model not in TOKEN_MODELS | {"clip"}:
                continue
            bench = case[1] == "bench"
            atol, rtol = (BENCH_ATOL, BENCH_RTOL) if bench else (ATOL, RTOL)

            def test(self, model=model, case=case, atol=atol, rtol=rtol):
                self.check(model, case, atol, rtol)

            setattr(CrossFrameworkTest, f"test_{model}_{case[0]}", test)


_add_tests()

if __name__ == "__main__":
    unittest.main(verbosity=2, warnings="ignore")
