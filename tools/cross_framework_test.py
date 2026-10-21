#!/usr/bin/env python3
"""Strict PyTorch / JAX / TensorFlow agreement tests for every zoo model.

Each model in tools/rml_export/zoo is defined separately in PyTorch, JAX and
TensorFlow over one set of seeded weights. For every model, and for several
inputs (seeds, batch sizes, scaled-up values), this test:

  1. runs the model in all three frameworks on the same input,
  2. lowers each framework's version to an rml-graph and runs it in rml
     (examples/graph_run:rml-graph-run, no Python in the loop),
  3. asserts that all six results (3 frameworks, 3 rml runs) agree pairwise
     to |a - b| <= ATOL + RTOL |b|, with equal shapes and no NaNs.

It uses only the standard library's unittest. Build the runner, then run from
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

from common import read_safetensors, write_safetensors  # noqa: E402
from weights import MODELS, example_inputs  # noqa: E402

RML_GRAPH_RUN = ROOT / ".bazel/bin/examples/graph_run/rml-graph-run"
ATOL = 1e-5
RTOL = 1e-5

# (name, size, batch, seed, input scale). Scaled inputs push activations into
# saturation and large logits, where numerically careless kernels diverge.
CASES = [
    ("b1", "tiny", 1, 11, 1.0),
    ("b2", "tiny", 2, 12, 1.0),
    ("b5", "tiny", 5, 13, 1.0),
    ("x4", "tiny", 3, 14, 4.0),
]
BENCH_CASES = [("bench_b2", "bench", 2, 21, 1.0)]
# Bench-size models accumulate over thousands of terms, so rounding differences grow.
BENCH_ATOL = 1e-4
BENCH_RTOL = 1e-4


def inputs_for(model, size, batch, seed, scale):
    xs = example_inputs(model, size, batch, seed=seed)
    return [x * np.float32(scale) if x.dtype == np.float32 else x for x in xs]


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


FRAMEWORKS = {"PyTorch": torch_version, "JAX": jax_version, "TensorFlow": tf_version}


def run_in_rml(builder, xs, workdir, name):
    stem = workdir / name
    builder.write(stem)
    inputs = workdir / f"{name}.in.safetensors"
    outputs = workdir / f"{name}.out.safetensors"
    write_safetensors(inputs, [(f"input.{i}", x) for i, x in enumerate(xs)])
    report = subprocess.run(
        [str(RML_GRAPH_RUN), str(stem), "--inputs", str(inputs), "--outputs", str(outputs)],
        check=True, stdout=subprocess.PIPE, text=True,
    ).stdout
    json.loads(report)
    out = read_safetensors(outputs)
    return [out[f"output.{i}"] for i in range(len(out))]


class CrossFrameworkTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not RML_GRAPH_RUN.exists():
            raise unittest.SkipTest(f"build {RML_GRAPH_RUN} first: bazel build --config=opt //examples/graph_run:rml-graph-run")
        cls.tmp = tempfile.TemporaryDirectory()
        cls.workdir = pathlib.Path(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def check(self, model, case, atol, rtol):
        name, size, batch, seed, scale = case
        xs = inputs_for(model, size, batch, seed, scale)
        results = {}
        for framework, version in FRAMEWORKS.items():
            builder, want = version(model, size, [x.copy() for x in xs])
            got = run_in_rml(builder, xs, self.workdir, f"{framework}_{model}_{name}")
            results[framework] = want
            results[f"rml <- {framework}"] = got
        names = list(results)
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


def _add_tests():
    cases = CASES + (BENCH_CASES if os.environ.get("RML_CROSS_BENCH") else [])
    for model in MODELS:
        for case in cases:
            bench = case[1] == "bench"
            atol, rtol = (BENCH_ATOL, BENCH_RTOL) if bench else (ATOL, RTOL)

            def test(self, model=model, case=case, atol=atol, rtol=rtol):
                self.check(model, case, atol, rtol)

            setattr(CrossFrameworkTest, f"test_{model}_{case[0]}", test)


_add_tests()

if __name__ == "__main__":
    unittest.main(verbosity=2, warnings="ignore")
