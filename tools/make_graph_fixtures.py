#!/usr/bin/env python3
"""Exports the tiny zoo models to rml/graph/testdata/.

For each framework and model this writes <framework>_<model>.json and
.safetensors (the graph) and .golden.safetensors (an input batch and the
framework's own outputs). The written graph is run with the
NumPy reference ops and must match the framework. golden_test.cc then checks
rml against the same outputs without Python. Run from the repo root in the
export virtualenv (tools/requirements-export.txt):

    python3 tools/make_graph_fixtures.py [--frameworks torch,jax,tf]
"""

import argparse
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "tools/rml_export"), str(ROOT / "tools/rml_export/zoo")]

from common import check_close, write_golden  # noqa: E402
from weights import MODELS, example_inputs  # noqa: E402

OUT = ROOT / "rml/graph/testdata"
FRAMEWORKS = ["torch", "jax", "tf"]
BATCH = 2


def export_torch(model, xs):
    import torch  # noqa: PLC0415

    import from_torch  # noqa: PLC0415
    import torch_zoo  # noqa: PLC0415

    torch.manual_seed(0)
    module = torch_zoo.build(model, "tiny")
    args = tuple(torch.from_numpy(x) for x in xs)
    return from_torch.export(module, args, producer="torch"), from_torch.run(module, args)


def export_jax(model, xs):
    import from_jax  # noqa: PLC0415
    import jax_zoo  # noqa: PLC0415

    fn, params = jax_zoo.build(model, "tiny")
    return from_jax.export(fn, params, xs, producer="jax"), from_jax.run(fn, params, xs)


def export_tf(model, xs):
    import from_tf  # noqa: PLC0415
    import tf_zoo  # noqa: PLC0415

    module = tf_zoo.build(model, "tiny")
    return from_tf.export(module, xs, producer="tensorflow"), from_tf.run(module, xs)


EXPORTERS = {"torch": export_torch, "jax": export_jax, "tf": export_tf}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frameworks", default=",".join(FRAMEWORKS))
    parser.add_argument("--models", default=",".join(MODELS))
    args = parser.parse_args()
    for framework in args.frameworks.split(","):
        for model in args.models.split(","):
            xs = example_inputs(model, "tiny", BATCH)
            graph, want = EXPORTERS[framework](model, xs)
            stem = OUT / f"{framework}_{model}"
            graph.write(stem)
            for i, (got, w) in enumerate(zip(graph.evaluate(xs), want)):
                check_close(f"{framework}_{model} output {i}", got, w)
            write_golden(stem, xs, want)
            print(f"wrote {stem.relative_to(ROOT)}: {len(graph.nodes)} nodes")


if __name__ == "__main__":
    main()
