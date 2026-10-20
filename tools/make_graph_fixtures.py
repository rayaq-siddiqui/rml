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
from weights import MODELS, example_input  # noqa: E402

OUT = ROOT / "rml/graph/testdata"
FRAMEWORKS = ["torch", "jax", "tf"]
BATCH = 2


def export_torch(model, x):
    import torch  # noqa: PLC0415

    import from_torch  # noqa: PLC0415
    import torch_zoo  # noqa: PLC0415

    torch.manual_seed(0)
    module = torch_zoo.build(model, "tiny")
    args = (torch.from_numpy(x),)
    return from_torch.export(module, args, producer="torch"), from_torch.run(module, args)


def export_jax(model, x):
    import from_jax  # noqa: PLC0415
    import jax_zoo  # noqa: PLC0415

    fn, params = jax_zoo.build(model, "tiny")
    return from_jax.export(fn, params, [x], producer="jax"), from_jax.run(fn, params, [x])


def export_tf(model, x):
    import from_tf  # noqa: PLC0415
    import tf_zoo  # noqa: PLC0415

    module = tf_zoo.build(model, "tiny")
    return from_tf.export(module, [x], producer="tensorflow"), from_tf.run(module, [x])


EXPORTERS = {"torch": export_torch, "jax": export_jax, "tf": export_tf}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frameworks", default=",".join(FRAMEWORKS))
    args = parser.parse_args()
    for framework in args.frameworks.split(","):
        for model in MODELS:
            x = example_input(model, "tiny", BATCH)
            graph, want = EXPORTERS[framework](model, x)
            stem = OUT / f"{framework}_{model}"
            graph.write(stem)
            check_close(f"{framework}_{model}", graph.evaluate([x])[0], want[0])
            write_golden(stem, [x], want)
            print(f"wrote {stem.relative_to(ROOT)}: {len(graph.nodes)} nodes")


if __name__ == "__main__":
    main()
