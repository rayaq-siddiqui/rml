#!/usr/bin/env python3
"""Benchmarks the zoo models in PyTorch, JAX and TensorFlow against rml.

For every framework, model (bench sizes from zoo/weights.py) and batch size,
this exports the model to models/graphs/<framework>_<model>_b<batch> along
with a golden file of the framework's outputs. It then times, at each thread
count:

  - the framework eagerly (torch eager, JAX op by op, TF eager),
  - the framework compiled (torch.compile, jax.jit, tf.function(jit_compile=True)),
  - rml running the exported graph (examples/graph_run:rml-graph-run).

Each framework runs in its own subprocess so its thread pool can be pinned
before it starts. Before anything is timed, the compiled framework and rml
must both match the eager outputs (the correctness gate). Everything is f32.
Each timing is the median of N runs after a warmup, with p10 and p90.

Build rml first, then run from the repo root in the export virtualenv:

    bazel build --config=opt //examples/graph_run:rml-graph-run
    ~/.venvs/rml-export/bin/python tools/bench_frameworks.py --out docs/bench/frameworks.md
"""

import argparse
import json
import os
import pathlib
import platform
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "tools/rml_export"), str(ROOT / "tools/rml_export/zoo")]

import numpy as np  # noqa: E402

from weights import MODELS, example_inputs  # noqa: E402

FRAMEWORKS = ["torch", "jax", "tf"]
GRAPH_DIR = ROOT / "models/graphs"
# One JSON line per finished cell, written as soon as it is measured, so an
# interrupted sweep restarts where it stopped (--resume).
RESULTS = GRAPH_DIR / "results.jsonl"
RML_BIN = None  # Resolved by rml_graph_run_binary() at run time: the opt build.
MODE_NAMES = {
    "torch": ("torch eager", "torch.compile"),
    "jax": ("JAX op-by-op", "jax.jit"),
    "tf": ("TF eager", "TF XLA"),
}


def gate(name, got, want):
    """The correctness gate: |got - want| <= 1e-4 + 1e-3 |want| everywhere."""
    got = np.asarray(got, dtype=np.float64)
    want = np.asarray(want, dtype=np.float64)
    err = np.abs(got - want)
    if got.shape != want.shape or not np.all(err <= 1e-4 + 1e-3 * np.abs(want)):
        raise SystemExit(f"correctness gate failed for {name}: max error {err.max():.3g}")
    return float(err.max())


def timed(fn, sync, min_runs, max_runs, budget_s, warmup):
    for _ in range(warmup):
        sync(fn())
    times = []
    start = time.perf_counter()
    while len(times) < max_runs and (len(times) < min_runs or time.perf_counter() - start < budget_s):
        t0 = time.perf_counter()
        sync(fn())
        times.append((time.perf_counter() - t0) * 1e3)
    return quantiles(times)


def quantiles(times_ms):
    t = np.sort(np.asarray(times_ms))
    rank = lambda q: float(t[max(0, int(np.ceil(q * len(t))) - 1)])  # noqa: E731
    return {"runs": len(t), "p10_ms": rank(0.1), "median_ms": rank(0.5), "p90_ms": rank(0.9)}


# --- Worker side: one framework, one thread count, in its own process --------


def pin_threads(framework, threads):
    if framework == "torch":
        import torch  # noqa: PLC0415

        torch.set_num_threads(threads)
        torch.set_num_interop_threads(1)
    elif framework == "tf":
        import tensorflow as tf  # noqa: PLC0415

        tf.config.threading.set_intra_op_parallelism_threads(threads)
        tf.config.threading.set_inter_op_parallelism_threads(1)


def framework_fns(framework, model, xs):
    """(eager, compiled, sync): callables computing the model on the inputs xs."""
    if framework == "torch":
        import torch  # noqa: PLC0415

        import torch_zoo  # noqa: PLC0415

        module = torch_zoo.build(model, "bench")
        xt = [torch.from_numpy(x) for x in xs]
        compiled = torch.compile(module)

        def eager():
            with torch.no_grad():
                return module(*xt)

        def comp():
            with torch.no_grad():
                return compiled(*xt)

        return eager, comp, lambda y: y.numpy()
    if framework == "jax":
        import jax  # noqa: PLC0415

        import jax_zoo  # noqa: PLC0415

        fn, params = jax_zoo.build(model, "bench")
        xj = [jax.device_put(x) for x in xs]
        jitted = jax.jit(fn)

        def eager():
            with jax.disable_jit():
                return fn(params, *xj)

        return eager, lambda: jitted(params, *xj), lambda y: np.asarray(y.block_until_ready())
    import tensorflow as tf  # noqa: PLC0415

    import tf_zoo  # noqa: PLC0415

    module = tf_zoo.build(model, "bench")
    xt = [tf.constant(x) for x in xs]
    xla = tf.function(module, jit_compile=True)
    return (lambda: module(*xt)), (lambda: xla(*xt)), lambda y: y.numpy()


def export(framework, model, xs, stem):
    from common import write_golden  # noqa: PLC0415

    if framework == "torch":
        import torch  # noqa: PLC0415

        import from_torch  # noqa: PLC0415
        import torch_zoo  # noqa: PLC0415

        module = torch_zoo.build(model, "bench")
        args = tuple(torch.from_numpy(x) for x in xs)
        graph, want = from_torch.export(module, args), from_torch.run(module, args)
    elif framework == "jax":
        import from_jax  # noqa: PLC0415
        import jax_zoo  # noqa: PLC0415

        fn, params = jax_zoo.build(model, "bench")
        graph, want = from_jax.export(fn, params, xs), from_jax.run(fn, params, xs)
    else:
        import from_tf  # noqa: PLC0415
        import tf_zoo  # noqa: PLC0415

        module = tf_zoo.build(model, "bench")
        graph, want = from_tf.export(module, xs), from_tf.run(module, xs)
    graph.write(stem)
    write_golden(stem, xs, want)
    export_stablehlo(framework, model, xs, want, stem.parent / f"stablehlo_{stem.name}")
    return want[0]


def export_stablehlo(framework, model, xs, want, stem):
    """The same model through the StableHLO route, written to `stem`."""
    import from_stablehlo  # noqa: PLC0415
    from common import write_golden  # noqa: PLC0415

    if framework == "torch":
        import torch  # noqa: PLC0415

        import torch_zoo  # noqa: PLC0415

        text, constants = from_stablehlo.torch_module(torch_zoo.build(model, "bench"),
                                                      tuple(torch.from_numpy(x) for x in xs))
    elif framework == "jax":
        import jax_zoo  # noqa: PLC0415

        text, constants = from_stablehlo.jax_module(*jax_zoo.build(model, "bench"), xs)
    else:
        import tf_zoo  # noqa: PLC0415

        text, constants = from_stablehlo.tf_module(tf_zoo.build(model, "bench"), xs)
    from_stablehlo.export(text, constants, xs, f"{framework} stablehlo").write(stem)
    write_golden(stem, xs, want)


def load_results():
    """Finished cells: {(kind, framework, model, batch, threads): row}."""
    done = {}
    if RESULTS.exists():
        for line in RESULTS.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                done[(row["kind"], row["framework"], row["model"], row["batch"], row["threads"])] = row
    return done


def append_result(row):
    with RESULTS.open("a") as f:
        f.write(json.dumps(row) + "\n")
        f.flush()
        os.fsync(f.fileno())


def worker(args):
    framework, threads = args.worker, args.threads
    pin_threads(framework, threads)
    done = load_results()
    for model in args.models.split(","):
        for batch in [int(b) for b in args.batches.split(",")]:
            xs = example_inputs(model, "bench", batch, seed=1)
            stem = GRAPH_DIR / f"{framework}_{model}_b{batch}"
            if args.export:
                export(framework, model, xs, stem)
                continue
            if ("framework", framework, model, batch, threads) in done:
                continue
            eager, compiled, sync = framework_fns(framework, model, xs)
            want = sync(eager())
            compiled_error = gate(f"{framework} {model} b{batch} compiled", sync(compiled()), want)
            row = {"kind": "framework", "framework": framework, "model": model, "batch": batch,
                   "threads": threads, "compiled_error": compiled_error}
            budget = dict(min_runs=args.min_runs, max_runs=args.max_runs, budget_s=args.budget, warmup=args.warmup)
            row["eager"] = timed(eager, sync, **budget)
            row["compiled"] = timed(compiled, sync, **budget)
            append_result(row)
            print(f"  {framework} {model} b{batch} t{threads}: eager {row['eager']['median_ms']:.3f} ms, "
                  f"compiled {row['compiled']['median_ms']:.3f} ms", file=sys.stderr, flush=True)


# --- Driver side --------------------------------------------------------------


def pinned(threads):
    """A preexec_fn that confines a child process to the first `threads` CPUs.

    Thread settings alone are not enough: recent JAX ignores XLA_FLAGS'
    intra_op_parallelism_threads and runs its matmuls on every core.
    """
    cpus = list(range(min(threads, os.cpu_count())))
    return lambda: os.sched_setaffinity(0, cpus)


def run_worker(framework, threads, args, export=False):
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads),
               TF_CPP_MIN_LOG_LEVEL="3", JAX_PLATFORMS="cpu")
    if framework == "jax":
        env["XLA_FLAGS"] = (
            f"--xla_cpu_multi_thread_eigen={'true' if threads > 1 else 'false'} "
            f"intra_op_parallelism_threads={threads}"
        )
    cmd = [sys.executable, __file__, "--worker", framework, "--threads", str(threads), "--models", args.models,
           "--batches", args.batches, "--min-runs", str(args.min_runs), "--max-runs", str(args.max_runs),
           "--budget", str(args.budget), "--warmup", str(args.warmup)]
    if export:
        cmd.append("--export")
    subprocess.run(cmd, env=env, check=True, preexec_fn=None if export else pinned(threads))


def run_rml(framework, model, batch, threads, args, route=""):
    stem = GRAPH_DIR / f"{route}{framework}_{model}_b{batch}"
    golden = f"{stem}.golden.safetensors"
    cmd = [str(args.rml_bin), str(stem), "--inputs", golden, "--check", "--threads", str(threads),
           "--warmup", str(args.warmup), "--bench", str(args.rml_runs)]
    report = json.loads(subprocess.run(cmd, check=True, stdout=subprocess.PIPE, text=True,
                                       preexec_fn=pinned(threads)).stdout)
    from common import read_safetensors  # noqa: PLC0415

    want = read_safetensors(golden)["output.0"]
    bound = 1e-4 + 1e-3 * float(np.abs(want).max())
    if report["max_abs_error"] > bound:
        raise SystemExit(f"correctness gate failed for rml {stem.name}: max error {report['max_abs_error']:.3g}")
    return report


def machine():
    cpu = platform.processor() or platform.machine()
    try:
        for line in pathlib.Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    if sys.platform == "darwin":
        cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], stdout=subprocess.PIPE, text=True).stdout.strip()
    return f"{cpu}, {os.cpu_count()} logical CPUs, {platform.system()} {platform.machine()}"


def versions():
    out = {}
    for name, mod in [("torch", "torch"), ("jax", "jax"), ("tensorflow", "tensorflow")]:
        try:
            out[name] = subprocess.run([sys.executable, "-c", f"import {mod}; print({mod}.__version__)"],
                                       stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                                       env=dict(os.environ, TF_CPP_MIN_LOG_LEVEL="3")).stdout.strip()
        except OSError:
            out[name] = "?"
    return out


def fmt(t):
    return f"{t['median_ms']:.3g} ({t['p10_ms']:.3g}–{t['p90_ms']:.3g})"


def write_markdown(path, rows, rml, stablehlo, args):
    v = versions()
    lines = [
        "# rml against PyTorch, JAX and TensorFlow",
        "",
        "Generated by `tools/bench_frameworks.py`. Each zoo model (`tools/rml_export/zoo`, bench sizes) is "
        "timed in its framework, eagerly and compiled, and in rml from the graph that framework exported. "
        "Cells are the median latency of one forward pass in milliseconds, with p10–p90 in parentheses. "
        "All values are f32 on CPU. Every timed result passed the correctness gate first: compiled and rml "
        "outputs agree with eager to 1e-4 + 1e-3 |x|.",
        "",
        f"- Machine: {machine()}",
        f"- Versions: torch {v['torch']}, jax {v['jax']}, tensorflow {v['tensorflow']}; rml built with `--config=opt`",
        f"- Threads: {', '.join(str(t) for t in args.thread_list)} (every process is confined to that many CPUs with sched_setaffinity, and frameworks and rml are also given the thread count)",
        "",
    ]
    for model in args.models.split(","):
        lines += [f"## {model}", ""]
        header = ["batch", "threads"]
        for fw in FRAMEWORKS:
            if fw in args.frameworks.split(","):
                header += [MODE_NAMES[fw][0], MODE_NAMES[fw][1], f"rml ← {fw}"]
        lines.append("| " + " | ".join(header) + " |")
        lines.append("|" + "---|" * len(header))
        for batch in [int(b) for b in args.batches.split(",")]:
            for threads in args.thread_list:
                cells = [str(batch), str(threads)]
                for fw in FRAMEWORKS:
                    if fw not in args.frameworks.split(","):
                        continue
                    r = next(r for r in rows if (r["framework"], r["model"], r["batch"], r["threads"]) == (fw, model, batch, threads))
                    rr = rml[(fw, model, batch, threads)]
                    best = min(r["eager"]["median_ms"], r["compiled"]["median_ms"])
                    cells += [fmt(r["eager"]), fmt(r["compiled"]), f"**{fmt(rr)}** ({best / rr['median_ms']:.2g}×)"]
                lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    lines += [
        "The factor after each rml time is the faster of that framework's two modes divided by rml's time: "
        "above 1× rml is faster.",
        "",
        "## Direct and StableHLO routes",
        "",
        "rml's median time for the graph each framework's direct exporter wrote and for the one imported "
        "from that framework's StableHLO (`tools/rml_export/from_stablehlo.py`), in milliseconds. The factor "
        "is direct / StableHLO: above 1× the StableHLO graph runs faster.",
        "",
    ]
    frameworks = [fw for fw in FRAMEWORKS if fw in args.frameworks.split(",")]
    header = ["model", "batch", "threads"] + [f"{fw} {route}" for fw in frameworks for route in ("direct", "StableHLO")]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "---|" * len(header))
    for model in args.models.split(","):
        for batch in [int(b) for b in args.batches.split(",")]:
            for threads in args.thread_list:
                cells = [model, str(batch), str(threads)]
                for fw in frameworks:
                    d, h = rml[(fw, model, batch, threads)]["median_ms"], stablehlo[(fw, model, batch, threads)]["median_ms"]
                    cells += [f"{d:.3g}", f"{h:.3g} ({d / h:.2g}×)"]
                lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frameworks", default=",".join(FRAMEWORKS))
    parser.add_argument("--models", default=",".join(MODELS))
    parser.add_argument("--batches", default="1,8,64")
    parser.add_argument("--threads", default=None, help="comma list; 'all' is os.cpu_count() (default 1,all)")
    parser.add_argument("--min-runs", type=int, default=10)
    parser.add_argument("--max-runs", type=int, default=200)
    parser.add_argument("--rml-runs", type=int, default=50)
    parser.add_argument("--budget", type=float, default=1.0, help="seconds of timed runs per cell")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--rml-bin", type=pathlib.Path, default=RML_BIN)
    parser.add_argument("--out", type=pathlib.Path, default=ROOT / "docs/bench/frameworks.md")
    parser.add_argument("--export-only", action="store_true", help="only write models/graphs")
    parser.add_argument("--skip-export", action="store_true", help="reuse the graphs in models/graphs")
    parser.add_argument("--resume", action="store_true", help=f"keep the cells already in {RESULTS}")
    parser.add_argument("--redo-rml", action="store_true",
                        help="keep the framework cells in the results, re-time every rml cell")
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    parser.add_argument("--export", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        args.threads = int(args.threads)
        return worker(args)

    spec = (args.threads or "1,all").split(",")
    args.thread_list = sorted({os.cpu_count() if t == "all" else int(t) for t in spec})
    frameworks = args.frameworks.split(",")
    if not args.skip_export:
        for fw in frameworks:
            print(f"exporting {fw}", file=sys.stderr, flush=True)
            run_worker(fw, os.cpu_count(), args, export=True)
    if args.export_only:
        return None
    if args.rml_bin is None:
        from common import rml_graph_run_binary  # noqa: PLC0415

        args.rml_bin = rml_graph_run_binary(ROOT)
    if not args.rml_bin.exists():
        raise SystemExit(f"{args.rml_bin} not found: bazel build --config=opt //examples/graph_run:rml-graph-run")
    if args.redo_rml and RESULTS.exists():
        kept = [line for line in RESULTS.read_text().splitlines() if line.strip() and json.loads(line)["kind"] == "framework"]
        RESULTS.write_text("".join(line + "\n" for line in kept))
    elif not args.resume and RESULTS.exists():
        RESULTS.unlink()
    for threads in args.thread_list:
        for fw in frameworks:
            print(f"timing {fw} with {threads} threads", file=sys.stderr, flush=True)
            run_worker(fw, threads, args)
            done = load_results()
            for model in args.models.split(","):
                for batch in [int(b) for b in args.batches.split(",")]:
                    for kind, route in (("rml", ""), ("rml_stablehlo", "stablehlo_")):
                        if (kind, fw, model, batch, threads) in done:
                            continue
                        report = run_rml(fw, model, batch, threads, args, route)
                        append_result({**report, "kind": kind, "framework": fw, "model": model,
                                       "batch": batch, "threads": threads})
                        print(f"  {kind} <- {fw} {model} b{batch} t{threads}: {report['median_ms']:.3f} ms",
                              file=sys.stderr, flush=True)
    done = load_results()
    rows = [r for (kind, *_), r in done.items() if kind == "framework"]
    rml = {(fw, m, b, t): r for (kind, fw, m, b, t), r in done.items() if kind == "rml"}
    stablehlo = {(fw, m, b, t): r for (kind, fw, m, b, t), r in done.items() if kind == "rml_stablehlo"}
    write_markdown(args.out, rows, rml, stablehlo, args)
    print(f"wrote {args.out}", file=sys.stderr)
    return None


if __name__ == "__main__":
    main()
