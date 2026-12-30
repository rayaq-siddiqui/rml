#!/usr/bin/env python3
"""Keeps docs/parity.csv complete: every documented public name of PyTorch, JAX and TensorFlow.

The names come from the frameworks themselves, at the versions pinned in
tools/requirements-export.txt. PyTorch and JAX list theirs in the API reference pages of their
repositories, which this script clones into a cache directory. TensorFlow and Keras generate their
reference from the public namespaces, which it walks.

  python tools/parity_inventory.py --names            # what each framework documents, by namespace
  python tools/parity_inventory.py --update           # add rows for names the table does not have
  python tools/parity_inventory.py --check            # fail if a name is missing, unknown or repeated
  python tools/parity_inventory.py --counts           # states per framework (needs no framework)

tools/parity_rules.py decides which names are one capability. `--update` never changes the state,
the rml names or the notes of a row that exists.
"""

import argparse
import collections
import csv
import importlib
import os
import pathlib
import re
import subprocess
import sys
import types
import warnings

import parity_rules as rules

ROOT = pathlib.Path(__file__).resolve().parent.parent
CACHE = pathlib.Path(os.environ.get("RML_PARITY_CACHE", pathlib.Path.home() / ".cache/rml-parity"))
DOC_SOURCES = {
    "torch": ("https://github.com/pytorch/pytorch", "v{}", "docs/source"),
    "jax": ("https://github.com/jax-ml/jax", "jax-v{}", "docs"),
}
NAMED = {"autofunction", "autoclass", "autodata", "autoexception", "automethod", "autoattribute",
         "autoproperty", "autodecorator", "function", "class", "data", "method", "attribute",
         "py:function", "py:method", "py:class", "py:data", "py:attribute", "decorator",
         "py:decorator", "exception", "autoenum"}
DIRECTIVE = re.compile(r"^(\s*)(?:\.\. |`{3,}\{|:{3,}\{)([a-z:]+)(?:::|\})\s*(.*?)\s*$")
DOTTED = re.compile(r"^[~!]?([A-Za-z_][\w.]*)")


def documentation(package, version):
    url, tag, directory = DOC_SOURCES[package]
    checkout = CACHE / f"{package}-{version}"
    if not (checkout / directory).is_dir():
        CACHE.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "-c", "advice.detachedHead=false", "clone", "-q", "--depth", "1",
                        "--filter=blob:none", "--sparse", "--branch", tag.format(version), url,
                        str(checkout)], check=True)
        subprocess.run(["git", "sparse-checkout", "set", directory], cwd=checkout, check=True)
    return checkout / directory


def resolve(path):
    """The object at a dotted path, or None. The longest importable prefix wins."""
    parts = path.split(".")
    for cut in range(len(parts), 0, -1):
        name = ".".join(parts[:cut])
        value = sys.modules.get(name)
        if value is None:
            try:
                value = importlib.import_module(name)
            except Exception:  # Not a module, or an optional part that is not installed.
                continue
        for part in parts[cut:]:
            try:
                value = getattr(value, part)
            except Exception:
                return None
        return value
    return None


def module_members(path):
    module = resolve(path)
    if not isinstance(module, types.ModuleType):
        return []
    names = getattr(module, "__all__", None)
    if names is None:
        names = [n for n, v in vars(module).items()
                 if getattr(v, "__module__", None) == module.__name__]
    return [f"{path}.{n}" for n in names if not n.startswith("_")]


def names_in_page(text, package):
    """The dotted names one reStructuredText or MyST page documents."""
    module = package
    lines = text.splitlines()
    index = 0
    while index < len(lines):
        match = DIRECTIVE.match(lines[index])
        index += 1
        if not match:
            continue
        indent, directive, argument = len(match[1]), match[2], match[3]
        fenced = lines[index - 1].lstrip()[0] in "`:"
        body = []
        while index < len(lines):
            line = lines[index]
            if fenced and re.match(r"^\s*(`{3,}|:{3,})\s*$", line):
                break
            if line.strip() and not fenced and len(line) - len(line.lstrip()) <= indent:
                break
            if directive not in NAMED | {"autosummary", "automodule"}:
                break  # A container such as eval-rst: its lines are read as directives.
            body.append(line.strip())
            index += 1
        if directive in ("currentmodule", "module", "py:module", "py:currentmodule"):
            module = argument
        elif directive == "automodule":
            module = argument
            if any(line.startswith(":members:") for line in body):
                yield from module_members(argument)
        elif directive == "autosummary":
            for line in body:
                entry = DOTTED.match(line)
                if entry and not line.startswith(":"):
                    yield qualify(entry[1], module, package)
        elif directive in NAMED:
            entry = DOTTED.match(argument)
            if entry:
                yield qualify(entry[1], module, package)


def qualify(name, module, package):
    if name.split(".")[0] == package:
        return name
    inside = f"{module}.{name}"
    if resolve(inside) is None and resolve(f"{package}.{name}") is not None:
        return f"{package}.{name}"
    return inside


def documented(package, version):
    names = {}
    for page in sorted(documentation(package, version).rglob("*")):
        if page.suffix not in (".md", ".rst") or not page.is_file():
            continue
        for name in names_in_page(page.read_text(errors="replace"), package):
            if isinstance(resolve(name), types.ModuleType):
                continue
            if any(part.startswith("_") and not part.endswith("__") for part in name.split(".")):
                continue
            names.setdefault(name, resolve(name))
    return names


def namespace(root, prefix, belongs):
    """Every public name below a module whose attributes are its public API."""
    names, seen, waiting = {}, set(), [(prefix, root)]
    while waiting:
        path, module = waiting.pop()
        if id(module) in seen:
            continue
        seen.add(id(module))
        for name in dir(module):
            if name.startswith("_"):
                continue
            try:
                value = getattr(module, name)
            except Exception:
                continue
            if not isinstance(value, types.ModuleType):
                names[f"{path}.{name}"] = value
            elif belongs(str(vars(value).get("__name__", ""))):
                waiting.append((f"{path}.{name}", value))
    return names


def class_members(cls, path):
    return {f"{path}.{n}": getattr(cls, n, None) for n in dir(cls) if not n.startswith("_")}


def torch_names():
    import torch
    return documented("torch", torch.__version__.split("+")[0])


def jax_names():
    import jax
    return documented("jax", jax.__version__)


def tensorflow_names():
    import keras
    import tensorflow as tf
    names = namespace(tf, "tf", lambda n: n.startswith("tensorflow._api"))
    names |= namespace(keras, "tf.keras",
                       lambda n: n.startswith("keras.") and not n.startswith("keras.src"))
    return names


FRAMEWORKS = {"pytorch": torch_names, "jax": jax_names, "tensorflow": tensorflow_names}
COLUMNS = ["area", "capability", "state", "cpp", "python", *FRAMEWORKS, "notes"]
STATES = ["missing", "mock", "rough", "done", "out of scope"]
TABLE = ROOT / "docs/parity.csv"


def with_members(framework, names):
    for path in rules.MEMBERS[framework]:
        names |= class_members(names.get(path) or resolve(path), path)
    return names


def without_compat_copies(names):
    """Drops tf.compat.vN.x when it is the very object tf.x, which the table lists already."""
    current = {id(v) for n, v in names.items() if not n.startswith("tf.compat.")}
    return {n: v for n, v in names.items()
            if not re.match(r"tf\.compat\.(v1\.compat\.|v2\.)", n)
            and not (n.startswith("tf.compat.v1.") and id(v) in current)}


def deprecated(value):
    if hasattr(value, "__deprecated__"):
        return True
    text = (getattr(value, "__doc__", None) or "")[:400]
    return bool(re.search(r"^DEPRECATED\b|\(deprecated\)|THIS FUNCTION IS DEPRECATED", text))


def group(names):
    """{name: (area, key)} for one framework. Aliases of one object share their capability."""
    result, by_object = {}, {}
    for name, value in names.items():
        owner = names.get(name.rpartition(".")[0]) or resolve(name.rpartition(".")[0])
        result[name] = rules.capability(name, isinstance(owner, type))
        if callable(value) and not name.startswith("tf.compat."):
            by_object.setdefault(id(value), []).append(name)
    for aliases in by_object.values():
        best = min(aliases, key=lambda n: (result[n][0] == "ops", n.count("."), len(n)))
        for alias in aliases:
            result[alias] = result[best]
    return result


def pool(capability):
    area, key = capability
    return ("shared" if area in rules.SHARED else area, key)


def fold_gradients(raw_names, known):
    """tf.raw_ops.ReluGrad is the gradient of relu, not a capability of its own."""
    folded = {}
    for name, (area, key) in raw_names.items():
        match = re.match(r"(\w+?)(gradgrad|grad|backprop\w*)$", key)
        base = match and rules.SYNONYMS.get(match[1], match[1])
        folded[name] = (area, base) if match and ("shared", base) in known else (area, key)
    return folded


def read_table():
    if not TABLE.exists():
        return []
    with TABLE.open(newline="") as file:
        return list(csv.DictReader(file))


def write_table(rows):
    rows.sort(key=lambda row: (row["area"], row["capability"]))
    with TABLE.open("w", newline="") as file:
        writer = csv.DictWriter(file, COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def update(collected):
    rows = read_table()
    known = {(f, n) for row in rows for f in FRAMEWORKS for n in row[f].split()}
    by_pool = {pool((row["area"], row["capability"])): row for row in rows}
    groups = {f: group(names) for f, names in collected.items()}
    keys = {pool(c) for g in groups.values() for n, c in g.items() if ".raw_ops." not in n}
    raw = {n: c for n, c in groups["tensorflow"].items() if ".raw_ops." in n}
    groups["tensorflow"].update(fold_gradients(raw, keys | set(by_pool)))
    added = {}
    for framework, names in groups.items():
        for name, capability in names.items():
            if (framework, name) in known:
                continue
            row = by_pool.get(pool(capability))
            if row is None:
                row = dict.fromkeys(COLUMNS, "") | {
                    "area": capability[0], "capability": capability[1], "state": "missing"}
                rows.append(row)
                by_pool[pool(capability)] = row
                added[id(row)] = (row, [])
            row[framework] = " ".join(sorted(row[framework].split() + [name]))
            if id(row) in added:
                added[id(row)][1].append((framework, name, capability[0]))
    for row, names in added.values():
        areas = [area for _, _, area in names]
        row["area"] = max(areas, key=lambda a: (areas.count(a), a))
        reasons = [scope(f, name, collected[f][name]) for f, name, _ in names]
        if all(reasons):
            row["state"], row["notes"] = "out of scope", "; ".join(sorted(set(reasons)))
    write_table(rows)
    print(f"{len(added)} capabilities added, {len(rows)} in all")


def scope(framework, name, value):
    if rules.out_of_scope(name):
        return rules.out_of_scope(name)
    if deprecated(value):
        return f"deprecated by {framework}"
    return rules.LEGACY if name.startswith("tf.compat.v1.") else None


def check(collected):
    """The problems of the table, as lines."""
    problems, seen = [], {}
    for row in read_table():
        where = f"{row['area']}/{row['capability']}"
        if row["state"] not in STATES:
            problems.append(f"{where}: unknown state {row['state']!r}")
        if row["state"] in ("rough", "out of scope") and not row["notes"]:
            problems.append(f"{where}: {row['state']} needs a note")
        if row["state"] == "done" and not (row["python"] and row["cpp"]) and not row["notes"]:
            problems.append(f"{where}: done needs its C++ and Python names, or a note")
        for framework in FRAMEWORKS:
            for name in row[framework].split():
                if (framework, name) in seen:
                    problems.append(f"{name}: in {seen[framework, name]} and in {where}")
                seen[framework, name] = where
    for framework, names in collected.items():
        problems += [f"{n}: not in the table" for n in names if (framework, n) not in seen]
        problems += [f"{n}: not in {framework} {f_where}" for (f, n), f_where in seen.items()
                     if f == framework and n not in names]
    return problems


def counts():
    rows = read_table()
    lines = ["| | " + " | ".join(STATES) + " | in scope |", "|---" * (len(STATES) + 2) + "|"]
    for label in ("all", *FRAMEWORKS):
        states = [r["state"] for r in rows if label == "all" or r[label]]
        cells = [states.count(s) for s in STATES]
        lines.append(f"| {label} | " + " | ".join(map(str, [*cells, sum(cells[:4])])) + " |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for flag in ("--names", "--update", "--check", "--counts"):
        parser.add_argument(flag, action="store_true")
    options = parser.parse_args()
    if options.names or options.update or options.check:
        collected = {f: without_compat_copies(with_members(f, collect()))
                     for f, collect in FRAMEWORKS.items()}
    if options.names:
        for framework, names in collected.items():
            spaces = collections.Counter(n.rpartition(".")[0] for n in names)
            for space, count in sorted(spaces.items()):
                print(framework, space, count, sep="\t")
    if options.update:
        update(collected)
    if options.check:
        problems = check(collected)
        print("\n".join(problems) or "every documented name is in docs/parity.csv once")
        if problems:
            sys.exit(1)
    if options.counts:
        print(counts())


if __name__ == "__main__":
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    warnings.simplefilter("ignore")
    main()
