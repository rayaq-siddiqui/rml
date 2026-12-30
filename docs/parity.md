# Parity with PyTorch, JAX and TensorFlow

`docs/parity.csv` lists everything the three frameworks document, and how far rml is with each.
It is the plan and the score at once: most rows are still `missing`.

## Reading the table

One row is one capability. Names that do the same thing share a row, so `torch.Tensor.add_`,
`jnp.add` and `tf.raw_ops.AddV2` are one.

| Column | Meaning |
|---|---|
| `area`, `capability` | The family, and a short key for the capability |
| `state` | `missing`, `mock`, `rough`, `done` or `out of scope`, as [AGENTS.md](../AGENTS.md) defines them |
| `cpp`, `python` | What answers it in rml |
| `pytorch`, `jax`, `tensorflow` | The names it stands for, separated by spaces |
| `notes` | What is missing from a rough row, or why a row is out of scope |

For example, to find out what rml has for `jax.nn.gelu`:

```sh
python3 - <<'EOF'
import csv
for row in csv.DictReader(open("docs/parity.csv")):
    if "jax.nn.gelu" in row["jax"].split():
        print(row["state"], row["cpp"], row["notes"], sep=" | ")
EOF
```

`python3 tools/parity_inventory.py --counts` prints how many rows are in each state.

## Where the names come from

`tools/parity_inventory.py` reads them from the frameworks at the versions pinned in
`tools/requirements-export.txt`, so a name cannot be forgotten by hand:

- PyTorch and JAX: every name in the API reference pages of their repositories.
- TensorFlow and Keras: every name in their public namespaces, which is how they generate theirs.
- The public methods of a few classes whose methods are the API, such as `torch.nn.Module` and
  `tf.data.Dataset`.

Out of scope are only device support, a vendor's cloud service, and what the framework itself has
deprecated. The names that exist only in `tf.compat.v1`, which TensorFlow keeps so that old
programs run, count as deprecated. Names in `tf.compat.v1` or `tf.compat.v2` that are the very
same object as a current name are not listed twice.

After a framework update, in the environment from `tools/requirements-export.txt`:

```sh
~/.venvs/rml-export/bin/python tools/parity_inventory.py --update   # adds rows for new names
~/.venvs/rml-export/bin/python tools/parity_inventory.py --check    # every name in one row, once
```

`tools/parity_rules.py` decides which names belong together. A row can also be edited by hand:
`--update` never changes one that exists.
