# Security

## Reporting a problem

Report it privately with
["Report a vulnerability"](https://github.com/rayaq-siddiqui/rml/security/advisories/new) on the
repository's Security tab, not in a public issue. Include the commit, the command, and the file that
causes it or a script that makes one. rml is one person's project: expect a first answer within a
week or two, not hours.

Only the latest commit on `main` gets fixes. There are no supported older releases.

## What rml promises about files

Model files, tokenizers, configs and graphs come from the internet, so a file must never make rml
read or write memory it should not, or run code. Specifically, for GGUF, safetensors, `config.json`,
`tokenizer.json`, rml-graph files and the CSV reader in `examples/tabular`:

- A malformed file gives an error (`rml::Status`), or loads and computes nonsense. Memory errors,
  aborts, uncaught exceptions and endless recursion are bugs, and worth a report.
- Nothing in a file is executed. A chat template is only matched against the formats rml knows.

`//rml/fuzz:mutated_files_test` checks this with thousands of damaged files. No outside party has
audited the loaders.

## What it does not promise

- **Memory and time.** A valid file can describe a model larger than your machine. An allocation
  that fails ends the process.
- **Files that change while open.** Weights are memory-mapped. If another program truncates the file,
  the process gets SIGBUS.
- **What a model says.** Model output is untrusted text. rml has no filter and runs no tools.
- **API misuse.** Calling the C++ API with wrong shapes aborts by design (`RML_CHECK`).
- **`tools/`.** The Python scripts are for developers and expect trusted input. PyTorch and
  TensorFlow run code from the models they load.

To open files from strangers, run rml in a container or a virtual machine with a memory limit.

## Example: check a file you do not trust

Load the file once under AddressSanitizer, without network access, before using it in a normal build.
It is slow, so ask for one token:

```sh
bazel build --config=asan //examples/rml_chat:rml-chat
unshare --net --map-root-user .bazel/bin/examples/rml_chat/rml-chat \
    models/gguf/Qwen3-0.6B-Q8_0.gguf --max-tokens 1 --prompt "Hi"
```

A report that starts with `ERROR: AddressSanitizer` is a bug in rml: please send it as above.

To search for such files yourself, run more mutants than the test does, from another seed:

```sh
bazel test --config=asan //rml/fuzz:mutated_files_test --test_timeout=3600 \
    --test_env=RML_FUZZ_SEED=7 --test_env=RML_FUZZ_MUTANTS=2000
```

or use coverage-guided fuzzing, which needs Clang with its sanitizer runtime (`libclang-rt-dev`):

```sh
CC=clang bazel run --config=fuzz //rml/fuzz:gguf_fuzzer -- -max_total_time=600
```
