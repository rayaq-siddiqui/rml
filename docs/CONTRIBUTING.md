# Contributing

Bug fixes, tests, clearer explanations, new models and faster kernels are all welcome. For anything
larger than a fix, open an issue first, so you do not build something that will not be merged.

By taking part you agree to the [code of conduct](CODE_OF_CONDUCT.md).

## Set up

Install a C++20 compiler and bazelisk as in the [quick start](../README.md#quick-start), then:

```sh
bazel test //...               # every test, unoptimized
bazel test //rml/llm/...       # one module
```

The library and its tests never need Python. `tools/` does, for regenerating fixtures.

[architecture.md](architecture.md) explains the modules, [kernels.md](kernels.md) the fast paths, and
[AGENTS.md](../AGENTS.md) holds the full code style. In short: Google C++ style, `clang-format`, no
new dependencies without asking, and code a reader can learn from.

## Send a change

Fork the repository, work on a branch, and open a pull request against `main`. Only the owner and the
owner's own agents push to `main` directly.

- Keep each pull request to one change that builds and passes tests on its own.
- Name commits `label: short description`, for example `fix: reject graphs with nine axes`, and say
  why in the body.
- Commit under your own name. Ignore the lines in AGENTS.md about the owner's name and email.

The owner's maintenance agents review pull requests, usually within a week or two. Expect questions
about correctness first (is there a test that would have failed?), then readability, then speed.

## Checks to run

CI runs on every pull request, but slowly. Run these yourself first, and say in the pull request which
ones you did:

| Your change touches | Run |
|---|---|
| Anything | `bazel test --config=opt //...` and `clang-format --dry-run --Werror` on the files you changed |
| Memory, threads or file loading | `bazel test --config=asan //...` and `--config=ubsan` (threads: `--config=tsan`) |
| A file loader | also `bazel test --config=asan //rml/fuzz:mutated_files_test`, with your new format added to it |
| A kernel | also `CC=clang bazel test --config=opt //...`, and `--test_env=RML_X86_ISA=avx2` and `none` |
| A document | every command in it, as written |

New behaviour comes with a test in the same commit. Every differentiable op gets a numerical gradient
check.

## Kernels

- Keep a scalar reference, and a test that compares the two over many shapes: exact for integers, a
  stated tolerance for floating point.
- x86 code beyond SSE2 uses `target` attributes and is chosen at run time, never by `-march`.
- Start with a comment on the tiling, the registers used, and why.
- Give the time before and after, the median of at least five alternating runs, with the CPU model.
  A faster benchmark that makes the code much harder to read may be declined.

## Licensing

Your contribution is licensed under the [Apache License 2.0](../LICENSE), as section 5 of the license
says. There is no contributor agreement to sign. Do not copy code from projects with incompatible
licenses (GPL, LGPL, AGPL, or none): implement from the paper or the specification, and link it.
If a file you add comes from elsewhere, list it in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## AI-assisted contributions

Much of rml was written with AI agents under the owner's direction, and the commit trailers say so.
You may use them too, on the same terms:

- You are the author. Read every line, understand it, and be able to answer questions about it
  yourself.
- Name the model in a `Co-Authored-By` trailer.
- Run the checks above for real. Never report a test or a timing that did not happen.
- Do not send bulk, unreviewed or automated pull requests and issues. They will be closed.

## Example: fix a loader bug

You found a safetensors file with nine-dimensional tensors that ends the process. First a test that
fails, in `rml/io/safetensors_test.cc`, next to the other malformed files:

```cpp
EXPECT_TRUE(rejects("rank_nine",
                    R"({"a":{"dtype":"F32","shape":[1,1,1,1,1,1,1,1,1],"data_offsets":[0,4]}})", 4));
```

Then the fix in `rml/io/safetensors.cc`, and the checks for a loader:

```sh
bazel test //rml/io:safetensors_test
bazel test --config=asan //rml/io/... //rml/fuzz:mutated_files_test
clang-format --dry-run --Werror rml/io/safetensors.cc rml/io/safetensors_test.cc
```

If the crash could be used to attack someone, report it [privately](SECURITY.md) instead.
