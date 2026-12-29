<!-- rml does not accept pull requests from other people for now. Please open an issue instead. -->

<!-- What changes, and why. Link the issue if there is one. -->

## Checks

<!-- Paste the commands you ran. docs/CONTRIBUTING.md says which a change needs. -->

- [ ] `bazel test --config=opt //...`
- [ ] New behaviour has a test, and a bug fix has a test that failed before
- [ ] Memory or file loading: `--config=asan` and `--config=ubsan`
- [ ] Kernel: scalar reference comparison, and timings before and after with the CPU model
- [ ] Nothing is copied from a project whose license does not allow it
- [ ] AI tools used, if any, are named in a `Co-Authored-By` trailer, and I understand every line
