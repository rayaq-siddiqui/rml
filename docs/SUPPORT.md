# Getting help

| You want to | Go to |
|---|---|
| Install rml and run a first model | [README](../README.md#quick-start) |
| Know whether a model fits in memory | [models.md](models.md) |
| Call rml from your own C++ project | [architecture.md](architecture.md#example-rml-in-your-own-project) |
| Run a PyTorch, JAX or TensorFlow model | [graph_ir.md](graph_ir.md) |
| Learn the ideas behind the code | [rayaq.ca/ml-models](https://rayaq.ca/ml-models), linked from each header |
| Report a bug, a slow result or a missing feature | [Issues](https://github.com/rayaq-siddiqui/rml/issues/new/choose) |
| Report a security problem | [SECURITY](SECURITY.md), privately |

For a question none of these answers, open a blank issue. rml is one person's project, so an answer
may take a while.

## Example: a question that gets a quick answer

"rml-chat says `unsupported model_type` for my model" cannot be answered without the model. This can:

```sh
git rev-parse HEAD
grep -m1 'model name' /proc/cpuinfo
grep -m1 model_type models/SmolLM2-135M-Instruct/config.json    # your model's directory
```

Paste the output with the command you ran and the full error.
