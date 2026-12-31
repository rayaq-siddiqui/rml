# Progress

Phase checklist, deviations and next steps. Update this file every session.

Milestone definition of done: on an ordinary 16 GB computer (Linux x86-64; a Mac is
optional since 2026-12-26), `rml-chat` loads an 8B model (Qwen3 8B or Llama 3.1 8B
Instruct) at 4-bit by mmap, stays under ~11 GB peak RSS, matches the reference top-1 tokens
on the golden prompts, decodes within 1.5× of llama.cpp's CPU tokens/s on the same file,
and every module has passing tests. Memory math: [`docs/models.md`](models.md).

## Status

Current phase: **7 — Breadth**. The speed milestone is met on x86-64 Linux (`docs/bench/llm.md`). What remains is optional Mac work (Metal, SMMLA, Accelerate) and the open items below.

## Going public (v0.1)

- [x] README pitch and limits, [demos](demos.md), contributing, security, support and conduct pages,
  issue forms, third-party notices, [release notes draft](release_notes.md)
- [ ] Loader review (2026-12-29): fixes for files that crashed or misled the GGUF, safetensors,
  config, tokenizer, graph and CSV loaders, and `//rml/fuzz:mutated_files_test`. Written, not yet
  built or run
- [ ] Every command in the new pages run as written
- [ ] libFuzzer targets in `//rml/fuzz` built with Clang's compiler-rt (the cloud container lacks it)

## Phase 1 — Core

- [x] Bazel skeleton (bzlmod, C++20, GoogleTest, `rml_cc_*` macros with `-Werror`, opt/asan/ubsan/tsan configs)
- [x] CI: GitHub Actions `macos-15` opt/asan/ubsan, `ubuntu-24.04` gcc/clang opt + gcc asan, clang-format check
- [x] `Status` / `Expected<T>` error types, `RML_CHECK`
- [x] DTypes: f32, f16, bf16, int8, int32 + Q8_0 / Q4_0 block layouts; conversions with round-to-nearest-even
- [x] Apache-2.0 LICENSE; dependency licenses audited
- [x] 64-byte aligned allocator, bump arena with reset/markers, allocation counter
- [x] `Shape`, `Strides`, `Tensor` with shared storage, views vs copies, reshape / transpose / permute / slice, `contiguous()`
- [x] Broadcasting rules + elementwise ops (unary, binary), reductions (sum, mean, max, argmax) over an axis
- [x] Persistent thread pool with `ParallelFor` (no allocation per dispatch, nested calls run inline)
- [x] Reference GEMM (`linalg::GemmRef`, double accumulation), blocked threaded `Gemm`, batched broadcasting `MatMul` / `MatMulRef`, `Dot`
- [x] README with build instructions
- [x] Google Benchmark wiring; GEMM benchmark
- [x] docs/architecture.md, docs/kernels.md

## Phase 2 — Autograd + nn + optim + data

- [x] Reverse-mode tape, `grad_fn` graph, `no_grad`, `detach`, custom `Function`, numerical gradient checker
- [x] `random/`: Philox RNG, Bernoulli / Categorical / Normal, `log_prob`, KL
- [x] `nn/`: Module, Linear, Embedding, activations, LayerNorm, RMSNorm, Dropout, initializers, MultiheadAttention, Transformer blocks
- [x] `losses/`: MSE, MAE, Huber, BCE/CE with logits (ignore_index, label smoothing), hinge, KL, contrastive, Gaussian KL to N(0, I) and the reparameterized sample (`variational.h`)
- [x] `optim/`: SGD (+momentum, Nesterov), RMSProp, Adam, AdamW, grad clipping, warmup+cosine / step / one-cycle, grad accumulation
- [x] `data/`: Dataset / DataLoader, shuffling, batching, collation, splits, k-fold, scalers, one-hot
- [x] `io/`: training checkpoint save/load (safetensors format, mmap reader, model + optimizer state)
- [x] Examples: MLP on a synthetic MNIST stand-in to a stated accuracy; ~10M-param char GPT whose loss falls; same seed ⇒ same result

## Phase 3 — Classical ML + metrics + linalg

- [x] `linalg/`: LU, QR (Householder), Cholesky, symmetric eigensolver, SVD, norms, condition number, rank, pseudo-inverse
- [x] `metrics/`: confusion matrix, precision/recall/F1, MCC, ROC-AUC, PR-AUC / average precision, log loss, Brier, R², ECE + reliability diagram
- [x] `classical/`: linear + ridge (normal equations and GD), logistic, k-NN, k-means++, PCA, CART, random forest, histogram GBDT, naive Bayes, and a kernel SVM (SMO with LIBSVM's second-order working-set selection; matches scikit-learn's SVC on linear, polynomial and RBF kernels)
- [x] `tools/make_sklearn_fixtures.py` + fixture tests

## Phase 4 — LLM inference, correct first

- [x] `io/`: safetensors (mmap, sharded `index.json`), GGUF v2/v3 reader and writer (mmap, metadata, tensor table, bounds-checked)
- [x] `quant/`: ggml type table, every block layout (Q4_0…Q8_1, Q2_K…Q8_K), scalar dequantize, Q8_0/Q4_0 quantize; checked against gguf-py fixtures
- [x] Tokenizers: byte-level BPE (GPT-2, Llama 3, Qwen2 pre-splits) and SentencePiece BPE (merges or scores, byte fallback), `tokenizer.json` loader; ids match HF `tokenizers` and `sentencepiece` exactly on trained fixtures
- [x] GGUF tokenizer loader (`tokenizer.ggml.*`: llama / gpt2 models, llama-bpe, qwen2, gpt-2, smollm pre-splits)
- [x] Config parser → one `DecoderLM` (norm, attention variant, RoPE + scaling, FFN/MoE, tied head, QK-norm, sliding window)
- [x] KV cache (paged), sampling (greedy, temperature, top-k, top-p, min-p, repetition penalty), chat templates
- [x] `rml-chat` CLI
- [x] `tools/make_llm_fixtures.py` + golden tests on toy configs (llama, mistral, mixtral, qwen2, qwen3, qwen3_moe, gemma3, olmoe; safetensors and GGUF, Q8_0)
- [x] Golden tests on real weights: `real_model_test` checks a downloaded checkpoint against `rml/llm/testdata/goldens/<model>.json` (from `tools/make_real_model_goldens.py`): tokenizer ids against HF `tokenizers` on assorted texts, the chat prompt, the top-8 logits at every prompt position against the numpy reference (worst error 1.4e-4 on SmolLM2-135M-Instruct) and an 8-token greedy continuation. It skips when `RML_MODELS_DIR` has no copy of the model
- [ ] Real-weight goldens for Llama 3.1 8B (Q8_0 / Q4) (done: TinyLlama-1.1B-Chat 1.1e-4, Qwen3-0.6B 1.1e-4, Gemma 3 1B 1.7e-4 and OLMoE-1B-7B-Instruct 1.3e-4 worst logit error in f32, run in the container — CI downloads only SmolLM2)

## Phase 5 — Fast on CPU

- [x] f32 GEMM: packed panels, register-tiled micro-kernel (6 x 8 SSE, 8 x 12 NEON), threaded — 2.5x the axpy baseline on x86
- [ ] GEMM benchmark against `cblas_sgemm` (macOS only)
- [x] Quantized GEMV with SDOT, on-the-fly int8 activation quantization (Q8_0, Q4_0, Q4_K, Q5_K, Q6_K) — the `sdot` path is verified only on macOS CI
- [ ] SMMLA (i8mm) path for prefill
- [x] Fused tiled online-softmax attention, causal + sliding window, GQA — 2.8x the two-pass reference
- [x] f16 KV cache (default for `NewCache`), widened per row inside the attention tile
- [x] Fusions: shared-input q/k/v and gate/up (one quantize, one dispatch), SwiGLU in the GEMV, residual add as accumulate, in-place RoPE — bit-identical to unfused; no measurable change on x86 decode
- [x] Zero allocations per decoded token, verified by `decoder_alloc_test` (counts every `operator new`; dense, MoE, q8_0, serial and pooled)
- [x] x86-64 quantized kernels, picked at run time: AVX2 and AVX-512 VNNI dot products for Q8_0, Q4_0, Q4_K, Q5_K and Q6_K, 16-row panels for prompts, weight prefetching, F16C
- [x] `docs/bench/llm.md`: Qwen3 8B Q4_K_M next to llama.cpp on 4 vCPUs, 2026-12-26: reply 7.7 vs 4.9 tok/s, prompt 53 vs 48 tok/s, peak RSS 4.7 vs 9.6 GB. The milestone (within 1.5x, under 11 GB) is met on x86-64; not run on the Mac
- [x] AVX2 panels for K-quant prompts, 2.4 to 4x the row-by-row kernels; Qwen3 8B with AVX2 only, 2026-12-26: prompt 20.3 vs llama.cpp's 14.3 tok/s, reply 5.5 vs 4.8. `RML_X86_ISA=avx2|none` caps the kernels to time or debug an older CPU's path
- [x] Panels for Q8_0 / Q4_0 prompts, and AVX2 rounding of Q8_0 activations. Qwen3 0.6B Q8_0, 2026-12-27: prompt 83 to 319 tok/s with AVX-512 VNNI, 102 to 214 with AVX2 only (`docs/bench/llm.md`)
- [x] Block attention for prompts through `Gemm` with a vectorized softmax, 2026-12-27: an 828-token prompt on Qwen3 0.6B from about 200 to over 400 tok/s
- [x] AMX int8 tiles for prompts, 16 rows streamed at a time for replies, and thread-pool workers that spin 2 ms in `rml-chat`, 2026-12-27: Qwen3 0.6B against llama.cpp on AVX-512 with AMX: Q8_0 prompt 641 vs 451 tok/s, Q4_0 prompt 576 vs 495, Q4_0 reply 88 vs 84
- [ ] Q8_0 replies on AVX-512: 63 tok/s against llama.cpp's 74 on Qwen3 0.6B. Not worth repeating: a row kernel taking four blocks of one row at a time in 512-bit vectors was slower in L1, and its gain on the whole model (0 to 8%) did not hold up

## Phase 6 — Metal, MoE, speculative decoding, int8 KV, second architecture

- [x] MoE: top-k router, per-expert SwiGLU (Mixtral, Qwen3-MoE, OLMoE), golden-tested on toy configs
- [x] int8 KV cache: per-group (≤ 32 channels) f32 scales, 1.125 B/entry; 1.3x faster than f16 at 4096 tokens on x86; logits within 5% of f32 on the toy models; `rml-chat --kv i8` selects it
- [x] Speculative decoding: `SpeculativeSession` drafts k tokens, verifies them in one batched target pass, keeps each with min(1, p/q) and resamples rejects from max(0, p − q); greedy output matches the target token for token (tested on the toy models). `rml-chat --draft MODEL [--draft-tokens N]` uses it, refusing a draft whose tokenizer differs. On SmolLM2-360M-Instruct with the 135M model as draft, greedy replies are byte-identical to the 360M alone, but on the 4-core x86 container decoding is slower (12.7 tok/s alone, 8.3 with 3 drafted tokens at 50% acceptance): a batched pass over 4 tokens costs about two single steps here and the draft is only 2.7x smaller. A real speedup needs a memory-bound target (8B at Q4 on the Mac) and is unmeasured
- [ ] Metal backend (macOS only)
- [x] Second architecture family: Gemma 3 text models (GeGLU with tanh GELU, (1 + w) RMSNorm, sandwich norms, sqrt(hidden) embedding scale, query_pre_attn_scalar, interleaved sliding/global layers with a separate local RoPE base) from config.json or GGUF, golden-tested on a toy config; logit soft-capping (Gemma 2) is rejected as Unsupported. Real Gemma 3 weights, its tokenizer and its chat template are untested here (no Hugging Face access)

## Phase 7 — Breadth (CNN, RNN/LSTM, VAE, diffusion toy, RL toy)

- [x] CNN layers: `Unfold` (im2col, col2im backward), `Conv2d` as unfold + GEMM with stride and zero padding, `MaxPool2d`, `Flatten`; checked against a direct-loop convolution and by numerical gradients
- [x] CNN training example: `examples/cnn` trains a two-layer CNN and an MLP baseline on 12x12 glyphs at random positions; the CNN reaches 94.5% test accuracy with 2.1k parameters, the MLP 38% with 9.7k
- [x] RNN / LSTM layers: `RnnCell`, `LstmCell` (forget bias starts at 1) and the `Rnn` / `Lstm` layers that unroll them over [batch, time, features], carrying state across calls; checked against hand-written cells and by gradients through time
- [x] RNN versus LSTM example: `examples/rnn` trains both on the adding problem with 50 steps; the LSTM reaches a test MSE of 0.002 to 0.01 across seeds while the RNN stays at the 1/6 of predicting the mean
- [x] VAE: `examples/vae` trains an MLP VAE with a 2-D latent on 8x8 bars images (one row and one column lit, 64 images); reconstructions are 99.9 to 100% pixel-accurate, and decoding N(0, I) samples gives exactly valid images 20 to 50% of the time, reaching 50 to 60 of the 64
- [x] Diffusion toy: `examples/diffusion` trains a DDPM (linear betas over 100 steps, an MLP noise predictor on sinusoidal timestep features, warmup-cosine learning rate) on eight Gaussians on a ring; 74 to 81% of samples land within 3 sd of a mode across seeds (N(0, I): 5%), split 10 to 15% per mode
- [x] Diffusion U-Net: `examples/diffusion_unet` swaps the toy's MLP for a time-conditioned U-Net (12 x 12 to 6 x 6 to 3 x 3 with strided convolutions, nearest-neighbour upsampling back, residual blocks with a timestep projection, encoder activations concatenated into the decoder) on 12 x 12 images of six glyphs, next to the same network with zeros for its skips; after 40 epochs (seed 0, 110k parameters each) the U-Net's held-out noise MSE is 0.018 for t < 25 against 0.088 without skips (0.020 against 0.033 at higher noise), and 38% of its samples are exactly a glyph, five of the six kinds, against none. Tests check the upsampling and residual-block gradients numerically
- [x] Flow matching: `examples/flow_matching` regresses the straight-path velocity x1 - x0 with the same MLP on Fourier time features and samples by Euler steps from N(0, I) on the same ring; one step lands every sample near the centre, 4 steps put 41 to 48% within 3 sd of a mode and 32 steps 63 to 75%, split 9 to 15% per mode
- [x] GAN: `examples/gan` trains an MLP generator from 8-D noise against an MLP discriminator on the same ring with the non-saturating loss and Adam (beta1 0.5), snapshotting fixed eval noise every 500 steps; after 3000 steps 30 to 52% of samples land within 3 sd of a mode across seeds, all or nearly all modes covered but one taking up to 47% of them, the start of mode collapse that longer training makes worse
- [x] Vision Transformer: `examples/vit` cuts the 12x12 glyph images from `examples/cnn` into sixteen 3x3 patches, embeds them with a class token and learned position embeddings, and classifies with two non-causal Transformer blocks; 12000 images and 5 epochs reach 85 to 89% test accuracy with 27k parameters, below the CNN's 94% on 4000, and tests check that without position embeddings the output ignores patch order
- [x] Graph neural network: `examples/gnn` trains a two-layer GCN (A_hat = D^-1/2 (A + I) D^-1/2) on a 400-node stochastic block model whose node features are their class mean under heavy noise; with 10 labels per class it classifies 96 to 99% of the other nodes, against 64 to 72% for an MLP of the same width on the features alone
- [x] State-space model: `examples/ssm` trains a diagonal linear SSM (h_t = a h_{t-1} + u_t per channel, decays initialised over timescales of 1 to 1000 steps, an MLP encoder and readout) on the adding problem at 200 steps, four times the LSTM's length; it reaches a test MSE of 0.002 to 0.011 over seeds 0 to 2, against 1/6 for predicting the mean. A test checks the scan against its convolution view and the decay gradient against finite differences
- [x] Encoder-only transformer: `examples/encoder` pretrains a two-layer bidirectional encoder by masked-token prediction on palindromes with BERT's 80/10/10 corruption (mask, random token, keep), where the hidden token's mirror lies to the right for the first half of the sequence, next to the same network under a causal mask; over seeds 0 to 2 the encoder recovers 100% of masked tokens in both halves, while the causal model gets 100% of the second half and 11% of the first (chance 12.5%)
- [x] Fine-tuning: `examples/finetune` copies the masked-token encoder into a mean-pooled classifier for palindrome-or-not with 1024 labels; over seeds 0 to 2 fine-tuning every weight at lr 1e-3 reaches 94 to 100%, training the same network from scratch 64 to 86%, and a linear probe on the frozen encoder stays at chance (50 to 52%). With fewer labels the gain disappears: on seed 0 fine-tuning reaches 61% at 512 labels and 54% at 256
- [x] Preference optimization: `examples/dpo` trains a two-layer character GPT on Markov-chain digit strings as the reference, labels 4000 pairs of its own samples by the larger digit sum, and trains copies with the DPO loss at beta 0.1 and 1; over seeds 0 to 2 both raise the mean digit sum from 36 to 57 to 64 (of 72) and order 95 to 97% of held-out pairs by their implicit reward, but beta 0.1 drifts 11 to 19 nats of KL from the reference and beta 1 only 5 to 6. Tests check the sequence log-probability against step-by-step prefixes and the loss gradient numerically
- [x] Time series: `examples/time_series` forecasts a linear trend plus a 24-step cycle plus AR(1) noise 24 steps ahead from 20 test origins, with every choice made before the test window; over seeds 0 to 2 the naive forecast scores MASE 2.3 to 2.5 and the seasonal naive about 1, the autoregression on the seasonal difference is best one step ahead (error 0.38 to 0.48 to the seasonal naive's 0.78 to 0.90) because the noise persists, and Holt-Winters is best overall (MASE 0.61 to 0.71 against 0.67 to 0.78) and a period ahead, since seasonal differencing also differences the noise. Tests check Holt-Winters is exact on a noise-free trending cycle and the regression recovers an AR(2) process
- [x] Collaborative filtering: `examples/collaborative_filtering` predicts held-out ratings of a synthetic 400 x 250 matrix (rank-4 tastes plus user and item biases, 15% observed, noise 0.3); over seeds 0 to 3 the test RMSE falls from 1.20 to 1.33 for the global mean to 1.00 to 1.10 for ridge-shrunk biases, 0.74 to 0.81 for item-item kNN on the bias residuals and 0.35 to 0.36 for rank-4 matrix factorization by alternating least squares. At rank 16 the factorization holds 0.43 to 0.45 with lambda 2 but reaches 1.6 to 1.8 with lambda 1e-3 while fitting the training ratings to 0.11 to 0.13
- [x] Learning to rank: `examples/learning_to_rank` fits one linear scorer three ways on queries whose rare exact-match feature decides the top grade while a second feature orders the bulk; over seeds 0 to 3 LambdaRank (RankNet gradients scaled by |delta NDCG|) reaches a test NDCG@5 of 0.75 to 0.76 against 0.64 to 0.69 for least-squares regression and 0.61 to 0.66 for RankNet, by weighting the exact-match feature 1.3 to 1.5 times the bulk one, while RankNet orders the most pairs correctly (0.86 to 0.87 against 0.76 to 0.78). Tests check NDCG by hand and the RankNet gradient numerically
- [x] Two-tower retrieval: `examples/two_tower` trains user and item towers (two-layer MLPs to 16-d embeddings) with an in-batch softmax on clicks sampled from a hidden affinity plus item popularity, with and without the logQ correction (each in-batch logit minus its item's log click share); on held-out users (seed 0) logQ reaches a warm recall@10 of 27.7% against 7.7% uncorrected, 20.4% for popularity and 29.1% for the true logits, and on items never seen in training 46.2% against 9.0% for popularity (50.5% true). Seeds 1 to 3 agree. An IVF index over the item embeddings (32 lists, 8 probes) returns 79% to 95% of the exact top 10 while scoring 10% to 24% of items. Tests check the split and recall by hand
- [x] Online learning: `examples/online_learning` scores logistic learners prequentially (test, then train) on a 20-feature stream whose 5 informative weights are redrawn at step 10000 of 20000; on seed 0 a batch model fit on the first 1000 steps falls to 50.6% accuracy after the drift, SGD with step 0.5 / sqrt(t) matches the true model before it (log loss 0.360 against 0.354) but recovers slowly (58.2% accuracy in the next 1000 steps), a constant step 0.05 recovers fastest (76.0%) at a higher settled loss, and FTRL-proximal tracks in between while keeping 8 of 20 weights nonzero. Seeds 1 to 3 give the same orderings. Tests check an SGD and an FTRL step by hand and the batch Newton fit against the true weights
- [x] Causal inference: `examples/causal_inference` estimates an average treatment effect of 2 from observational samples (8000 units) where x0 raises both the treatment probability and the outcome, the latter through exp(x0); over 200 replicates (seed 0) the difference in means is 4.18, regression adjustment with a linear model per arm stays biased at 1.88, inverse propensity weighting with a logistic propensity is unbiased (2.00) with a spread of 0.110, and AIPW is unbiased with 0.084, next to 0.059 for a randomized trial of the same size. Seeds 1 to 3 agree. Tests check the linear and logistic fits, that regression and AIPW are exact on a linear noiseless outcome, and the estimator orderings
- [x] Multimodal models: `examples/multimodal` trains a CLIP-style image encoder (a small CNN) and caption encoder (summed word embeddings through an MLP) with a symmetric contrastive loss on 12x12 glyph images captioned by shape, size and quadrant. Eight of the 32 combinations never appear in training. Labelling each test image by its nearest caption, CLIP is right on 95-97% of seen combinations and 34-36% of held-out ones over seeds 0-3 (chance 3%), while a classifier on the same CNN matches it on seen combinations and cannot name the others. An MLP image encoder reaches only 9% held out, and temperature 0.2 falls to chance. Tests check the concept split, captions, image placement and the zero-shot comparison
- [x] Distillation: `examples/distillation` trains a teacher MLP (72714 parameters) on 20000 noisy labels and a student with 442 parameters on a 1000-example transfer set. Over seeds 0-3, distilling at T = 4 (alpha 0.9) lifts the student from 62-70% to 67-73% test accuracy, within 2 points of the same student on all 20000 labels, and cuts its test cross-entropy from 0.95-1.19 to 0.73-0.92 nats. Temperatures 1 to 8 agree within a point because the noisy labels already make the teacher soft. Tests check label sampling against the true distribution and that the distilled student beats hard labels
- [x] Monitoring and drift: `examples/drift` fits a logistic model on a reference window and watches 60 daily batches with feature PSI, two-sample KS (Bonferroni at 1%), score PSI and accuracy on labels that arrive a week late. Over seeds 0-3 the no-drift stream raises one KS alarm in 60 days on two seeds and nothing else. A covariate shift of 0.03 sigma a day from day 20 trips KS on days 22-24 and both PSI monitors on days 28-32, while accuracy rises and never alarms; a concept change on day 30 leaves every input monitor silent and trips accuracy on day 37, the day its labels land. Tests check PSI and KS on known inputs, the KS critical value, and which detectors fire in each scenario
- [x] Distributed training: `examples/distributed` runs data-parallel SGD over worker replicas on threads, averaging gradients with a ring all-reduce (reduce-scatter, then all-gather). Over seeds 0-3, splitting a 256-example batch over 1-8 workers trains the same model while each worker sends 2(K-1)/K of the 1348 parameters a step. At 32 examples per worker, a fixed learning rate loses 4, 9 and 18 points of test accuracy at K = 4, 16 and 64; scaling it with K after a one-epoch warmup keeps 92-95%. Local SGD averaging every 4 steps matches synchronous training on a quarter of the traffic. Tests cover a numerical gradient check, the all-reduce against the mean over worker counts and uneven sizes (also under tsan), batch-split equivalence and local SGD
- [x] Model serving: `examples/serving` simulates a server in virtual time. For one-shot requests with Poisson arrivals, dynamic batching (up to 32 requests, optionally waiting up to 5 ms for a batch to fill) cuts p99 latency at 450 requests/s from 73 ms to 4 ms, holds p99 under 9 ms at 2000/s where the unbatched server is overloaded (p50 16 s), and caps at about 6150/s with full batches. For generation, static batching that waits for a batch to finish tops out near 260 tokens/s and is overloaded at 5 requests/s, while continuous batching that refills free slots every decode step serves about 790 tokens/s at 8 requests/s with a p50 of 1.6 s. Tests cover quantiles, the Poisson gap, hand-computed one-shot schedules, batching capacity, a single generation request, static against continuous batching, and geometric lengths
- [x] Retrieval-augmented generation: `examples/rag` gives 64 entities one fact each in a knowledge base, retrieves the top 3 passages by cosine similarity for a noisy question embedding (recall@3 99.7%), and trains a two-layer causal reader on passages with fresh random values so it has to read rather than memorise; over seeds 0 to 3 the reader answers about 99% of questions on trained facts, held-out entities and facts edited after training, while the same network trained closed-book scores 100% on trained facts, 0 to 14% on held-out entities (chance 6.25%) and 0% on edited facts, giving the stale value every time
- [x] RL toy: `examples/rl` solves cliff walking with value iteration, Q-learning and SARSA; Q-learning learns the optimal 13-step path along the cliff edge, SARSA the safer 17-step path along the top, and while exploring SARSA averages about -24 per episode to Q-learning's -73

## Python front ends (PyTorch, JAX, TensorFlow lowered to rml)

Models defined in a Python framework are exported offline by `tools/rml_export/` to the
graph format in [`docs/graph_ir.md`](graph_ir.md) and run by `rml/graph` with no Python.
Inference only.

- [x] 1. docs: `docs/graph_ir.md` + this section
- [x] 2. graph: IR structs, loader, validation + tests
- [x] 3. graph: shape inference + executor + elementwise / reduction / matmul / shape op tests
- [x] 4. graph: conv / pool / gather / norm / sdpa ops + tests
- [x] 5. tools: `common.py` + `from_torch.py` + torch zoo + fixtures + `golden_test`
- [x] 6. tools: `from_jax.py` + fixtures
- [x] 7. tools: `from_tf.py` + fixtures
- [x] 8. examples: `rml-graph-run` + `executor_benchmark`
- [x] 9. bench: `bench_frameworks.py` + first results in `docs/bench/frameworks.md`

First results (Linux x86_64 container, 4 vCPUs): rml beats every framework only on the
batch-1 CNN (1.6–3.5× on one thread). It is 2–20× slower wherever GEMM dominates. Only
GEMM is threaded, and the JAX / TF graphs arrive with layer norm, softmax and GELU
decomposed. Not run here: Apple Silicon numbers (NEON / Accelerate), which need the Mac.
Follow-ups are listed in `docs/bench/frameworks.md`: faster GEMM and matvec, threaded
elementwise kernels with planned buffers, and export-time fusion.

## Every neural model from PyTorch, JAX and TensorFlow, fast on CPU

Extends the Python front ends to every neural model on https://rayaq.ca/ml-models.
The IR is layered in the MLIR style. Frameworks hand over StableHLO through their own
production exporters, which is what an MLIR pipeline consumes. `tools/` lowers it to
rml-graph. Inside rml, rml-graph lowers to a kernel-level plan that runs fused, threaded
kernels. The direct per-framework exporters stay as a second route, and the two are
checked against each other.
Each model is defined in all three frameworks (`tools/rml_export/zoo`), exported, checked
against the framework, and benchmarked on CPU. Inference only. Classical ML and
KV-cache decoding stay out. Sampling loops stay outside the graph: the exported network
is one step, and noise is an input.

- [x] graph: nodes with several outputs
- [x] graph: `sin`, `cos`, `top_k`
- [x] tools: models with several inputs; golden_test discovers its fixtures
- [x] zoo: `vit`, `encoder`, `tiny_gpt`
- [x] zoo: `rnn`, `lstm`, `ssm` (JAX `scan`, torch RNN modules unrolled)
- [x] zoo: `autoencoder`, `vae`, `gan_generator`
- [x] zoo: `diffusion_mlp`, `unet` (nearest upsampling)
- [x] zoo: `gcn`, `two_tower`, `clip`
- [x] zoo: `moe` (`top_k` routing)
- [x] tools: StableHLO route: `from_stablehlo.py` lowers StableHLO (from torch-mlir, `jax.export`, TF's XLA StableHLO stage) to rml-graph for all 19 models from all three frameworks; `stablehlo_<framework>_<model>` fixtures sit beside the direct ones and all twelve results per model must agree
- [x] graph: kernel-level IR below rml-graph: fused elementwise programs over row tiles, threaded; `rml-graph-run --profile` lists each step (`--no-fusion` turns it off)
- [x] fast CPU: packed SIMD GEMM (AVX-512 and AVX2/FMA, runtime dispatch) with an M = 1 path, checked against `GemmRef`: 113 GFLOP/s on one core and 376 on four for 1024³, up from 16.5 and 60
- [x] fast CPU: threaded, vectorized elementwise / softmax / norm / reduction kernels (`rml/graph/kernels`), used by the executor: PyTorch's batch-8 transformer block went from 23 ms to 6.7 ms on 4 threads
- [x] fast CPU: no per-op allocation (buffers reused through a BufferPool across runs) and fused elementwise chains (`rml/graph/fusion`, the kernel-level layer below rml-graph)
- [x] tools: export passes that drop explicit broadcasts, shrink constants folded from broadcasts, and fuse `sum / N` into `reduce_mean` and the decomposed softmax into `softmax`
- [x] fast CPU: export-time fusion of decomposed layer norm and GELU (`fuse_layer_norm`, `fuse_gelu` in `tools/rml_export/passes.py`)
- [x] bench: all 19 models re-run (684 cells), `docs/bench/frameworks.md` rewritten: rml leads at batch 1 and roughly ties PyTorch on the big transformer cells, and trails jax.jit by about 2× at batch 8 and 64
- [x] fast CPU: constant matmul weights packed once at compile time (torch_lstm_b64 49 to 35 ms on 4 threads); fusion groups take independent members, several outputs, leading-1 reshapes and row-strided slice views, so an LSTM step's gates and cell update run as two fused steps (torch/jax/tf lstm_b64 about 39 to 26 ms)
- [x] fast CPU: GEMM column chunks balanced across threads (torch_rnn_b64 about 15 to 8.5 ms on 4 threads); folding the recurrence adds into the step GEMM gave no gain and was dropped (see `docs/kernels.md`)
- [x] fast CPU: coalesced, blocked, threaded strided copy (unet b64 upsample reshape 8 to 1.7 ms) and conv bias adds folded into conv2d (tf/jax unet_b64 about 46 to 37 ms on 4 threads)
- [x] bench: rml cells re-run on the current runtime (`--redo-rml`): rml leads the best framework mode on average at every batch (1 / 8 / 64) and thread count (1 / 4), 1.08–1.55× geometric mean, and wins 80 of 114 cells; still behind on lstm (0.76×), unet (0.79×), ssm, cnn, rnn and gcn
- [x] tools: `hoist_step_projections` turns the per-step input projections `x[:, t] @ W` that JAX and TensorFlow leave inside an unrolled RNN or LSTM into one product sliced per step, as PyTorch's export already has (lstm_b64 128 to 65 matmuls). Interleaved A/B on 4 threads in the Linux container: jax/tf lstm_b64 about 1.15–1.2× faster, jax rnn_b64 1.36×, the batch-1 and batch-8 cells within noise or slightly faster
- [x] graph: `Im2ColPositions` copies and zero-fills each output-row segment with plain loops (cloned for AVX-512 / AVX2) instead of `std::copy` / `std::fill`. The segments are one output row (16–32 floats), so the libc call per segment cost more than the copy, and im2col took as long as the convolution's GEMM. im2col is now about 2.3× faster on the unet shapes. Interleaved A/B in the Linux container: unet_b64 about 1.25–1.5× faster on 4 threads (100–125 ms to 77 ms, all three frameworks) and 1.4× on 1 thread, unet_b8 1.3×, cnn_b64 1.3×. This host runs about 40% slower today than when `docs/bench/frameworks.md` was measured, so only A/B ratios are recorded here.
- [x] bench: full same-day re-run of every framework and rml cell (2026-11-03). The earlier summary mixed fresh rml cells with older framework cells, some pathological (torch.compile unet at 4 threads 152 ms then, 0.75 ms now), and overstated rml. Against the best framework rml is now 0.96× overall (46 of 114 cells): 1.16× at 1 thread for batches 1 and 8, 0.93× at 1/64, 0.85–0.87× at 4 threads. Ahead of JAX and TensorFlow in every row; behind PyTorch at 1/64 and at 4 threads. Worst models: unet 0.48×, gcn 0.6×, lstm 0.64×, ssm 0.69×, cnn 0.75×, rnn 0.78×
- [x] fast CPU: stride-1 k x k convolutions with at least 8 channels run as shifted products of the padded image (`ShiftedConv2d` in `rml/graph/ops.cc`): one GEMM per tap, the strided filter view against the padded image read in place, with filter groups of at most 32 rows so Gemm streams B instead of packing it. No patch matrix is built. im2col (still used for strided, few-channel and narrow convs) no longer divides per row. Interleaved A/B against 13234ae: unet_b64 1.2–1.4x faster at 4 threads and 1.3x at 1 (torch, jax, tf), unet_b8 1.3–1.4x, cnn_b64 about 1.15–1.2x, unet_b1 level at 4 threads and 1.3x at 1. The C >= 8 gate came from an A/B: with C = 1 (cnn's first conv) each tap is a rank-1 update and im2col is faster. Tried and dropped: packing B for the blocked GEMM through an im2col callback, 20–30% slower than plain im2col plus GEMM
- [x] fast CPU: f32 `concat` in the graph runtime copies contiguous blocks (`ConcatBlocks` in `rml/graph/ops.cc`): viewed as [outer, dim(axis) x inner], each part adds one block per outer index, split across the pool above 64K floats. Other dtypes keep core `Concat`, which stays the reference; `ConcatBlocksMatchesCoreConcat` checks every axis, a transposed input and the threaded size exactly. Interleaved A/B (3 rounds, 4 threads) against b5c2fb9: torch_unet_b64 1.15x faster, tf_unet_b64 1.08x, torch_unet_b8 1.08x.
- [x] fast CPU: batched `MatMul` splits by batch whenever there are at least 4 products per thread, not only for products under 4M multiply-adds; each product then runs whole on one thread instead of each being a thinly parallel GEMM. gcn (64 x [256 x 256] adjacency times [256 x 64] and [256 x 128] features) is the case. `ManyLargeBatchesWithSharedLeftMatchReference` covers the path. Interleaved A/B (3 rounds, 4 threads): torch_gcn_b64 and tf_gcn_b64 1.95x faster (10.8 to 5.5 ms; PyTorch eager 4.2 ms), gcn_b8 and vit_b64 level.
- [x] fast CPU: the few-row GEMM paths (`GemvRows`, `SmallM`; at most 32 rows, B streamed in place) split across threads from 64K multiply-adds per task instead of 1M. They are bound by reading B, and each core's cache adds bandwidth, so a 1 x 256 x 1024 LSTM step now uses every thread. Thresholds tried at 4 threads: 2^15 level with 2^16, 2^17 loses lstm_b1 by 0.74x. Interleaved A/B against the previous commit (3 rounds, 4 threads): torch_lstm_b1 1.74x faster (1.56 to 0.89 ms; PyTorch eager 0.75), lstm_b8 1.41x, mlp_b1 1.6x, vae_b8 1.33x, rnn_b8 1.1x, tiny_gpt_b1 1.08x; transformer_block, vit, encoder, clip, moe, ssm and gcn at b1/b8 within 0.93–1.06x (noise).
- [x] fast CPU: matmul nodes that read the same constant weight share one packed copy (`PackedWeights`, filled per executor in `CompileOp`). Each of an unrolled LSTM's 64 recurrent steps used to pack its own copy of the 256 x 1024 W_hh, so every step streamed a different 1 MB copy (64 MB in all) instead of one copy kept in L2; a 64 x 256 x 1024 step took about 340 us in the graph against 235 us in `gemm_benchmark`, and now matches it. Interleaved A/B against the previous commit (3 rounds): lstm_b64 at 4 threads torch 1.20x (12.2 to 10.1 ms), tf 1.28x, jax 1.20x; at 1 thread torch 1.25x (38.9 to 31.2 ms), tf 1.25x; rnn_b64 1.05x (4 threads) and 1.11x (1 thread); lstm_b8, rnn_b8 and mlp_b64 within noise or faster.
- [x] fast CPU: shifted stride-1 convolutions read their filters tap-major ([k*k][O][C], `TapMajorFilters` in `rml/graph/ops.cc`), laid out once when the graph loads for constant filters. With the filters' own [O][C][k][k] layout each tap's GEMM read A with a stride of k*k floats, so a tile's A rows no longer fit in L1 beside the shifted image; a per-call repack won on toy convs (64->64 on 16x16 1.24x) but cost unet_b8 at 4 threads 0.90x, so the repack moved to compile time. Interleaved A/B (9 rounds, 4 threads): torch_unet_b8 1.16x (3.10 to 2.68 ms), unet_b64 1.00-1.02x, cnn_b64 within noise (its convs take other paths); 1 thread: unet_b8 1.08x, unet_b1 1.05x. Tried and dropped the same day: folding a constant row bias into matmul (beta=1 slowed the few-row GEMM paths and the fold broke elementwise fusion groups; lstm_b64 0.74x).
- [x] fast CPU: the f32 block concat splits across the pool only from 1 MB (256K floats), up from 256 KB. ssm_b1 ends in one 64K-float concat of 256 tiny blocks after a serial chain of 510 small ops; by then the workers had gone to sleep, and waking them cost more than the copy (concat 0.116 ms at 4 threads against 0.024 ms at 1). Interleaved A/B at 4 threads (9 rounds): torch_ssm_b1 1.14x (0.580 to 0.508 ms), jax_ssm_b1 1.07x, ssm_b8 and unet_b8 1.02x, unet_b1 1.00x (15 rounds). Plain benchmarks at b1 show ssm was the only small graph slower on 4 threads than on 1; gcn, mlp and lstm at b1 already gain from threads (the `--profile` timings overstate per-node cost at 4 threads).
- [x] fast CPU: graph reshapes return a strided view whenever the dimensions being split or merged sit together in memory (`ViewStrides` / `Tensor::TryView`), instead of copying every non-contiguous input. The attention models split each q/k/v column slice of the fused qkv projection into heads with `reshape [B,S,H,D]`; those were three full copies per block (vit_b64 spent 5.2 ms of 51 in reshape at 4 threads). `Tensor::Reshape` still returns a contiguous tensor for core callers. A/B at 4 threads (9 rounds): torch_vit_b64 1.13x, torch_tiny_gpt_b64 1.14x, jax_vit_b64 1.12x, tf_transformer_block_b64 1.13x, torch_vit_b1 1.00x; all 114 b64 graphs still match their goldens (max error 3.6e-6).
- [x] fast CPU: elementwise fusion groups span reshapes that keep the rows (same element count and last dimension), since the fused kernel only walks rows of the last dimension. Each transformer MLP's `add(bias) -> reshape [B,S,D] -> gelu` and each residual `add -> reshape -> add` now run as one pass instead of two or three; operand layouts are taken against each node's own output shape. GELU itself (polynomial erf, already vectorized) is most of what is left in those groups. A/B at 4 threads (9 rounds, two days): torch_vit_b64 1.01-1.08x, tf_transformer_block_b64 1.03x, torch_encoder_b64 1.02x, jax_vit_b64 0.98-1.02x, torch_unet_b8 and torch_lstm_b64 0.98-0.99x (unchanged graphs, noise); all 342 b1/b8/b64 graphs match their goldens (max error 4e-6).
- [x] fast CPU: a binary op with a per-channel operand ([N, C, H, W] with [N, C, 1, 1], such as unet's time-embedding add) runs on the fast row kernel, viewing the output as [N C, H W] with one operand value per row (`ColumnSplit` / `SplitLayout` in `rml/graph/ops.cc`); it used to take the generic strided broadcast loop at about 9 GB/s (1.8 ms of unet_b64's 25 ms at 4 threads). Fusion groups still need the last-dimension layouts. A/B at 4 threads (9 rounds): torch_unet_b8 1.19x, torch_unet_b64 1.13x, jax_unet_b64 1.11x, tf_unet_b64 1.04x; all 342 graphs match their goldens. Per-conv timings of unet_b64 for the next steps (4 threads, GEMM peak about 420 GFLOP/s here): the stride-2 conv runs at 165 GFLOP/s and the 3-channel input conv at 147, against 316-371 for the shifted stride-1 convs.
- [ ] fast CPU: keep small ops on the calling thread; rml on 4 threads is slower than on 1 in 32 of 171 cells, almost all sub-millisecond batch-1 cells
- [x] bench: time the StableHLO route against the direct one (the "Direct and StableHLO routes" table in `docs/bench/frameworks.md`)
- [x] bench: full re-sweep of every framework and rml cell on 2026-12-22 (new host, 2.1 GHz). Against the best framework per cell rml wins 66 of 114 cells, geometric mean 1.09 (was 46 and 0.96 on 2026-11-03); at or ahead on average in every batch/thread row except batch 64 on 4 threads (0.91, behind PyTorch). Trailing: gcn 0.71, unet 0.74, lstm 0.78, ssm 0.82. StableHLO outliers: ssm from JAX (306 ms against 10 ms) and unet from PyTorch / TensorFlow. Tried and dropped the same day: shifted (per-tap GEMM) convolutions for stride 2 through stride-phase images (conv12 0.98–1.11x, unet 0.96–1.06x, noise) and handing constant filters to the fused conv2d+add step (unet 0.96–1.03x).
- [x] fast CPU: GEMM packs A with a 16 x 16 AVX-512 transpose per 12-row panel (`PackPanelAvx512` in `rml/linalg/gemm.cc`) instead of element by element. With a B of only 64-128 columns, as in gcn's batched 256 x 256 products, the scalar pack was a large share of the product. Interleaved A/B: torch_gcn_b64 1.09x at 4 threads (5.22 to 4.79 ms) and 1.10x at 1 thread, gcn_b8 1.15x, ssm_b64 1.07x, rnn_b64 1.07x, mlp_b64 1.04x, vit_b64 1.03x, transformer_block_b64 1.02x, cnn_b64 1.02x; lstm_b64 1.00x (its 256 x 1024 products spend little on A) and unet_b64 0.98x at 11 rounds (its convolutions mostly take the unpacked few-row path; noise).
- [x] example: `examples/tiny_net` defines x[2, 4] -> Dense(4, 8) -> ReLU -> Dense(8, 3) in PyTorch, JAX and TensorFlow (`tools/make_tiny_net.py`), lowers each to rml-graph and runs it from C++ (`tiny-net`, `tiny_net_test`); non-zero dyadic dummy weights make the output exact, so the tests compare bit for bit, fused and unfused
- [x] example: `examples/tiny_models` defines a CNN (conv 3x3 -> ReLU -> max pool -> dense), an LSTM (12 steps, then a dense head) and a pre-norm causal transformer block in PyTorch, JAX and TensorFlow (`tools/make_tiny_models.py`), lowers all nine to rml-graph and runs them from C++ (`tiny-models`, `tiny_models_test`). The non-zero dummy values keep every op exact in f32: gate pre-activations are 0 or saturated, layer-norm rows have variance 1 or 4, and attention is one-hot. So the outputs are compared bit for bit, fused and unfused, and they match. Finding: `torch.nn.LayerNorm`'s one-pass CPU kernel rounds the variance by an ulp once a row's mean exceeds about 1/6, so the PyTorch block uses a two-pass layer norm
- [x] fast CPU: the AVX-512 GEMM kernel stores its tiles with two masked vectors per row (`StoreTileAvx512`) instead of baseline 4-wide loops. A small gain: gcn_b64 1.04x and lstm_b64 1.02x at 1 thread, both 1.02x at 4 threads (13 rounds), rnn_b64 0.98x (noise).
- [x] fast CPU: max pooling with stride 1 or 2 runs a masked AVX-512 row kernel (`MaxPoolRowAvx512` in `rml/graph/kernels.cc`); other pooling loops over window taps outside and the output row inside. Reducing one window at a time branched on the data: all-zero inputs (the runner's default) hid it, but on real inputs pooling was over half of cnn. The CNN's rows are 14 and 7 outputs, shorter than a vector, so a plain vectorized loop fell to its scalar tail (1.2x); masks gave the rest. Interleaved A/B on the golden inputs: torch_cnn_b64 2.07x at 4 threads (2.41 to 1.16 ms) and 2.19x at 1 thread, cnn_b8 2.84x and 2.46x, jax_cnn_b64 1.74x, cnn_b1 1.99x at 1 thread. A/B runs now use `--inputs` with the golden file.
- [x] fast CPU: `gather` runs in parallel, with the bounds check and the single-float case as vectorized kernels (`Gather`, `IndicesInRange` in `rml/graph/kernels.cc`); it was one thread, one element and one check at a time. PyTorch's StableHLO unet upsamples with a gather of 4M single floats (16.7 to 1.1 ms). Interleaved A/B at 4 threads: stablehlo_torch_unet_b64 2.03x (38.9 to 19.2 ms, now level with the direct export), stablehlo_tf_unet_b64 1.07x.
- [x] tools: `flatten_slice_concats` traces concats of slices of concats back to the original values, so a JAX scan that stores each step with dynamic_update_slice exports as one concat of the steps. Before, each of ssm's 256 steps copied the whole 16 MB stacked output. stablehlo_jax_ssm_b64 at 4 threads: 250 to 7.6 ms per run, level with the direct export. Only the StableHLO graphs of the JAX ssm change.
- [x] fast CPU: the packed GEMM prefetches each tile of C before computing it (its lines are usually out of cache and stalled the store), and the AVX-512 kernel has a version per edge size (`Avx512Kernel::Tile<R, V>`), so 64 rows cost 5 1/3 tiles instead of 6. The bare 12 x 32 kernel runs at about 190 GFLOP/s on this host, so the driver was the loss. `gemm_benchmark` packed-B 64 x 256 x 1024: 151 to 167 GFLOP/s at 1 thread, 517 to 576 at 4; 64 x 256 x 256 at 1 thread 132 to 163. Interleaved A/B at 4 threads: mlp_b64 1.11x, transformer_block_b64 1.06x, rnn_b64 1.03x, gcn / ssm / vit / moe_b64 1.02x, lstm_b64 1.01x, unet_b64 0.99x (its convolutions take other paths); 1 thread: lstm_b64 and vit_b64 1.05x. Checked and dropped: aligning the packed panels to 64 bytes makes no difference.
- [x] fast CPU: one convolution path instead of two. Filters are packed once at load time (`linalg::PackedA`), and each panel of patches is copied from the padded image straight into the micro-kernel's layout (`PackPatches`) and multiplied at once (`GemmPanel`). It replaces both im2col + GEMM and the per-tap shifted products, which ran on the slower few-row kernel, and small convolutions no longer wake the pool. JAX and TensorFlow convs with a folded bias now get packed filters too. Interleaved A/B at 4 threads: torch / jax / tf unet_b64 1.15x / 1.14x / 1.12x, unet_b8 1.13x, unet_b1 1.63x, cnn_b64 1.12x, cnn_b8 1.08x, cnn_b1 1.25x; 1 thread 1.16-1.28x. Left: packing is about 24% of the 96 -> 32 conv (only 32 filters share each panel), which a kernel that reads the patches in place would save; a 1x1 conv to 3 channels alone is slower (0.32 to 0.56 ms at 1 thread).
- [x] fast CPU: products against an already packed weight use the packed kernel from 12 rows (was 33), few-row products thread at the finer grain there too, and a short row remainder is shared with the previous tile (16 rows as 8 + 8). It matters once the batch is split (next entry); at 8 rows the streaming path stayed faster on threads (mlp_b8 0.03 against 0.05 ms).
- [x] fast CPU: the executor splits the batch instead of each op when it can prove the examples independent (`rml/graph/batch_split.h`): one fork and join per run, and each part's activations stay in one core's cache. One part per thread, halved while a node's mean output is over 512 KB per part; no split below about 1M multiply-adds per part, counting products that leave a part under 6 rows at an eighth (each part would read the whole weight: mlp_b8 lost 1.5x). Interleaved A/B at 4 threads, best of runs: batch 64 rnn 2.1x, ssm 1.5x, cnn 1.37x, vit 1.27x, two_tower 1.5x, moe 1.19x, unet 1.17x, transformer_block 1.2x, tiny_gpt and encoder 1.15x, lstm 1.2-1.4x; batch 8 gcn 2.1x, cnn 2.0x, vit 1.6x, rnn 1.5x, transformer_block / encoder / tiny_gpt 1.3x. One thread: unet and transformer_block_b64 1.1x from the smaller parts. All 342 goldens match; tsan, asan and ubsan pass. Tried and dropped: transparent huge pages (at most 1.02x).
- [x] fast CPU: stride-1 convolutions on AVX-512 read their patches in place through an offset table (`linalg::GemmScatteredPanel`) instead of packing them. Interleaved A/B: unet_b64 1.28x and cnn_b64 1.2x at 4 threads, unet b1 / b8 1.12-1.17x, cnn_b8 1.17x at 1 thread. Tried and dropped: depth slices of 96 to 288 taps (no difference from 256).
- [x] fast CPU: Winograd F(4x4, 3x3) for stride-1 3x3 convolutions with 16+ channels on both sides (`rml/graph/winograd.h`), with the transforms in AVX-512 registers and panels that take tiles across images; other CPUs use the portable transforms. Single convolutions 2.4x (96→32, 32x32) and 2.5x (64→64, 16x16) at 1 thread; interleaved A/B unet_b64 1.7x, unet_b8 1.6x, unet_b1 1.6x at 1 thread and 1.1x at 4, cnn_b64 1.1x. Accuracy: about 4x the rounding error of a direct float32 sum (relative RMS 2e-6); the worst golden error over 342 graphs is unchanged at 4e-6. Loops inside a split batch now size their work by `ThreadPool::available_threads`.
- [x] fast CPU: few-row products read packed weights from a single row on AVX-512, with A in place and tiles spanning 1, 2 or 4 panels, and prefetch the weights from L2; unpacked products of at most 128 columns copy neither side. One core, k = 256, n = 1024: 4 rows 68 to 131 GFLOP/s, 24 rows 127 to 165. Interleaved A/B at batch 1 and 4 threads: autoencoder 2.3x, vae 2.4x, mlp and gan_generator 1.7x, lstm 1.13x; gcn_b64 1.03x. On one thread autoencoder_b1 and vae_b1 lose about 10% (weights beyond L2 stream faster row by row). AVX-512 sigmoid, tanh, erf, silu and gelu without a divide: lstm gates 1.18x.
- [x] fast CPU: unrolled recurrences fuse whole. Slices, squeezes and unsqueezes are hoisted to just after their input (`HoistViews`), so an SSM's 510 add and mul nodes form one fused program with recycled tile buffers, and a concat right after a group is written in place instead of copied. Interleaved A/B: ssm b1 2.1x at 1 and 4 threads, b8 1.3x / 1.85x, b64 1.14x / 1.3x. ssm now leads PyTorch at every batch and thread count measured (1.2-1.7x). Tried and dropped: sizing batch parts by the size-weighted mean output (ssm_b64 got slower with smaller parts, nothing else gained).
- [x] fast CPU: the AVX-512 tiles that read A or the convolution patches in place no longer mask full-width loads; GCC reloaded the masks at every step on a port the FMAs need. Interleaved A/B: gcn 1.09-1.14x, lstm and rnn 1.05-1.09x at 1 thread.
- [x] fast CPU: a product by a packed weight makes the adds that follow it (a bias, a recurrent cell's other summand) while storing its result, and a tile loop can sum several products. A whole-sequence projection larger than L2 that a recurrence reads step by step is computed inside the steps instead of stored. In its own file, `rml/graph/matmul_fusion`. Interleaved A/B: lstm 1.09x at b1 and b8 and 1.17x at b64 on 1 thread, rnn 1.08-1.12x; about 1.1x at 4 threads. gcn and rnn now lead PyTorch at every batch and thread count duelled; lstm still trails at b8 (0.96 on 1 thread, 0.78 on 4) and b64 on 1 thread (0.92).
- [x] fast CPU: recurrent steps run as cells (`rml/graph/cell_fusion`): the gate product and the elementwise group it feeds share one loop over hidden units, pinned to threads (`ThreadPool::ParallelForPinned`), so only the state crosses cores; a lone activation after a product joins the same way. The batch is no longer split when each part would mostly wait on reading whole weights (`SplittingPays`). A slice of a concat reads its part directly and dead nodes go (`rml/graph/simplify`): an LSTM that returns its last state no longer stacks all of them. In-place tiles accumulate several depth slices before one store, rows divide evenly over tiles (64 = 4 x 11 + 2 x 10), and AVX-512 exp, sigmoid and tanh use a 16-entry table and a cubic. Interleaved A/B against the previous commit, best runs: lstm b1 1.48x and b8 1.65x at 4 threads, 1.06x at 1 thread; autoencoder b1 1.3x and moe b1 1.2x at 4 threads; rnn b64 1.09x at 1 thread. Duels against PyTorch's best: lstm leads at b1, b8 and b64 on 4 threads and b1 and b8 on 1; b64 on 1 thread is within 5% (19.4 against 18.4 ms, best runs). Tried and dropped: prefetching the state at the start of a step, narrower unit ranges, smaller row blocks.
- [x] fast CPU: batch parts also shrink until a batched product's operands and result fit in a quarter of L2, so gcn's two layers find each example's adjacency matrix still in cache. Interleaved A/B on gcn: 1.05x at b8 and 1.02-1.04x at b64 on 1 thread, about 1.05x at b64 on 4. Duels of all 19 models against the best of PyTorch eager and compiled at b1, b8 and b64 on 1 and 4 threads, before this change: rml led in 110 of 114; behind were gcn b64 (0.94 / 0.96), lstm b64 on 1 thread (0.96) and one noisy moe b8 reading that a repeat put at 1.21. Tried and dropped (no gain or slower): 128-deep slices in in-place tiles, prefetching the next tile's rows of A, unrolling the packed tile loop by 4, packing narrow Bs whole or a panel at a time, smaller parts for every graph.
- [x] full framework sweep, 2026-12-24 (`docs/bench/frameworks.md`): against the best framework per cell rml wins 108 of 114 with a geometric mean of 1.75 (2026-12-22: 66, 1.09), and is ahead on average in every batch and thread row against each framework. Every model beats PyTorch on average; 102 of 114 PyTorch cells are ahead. The other 12 re-timed with interleaved runs: 9 ahead, 2 tied (lstm b8 and gcn b64 on 1 thread), 1 behind (lstm b64 on 1 thread, 0.95). Still behind JAX: ssm and rnn at batch 1. NEON paths and Apple Silicon timings were not run here.
- [x] fix: Clang builds of the graph runtime, broken by GCC-only pragmas and `target_clones` uses that Clang 18 rejects or miscompiles. Those functions compile for the baseline instruction set under Clang; GCC builds are unchanged. All tests pass here with Clang 18 on Linux; macOS still depends on CI, whose runs had been cancelled by each following push. Run `CC=clang bazel test --config=opt //...` before pushing kernel changes.
- [x] CI on `macos-15`: GitHub no longer offers `macos-14`, so its jobs were cancelled at start and the NEON paths written since had not been compiled or tested. Also fixed tanh(-0) on CPUs without AVX-512. `qemu-x86_64 -cpu Haswell` (apt `qemu-user`) runs a test binary on the AVX2 paths from an AVX-512 machine.
- [x] fast CPU: scans exported by JAX fuse like PyTorch's. A reshape that only adds or drops 1s moves out of the way like a squeeze (`HoistViews`), and steps stacked time first and transposed back are concatenated side by side instead (`StackSideBySide` in `rml/graph/simplify`), so the 511-step recurrence is one fused group that writes in place. Interleaved A/B on the JAX ssm graph: b1 2.1x on 1 thread and 2.0x on 4, b8 1.5x and 1.8x; rnn and lstm unchanged.
- [x] fast CPU: the executor reads the clock only when profiling and moves a value into the step that reads it last instead of copying it. ssm b1 1.07x on 1 thread and about 1.2x on 4 (interleaved A/B); others within noise. Interleaved duels against JAX: ssm b1 went from 0.44 to 0.67 on 1 thread and from 0.26 to 0.92 on 4 before this change; at b8 and b64 rml leads both ssm and rnn. rnn b1 is still behind (0.71 / 0.95). Kept: idle workers spin 50 us. 200 us makes ssm b1 about 1.2x faster on an idle machine but encoder and vit about 2x slower beside two busy processes.
- [x] benchmark docs, 2026-12-25: added interleaved ssm and rnn duels against JAX to the findings and kept the 2026-12-24 tables. A `--redo-rml` pass was discarded: it set rml times from a slower machine day against framework times from the day before (95 of 114 cells ahead of the best framework, mean 1.55, against 108 and 1.75), while the builds of both days run at the same speed interleaved. Re-time frameworks and rml in the same sweep. CI did not run on 6e49ee7: GitHub refused to start any job because of an account payment or spending limit. b630b46 passed on Linux and macOS opt and asan.
- [x] full local test run, 2026-12-25, in place of GitHub Actions (manual-only now, to cost nothing): all 129 tests pass with gcc opt, clang opt, fastbuild, ubsan, asan and tsan; every
  portable `rml/` test passes cross-compiled to aarch64 and as AVX2 (Haswell) under QEMU; real weights pass for SmolLM2-135M, TinyLlama-1.1B, Qwen3-0.6B and OLMoE-1B-7B. Fixed on the way: tsan
  now builds with `-O2`, since four training demos hit their time limits at `-O0`. Not run: Gemma 3 1B (gated download), and Apple Clang, Accelerate and Metal, which need the Mac

Cross-framework testing: every zoo model is checked at two levels.
- `//rml/graph:cross_framework_test` (C++, in `bazel test //...`, no Python) runs the
  committed PyTorch, JAX and TensorFlow exports, direct and through StableHLO, on
  identical inputs. All twelve results must agree within 1e-5.
- `tools/cross_framework_test.py` (unittest) runs the three frameworks live and lowers each
  to rml by both routes, then asserts nine-way agreement (three framework outputs, six rml
  runs). It covers nine input cases per model
  (several batch sizes, inputs scaled by 4 and 10, all zeros, extreme token ids), rml
  determinism across runs and thread counts, and unsupported-op errors. The total is 180
  tests with `RML_CROSS_BENCH=1`.
- The suite found one real framework difference: `torch.topk` on CPU breaks ties
  differently from JAX, TensorFlow and rml. It is recorded in `KNOWN_DIVERGENCE`.

| Site page | Zoo model |
|---|---|
| neurons-and-layers, activation-functions | `mlp` |
| cnns | `cnn` |
| transformer, attention, layernorm-and-residuals | `transformer_block`, `layernorm_gelu` |
| vision-transformer | `vit` |
| encoder-only, embeddings, positional-encoding | `encoder` |
| decoder-only-llm, autoregressive-models | `tiny_gpt` |
| rnns-and-lstms | `rnn`, `lstm` |
| state-space-models | `ssm` |
| autoencoders | `autoencoder` |
| variational-autoencoders | `vae` |
| gans | `gan_generator` |
| diffusion-models, flow-matching | `diffusion_mlp` |
| diffusion-unet | `unet` |
| graph-neural-networks | `gcn` |
| two-tower-models | `two_tower` |
| multimodal-models | `clip` |
| mixture-of-experts | `moe` |

CI on GitHub has failed before any job starts since Oct 17 (job logs return 404), so
these changes are verified only in the Linux container until the Actions account is
fixed.
- [x] Full re-sweep on 2026-12-28, after the JAX scan fusion and the week's kernel work: 104 of 114
  cells ahead of the best framework, geometric mean 1.69. The 13 cells behind PyTorch in the sweep
  were noise: alternating runs put rml ahead in 12 and level in one. Still behind compiled JAX on
  single-example rnn, ssm and lstm, by 0.02 to 0.08 ms

## Speed contest (postponed to July 2027)

Three experimental branches, `contest/agent-a`, `-b` and `-c`, try to make LLM inference faster. Their
own measurements claim 3.2x to 4.5x on a mixed workload; nobody has checked them on new prompts yet.
The owner moved judging and merging to after the parity goal. The branches stay as they are until then.

## Framework parity (goal: June 30, 2027)

The long-term goal is feature parity with PyTorch, TensorFlow and JAX on Linux x86-64. Matching
their speed or their GPU, TPU and other device support is not part of it. Scheduled runs
work on it.

Owner's decision, 2026-12-31: rml becomes one Python frontend over backends in several languages, first
C++ and [Blood](https://github.com/anomalyco/blood). [backends.md](backends.md) has the design and
a first test.

How progress is counted (chosen by the agent, open to change): a feature counts when it works from
Python on the C++ backend, and what works on the Blood backend is counted separately. Both aim at the
dates below. If time runs short, the feature list on C++ comes first.

Two passes, with the states defined in [AGENTS.md](../AGENTS.md):

- By February 28, 2027: a rough version of everything. The rough run, three days a week, aims
  for breadth.
- By June 30, 2027: everything done. The senior run, the other four days, makes rough
  code production quality, and from March 1 both runs do.

Done means: usable from the Python package on Linux, with the options and data types the framework
documents; results within a stated tolerance of the framework's, on fixtures from `tools/`; a
numerical gradient check where it is differentiable; and documented with an example.

- [x] Inventory: `tools/parity_inventory.py` lists every public name of the pinned framework
  versions, and `docs/parity.csv` gives each capability a state ([parity.md](parity.md))
- [ ] In progress, on branch `claude/determined-pasteur-daocpb`: tensor operations on every data
  type (`rml/core/elementwise.h`, `dispatch.h`). Finish and test it, check that f32 speed did not
  drop, and bring it to `main` before the next steps. These become the C++ backend's primitives.
- [ ] Contract: the schema of primitives, the C interface, and its C++ side. Prove it with about ten
  primitives of different kinds (add, exp, sum, matmul, a comparison, indexing, conv2d, sort, random,
  cholesky) on both C++ and Blood before adding more
- [ ] Frontend in `python/`: `rml.Tensor`, NumPy sharing, gradients of any order, vmap and jvp, written in
  Python over the primitives. Tests run once per backend. This replaces the earlier plan to put
  gradients behind a C++ registry; `rml/autograd` stays as the readable C++ version
- [ ] Blood backend in `backends/blood/`: pinned Blood version, one install command, its own CI job on
  Linux, and an entry in the README's dependency table in the same commit
- [ ] `docs/parity.csv`: a `blood` column with that backend's state, filled from which tests pass on it.
  Move features that already exist only in C++ behind Python
- [ ] Comparison page in `docs/bench/`: C++ and Blood on the same primitives, updated monthly

Owner's decision, 2026-12-29: a full rewrite or major design changes are fine if parity needs them.
APIs, module layout, `Tensor`, autograd and the graph format may all be replaced. Choose what makes
parity reachable over keeping what exists, write the reasons down first, and move in steps that
keep `main` building and passing, so that no run leaves it broken. The license rules and the ban on
ML dependencies stay.

## Concept coverage

Each page on https://rayaq.ca/ml-models maps to the module that implements it. Pages
marked "—" are prose-only on the site or belong to a later phase.

| Area | Page slug | Module |
|---|---|---|
| foundations | tensors-and-shapes | core |
| foundations | vectors-and-dot-products | core, linalg |
| foundations | matrix-multiplication | linalg (GEMM) |
| foundations | linear-algebra-toolkit | linalg (SVD, eigen) |
| foundations | matrix-decompositions | linalg (LU, QR, Cholesky, norms) |
| foundations | derivatives-and-gradients, chain-rule | autograd |
| foundations | probability-and-distributions, expectation-and-variance, bayes-rule, entropy-and-kl | random; classical (naive Bayes) |
| core-ml | loss-functions | losses |
| core-ml | regularization | optim (weight decay), nn (dropout) |
| core-ml | learning-paradigms, generalization, bias-variance, overfitting | examples |
| data-evaluation | data-splits, cross-validation, preprocessing, missing-data, class-imbalance | data |
| data-evaluation | classification-metrics, regression-metrics, calibration | metrics |
| data-evaluation | data-leakage, uncertainty | examples / docs |
| classical-ml | linear-regression, logistic-regression, nearest-neighbors, clustering, pca, decision-trees, random-forests, gradient-boosting, support-vector-machines | classical |
| neural-networks | neurons-and-layers, activation-functions, initialization, layernorm-and-residuals | nn |
| neural-networks | backpropagation, computation-graphs | autograd |
| neural-networks | optimizers, learning-rate-schedules, training-loop | optim |
| architectures | cnns, rnns-and-lstms, transformer, autoencoders, mixture-of-experts | nn, llm |
| architectures | vision-transformer, graph-neural-networks, state-space-models | examples (vit, gnn, ssm) |
| generative | autoregressive-models | llm |
| generative | variational-autoencoders, diffusion-models, flow-matching, gans | examples (vae, diffusion, flow_matching, gan) |
| generative | diffusion-unet | examples (diffusion_unet) |
| language-models | tokenization, embeddings, positional-encoding, attention, decoder-only-llm, decoding, kv-cache | llm |
| language-models | encoder-only, pretraining | examples (encoder) |
| language-models | fine-tuning, preference-optimization | examples (finetune, dpo) |
| retrieval | similarity-search, vector-indexes | retrieval |
| retrieval | retrieval-augmented-generation | examples (rag) |
| retrieval | collaborative-filtering | examples (collaborative_filtering) |
| retrieval | learning-to-rank | examples (learning_to_rank) |
| retrieval | two-tower-models | examples (two_tower) |
| training-systems | gpu-execution, mixed-precision | backend |
| training-systems | data-loading-and-batching | data |
| training-systems | gradient-accumulation | optim |
| training-systems | checkpointing | io |
| training-systems | profiling | profile |
| training-systems | distributed-training | examples (distributed) |
| inference | quantization | quant |
| inference | latency-and-throughput | profile |
| inference | reproducibility | random |
| inference | distillation | examples (distillation) |
| inference | monitoring-and-drift | examples (drift) |
| inference | model-serving | examples (serving) |
| specialized | reinforcement-learning | examples/rl |
| specialized | time-series | examples (time_series) |
| specialized | online-learning | examples (online_learning) |
| specialized | causal-inference | examples (causal_inference) |
| specialized | multimodal-models | examples (multimodal) |

## Deviations

- Development sessions run in a Linux x86_64 container. NEON, Accelerate and Metal code
  is verified locally on the Mac, not in the session that writes
  it. The container can download checkpoints from Hugging Face (`tools/download_model.py`),
  so the small real-weight goldens are generated and checked there.
- Build system is Bazel, not CMake (owner's request): clearer, hermetic, standard for
  Google-style C++. Layout follows Abseil (`rml/<module>/` with tests beside sources)
  instead of `include/` + `src/` + `tests/`, and files use `.h` / `.cc`.
- `MODULE.bazel.lock` is not committed: cloud sessions resolve modules through a GitHub
  mirror of the Bazel Central Registry, which would rewrite the lockfile.
- The char-GPT example takes about 10 s per training step at its default 10.7M-parameter
  size in the Linux container (portable GEMM), so the binary defaults to 200 steps and the
  test trains a tiny config. Faster GEMM arrives in Phase 5.
- Pre-tokenizer regexes are matched by hand-written code for the known patterns (GPT-2,
  Llama 3, Qwen2, digits) instead of a regex engine; an unknown `Split` regex is rejected.
- The `tokenizer.json` loader skips an NFC normalizer (Qwen2), which only changes text
  that is not already NFC, and treats Metaspace `prepend_scheme: first` like `always`
  (they differ only right after a special token).

## Example: check the milestone yourself

With the Qwen3 8B file from [models.md](models.md#example-will-this-model-fit-and-does-it-work) in
place, this runs the claim at the top of this page: an 8B model answers within the memory budget
at a usable speed. The first command also runs the golden-logit tests of any other checkpoint
found under `models/`.

```sh
bazel test --config=opt //rml/llm:real_model_test --nocache_test_results --test_env=RML_MODELS_DIR=$PWD/models
sed -n '/^## Phase 5/,/^## Phase 6/p' docs/progress.md > models/phase5.md
bazel run --config=opt //examples/ask_file:ask-file -- $PWD/models/gguf/Qwen3-8B-Q4_K_M.gguf \
    $PWD/models/phase5.md "Which items are still unchecked? /no_think"
```

## Next steps

1. Q8_0 replies on AVX-512 CPUs, and a timing on a real AVX2 desktop. A measured speculative-decoding
   speedup and Llama 3.1 8B against its golden. Optional, on the Mac: the Metal backend.
2. A Qwen1.5-MoE real-weight golden (OLMoE-1B-7B covers MoE routing on a real checkpoint).
   Its bf16 weights (about 29 GB) do not fit the cloud container's disk, so it needs the Mac.
3. Every concept page now has an implementation; new pages on rayaq.ca/ml-models get one as
   they appear.
