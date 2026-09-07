# GDN integration: correctness passes, inference gain unresolved

Measured September 6, 2026 local time on gfx1151 with ROCm 7.2.4. Correctness status: **TARGET PASS** for the tested Qwen3.5-4B model and ROCm backend. Performance status: **INCONCLUSIVE**. Keep the implementation as an unmerged research prototype; these results do not establish an inference speedup.

The corrected fusion replaces the actual RMS_NORM/SCALE q/k sequence with one kernel. It preserves FP32 reduction order, intermediate rounding, and scale arithmetic. Graph guards cover width, shared source, strides, consumers, output flags, parameters, and aliasing. A dedicated disable switch and test-visible launch log make engagement and fallback observable.

## Identities and environment

- Stock source: `7baf0a98c7ed0bd7c9f6fd3b7f8c3d8747c3889a`.
- Candidate source: `1f077564b03a161f1548c1051226b0a66266708e`, local branch `research/gdn-integration-map` in the separate provider worktree.
- Comparison probe: StrixLab commit `5c31303c0f3dcc2583a9ccb2b5c78500338a949a`; the same C++ source was compiled against each provider.
- Model: `Qwen_Qwen3.5-4B-Q4_K_M.gguf`, SHA-256 `13c16f426047e2de38cd075bdade4a7bcbc8c774384876f677740cda65f8a983`.
- Candidate HIP library SHA-256: `4f515f43d4ef8cac6ff748161d9f53fb211bd9bcf924cb32e6c6fafd685b4381`.
- Separate Release builds used GNU GCC/G++ 16.2.1, HIP Clang 22, `GGML_HIP=ON`, `GPU_TARGETS=gfx1151`, and `GGML_HIP_GRAPHS=ON`. Compiler paths, flags, and relevant CMake settings matched.
- Power profile and CPU governor were both `performance`. No clock settings were changed. Chassis, sustained TDP, and BIOS UMA split were not recorded; this is a same-machine comparison, not a cross-machine performance claim.
- Runtime library resolution selected each provider's own libraries and the established `/opt/rocm` installation. Eleven candidate library hashes and the model hash were rechecked after all runs and were unchanged.

The raw benchmark's embedded build revision remains the pre-commit configuration revision. Use the source revisions, frozen executable/library hashes, and manifests above to identify the candidate; do not infer candidate identity from that embedded string alone.

## Correctness evidence

The full affected backend suite passed on ROCm0. The focused test passed all 16 cases, including multi-sequence and near-zero inputs, unequal q/k epsilon, width-64/256 fallback, external consumers, output flags, negative-zero bias, and manual-buffer aliasing. Eligible cases recorded fusion hits; rejected and disabled cases recorded zero hits. Manual positive and overlap cases used the same placement path. Fresh backend contexts prevented graph-cache reuse across the on/off toggle. Individual q/k outputs were finite and byte-identical, with an additional float64 oracle where the alias fixture preserved ordinary mathematical semantics.

The model matrix used all four repository corpora at batch/ubatch 128 and 512. A ninth case repeated the prose corpus 20 times, producing 12,660 prompt tokens. Every case compared the complete 248,320-element F32 logit vector and greedy token after prefill and each of 32 decode steps, across two memory-reset passes. **All nine captures matched stock byte for byte**, and fusion engagement was observed in every enabled run.

Separate-process disable-switch diagnostics on the code and long-prose cases also matched stock, with zero fusion hits. Perplexity over all 24 chunks of the repeated prose corpus at context 512 was identical as reported: **11.1516 +/- 0.37453** for both providers.

This does not certify other models, GPU architectures, or backends.

## Inference measurements

Both providers used PP2048 and TG128, batch/ubatch 512, four CPU threads, full offload (`-ngl 99`), Flash Attention on, F16 K/V caches, and `--load-mode none`. Five repetitions satisfy the CONTRIBUTING minimum, exceeding the four-repetition AGENTS example. Stock/candidate order alternated at successive depths. Values below are mean tokens/s +/- sample standard deviation; gain is `100 * (candidate / stock - 1)`.

| Depth | Workload | Stock tok/s | Candidate tok/s | Gain |
| ---: | :--- | ---: | ---: | ---: |
| 0 | PP2048 | 2226.73 +/- 20.15 | 2256.67 +/- 33.46 | +1.34% |
| 0 | TG128 | 56.08 +/- 1.03 | 55.65 +/- 3.19 | -0.76% |
| 12000 | PP2048 | 1533.55 +/- 159.57 | 1513.64 +/- 99.71 | -1.30% |
| 12000 | TG128 | 50.03 +/- 2.27 | 50.54 +/- 1.89 | +1.02% |
| 32000 | PP2048 | 1040.20 +/- 118.97 | 1033.09 +/- 131.22 | -0.68% |
| 32000 | TG128 | 43.62 +/- 1.18 | 43.82 +/- 0.77 | +0.46% |
| 64000 | PP2048 | 730.06 +/- 0.86 | 731.04 +/- 0.41 | +0.13% |
| 64000 | TG128 | 35.11 +/- 2.35 | 35.35 +/- 2.37 | +0.70% |

A separate 20-repetition depth-zero repeat reversed provider order because the first run had wide spread. No original samples or outliers were removed.

| Repetitions | Workload | Stock tok/s | Candidate tok/s | Gain |
| ---: | :--- | ---: | ---: | ---: |
| 20 | PP2048 | 2255.22 +/- 60.88 | 2276.35 +/- 3.87 | +0.94% |
| 20 | TG128 | 55.91 +/- 1.54 | 56.78 +/- 0.56 | +1.54% |

Stock/candidate mean +/- standard-deviation intervals overlap in every comparison, including the repeat. The prototype is correct for the tested target, but the inference gain is unresolved. The earlier isolated norm microbenchmark is not evidence of an end-to-end gain for this integration.

## Reproduction and retained evidence

See [the probe instructions](../README.md) for compilation and complete-logit comparison. The benchmark command for each provider and depth was:

```sh
llama-bench -m MODEL -p 2048 -n 128 -d DEPTH -b 512 -ub 512 -t 4 \
    -r 5 -ngl 99 -fa on -ctk f16 -ctv f16 --load-mode none \
    -o jsonl -oe md --progress
```

This emits separate PP and TG results. Use depths `0,12000,32000,64000` as separate invocations and alternate provider order. The depth-zero repeat used `-r 20` and candidate-first order. Runs were serialized with `/tmp/strixlab-gpu.lock`.

Local evidence root: `/home/dgh/.local/share/strixlab/research/gdn-integration-20260906T231500Z`. It retains stock/candidate manifests, corpus/source/model/capture hashes, full F32 captures, per-case comparison JSON, focused/full-backend logs, perplexity output, environment and library-resolution records, and every benchmark JSONL/raw Markdown table with its exact command and timestamps. `bench/manifest.json` records the initial matrix; `bench/repeat-manifest.json` records the repeat. Large captures and binaries are outside Git.
