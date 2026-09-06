# GDN model comparison probe

`gdn_model_probe.cpp` captures the complete F32 vocabulary logits and greedy top-1 token after prefill and each decode step. It clears the context memory and repeats the same prompt in the same context to exercise recurrent-state reset. Build the same source against isolated stock and candidate providers with equivalent build options.

The probe fixes full GPU offload (`n_gpu_layers=99`), Flash Attention on, F16 K/V cache, one sequence, four CPU threads, and context size `max(2048, prompt_tokens + decode_steps + 32)`. Batch and ubatch both use the supplied batch size. Check provider logs to verify offload and backend selection; requesting offload alone does not prove GPU execution.

```sh
provider=/absolute/path/to/provider
build="$provider/build-gdn-rocm724"
g++ -std=c++17 -O2 -Wall -Wextra -Werror \
    -I"$provider/include" -I"$provider/ggml/include" \
    research/inference/gdn_model_probe.cpp \
    -L"$build/bin" -Wl,-rpath,"$build/bin" \
    -lllama -lggml -lggml-base -o /absolute/path/to/probe

flock /tmp/strixlab-gpu.lock /absolute/path/to/probe \
    /absolute/path/to/model.gguf /absolute/path/to/corpus.txt \
    /absolute/path/to/new-capture.bin 512 32 2

python research/inference/compare_gdn_probe.py stock.bin candidate.bin
python research/inference/test_compare_gdn_probe.py
```

The required comparison matrix uses 32 decode steps and two reset passes; enforce those values in the run manifest. The probe accepts smaller configurations for diagnostics, and a generic comparator PASS does not certify matrix coverage. One pass cannot test reset reproducibility.

Run providers in separate processes. Preserve their executable/library identities, commands, exit status, stdout, stderr, and capture hashes. The output path must be new; a failed probe can leave a partial capture, which must not be treated as a successful run. The comparison rejects malformed lengths, different prompt IDs or metadata, any changed logit bytes, different top-1 IDs, or drift between reset passes. It exits 0 for PASS, 1 for a comparison failure, and 2 for malformed input or an I/O error.

Use all four provider `tests/corpus/correctness-{code,numeric,prose,structured}.txt` files with the same bytes for both providers. Batch sizes 128 and 512 cover different prefill boundaries. For long-context coverage, repeat a corpus deterministically and save that prompt before either run. A candidate-specific fusion-disable run is diagnostic; the default candidate must pass against stock. Matching files do not prove that the intended fusion executed: verify that separately with focused backend coverage or profiling.

Captures use native-endian values on the same host: eight-byte `GDNPRB01` magic; five uint32 fields (vocabulary, prompt token count, batch size, decode steps, reset passes); prompt int32 token IDs; then each pass's prefill and decode records. Each record contains a uint32 top-1 token and `vocabulary` F32 logits. A Qwen3.5-4B capture with 32 decode steps and two passes is about 66 MB. Keep these binaries in local experiment evidence, outside Git.

This probe is a correctness check, not a performance benchmark or a replacement for affected backend tests. Complete the provider's required correctness and benchmark matrix before retaining an integration speedup.
