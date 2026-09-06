// Local comparison probe: full F32 logits and greedy tokens across prefill,
// decode, and repeated context reset. Build unchanged against each provider.
#include "llama.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <fcntl.h>
#include <unistd.h>

static void require(bool value, const char * message) {
    if (!value) throw std::runtime_error(message);
}
static int number(const char * value, int low, int high) {
    size_t used = 0;
    int result = std::stoi(value, &used);
    require(used == std::string(value).size() && result >= low && result <= high, "invalid numeric argument");
    return result;
}
struct Output {
    int fd;
    explicit Output(const char * path) : fd(open(path, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0600)) {
        require(fd >= 0, "output must be a new file");
    }
    ~Output() { if (fd >= 0) close(fd); }
    void bytes(const void * data, size_t size) {
        auto p = static_cast<const char *>(data);
        while (size) {
            const ssize_t n = write(fd, p, size);
            require(n > 0, "output write failed");
            p += n;
            size -= static_cast<size_t>(n);
        }
    }
    void word(uint32_t value) { bytes(&value, sizeof(value)); }
    void finish() {
        require(fsync(fd) == 0, "output sync failed");
        const int saved = fd;
        fd = -1;
        require(close(saved) == 0, "output close failed");
    }
};
int main(int argc, char ** argv) {
    try {
        require(argc == 7, "usage: probe MODEL CORPUS OUTPUT BATCH DECODE_STEPS RESET_PASSES");
        const int batch_size = number(argv[4], 1, 512);
        const int decode_steps = number(argv[5], 1, 64);
        const int passes = number(argv[6], 1, 4);
        require(sizeof(float) == 4 && sizeof(llama_token) == 4, "unexpected scalar format");
        std::ifstream corpus(argv[2], std::ios::binary);
        require(bool(corpus), "cannot read corpus");
        const std::string prompt((std::istreambuf_iterator<char>(corpus)), {});
        require(!prompt.empty() && prompt.size() <= 1024 * 1024, "corpus size limit");
        ggml_backend_load_all();
        llama_backend_init();
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = 99;
        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(llama_model_load_from_file(argv[1], mp), llama_model_free);
        require(bool(model), "model load failed");
        const auto * vocab = llama_model_get_vocab(model.get());
        const int needed = -llama_tokenize(vocab, prompt.data(), int(prompt.size()), nullptr, 0, true, true);
        require(needed > 0 && needed <= 16384, "prompt token limit");
        std::vector<llama_token> tokens(needed);
        require(llama_tokenize(vocab, prompt.data(), int(prompt.size()), tokens.data(), needed, true, true) == needed, "tokenization mismatch");
        const int vocabulary = llama_vocab_n_tokens(vocab);
        require(vocabulary > 0 && vocabulary <= 1024 * 1024, "vocabulary limit");
        auto cp = llama_context_default_params();
        cp.n_ctx = std::max(2048, needed + decode_steps + 32);
        cp.n_batch = batch_size;
        cp.n_ubatch = batch_size;
        cp.n_seq_max = 1;
        cp.n_threads = 4;
        cp.n_threads_batch = 4;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.type_k = GGML_TYPE_F16;
        cp.type_v = GGML_TYPE_F16;
        cp.no_perf = false;
        std::unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(model.get(), cp), llama_free);
        require(bool(ctx), "context initialization failed");
        Output out(argv[3]);
        // Native-endian on the same host: header, prompt tokens, then for each
        // pass and step (prefill included): top1 token followed by n_vocab F32.
        out.bytes("GDNPRB01", 8);
        for (uint32_t n : {uint32_t(vocabulary), uint32_t(needed), uint32_t(batch_size), uint32_t(decode_steps), uint32_t(passes)}) out.word(n);
        out.bytes(tokens.data(), tokens.size() * sizeof(llama_token));
        for (int pass = 0; pass < passes; ++pass) {
            llama_memory_clear(llama_get_memory(ctx.get()), true);
            for (int begin = 0; begin < needed; begin += batch_size) {
                auto batch = llama_batch_get_one(tokens.data() + begin, std::min(batch_size, needed - begin));
                require(llama_decode(ctx.get(), batch) == 0, "prefill failed");
            }
            for (int step = 0; step <= decode_steps; ++step) {
                const float * logits = llama_get_logits_ith(ctx.get(), -1);
                require(logits != nullptr, "missing logits");
                llama_token top = 0;
                for (int i = 0; i < vocabulary; ++i) {
                    require(std::isfinite(logits[i]), "nonfinite logits");
                    if (logits[i] > logits[top]) top = i;
                }
                out.word(uint32_t(top));
                out.bytes(logits, size_t(vocabulary) * sizeof(float));
                if (step != decode_steps) {
                    auto batch = llama_batch_get_one(&top, 1);
                    require(llama_decode(ctx.get(), batch) == 0, "decode failed");
                }
            }
        }
        llama_synchronize(ctx.get());
        out.finish();
        std::printf("{\"success\":true,\"prompt_tokens\":%d,\"vocabulary\":%d,\"batch\":%d,\"decode_steps\":%d,\"reset_passes\":%d}\n", needed, vocabulary, batch_size, decode_steps, passes);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "probe: %s\n", e.what());
        return 1;
    }
}
