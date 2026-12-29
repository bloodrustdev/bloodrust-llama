#include <llama.h>
#include <ggml-backend.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <string>

int main(int argc, char **argv) {
    if (argc < 4) return 2;
    ggml_backend_load_all();
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    auto *model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 3;
    auto cp = llama_context_default_params();
    cp.n_ctx = 2048;
    cp.n_batch = 512;
    cp.n_ubatch = 512;
    cp.type_k = GGML_TYPE_F32;
    cp.type_v = GGML_TYPE_F32;
    int token_start = 3;
    while (token_start < argc) {
        std::string option = argv[token_start];
        if (option == "--microbatch" && token_start + 1 < argc) {
            int n = std::stoi(argv[token_start + 1]);
            if (n < 1 || n > 512) return 2;
            cp.n_ubatch = static_cast<uint32_t>(n);
            token_start += 2;
        } else if (option == "--no-flash") {
            cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
            ++token_start;
        } else {
            break;
        }
    }
    if (token_start == argc) return 2;
    auto *ctx = llama_init_from_model(model, cp);
    if (!ctx) { llama_model_free(model); return 4; }
    std::vector<llama_token> ids;
    for (int i = token_start; i < argc; ++i) ids.push_back(std::stoi(argv[i]));
    auto batch = llama_batch_get_one(ids.data(), static_cast<int32_t>(ids.size()));
    if (llama_decode(ctx, batch) != 0) return 5;
    auto *logits = llama_get_logits_ith(ctx, -1);
    auto *out = std::fopen(argv[2], "wb");
    if (!out || !logits) return 6;
    const auto n = static_cast<size_t>(llama_vocab_n_tokens(llama_model_get_vocab(model)));
    bool ok = std::fwrite(logits, sizeof(float), n, out) == n;
    ok = std::fclose(out) == 0 && ok;
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return ok ? 0 : 7;
}
