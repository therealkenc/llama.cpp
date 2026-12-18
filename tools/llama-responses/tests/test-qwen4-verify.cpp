// Inspect real target graphs on the CPU using test-llama-archs' small Qwen4 fixture.
#include "ggml-backend.h"
#include "ggml.h"
#include "llama-cpp.h"
#include "llama-ext.h"
#include "llama.h"

#include <string_view>

static bool marked(const ggml_tensor * tensor) {
    return (tensor->flags & GGML_TENSOR_FLAG_MATCH_DECODE) != 0;
}

static void check_graph(llama_context * ctx, int width, int outputs, bool verify, bool select) {
    auto * graph = llama_graph_reserve(ctx, width, 1, outputs);
    GGML_ASSERT(graph);
    bool dense = false;
    bool experts = false;
    bool pools = false;
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        const auto * node = ggml_graph_node(graph, i);
        if (node->op == GGML_OP_MUL_MAT_ID) {
            experts = true;
            GGML_ASSERT(marked(node->src[2]) == verify);
        } else if (node->op == GGML_OP_TOP_K && node->src[0]->op == GGML_OP_LIGHTNING_INDEXER) {
            pools = true;
            GGML_ASSERT(marked(node) == select);
        } else if (node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_ROPE ||
                   node->op == GGML_OP_LIGHTNING_INDEXER || node->op == GGML_OP_FLASH_ATTN_EXT) {
            dense |= node->op == GGML_OP_MUL_MAT;
            GGML_ASSERT(marked(node) == verify);
        }
    }
    GGML_ASSERT(dense && experts && pools);
}

int main(int argc, char ** argv) {
    GGML_ASSERT(argc == 3);
    const bool enabled = std::string_view(argv[2]) == "1";
    ggml_backend_load_all();
    llama_backend_init();

    // The generator deliberately sets top_k high enough to select every pool.
    // Use the 35B model's limit to exercise the last padding transition.
    const llama_model_kv_override overrides[] = {
        { LLAMA_KV_OVERRIDE_TYPE_INT, "qwen4exp.attention.indexer.top_k", { 2048 } }, {},
    };
    auto mp = llama_model_default_params();
    mp.kv_overrides = overrides;
    mp.n_gpu_layers = 0;
    llama_model_ptr model(llama_model_load_from_file(argv[1], mp));
    GGML_ASSERT(model);

    for (int boundary = 256; boundary < 2048; boundary += 256) {
        // The anchor counts as a row. A block starting on the boundary is safe.
        GGML_ASSERT(llama_model_limit_draft(model.get(), boundary - 4, 1) == 1);
        GGML_ASSERT(llama_model_limit_draft(model.get(), boundary - 3, 7) == (enabled ? 1 : 7));
        GGML_ASSERT(llama_model_limit_draft(model.get(), boundary - 2, 7) == (enabled ? 0 : 7));
        GGML_ASSERT(llama_model_limit_draft(model.get(), boundary - 1, 7) == 7);
    }
    GGML_ASSERT(llama_model_limit_draft(model.get(), 2046, 7) == 7);

    auto cp = llama_context_default_params();
    cp.n_ctx = 512;
    cp.n_batch = 32;
    cp.n_ubatch = 32;
    cp.offload_kqv = false;
    cp.op_offload = false;
    llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
    GGML_ASSERT(ctx);
    check_graph(ctx.get(), 1, 1, false, enabled);
    for (int width = 2; width <= 8; ++width) {
        check_graph(ctx.get(), width, width, enabled, enabled);
    }
    check_graph(ctx.get(), 9, 9, false, false);
    check_graph(ctx.get(), 4, 1, false, false); // ordinary prompt chunk
}
