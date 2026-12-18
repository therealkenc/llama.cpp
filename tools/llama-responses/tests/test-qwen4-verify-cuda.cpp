// Compare each batched CUDA result with the same operation on one token.
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-cuda.h"
#include "ggml.h"

#include <cuda_runtime_api.h>
#include <driver_types.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <numeric>
#include <vector>

namespace {

constexpr int inputs = 2048;
constexpr int rows = 64;
constexpr int experts = 4;
constexpr int max_width = 8;
using outputs = std::array<std::vector<float>, 5>;

struct fixture {
    std::vector<float> data;
    std::vector<uint8_t> weights;

    fixture() : data(inputs * rows * experts), weights(ggml_row_size(GGML_TYPE_Q6_K, data.size())) {
        // A fixed signal with nontrivial low bits, independent of batch width.
        for (size_t i = 0; i < data.size(); ++i) {
            data[i] = 0.25f * std::sin(static_cast<float>(i));
        }
        const auto size = ggml_quantize_chunk(GGML_TYPE_Q6_K, data.data(), weights.data(), 0, rows * experts, inputs, nullptr);
        GGML_ASSERT(size == weights.size());
    }
};

void evaluate(ggml_backend_t backend, const fixture & f, int first, int width, outputs & result) {
    const auto bytes = ggml_graph_overhead_custom(64, false) + 64 * ggml_tensor_overhead();
    ggml_context_ptr ctx(ggml_init({bytes, nullptr, true}));
    auto * c = ctx.get();
    auto * graph = ggml_new_graph_custom(c, 64, false);
    auto * x = ggml_new_tensor_2d(c, GGML_TYPE_F32, inputs, width);
    auto * w = ggml_new_tensor_1d(c, GGML_TYPE_F32, inputs);
    auto * gate = ggml_mul_mat(c, w, x);

    // Each token selects two different experts. Leave two padding slots per
    // token so using a packed stride or reusing the first IDs is observable.
    auto * bank = ggml_new_tensor_3d(c, GGML_TYPE_Q6_K, inputs, rows, experts);
    auto * slots = ggml_new_tensor_2d(c, GGML_TYPE_I32, 4, width);
    auto * ids = ggml_view_2d(c, slots, 2, width, slots->nb[1], 0);
    auto * routed = ggml_mul_mat_id(c, bank, ggml_reshape_3d(c, x, inputs, 1, width), ids);
    auto * dense = ggml_mul_mat(c, ggml_view_2d(c, bank, inputs, rows, bank->nb[1], 0), x);

    auto * pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, width);
    auto * scale = ggml_new_tensor_1d(c, GGML_TYPE_F32, 256);
    auto * norm = ggml_rms_norm(c, ggml_reshape_3d(c, x, 256, inputs / 256, width), 1e-6f);
    auto * rope = ggml_rope(c, ggml_mul(c, norm, scale), pos, 64, GGML_ROPE_TYPE_NEOX);

    // QSA grows the number of slices, keeping one query per slice. All
    // slices share the cache but have their own query and list of rows.
    constexpr int cells = 1024;
    auto * q = ggml_new_tensor_4d(c, GGML_TYPE_F32, 256, 1, 16, width);
    auto * k = ggml_new_tensor_3d(c, GGML_TYPE_Q8_0, 256, 2, cells);
    auto * v = ggml_dup_tensor(c, k);
    auto * mask = ggml_new_tensor_4d(c, GGML_TYPE_F16, cells, 1, 1, width);
    auto * list = ggml_new_tensor_2d(c, GGML_TYPE_I32, cells, width);
    auto * attn = ggml_flash_attn_ext_rows(c, q, ggml_permute(c, k, 0, 2, 1, 3), ggml_permute(c, v, 0, 2, 1, 3),
                                           mask, list, 1.0f / 16, 0, 0);
    ggml_prec_set_acc(attn, GGML_PREC_F32);

    if (width > 1) {
        for (auto * tensor : {gate, ids, dense, rope, attn}) {
            tensor->flags |= GGML_TENSOR_FLAG_MATCH_DECODE;
        }
    }
    const std::array<ggml_tensor *, 5> tensors = {gate, routed, dense, rope, attn};
    const bool use_attn = ggml_backend_supports_op(backend, attn);
    const size_t count = use_attn ? tensors.size() : tensors.size() - 1;
    for (size_t i = 0; i < count; ++i) {
        ggml_build_forward_expand(graph, tensors[i]);
    }
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(c, backend));
    GGML_ASSERT(buffer);

    ggml_backend_tensor_set(bank, f.weights.data(), 0, f.weights.size());
    ggml_backend_tensor_set(w, f.data.data(), 0, ggml_nbytes(w));
    ggml_backend_tensor_set(scale, f.data.data() + inputs, 0, ggml_nbytes(scale));
    ggml_backend_tensor_set(x, f.data.data() + (first + 2) * inputs, 0, ggml_nbytes(x));
    std::vector<int32_t> positions(width);
    std::iota(positions.begin(), positions.end(), first + 26);
    ggml_backend_tensor_set(pos, positions.data(), 0, ggml_nbytes(pos));
    std::vector<int32_t> indices;
    for (int i = first; i < first + width; ++i) {
        indices.insert(indices.end(), {i % experts, (i + 1) % experts, -1, -1});
    }
    ggml_backend_tensor_set(slots, indices.data(), 0, ggml_nbytes(slots));

    if (use_attn) {
        GGML_ASSERT(f.data.size() >= size_t(ggml_nelements(k)));
        std::vector<uint8_t> cache(ggml_nbytes(k));
        const auto size = ggml_quantize_chunk(k->type, f.data.data(), cache.data(), 0, cells * 2, 256, nullptr);
        GGML_ASSERT(size == cache.size());
        ggml_backend_tensor_set(k, cache.data(), 0, cache.size());
        ggml_backend_tensor_set(v, cache.data(), 0, cache.size());
        ggml_backend_tensor_set(q, f.data.data() + first * 256 * 16, 0, ggml_nbytes(q));
        ggml_backend_tensor_memset(mask, 0, 0, ggml_nbytes(mask));
        std::vector<int32_t> order(cells);
        for (int i = 0; i < width; ++i) {
            std::iota(order.begin(), order.end(), 0);
            std::rotate(order.begin(), order.begin() + first + i, order.end());
            ggml_backend_tensor_set(list, order.data(), i * list->nb[1], list->nb[1]);
        }
    } else if (first == 0 && width == 1) {
        std::puts("Skipping unsupported indexed Q8_0 attention");
    }

    GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    for (size_t i = 0; i < count; ++i) {
        const auto offset = result[i].size();
        result[i].resize(offset + ggml_nelements(tensors[i]));
        ggml_backend_tensor_get(tensors[i], result[i].data() + offset, 0, ggml_nbytes(tensors[i]));
    }
}

bool compare(const char * name, int width, const std::vector<float> & serial, const std::vector<float> & batch) {
    const auto stride = serial.size() / max_width;
    GGML_ASSERT(stride > 0 && batch.size() == width * stride);
    for (size_t j = 0; j < batch.size(); ++j) {
        if (!std::isfinite(batch[j]) || batch[j] != serial[j]) {
            std::fprintf(stderr, "%s width %d token %zu element %zu, serial %.9g vs batch %.9g\n",
                         name, width, j / stride, j % stride, serial[j], batch[j]);
            return false;
        }
    }
    return true;
}

// The 513th pool forces a choice. Of 24 tied zeros, drop the highest
// index (23). TOP_K does not specify the order of the returned set.
bool check_pools(ggml_backend_t backend, int width) {
    constexpr int padded = 576;
    constexpr int keep = 512;
    const auto bytes = ggml_graph_overhead_custom(4, false) + 4 * ggml_tensor_overhead();
    ggml_context_ptr ctx(ggml_init({bytes, nullptr, true}));
    auto * scores = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, padded, width);
    auto * selected = ggml_top_k(ctx.get(), scores, keep);
    selected->flags |= GGML_TENSOR_FLAG_MATCH_DECODE;
    auto * graph = ggml_new_graph_custom(ctx.get(), 4, false);
    ggml_build_forward_expand(graph, selected);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    GGML_ASSERT(buffer);
    std::vector<float> data(padded * width, -std::numeric_limits<float>::infinity());
    for (int i = 0; i < width; ++i) {
        auto row = data.begin() + i * padded;
        std::fill(row, row + 24, 0.0f);
        std::fill(row + 24, row + 513, 1.0f);
    }
    ggml_backend_tensor_set(scores, data.data(), 0, ggml_nbytes(scores));
    GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    std::array<int32_t, keep> ids{};
    for (int i = 0; i < width; ++i) {
        ggml_backend_tensor_get(selected, ids.data(), i * selected->nb[1], sizeof(ids));
        std::sort(ids.begin(), ids.end());
        for (int j = 0; j < keep; ++j) {
            if (ids[j] != (j < 23 ? j : j + 1)) {
                std::fprintf(stderr, "QSA width %d token %d, unexpected pool %d at rank %d\n", width, i, ids[j], j);
                return false;
            }
        }
    }
    return true;
}

bool check(ggml_backend_t backend) {
    const fixture f;
    outputs serial;
    for (int i = 0; i < max_width; ++i) {
        evaluate(backend, f, i, 1, serial);
    }
    constexpr std::array<const char *, 5> names = {
        "shared gate", "Q6_K experts", "Q6_K dense", "RMS norm + RoPE", "indexed Q8_0 attention",
    };
    bool ok = check_pools(backend, 1);
    for (int width = 2; width <= max_width; ++width) {
        ok &= check_pools(backend, width);
        outputs batch;
        evaluate(backend, f, 0, width, batch);
        for (size_t op = 0; op < batch.size(); ++op) {
            if (op == names.size() - 1 && serial[op].empty() && batch[op].empty()) {
                continue; // CUDA builds without flash attention
            }
            ok &= compare(names[op], width, serial[op], batch[op]);
        }
    }
    return ok;
}

} // namespace

int main() {
    // ggml can expose multiple virtual devices per physical GPU.
    int count = 0;
    if (ggml_backend_cuda_get_device_count() > 0) {
        GGML_ASSERT(cudaGetDeviceCount(&count) == cudaSuccess);
    }
    for (int i = 0; i < std::min(count, ggml_backend_cuda_get_device_count()); ++i) {
        int major = 0;
        int minor = 0;
        GGML_ASSERT(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, i) == cudaSuccess);
        GGML_ASSERT(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, i) == cudaSuccess);
        if (major == 12 && minor == 0) {
            ggml_backend_ptr backend(ggml_backend_cuda_init(i));
            GGML_ASSERT(backend);
            return check(backend.get()) ? 0 : 1;
        }
    }
    std::puts("Qwen4 dense verification requires a CUDA device with compute capability 12.0");
    return 77;
}
