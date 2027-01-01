#include "doryx/cpu_ops.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/backend/level_zero.hpp>

#include <algorithm>
#include <cmath>
#include <limits>\n#include <new>
#include <stdexcept>
#include <string>
#include <vector>

namespace doryx {
namespace {
std::vector<sycl::device> intel_gpu_devices() {
    std::vector<sycl::device> devices;
    for (const auto& platform : sycl::platform::get_platforms()) {
        if (platform.get_backend() != sycl::backend::ext_oneapi_level_zero) continue;
        for (const auto& device : platform.get_devices()) {
            if (device.is_gpu() && device.get_info<sycl::info::device::vendor>().find("Intel") != std::string::npos) {
                devices.push_back(device);
            }
        }
    }
    return devices;
}

template<class T> struct Usm {
    sycl::queue& queue;
    std::vector<T*> values;
    explicit Usm(sycl::queue& q) : queue(q) {}
    T* alloc(std::size_t n) {
        auto* p = sycl::malloc_shared<T>(n, queue);
        if (!p) throw std::bad_alloc{};
        values.push_back(p);
        return p;
    }
    ~Usm() { for (auto* p : values) sycl::free(p, queue); }
};
} // namespace

std::vector<float> gqa_attention_sycl(
    std::span<const float> query, std::span<const float> keys, std::span<const float> values,
    std::size_t query_tokens, std::size_t kv_tokens, std::size_t query_heads,
    std::size_t kv_heads, std::size_t head_dim, std::size_t query_position_offset,
    bool causal, float scale) {
    if (!query_tokens || !kv_tokens || !query_heads || !kv_heads || !head_dim ||
        query_heads % kv_heads || head_dim > std::numeric_limits<std::size_t>::max() / query_heads ||
        query_tokens > std::numeric_limits<std::size_t>::max() / (query_heads * head_dim) ||
        kv_tokens > std::numeric_limits<std::size_t>::max() / (kv_heads * head_dim) ||
        query.size() != query_tokens * query_heads * head_dim ||
        keys.size() != kv_tokens * kv_heads * head_dim || values.size() != keys.size() ||
        !std::isfinite(scale)) {
        throw std::invalid_argument("SYCL GQA attention dimensions or scale are invalid");
    }
    if (scale == 0.0F) scale = 1.0F / std::sqrt(static_cast<float>(head_dim));
    if (causal && (query_position_offset > std::numeric_limits<std::size_t>::max() - query_tokens ||
        query_position_offset + query_tokens > kv_tokens)) {
        throw std::invalid_argument("SYCL GQA causal query positions exceed the supplied KV cache");
    }
    for (float x : query) if (!std::isfinite(x)) throw std::invalid_argument("SYCL GQA query is non-finite");
    for (float x : keys) if (!std::isfinite(x)) throw std::invalid_argument("SYCL GQA key is non-finite");
    for (float x : values) if (!std::isfinite(x)) throw std::invalid_argument("SYCL GQA value is non-finite");

    std::vector<sycl::device> devices;
    try { devices = intel_gpu_devices(); }
    catch (const sycl::exception& e) { throw std::runtime_error(std::string("SYCL Level Zero discovery failed: ") + e.what()); }
    if (devices.empty()) throw std::runtime_error("SYCL GQA requires an Intel Level Zero GPU; CPU fallback is disabled");

    sycl::queue queue{devices.front()};
    Usm<float> memory{queue};
    auto* q = memory.alloc(query.size());
    auto* k = memory.alloc(keys.size());
    auto* v = memory.alloc(values.size());
    const std::size_t output_count = query.size();
    auto* out = memory.alloc(output_count);
    std::copy(query.begin(), query.end(), q);
    std::copy(keys.begin(), keys.end(), k);
    std::copy(values.begin(), values.end(), v);

    queue.parallel_for(sycl::range<1>{output_count}, [=](sycl::id<1> id) {
        const std::size_t linear = id[0];
        const std::size_t dim = linear % head_dim;
        const std::size_t head = (linear / head_dim) % query_heads;
        const std::size_t token = linear / (head_dim * query_heads);
        const std::size_t kv_head = head / (query_heads / kv_heads);
        const std::size_t q_base = (token * query_heads + head) * head_dim;
        const std::size_t kv_base = kv_head * head_dim;
        const std::size_t limit = causal
            ? sycl::min(kv_tokens, query_position_offset + token + 1)
            : kv_tokens;
        float maximum = -INFINITY;
        for (std::size_t t = 0; t < limit; ++t) {
            float score = 0.0F;
            const std::size_t base = t * kv_heads * head_dim + kv_base;
            for (std::size_t d = 0; d < head_dim; ++d) score += q[q_base + d] * k[base + d];
            maximum = sycl::fmax(maximum, score * scale);
        }
        float denominator = 0.0F;
        float numerator = 0.0F;
        for (std::size_t t = 0; t < limit; ++t) {
            float score = 0.0F;
            const std::size_t base = t * kv_heads * head_dim + kv_base;
            for (std::size_t d = 0; d < head_dim; ++d) score += q[q_base + d] * k[base + d];
            const float weight = sycl::exp(score * scale - maximum);
            denominator += weight;
            numerator += weight * v[base + dim];
        }
        out[linear] = numerator / denominator;
    });
    queue.wait_and_throw();
    std::vector<float> result(out, out + output_count);
    for (float x : result) if (!std::isfinite(x)) throw std::runtime_error("SYCL GQA produced non-finite output");
    return result;
}
} // namespace doryx
