#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace doryx {

// Cache policy for the three attention layers inside Dory2's shared recurrent block.
enum class KvCachePolicy {
    per_loop,  // Keep a distinct recurrent-attention KV cache for each loop.
    last_loop  // Reuse one recurrent-attention KV cache across recurrent loops.
};

struct Dory2MemoryConfig {
    std::size_t context_tokens{0};
    std::size_t batch_size{1};
    std::size_t loop_count{1};
    KvCachePolicy cache_policy{KvCachePolicy::last_loop};

    std::size_t kv_heads{8};
    std::size_t kv_head_dim{128};
    std::size_t recurrent_attention_layers{3};
    std::size_t outer_attention_layers{3};
    std::size_t kv_element_bytes{2};

    std::size_t gdp_layers{23};
    std::size_t key_heads{8};
    std::size_t key_head_dim{64};
    std::size_t value_heads{96};
    std::size_t value_head_dim{32};
    std::size_t recurrent_state_element_bytes{4};

    // Caller-supplied allocations; model file size is not inferred from quantisation.
    std::size_t weight_bytes{0};
    std::size_t scratch_bytes{0};
    // Zero means "report only"; non-zero enables a budget-fit decision.
    std::size_t memory_budget_bytes{0};
};

struct Dory2MemoryEstimate {
    std::size_t weight_bytes{0};
    std::size_t kv_cache_bytes{0};
    std::size_t recurrent_state_bytes{0};
    std::size_t scratch_bytes{0};
    std::size_t total_bytes{0};
    std::size_t effective_attention_layers{0};
    bool fits_budget{true};
};

namespace detail {
[[nodiscard]] inline std::size_t checked_memory_product(std::size_t a, std::size_t b) {
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
        throw std::overflow_error("Dory2 memory estimate overflows size_t");
    }
    return a * b;
}
[[nodiscard]] inline std::size_t checked_memory_sum(std::size_t a, std::size_t b) {
    if (b > std::numeric_limits<std::size_t>::max() - a) {
        throw std::overflow_error("Dory2 memory estimate overflows size_t");
    }
    return a + b;
}
} // namespace detail

// Estimates persistent model allocations, not temporary allocator fragmentation.
// KV storage is K+V; GDP state is fixed-size and independent of context length.
[[nodiscard]] inline Dory2MemoryEstimate estimate_dory2_memory(const Dory2MemoryConfig& config) {
    if (config.context_tokens == 0 || config.batch_size == 0 ||
        config.loop_count < 1 || config.loop_count > 4 ||
        config.kv_heads == 0 || config.kv_head_dim == 0 ||
        config.recurrent_attention_layers == 0 || config.kv_element_bytes == 0 ||
        config.gdp_layers == 0 || config.key_heads == 0 || config.key_head_dim == 0 ||
        config.value_heads == 0 || config.value_head_dim == 0 ||
        config.recurrent_state_element_bytes == 0) {
        throw std::invalid_argument("Dory2 memory configuration contains a zero or invalid dimension");
    }

    const std::size_t recurrent_cache_layers =
        config.cache_policy == KvCachePolicy::last_loop
            ? config.recurrent_attention_layers
            : detail::checked_memory_product(config.recurrent_attention_layers, config.loop_count);
    const std::size_t attention_layers =
        detail::checked_memory_sum(config.outer_attention_layers, recurrent_cache_layers);

    std::size_t kv = detail::checked_memory_product(config.batch_size, config.context_tokens);
    kv = detail::checked_memory_product(kv, attention_layers);
    kv = detail::checked_memory_product(kv, config.kv_heads);
    kv = detail::checked_memory_product(kv, config.kv_head_dim);
    kv = detail::checked_memory_product(kv, 2); // keys and values
    kv = detail::checked_memory_product(kv, config.kv_element_bytes);

    std::size_t state = detail::checked_memory_product(config.gdp_layers, config.value_heads);
    state = detail::checked_memory_product(state, config.value_head_dim);
    state = detail::checked_memory_product(state, config.key_heads);
    state = detail::checked_memory_product(state, config.key_head_dim);
    state = detail::checked_memory_product(state, config.recurrent_state_element_bytes);

    std::size_t total = detail::checked_memory_sum(config.weight_bytes, kv);
    total = detail::checked_memory_sum(total, state);
    total = detail::checked_memory_sum(total, config.scratch_bytes);

    return {config.weight_bytes, kv, state, config.scratch_bytes, total,
            attention_layers, config.memory_budget_bytes == 0 || total <= config.memory_budget_bytes};
}

} // namespace doryx
