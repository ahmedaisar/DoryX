#pragma once

#include <cstddef>

namespace doryx {

// Verified public architecture facts for NVIDIA Nemotron Labs Dory2.0 4B.
// Keep operator-level details out of this manifest until checked against the
// model metadata and a trusted reference implementation.
struct Dory2ModelConfig final {
    static constexpr std::size_t parameter_count_billions = 4;
    static constexpr std::size_t input_block_layers = 14;
    static constexpr std::size_t recurrent_block_layers = 24;
    static constexpr std::size_t output_block_layers = 14;
    static constexpr std::size_t unique_layer_count = 52;

    static constexpr std::size_t gdp_layer_count = 23;
    static constexpr std::size_t attention_layer_count = 6;
    static constexpr std::size_t mlp_layer_count = 23;
    static constexpr std::size_t recurrent_attention_layer_count = 3;

    static constexpr std::size_t minimum_loop_count = 1;
    static constexpr std::size_t maximum_loop_count = 4;
    static constexpr std::size_t maximum_context_tokens = 262144;

    [[nodiscard]] static constexpr bool valid_loop_count(const std::size_t loops) noexcept {
        return loops >= minimum_loop_count && loops <= maximum_loop_count;
    }

    [[nodiscard]] static constexpr std::size_t effective_layer_visits(
        const std::size_t loops) noexcept {
        return input_block_layers + recurrent_block_layers * loops + output_block_layers;
    }
};

static_assert(Dory2ModelConfig::input_block_layers +
              Dory2ModelConfig::recurrent_block_layers +
              Dory2ModelConfig::output_block_layers == Dory2ModelConfig::unique_layer_count);
static_assert(Dory2ModelConfig::gdp_layer_count +
              Dory2ModelConfig::attention_layer_count +
              Dory2ModelConfig::mlp_layer_count == Dory2ModelConfig::unique_layer_count);
static_assert(Dory2ModelConfig::effective_layer_visits(1) == 52);
static_assert(Dory2ModelConfig::effective_layer_visits(4) == 124);

} // namespace doryx
