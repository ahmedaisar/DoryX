#pragma once

#include "doryx/model_config.hpp"

#include <cstddef>
#include <string>

namespace doryx {

enum class RecurrentKvCacheMode {
    per_loop,
    last_loop
};

enum class Dory2MetadataError {
    none,
    invalid_layer_counts,
    invalid_loop_configuration,
    invalid_layer_pattern,
    invalid_cache_mode,
    invalid_conditioning_dimensions,
    invalid_recurrent_dimensions,
    unsupported_activation,
    fused_qkv_not_supported
};

// Values map to Dory2 GGUF metadata emitted by the pinned llama.cpp converter.
// The loader that reads GGUF should populate this structure, then validate it
// before allocating weights, recurrent state, or KV caches.
struct Dory2Metadata final {
    std::size_t input_layer_count{0};
    std::size_t recurrent_layer_count{0};
    std::size_t output_layer_count{0};
    std::size_t num_loops{0};
    std::size_t max_loops{0};

    std::size_t hidden_size{0};
    std::size_t attention_head_count{0};
    std::size_t attention_head_count_kv{0};
    std::size_t attention_head_size{0};
    std::size_t feed_forward_size{0};
    std::size_t conditioning_hidden_size{0};
    std::size_t adapter_rank{0};
    bool input_mixing{false};

    std::size_t conv_kernel{0};
    std::size_t inner_size{0};
    std::size_t state_size{0};
    std::size_t timestep_rank{0};
    std::size_t group_count{0};
    std::size_t householder_count{0};

    std::string layer_pattern{};
    RecurrentKvCacheMode cache_mode{RecurrentKvCacheMode::per_loop};
    bool relu2_activation{true};
    bool fused_qkv{false};
};

[[nodiscard]] inline Dory2MetadataError validate_dory2_metadata(
    const Dory2Metadata& metadata) noexcept {
    constexpr auto max_physical_layers = Dory2ModelConfig::unique_layer_count;
    if (metadata.input_layer_count > max_physical_layers ||
        metadata.recurrent_layer_count > max_physical_layers ||
        metadata.output_layer_count > max_physical_layers) {
        return Dory2MetadataError::invalid_layer_counts;
    }

    const auto physical_layers = metadata.input_layer_count +
                                 metadata.recurrent_layer_count +
                                 metadata.output_layer_count;
    if (physical_layers != max_physical_layers) {
        return Dory2MetadataError::invalid_layer_counts;
    }

    if (!Dory2ModelConfig::valid_loop_count(metadata.num_loops) ||
        metadata.max_loops == 0 ||
        metadata.max_loops > Dory2ModelConfig::maximum_loop_count ||
        metadata.num_loops > metadata.max_loops) {
        return Dory2MetadataError::invalid_loop_configuration;
    }

    if (metadata.layer_pattern.size() != physical_layers) {
        return Dory2MetadataError::invalid_layer_pattern;
    }

    std::size_t gdp_count = 0;
    std::size_t attention_count = 0;
    std::size_t mlp_count = 0;
    std::size_t recurrent_attention_count = 0;
    for (std::size_t i = 0; i < metadata.layer_pattern.size(); ++i) {
        switch (metadata.layer_pattern[i]) {
        case 'M':
            ++gdp_count;
            break;
        case '*':
            ++attention_count;
            if (i >= metadata.input_layer_count &&
                i < metadata.input_layer_count + metadata.recurrent_layer_count) {
                ++recurrent_attention_count;
            }
            break;
        case '-':
            ++mlp_count;
            break;
        default:
            return Dory2MetadataError::invalid_layer_pattern;
        }
    }

    if (gdp_count != Dory2ModelConfig::gdp_layer_count ||
        attention_count != Dory2ModelConfig::attention_layer_count ||
        mlp_count != Dory2ModelConfig::mlp_layer_count ||
        recurrent_attention_count != Dory2ModelConfig::recurrent_attention_layer_count) {
        return Dory2MetadataError::invalid_layer_pattern;
    }

    switch (metadata.cache_mode) {
    case RecurrentKvCacheMode::per_loop:
    case RecurrentKvCacheMode::last_loop:
        break;
    default:
        return Dory2MetadataError::invalid_cache_mode;
    }

    if (metadata.hidden_size == 0 ||
        metadata.attention_head_count == 0 ||
        metadata.attention_head_count_kv == 0 ||
        metadata.attention_head_count % metadata.attention_head_count_kv != 0 ||
        metadata.attention_head_size == 0 ||
        metadata.feed_forward_size == 0 ||
        metadata.hidden_size > 1048576 ||
        metadata.attention_head_count > 65536 ||
        metadata.attention_head_count_kv > 65536 ||
        metadata.attention_head_size > 65536 ||
        metadata.feed_forward_size > 1048576 ||
        metadata.attention_head_count * metadata.attention_head_size != metadata.hidden_size ||
        metadata.conditioning_hidden_size == 0 ||
        metadata.conditioning_hidden_size % 2 != 0 ||
        metadata.conditioning_hidden_size > metadata.hidden_size ||
        metadata.adapter_rank > metadata.hidden_size) {
        return Dory2MetadataError::invalid_conditioning_dimensions;
    }

    if (metadata.conv_kernel < 2 ||
        metadata.conv_kernel > 4096 ||
        metadata.inner_size == 0 ||
        metadata.inner_size > 1048576 ||
        metadata.state_size == 0 ||
        metadata.state_size > 1048576 ||
        metadata.timestep_rank == 0 ||
        metadata.timestep_rank > 65536 ||
        metadata.group_count == 0 ||
        metadata.group_count > 65536 ||
        metadata.timestep_rank % metadata.group_count != 0 ||
        metadata.inner_size % metadata.timestep_rank != 0 ||
        metadata.householder_count == 0 ||
        metadata.householder_count > 16) {
        return Dory2MetadataError::invalid_recurrent_dimensions;
    }

    if (!metadata.relu2_activation) {
        return Dory2MetadataError::unsupported_activation;
    }
    if (metadata.fused_qkv) {
        return Dory2MetadataError::fused_qkv_not_supported;
    }

    return Dory2MetadataError::none;
}

} // namespace doryx
