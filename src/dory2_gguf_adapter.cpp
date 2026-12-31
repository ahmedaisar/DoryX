#include "doryx/dory2_gguf_adapter.hpp"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>

namespace doryx {
namespace {

const GgufMetadataValue& require_value(const GgufFile& file, const std::string_view key) {
    const auto found = file.metadata.find(std::string{key});
    if (found == file.metadata.end()) {
        throw std::runtime_error("Dory2 GGUF: missing metadata key: " + std::string{key});
    }
    return found->second;
}

std::uint64_t require_unsigned(const GgufFile& file, const std::string_view key) {
    const auto& value = require_value(file, key);
    if (const auto* unsigned_value = std::get_if<std::uint64_t>(&value)) {
        return *unsigned_value;
    }
    if (const auto* signed_value = std::get_if<std::int64_t>(&value);
        signed_value != nullptr && *signed_value >= 0) {
        return static_cast<std::uint64_t>(*signed_value);
    }
    throw std::runtime_error("Dory2 GGUF: expected non-negative integer: " + std::string{key});
}

std::string require_string(const GgufFile& file, const std::string_view key) {
    const auto& value = require_value(file, key);
    const auto* string_value = std::get_if<std::string>(&value);
    if (string_value == nullptr) {
        throw std::runtime_error("Dory2 GGUF: expected string: " + std::string{key});
    }
    return *string_value;
}

bool require_bool(const GgufFile& file, const std::string_view key) {
    const auto& value = require_value(file, key);
    const auto* bool_value = std::get_if<bool>(&value);
    if (bool_value == nullptr) {
        throw std::runtime_error("Dory2 GGUF: expected boolean: " + std::string{key});
    }
    return *bool_value;
}

} // namespace

Dory2Metadata read_dory2_metadata(const GgufFile& file) {
    if (require_string(file, "general.architecture") != "dory2") {
        throw std::runtime_error("Dory2 GGUF: general.architecture must be dory2");
    }

    Dory2Metadata metadata;
    metadata.input_layer_count = require_unsigned(file, "dory2.input_layer_count");
    metadata.recurrent_layer_count = require_unsigned(file, "dory2.recurrent_layer_count");
    metadata.output_layer_count = require_unsigned(file, "dory2.output_layer_count");
    metadata.num_loops = require_unsigned(file, "dory2.num_loops");
    metadata.max_loops = require_unsigned(file, "dory2.loop_conditioning.max_loops");

    metadata.hidden_size = require_unsigned(file, "dory2.embedding_length");
    metadata.attention_head_count = require_unsigned(file, "dory2.attention.head_count");
    metadata.attention_head_count_kv = require_unsigned(file, "dory2.attention.head_count_kv");
    metadata.attention_head_size = require_unsigned(file, "dory2.attention.key_length");
    const auto value_head_size = require_unsigned(file, "dory2.attention.value_length");
    if (value_head_size != metadata.attention_head_size) {
        throw std::runtime_error("Dory2 GGUF: key/value attention head sizes must match");
    }
    metadata.feed_forward_size = require_unsigned(file, "dory2.feed_forward_length");
    metadata.conditioning_hidden_size =
        require_unsigned(file, "dory2.loop_conditioning.hidden_size");
    metadata.adapter_rank = require_unsigned(file, "dory2.loop_adapter_rank");
    metadata.input_mixing = require_bool(file, "dory2.loop_input_mixing");

    metadata.conv_kernel = require_unsigned(file, "dory2.ssm.conv_kernel");
    metadata.inner_size = require_unsigned(file, "dory2.ssm.inner_size");
    metadata.state_size = require_unsigned(file, "dory2.ssm.state_size");
    metadata.timestep_rank = require_unsigned(file, "dory2.ssm.time_step_rank");
    metadata.group_count = require_unsigned(file, "dory2.ssm.group_count");
    metadata.householder_count = require_unsigned(file, "dory2.ssm.householder_count");

    metadata.layer_pattern = require_string(file, "dory2.layer_pattern");
    const auto cache_mode = require_string(file, "dory2.recurrent_kv_cache_mode");
    if (cache_mode == "per_loop") {
        metadata.cache_mode = RecurrentKvCacheMode::per_loop;
    } else if (cache_mode == "last_loop") {
        metadata.cache_mode = RecurrentKvCacheMode::last_loop;
    } else {
        throw std::runtime_error("Dory2 GGUF: unsupported recurrent KV cache mode");
    }

    // The reference converter rejects non-relu2 models and fused QKV before writing GGUF.
    // Tensor-level verification remains a separate model-inventory validation step.
    metadata.relu2_activation = true;
    metadata.fused_qkv = false;
    return metadata;
}

} // namespace doryx
