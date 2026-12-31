#include "doryx/dory2_tensor_inventory.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace doryx {
namespace {

void add_weight(
    Dory2TensorInventory& inventory,
    const std::string& base,
    std::vector<std::uint64_t> dimensions,
    const bool optional = false) {
    const auto name = base + ".weight";
    (optional ? inventory.optional : inventory.required).push_back(name);
    inventory.expected_dimensions.emplace(name, std::move(dimensions));
}

void add_bias(
    Dory2TensorInventory& inventory,
    const std::string& base,
    std::vector<std::uint64_t> dimensions,
    const bool optional = false) {
    const auto name = base + ".bias";
    (optional ? inventory.optional : inventory.required).push_back(name);
    inventory.expected_dimensions.emplace(name, std::move(dimensions));
}

void add_linear(
    Dory2TensorInventory& inventory,
    const std::string& base,
    const std::uint64_t input,
    const std::uint64_t output,
    const bool optional = false) {
    add_weight(inventory, base, {input, output}, optional);
    add_bias(inventory, base, {output}, optional);
}

} // namespace

Dory2TensorInventory inspect_dory2_tensors(
    const Dory2Metadata& metadata,
    const GgufFile& file) {
    Dory2TensorInventory inventory;

    const auto tokens = file.metadata.find("tokenizer.ggml.tokens");
    if (tokens == file.metadata.end()) {
        throw std::runtime_error("Dory2 GGUF: tokenizer.ggml.tokens is required for shape validation");
    }
    const auto* token_array = std::get_if<GgufArraySummary>(&tokens->second);
    if (token_array == nullptr || token_array->element_type != GgufValueType::string ||
        token_array->element_count == 0) {
        throw std::runtime_error("Dory2 GGUF: tokenizer.ggml.tokens must be a non-empty string array");
    }

    const auto hidden = static_cast<std::uint64_t>(metadata.hidden_size);
    const auto cond = static_cast<std::uint64_t>(metadata.conditioning_hidden_size);
    const auto rank = static_cast<std::uint64_t>(metadata.adapter_rank);
    const auto inner = static_cast<std::uint64_t>(metadata.inner_size);
    const auto state = static_cast<std::uint64_t>(metadata.state_size);
    const auto timestep = static_cast<std::uint64_t>(metadata.timestep_rank);
    const auto groups = static_cast<std::uint64_t>(metadata.group_count);
    const auto householder = static_cast<std::uint64_t>(metadata.householder_count);
    const auto kernel = static_cast<std::uint64_t>(metadata.conv_kernel);
    const auto head_size = static_cast<std::uint64_t>(metadata.attention_head_size);
    const auto q_width = static_cast<std::uint64_t>(metadata.attention_head_count) * head_size;
    const auto kv_width = static_cast<std::uint64_t>(metadata.attention_head_count_kv) * head_size;
    const auto key_width = groups * state;
    const auto conv_width = householder * inner + (householder + 1) * key_width;

    add_weight(inventory, "token_embd", {hidden, token_array->element_count});
    add_weight(inventory, "output_norm", {hidden});
    add_weight(inventory, "output", {hidden, token_array->element_count}, true);

    add_linear(inventory, "loop_cond_up", 2 * cond, cond);
    add_linear(inventory, "loop_cond_down", cond, cond);
    add_linear(inventory, "loop_entry_gamma", cond, hidden);
    add_linear(inventory, "loop_entry_beta", cond, hidden);
    add_linear(inventory, "loop_exit_gate", cond, hidden);
    add_linear(inventory, "loop_input_mix", cond, hidden, !metadata.input_mixing);
    add_linear(inventory, "state_update", hidden, hidden);
    add_weight(inventory, "loop_entry_norm", {hidden});
    add_weight(inventory, "state_alpha", {hidden});

    for (std::size_t layer = 0; layer < metadata.layer_pattern.size(); ++layer) {
        const auto prefix = "blk." + std::to_string(layer) + ".";
        add_weight(inventory, prefix + "attn_norm", {hidden});

        if (layer >= metadata.input_layer_count) {
            add_linear(inventory, prefix + "loop_gamma", cond, hidden);
            add_linear(inventory, prefix + "loop_beta", cond, hidden);
            add_linear(inventory, prefix + "loop_gate", cond, hidden);
            if (rank != 0) {
                add_linear(inventory, prefix + "loop_adapter_gate", cond, rank);
                add_weight(inventory, prefix + "loop_adapter_up", {rank, hidden});
                add_weight(inventory, prefix + "loop_adapter_down", {hidden, rank});
            }
        }

        switch (metadata.layer_pattern[layer]) {
        case 'M':
            add_weight(inventory, prefix + "attn_q", {hidden, key_width});
            add_weight(inventory, prefix + "attn_k", {hidden, householder * key_width});
            add_weight(inventory, prefix + "attn_v", {hidden, householder * inner});
            add_weight(inventory, prefix + "attn_gate", {hidden, inner});
            add_weight(inventory, prefix + "ssm_alpha", {hidden, timestep});
            add_weight(inventory, prefix + "ssm_beta", {hidden, householder * timestep});
            inventory.required.push_back(prefix + "ssm_a");
            inventory.expected_dimensions.emplace(prefix + "ssm_a", std::vector<std::uint64_t>{timestep});
            inventory.required.push_back(prefix + "ssm_dt.bias");
            inventory.expected_dimensions.emplace(prefix + "ssm_dt.bias", std::vector<std::uint64_t>{timestep});
            add_weight(inventory, prefix + "ssm_conv1d", {kernel, conv_width});
            add_weight(inventory, prefix + "ssm_norm", {inner});
            add_weight(inventory, prefix + "ssm_out", {inner, hidden});
            break;
        case '*':
            add_weight(inventory, prefix + "attn_q", {hidden, q_width});
            add_weight(inventory, prefix + "attn_k", {hidden, kv_width});
            add_weight(inventory, prefix + "attn_v", {hidden, kv_width});
            add_weight(inventory, prefix + "attn_output", {q_width, hidden});
            break;
        case '-':
            add_weight(inventory, prefix + "ffn_up", {hidden, metadata.feed_forward_size});
            add_weight(inventory, prefix + "ffn_down", {metadata.feed_forward_size, hidden});
            break;
        default:
            inventory.missing_required.push_back(prefix + "<invalid-layer-kind>");
            break;
        }
    }

    std::unordered_map<std::string, const GgufTensorInfo*> present;
    present.reserve(file.tensors.size());
    for (const auto& tensor : file.tensors) {
        present.emplace(tensor.name, &tensor);
    }

    const auto check_names = [&](const std::vector<std::string>& names, std::vector<std::string>& missing) {
        for (const auto& name : names) {
            const auto found = present.find(name);
            if (found == present.end()) {
                missing.push_back(name);
                continue;
            }
            const auto expected = inventory.expected_dimensions.find(name);
            if (expected != inventory.expected_dimensions.end() &&
                found->second->dimensions != expected->second) {
                inventory.shape_mismatches.push_back(
                    {name, expected->second, found->second->dimensions});
            }
        }
    };

    check_names(inventory.required, inventory.missing_required);
    check_names(inventory.optional, inventory.missing_optional);
    return inventory;
}

} // namespace doryx
