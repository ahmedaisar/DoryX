#include "doryx/dory2_tensor_inventory.hpp"

#include <algorithm>
#include <string>
#include <unordered_set>
#include <utility>

namespace doryx {
namespace {

void add_linear(std::vector<std::string>& names, const std::string& base) {
    names.push_back(base + ".weight");
    names.push_back(base + ".bias");
}

void add_weight(std::vector<std::string>& names, const std::string& base) {
    names.push_back(base + ".weight");
}

} // namespace

Dory2TensorInventory inspect_dory2_tensors(
    const Dory2Metadata& metadata,
    const GgufFile& file) {
    Dory2TensorInventory inventory;

    add_weight(inventory.required, "token_embd");
    add_weight(inventory.required, "output_norm");
    inventory.optional.emplace_back("output.weight");

    add_linear(inventory.required, "loop_cond_up");
    add_linear(inventory.required, "loop_cond_down");
    add_linear(inventory.required, "loop_entry_gamma");
    add_linear(inventory.required, "loop_entry_beta");
    add_linear(inventory.required, "loop_exit_gate");
    if (metadata.input_mixing) {
        add_linear(inventory.required, "loop_input_mix");
    } else {
        inventory.optional.emplace_back("loop_input_mix.weight");
        inventory.optional.emplace_back("loop_input_mix.bias");
    }
    add_linear(inventory.required, "state_update");
    add_weight(inventory.required, "loop_entry_norm");
    add_weight(inventory.required, "state_alpha");

    for (std::size_t layer = 0; layer < metadata.layer_pattern.size(); ++layer) {
        const auto prefix = "blk." + std::to_string(layer) + ".";
        add_weight(inventory.required, prefix + "attn_norm");

        if (layer >= metadata.input_layer_count) {
            add_linear(inventory.required, prefix + "loop_gamma");
            add_linear(inventory.required, prefix + "loop_beta");
            add_linear(inventory.required, prefix + "loop_gate");
            if (metadata.adapter_rank != 0) {
                add_linear(inventory.required, prefix + "loop_adapter_gate");
                add_weight(inventory.required, prefix + "loop_adapter_up");
                add_weight(inventory.required, prefix + "loop_adapter_down");
            }
        }

        switch (metadata.layer_pattern[layer]) {
        case 'M':
            add_weight(inventory.required, prefix + "attn_q");
            add_weight(inventory.required, prefix + "attn_k");
            add_weight(inventory.required, prefix + "attn_v");
            add_weight(inventory.required, prefix + "attn_gate");
            add_weight(inventory.required, prefix + "ssm_alpha");
            add_weight(inventory.required, prefix + "ssm_beta");
            inventory.required.push_back(prefix + "ssm_a");
            inventory.required.push_back(prefix + "ssm_dt.bias");
            add_weight(inventory.required, prefix + "ssm_conv1d");
            add_weight(inventory.required, prefix + "ssm_norm");
            add_weight(inventory.required, prefix + "ssm_out");
            break;
        case '*':
            add_weight(inventory.required, prefix + "attn_q");
            add_weight(inventory.required, prefix + "attn_k");
            add_weight(inventory.required, prefix + "attn_v");
            add_weight(inventory.required, prefix + "attn_output");
            break;
        case '-':
            add_weight(inventory.required, prefix + "ffn_up");
            add_weight(inventory.required, prefix + "ffn_down");
            break;
        default:
            // The metadata validator owns pattern validity. Keep this function
            // deterministic and report an impossible marker as a missing sentinel.
            inventory.missing_required.push_back(prefix + "<invalid-layer-kind>");
            break;
        }
    }

    std::unordered_set<std::string> present;
    present.reserve(file.tensors.size());
    for (const auto& tensor : file.tensors) {
        present.emplace(tensor.name);
    }

    for (const auto& name : inventory.required) {
        if (!present.contains(name)) {
            inventory.missing_required.push_back(name);
        }
    }
    for (const auto& name : inventory.optional) {
        if (!present.contains(name)) {
            inventory.missing_optional.push_back(name);
        }
    }

    return inventory;
}

} // namespace doryx
