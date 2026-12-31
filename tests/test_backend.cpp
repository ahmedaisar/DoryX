#include "doryx/backend.hpp"
#include "doryx/dory2_metadata.hpp"
#include "doryx/model_config.hpp"

#include <cassert>
#include <string>
#include <string_view>

namespace {

doryx::Dory2Metadata make_valid_metadata(std::string& pattern) {
    pattern.assign(14, 'M');
    pattern += std::string(9, 'M') + std::string(3, '*') + std::string(12, '-');
    pattern += std::string(11, '-') + std::string(3, '*');

    doryx::Dory2Metadata metadata;
    metadata.input_layer_count = 14;
    metadata.recurrent_layer_count = 24;
    metadata.output_layer_count = 14;
    metadata.num_loops = 2;
    metadata.max_loops = 4;
    metadata.hidden_size = 256;
    metadata.conditioning_hidden_size = 128;
    metadata.adapter_rank = 16;
    metadata.conv_kernel = 4;
    metadata.inner_size = 256;
    metadata.state_size = 64;
    metadata.timestep_rank = 8;
    metadata.group_count = 2;
    metadata.householder_count = 2;
    metadata.layer_pattern = pattern;
    return metadata;
}

} // namespace

int main() {
    using doryx::BackendKind;
    assert(doryx::to_string(BackendKind::none) == std::string_view{"none"});
    assert(doryx::to_string(BackendKind::cpu_reference) == std::string_view{"cpu-reference"});
    assert(doryx::to_string(BackendKind::sycl_level_zero) == std::string_view{"sycl-level-zero"});

    using Model = doryx::Dory2ModelConfig;
    assert(Model::valid_loop_count(1));
    assert(Model::valid_loop_count(4));
    assert(!Model::valid_loop_count(0));
    assert(!Model::valid_loop_count(5));
    assert(Model::effective_layer_visits(1) == 52);
    assert(Model::effective_layer_visits(2) == 76);
    assert(Model::effective_layer_visits(3) == 100);
    assert(Model::effective_layer_visits(4) == 124);
    assert(Model::maximum_context_tokens == 262144);

    std::string pattern;
    auto metadata = make_valid_metadata(pattern);
    assert(pattern.size() == Model::unique_layer_count);
    assert(doryx::validate_dory2_metadata(metadata) == doryx::Dory2MetadataError::none);

    metadata.num_loops = 5;
    assert(doryx::validate_dory2_metadata(metadata) ==
           doryx::Dory2MetadataError::invalid_loop_configuration);

    metadata.num_loops = 2;
    metadata.layer_pattern = std::string_view{"invalid"};
    assert(doryx::validate_dory2_metadata(metadata) ==
           doryx::Dory2MetadataError::invalid_layer_pattern);

    metadata.layer_pattern = pattern;
    metadata.state_size = 0;
    assert(doryx::validate_dory2_metadata(metadata) ==
           doryx::Dory2MetadataError::invalid_recurrent_dimensions);

    metadata.state_size = 64;
    metadata.relu2_activation = false;
    assert(doryx::validate_dory2_metadata(metadata) ==
           doryx::Dory2MetadataError::unsupported_activation);

    metadata.relu2_activation = true;
    metadata.fused_qkv = true;
    assert(doryx::validate_dory2_metadata(metadata) ==
           doryx::Dory2MetadataError::fused_qkv_not_supported);

    metadata.fused_qkv = false;
    metadata.cache_mode = doryx::RecurrentKvCacheMode::last_loop;
    assert(doryx::validate_dory2_metadata(metadata) == doryx::Dory2MetadataError::none);
}
