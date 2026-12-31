#include "doryx/backend.hpp"
#include "doryx/dory2_metadata.hpp"
#include "doryx/gguf_reader.hpp"
#include "doryx/model_config.hpp"

#include <cassert>
#include <cstdint>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

void append_u32(std::string& bytes, const std::uint32_t value) {
    for (unsigned int shift = 0; shift < 32; shift += 8) {
        bytes.push_back(static_cast<char>((value >> shift) & 0xffU));
    }
}

void append_u64(std::string& bytes, const std::uint64_t value) {
    for (unsigned int shift = 0; shift < 64; shift += 8) {
        bytes.push_back(static_cast<char>((value >> shift) & 0xffU));
    }
}

void append_string(std::string& bytes, const std::string_view value) {
    append_u64(bytes, value.size());
    bytes.append(value);
}

std::string make_gguf_fixture() {
    std::string bytes{"GGUF", 4};
    append_u32(bytes, 3);
    append_u64(bytes, 1);
    append_u64(bytes, 3);

    append_string(bytes, "general.alignment");
    append_u32(bytes, 4);
    append_u32(bytes, 32);

    append_string(bytes, "dory2.layer_pattern");
    append_u32(bytes, 8);
    append_string(bytes, "M*-");

    append_string(bytes, "tokenizer.ggml.tokens");
    append_u32(bytes, 9);
    append_u32(bytes, 8);
    append_u64(bytes, 2);
    append_string(bytes, "alpha");
    append_string(bytes, "beta");

    append_string(bytes, "embedding.weight");
    append_u32(bytes, 2);
    append_u64(bytes, 2);
    append_u64(bytes, 3);
    append_u32(bytes, 0);
    append_u64(bytes, 0);

    while (bytes.size() % 32 != 0) {
        bytes.push_back('\0');
    }
    bytes.append(24, '\0');
    return bytes;
}

template <typename Callback>
void expect_gguf_error(Callback&& callback) {
    bool threw = false;
    try {
        callback();
    } catch (const std::runtime_error&) {
        threw = true;
    }
    assert(threw);
}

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

    const auto fixture = make_gguf_fixture();
    std::istringstream valid_input(fixture, std::ios::binary);
    const auto parsed = doryx::GgufReader::read(valid_input, fixture.size());
    assert(parsed.version == 3);
    assert(parsed.alignment == 32);
    assert(parsed.data_offset % parsed.alignment == 0);
    assert(parsed.tensors.size() == 1);
    assert(parsed.tensors[0].name == "embedding.weight");
    assert(parsed.tensors[0].dimensions.size() == 2);
    assert(parsed.tensors[0].dimensions[0] == 2);
    assert(parsed.tensors[0].dimensions[1] == 3);
    assert(parsed.metadata.contains("dory2.layer_pattern"));
    assert(std::get<std::string>(parsed.metadata.at("dory2.layer_pattern")) == "M*-");
    const auto& tokens = std::get<doryx::GgufArraySummary>(
        parsed.metadata.at("tokenizer.ggml.tokens"));
    assert(tokens.element_type == doryx::GgufValueType::string);
    assert(tokens.element_count == 2);

    expect_gguf_error([] {
        const std::string invalid{"NOPE", 4};
        std::istringstream input(invalid, std::ios::binary);
        static_cast<void>(doryx::GgufReader::read(input, invalid.size()));
    });
    expect_gguf_error([] {
        const std::string truncated{"GGUF", 4};
        std::istringstream input(truncated, std::ios::binary);
        static_cast<void>(doryx::GgufReader::read(input, truncated.size()));
    });
}
