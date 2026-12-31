#include "doryx/backend.hpp"
#include "doryx/dory2_metadata.hpp"
#include "doryx/dory2_gguf_adapter.hpp"
#include "doryx/dory2_tensor_inventory.hpp"
#include "doryx/gguf_reader.hpp"
#include "doryx/gguf_storage.hpp"
#include "doryx/gguf_tensor_reader.hpp"
#include "doryx/gguf_dequantize.hpp"
#include "doryx/model_config.hpp"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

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

doryx::GgufFile make_dory2_gguf_metadata(const std::string& pattern) {
    doryx::GgufFile file;
    file.metadata.emplace("general.architecture", std::string{"dory2"});
    file.metadata.emplace("dory2.input_layer_count", std::uint64_t{14});
    file.metadata.emplace("dory2.recurrent_layer_count", std::uint64_t{24});
    file.metadata.emplace("dory2.output_layer_count", std::uint64_t{14});
    file.metadata.emplace("dory2.num_loops", std::uint64_t{2});
    file.metadata.emplace("dory2.loop_conditioning.max_loops", std::uint64_t{4});
    file.metadata.emplace("dory2.embedding_length", std::uint64_t{256});
    file.metadata.emplace("dory2.attention.head_count", std::uint64_t{8});
    file.metadata.emplace("dory2.attention.head_count_kv", std::uint64_t{2});
    file.metadata.emplace("dory2.attention.key_length", std::uint64_t{32});
    file.metadata.emplace("dory2.attention.value_length", std::uint64_t{32});
    file.metadata.emplace("dory2.feed_forward_length", std::uint64_t{1024});
    file.metadata.emplace("dory2.loop_conditioning.hidden_size", std::uint64_t{128});
    file.metadata.emplace("dory2.loop_adapter_rank", std::uint64_t{16});
    file.metadata.emplace("dory2.loop_input_mixing", false);
    file.metadata.emplace("dory2.ssm.conv_kernel", std::uint64_t{4});
    file.metadata.emplace("dory2.ssm.inner_size", std::uint64_t{256});
    file.metadata.emplace("dory2.ssm.state_size", std::uint64_t{64});
    file.metadata.emplace("dory2.ssm.time_step_rank", std::uint64_t{8});
    file.metadata.emplace("dory2.ssm.group_count", std::uint64_t{2});
    file.metadata.emplace("dory2.ssm.householder_count", std::uint64_t{2});
    file.metadata.emplace("dory2.layer_pattern", pattern);
    file.metadata.emplace("dory2.recurrent_kv_cache_mode", std::string{"per_loop"});
    return file;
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
    metadata.attention_head_count = 8;
    metadata.attention_head_count_kv = 2;
    metadata.attention_head_size = 32;
    metadata.feed_forward_size = 1024;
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

    const auto backends = doryx::discover_backends();
    const auto cpu_backend = std::find_if(backends.begin(), backends.end(),
        [](const auto& backend) { return backend.kind == BackendKind::cpu_reference; });
    const auto gpu_backend = std::find_if(backends.begin(), backends.end(),
        [](const auto& backend) { return backend.kind == BackendKind::sycl_level_zero; });
    assert(cpu_backend != backends.end() && cpu_backend->available);
    assert(gpu_backend != backends.end());
    assert(doryx::backend_capabilities(BackendKind::cpu_reference).available);
#ifndef DORYX_ENABLE_SYCL
    assert(!gpu_backend->available);
    std::string gpu_detail;
    assert(!doryx::sycl_level_zero_smoke_test(gpu_detail));
    assert(!gpu_detail.empty());
#endif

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


    const auto dory2_file = make_dory2_gguf_metadata(pattern);
    const auto adapted = doryx::read_dory2_metadata(dory2_file);
    assert(doryx::validate_dory2_metadata(adapted) == doryx::Dory2MetadataError::none);
    assert(adapted.hidden_size == 256);
    assert(adapted.state_size == 64);
    assert(adapted.layer_pattern == pattern);

    expect_gguf_error([&] {
        auto invalid = dory2_file;
        invalid.metadata.erase("dory2.num_loops");
        static_cast<void>(doryx::read_dory2_metadata(invalid));
    });
    expect_gguf_error([&] {
        auto invalid = dory2_file;
        invalid.metadata["general.architecture"] = std::string{"llama"};
        static_cast<void>(doryx::read_dory2_metadata(invalid));
    });
    expect_gguf_error([&] {
        auto invalid = dory2_file;
        invalid.metadata["dory2.recurrent_kv_cache_mode"] = std::string{"unknown"};
        static_cast<void>(doryx::read_dory2_metadata(invalid));
    });


    // The reference loader requires a distinct set of tensors for each physical
    // layer kind. Construct a synthetic complete inventory from the manifest.
    doryx::GgufFile tensor_file;
    tensor_file.metadata.emplace("tokenizer.ggml.tokens",
        doryx::GgufArraySummary{doryx::GgufValueType::string, 32000});
    const auto manifest = doryx::inspect_dory2_tensors(adapted, tensor_file);
    for (const auto& name : manifest.required) {
        doryx::GgufTensorInfo tensor;
        tensor.name = name;
        tensor.dimensions = manifest.expected_dimensions.at(name);
        tensor_file.tensors.push_back(std::move(tensor));
    }
    const auto complete_inventory = doryx::inspect_dory2_tensors(adapted, tensor_file);
    assert(complete_inventory.complete());
    assert(complete_inventory.missing_optional.size() == 3);
    assert(complete_inventory.shape_mismatches.empty());
    assert(std::find(complete_inventory.missing_optional.begin(),
                     complete_inventory.missing_optional.end(), "output.weight") !=
           complete_inventory.missing_optional.end());
    assert(std::find(complete_inventory.missing_optional.begin(),
                     complete_inventory.missing_optional.end(), "loop_input_mix.weight") !=
           complete_inventory.missing_optional.end());
    assert(std::find(complete_inventory.missing_optional.begin(),
                     complete_inventory.missing_optional.end(), "loop_input_mix.bias") !=
           complete_inventory.missing_optional.end());
    assert(std::find(complete_inventory.required.begin(), complete_inventory.required.end(),
                     "blk.14.ssm_a") != complete_inventory.required.end());
    assert(std::find(complete_inventory.required.begin(), complete_inventory.required.end(),
                     "blk.23.attn_output.weight") != complete_inventory.required.end());


    auto wrong_shape_file = tensor_file;
    for (auto& tensor : wrong_shape_file.tensors) {
        if (tensor.name == "blk.14.ssm_conv1d.weight") {
            tensor.dimensions[0] += 1;
        }
    }
    const auto wrong_shape_inventory = doryx::inspect_dory2_tensors(adapted, wrong_shape_file);
    assert(!wrong_shape_inventory.complete());
    assert(wrong_shape_inventory.shape_mismatches.size() == 1);
    assert(wrong_shape_inventory.shape_mismatches[0].name == "blk.14.ssm_conv1d.weight");

    tensor_file.tensors.erase(
        std::remove_if(tensor_file.tensors.begin(), tensor_file.tensors.end(),
            [](const auto& tensor) { return tensor.name == "blk.14.ssm_conv1d.weight"; }),
        tensor_file.tensors.end());
    const auto incomplete_inventory = doryx::inspect_dory2_tensors(adapted, tensor_file);
    assert(!incomplete_inventory.complete());
    assert(std::find(incomplete_inventory.missing_required.begin(),
                     incomplete_inventory.missing_required.end(),
                     "blk.14.ssm_conv1d.weight") != incomplete_inventory.missing_required.end());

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

    const auto storage = doryx::validate_gguf_storage(parsed, fixture.size());
    const auto fixture_path = std::filesystem::temp_directory_path() / "doryx-tensor-row-test.gguf";
    {
        std::ofstream output(fixture_path, std::ios::binary | std::ios::trunc);
        output.write(fixture.data(), static_cast<std::streamsize>(fixture.size()));
        assert(output.good());
    }
    const auto row_zero = doryx::read_gguf_tensor_row(fixture_path, parsed, "embedding.weight", 0);
    const auto row_two = doryx::read_gguf_tensor_row(fixture_path, parsed, "embedding.weight", 2);
    assert(row_zero.size() == 8);
    assert(row_two.size() == 8);
    assert(std::all_of(row_zero.begin(), row_zero.end(), [](auto byte) { return byte == std::byte{0}; }));
    bool row_out_of_range = false;
    try {
        static_cast<void>(doryx::read_gguf_tensor_row(fixture_path, parsed, "embedding.weight", 3));
    } catch (const std::out_of_range&) {
        row_out_of_range = true;
    }
    assert(row_out_of_range);
    bool missing_tensor = false;
    try {
        static_cast<void>(doryx::read_gguf_tensor_row(fixture_path, parsed, "missing.weight", 0));
    } catch (const std::invalid_argument&) {
        missing_tensor = true;
    }
    assert(missing_tensor);
    std::filesystem::remove(fixture_path);
    assert(storage.valid());
    assert(storage.validated_tensors == 1);
    assert(storage.known_tensor_bytes == 24);
    assert(doryx::ggml_row_size(2, 64) == 36);
    assert(doryx::ggml_row_size(12, 512) == 288);
    assert(doryx::ggml_row_size(40, 128) == 72);
    assert(doryx::ggml_row_size(39, 64) == 34);
    assert(doryx::ggml_type_layout(30)->block_bytes == 2);
    assert(doryx::ggml_type_layout(143)->block_bytes == 28);

    bool invalid_row = false;
    try {
        static_cast<void>(doryx::ggml_row_size(2, 31));
    } catch (const std::invalid_argument&) {
        invalid_row = true;
    }
    assert(invalid_row);

    auto overlapping = parsed;
    auto second = overlapping.tensors.front();
    second.name = "overlap.weight";
    overlapping.tensors.push_back(second);
    const auto overlap_report = doryx::validate_gguf_storage(overlapping, fixture.size());
    assert(!overlap_report.valid());
    assert(std::any_of(overlap_report.issues.begin(), overlap_report.issues.end(),
        [](const auto& issue) { return issue.message.find("overlaps") != std::string::npos; }));

    auto out_of_range = parsed;
    out_of_range.tensors.front().dimensions = {100};
    const auto bounds_report = doryx::validate_gguf_storage(out_of_range, fixture.size());
    assert(!bounds_report.valid());

    auto unknown = parsed;
    unknown.tensors.front().tensor_type = 999;
    const auto unknown_report = doryx::validate_gguf_storage(unknown, fixture.size());
    assert(unknown_report.valid());
    assert(unknown_report.unsupported_tensors == 1);
    assert(unknown_report.issues.front().severity == doryx::GgufStorageIssue::Severity::warning);


    // Verify scalar and quantized CPU reference dequantization on known encodings.
    doryx::GgufFile decode_file;
    doryx::GgufTensorInfo decode_tensor;
    decode_tensor.name = "decode.weight";
    decode_tensor.dimensions = {32};
    decode_tensor.tensor_type = 2; // Q4_0
    decode_file.tensors.push_back(decode_tensor);
    std::vector<std::byte> q4_row(18, std::byte{0});
    q4_row[0] = std::byte{0x00}; q4_row[1] = std::byte{0x3c}; // fp16 scale = 1
    for (std::size_t i = 2; i < q4_row.size(); ++i) q4_row[i] = std::byte{0x98};
    const auto q4_values = doryx::dequantize_gguf_tensor_row(decode_file, "decode.weight", q4_row);
    assert(q4_values.size() == 32);
    assert(q4_values[0] == 0.0F && q4_values[1] == 0.0F);
    assert(q4_values[16] == 1.0F && q4_values[17] == 1.0F);

    decode_file.tensors.front().tensor_type = 8; // Q8_0
    std::vector<std::byte> q8_row(34, std::byte{0});
    q8_row[0] = std::byte{0x00}; q8_row[1] = std::byte{0x3c};
    q8_row[2] = std::byte{0xff}; q8_row[3] = std::byte{0x02};
    const auto q8_values = doryx::dequantize_gguf_tensor_row(decode_file, "decode.weight", q8_row);
    assert(q8_values[0] == -1.0F && q8_values[1] == 2.0F);

    decode_file.tensors.front().tensor_type = 1; // F16
    decode_file.tensors.front().dimensions = {2};
    const std::vector<std::byte> f16_row{std::byte{0x00},std::byte{0x3c},
                                         std::byte{0x00},std::byte{0xc0}};
    const auto f16_values = doryx::dequantize_gguf_tensor_row(decode_file, "decode.weight", f16_row);
    assert(f16_values[0] == 1.0F && f16_values[1] == -2.0F);

    // K-quant known-value fixtures: one 256-element super-block each.
    decode_file.tensors.front().dimensions = {256};
    decode_file.tensors.front().tensor_type = 12; // Q4_K
    std::vector<std::byte> q4k_row(144, std::byte{0});
    q4k_row[0] = std::byte{0x00}; q4k_row[1] = std::byte{0x3c}; // d = 1
    q4k_row[4] = std::byte{1}; q4k_row[5] = std::byte{1}; // first two 6-bit scales = 1
    q4k_row[16] = std::byte{0x21};
    const auto q4k_values = doryx::dequantize_gguf_tensor_row(decode_file, "decode.weight", q4k_row);
    assert(q4k_values[0] == 1.0F && q4k_values[32] == 2.0F);

    decode_file.tensors.front().tensor_type = 13; // Q5_K
    std::vector<std::byte> q5k_row(176, std::byte{0});
    q5k_row[0] = std::byte{0x00}; q5k_row[1] = std::byte{0x3c};
    q5k_row[4] = std::byte{1}; q5k_row[5] = std::byte{1};
    q5k_row[48] = std::byte{0x21};
    const auto q5k_values = doryx::dequantize_gguf_tensor_row(decode_file, "decode.weight", q5k_row);
    assert(q5k_values[0] == 1.0F && q5k_values[32] == 2.0F);

    decode_file.tensors.front().tensor_type = 14; // Q6_K
    std::vector<std::byte> q6k_row(210, std::byte{0});
    q6k_row[192] = std::byte{1}; // first signed 8-bit subgroup scale
    q6k_row[208] = std::byte{0x00}; q6k_row[209] = std::byte{0x3c}; // d = 1
    const auto q6k_values = doryx::dequantize_gguf_tensor_row(decode_file, "decode.weight", q6k_row);
    assert(q6k_values[0] == -32.0F);

    decode_file.tensors.front().tensor_type = 999;
    bool unsupported_decode = false;
    try {
        static_cast<void>(doryx::dequantize_gguf_tensor_row(decode_file, "decode.weight", f16_row));
    } catch (const std::invalid_argument&) { unsupported_decode = true; }
    assert(unsupported_decode);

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
