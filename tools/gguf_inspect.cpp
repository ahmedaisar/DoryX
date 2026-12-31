#include "doryx/dory2_gguf_adapter.hpp"
#include "doryx/dory2_metadata.hpp"
#include "doryx/dory2_tensor_inventory.hpp"
#include "doryx/gguf_reader.hpp"
#include "doryx/gguf_storage.hpp"
#include "doryx/gguf_tensor_reader.hpp"
#include "doryx/gguf_dequantize.hpp"
#include "doryx/cpu_ops.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <string_view>
#include <type_traits>
#include <variant>

namespace {
bool supported_dequant_type(const std::uint32_t type) {
    switch (type) {
    case 0: case 1: case 2: case 3: case 6: case 7: case 8:
    case 12: case 13: case 14: case 30:
        return true;
    default:
        return false;
    }
}

std::uint64_t tensor_row_count(const doryx::GgufTensorInfo& tensor) {
    std::uint64_t rows = 1;
    for (std::size_t i = 1; i < tensor.dimensions.size(); ++i) {
        if (tensor.dimensions[i] == 0 ||
            rows > std::numeric_limits<std::uint64_t>::max() / tensor.dimensions[i]) {
            throw std::runtime_error("Invalid or overflowing row count for tensor " + tensor.name);
        }
        rows *= tensor.dimensions[i];
    }
    return rows;
}

void validate_sampled_decoding(const std::filesystem::path& path, const doryx::GgufFile& model) {
    std::map<std::uint32_t, std::uint64_t> unsupported_by_type;
    std::uint64_t decoded_tensors = 0;
    std::uint64_t decoded_rows = 0;
    std::uint64_t decoded_values = 0;
    float global_min = std::numeric_limits<float>::infinity();
    float global_max = -std::numeric_limits<float>::infinity();

    for (const auto& tensor : model.tensors) {
        if (!supported_dequant_type(tensor.tensor_type)) {
            ++unsupported_by_type[tensor.tensor_type];
            continue;
        }
        if (tensor.dimensions.empty()) {
            throw std::runtime_error("Tensor has no dimensions: " + tensor.name);
        }
        const auto rows = tensor_row_count(tensor);
        const auto last = rows - 1;
        const std::uint64_t sample_indices[] = {0, last};
        const std::size_t sample_count = rows == 1 ? 1 : 2;
        for (std::size_t sample = 0; sample < sample_count; ++sample) {
            const auto encoded = doryx::read_gguf_tensor_row(path, model, tensor.name,
                                                             sample_indices[sample]);
            const auto values = doryx::dequantize_gguf_tensor_row(model, tensor.name, encoded);
            for (const float value : values) {
                if (!std::isfinite(value)) {
                    throw std::runtime_error("Non-finite decoded value in tensor " + tensor.name);
                }
                global_min = std::min(global_min, value);
                global_max = std::max(global_max, value);
                ++decoded_values;
            }
            ++decoded_rows;
        }
        ++decoded_tensors;
    }

    std::cout << "\nSampled tensor dequantization: "
              << (unsupported_by_type.empty() ? "all tensor types supported" : "partial - unsupported types present") << '\n'
              << "Decoded tensors: " << decoded_tensors << '\n'
              << "Decoded rows: " << decoded_rows << '\n'
              << "Decoded values: " << decoded_values << '\n';
    if (decoded_values != 0) {
        std::cout << "Decoded value range: [" << global_min << ", " << global_max << "]\n";
    }
    std::uint64_t unsupported_tensors = 0;
    for (const auto& [type, count] : unsupported_by_type) {
        unsupported_tensors += count;
        std::cout << "Unsupported dequantization type " << type << ": " << count << " tensors\n";
    }
    std::cout << "Unsupported tensors: " << unsupported_tensors << '\n';
    if (decoded_tensors == 0 || unsupported_tensors != 0) {
        throw std::runtime_error("Sampled dequantization did not cover every tensor type in the checkpoint");
    }
}
void validate_real_matvec_smoke(const std::filesystem::path& path, const doryx::GgufFile& model) {
    struct Case { const char* name; std::uint32_t type; std::uint64_t output_width; };
    constexpr Case cases[] = {
        {"blk.0.attn_gate.weight", 12, 3072},
        {"blk.0.attn_v.weight", 14, 9216}
    };
    for (const auto& test : cases) {
        const auto found = std::find_if(model.tensors.begin(), model.tensors.end(),
            [&](const auto& tensor) { return tensor.name == test.name; });
        if (found == model.tensors.end() || found->dimensions.size() != 2 ||
            found->dimensions[0] != 3072 || found->dimensions[1] != test.output_width ||
            found->tensor_type != test.type) {
            throw std::runtime_error(std::string("Unexpected checkpoint tensor descriptor for matvec smoke: ") + test.name);
        }
        std::vector<float> input(static_cast<std::size_t>(found->dimensions[0]));
        for (std::size_t i = 0; i < input.size(); ++i) {
            input[i] = 0.1F * std::sin(static_cast<float>(i) * 0.017F);
        }
        const auto output = doryx::gguf_matvec(path, model, test.name, input);
        float minimum = std::numeric_limits<float>::infinity();
        float maximum = -std::numeric_limits<float>::infinity();
        for (const float value : output) {
            if (!std::isfinite(value)) {
                throw std::runtime_error(std::string("Non-finite real-checkpoint matvec output: ") + test.name);
            }
            minimum = std::min(minimum, value);
            maximum = std::max(maximum, value);
        }
        std::cout << "Matvec smoke " << test.name << ": " << output.size()
                  << " outputs, finite range [" << minimum << ", " << maximum << "]\\n";
    }
}

} // namespace

int main(int argc, char** argv) {
    bool validate_dory2 = false;
    bool decode_samples = false;
    bool matvec_smoke = false;
    const char* input_path = nullptr;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg{argv[i]};
        if (arg == "--dory2") validate_dory2 = true;
        else if (arg == "--decode-samples") decode_samples = true;
        else if (arg == "--matvec-smoke") matvec_smoke = true;
        else if (!arg.empty() && arg.front() == '-') {
            std::cerr << "Unknown option: " << arg << '\n';
            return 2;
        } else if (input_path == nullptr) input_path = argv[i];
        else {
            std::cerr << "Only one input GGUF path may be supplied\n";
            return 2;
        }
    }
    if (input_path == nullptr) {
        std::cerr << "Usage: doryx-gguf-inspect [--dory2] [--decode-samples] [--matvec-smoke] <model.gguf>\n";
        return 2;
    }

    try {
        const std::filesystem::path path{input_path};
        const auto file_size = std::filesystem::file_size(path);
        std::ifstream input(path, std::ios::binary);
        if (!input) throw std::runtime_error("Unable to open input file");

        const auto model = doryx::GgufReader::read(input, file_size);
        std::cout << "GGUF version: " << model.version << '\n'
                  << "File size: " << file_size << " bytes\n"
                  << "Alignment: " << model.alignment << '\n'
                  << "Tensor data offset: " << model.data_offset << '\n'
                  << "Metadata entries: " << model.metadata.size() << '\n'
                  << "Tensors: " << model.tensors.size() << '\n';

        const auto storage = doryx::validate_gguf_storage(model, file_size);
        std::cout << "\nGGUF storage validation: " << (storage.valid() ? "valid" : "INVALID") << '\n'
                  << "Validated tensors: " << storage.validated_tensors << '\n'
                  << "Unsupported tensors: " << storage.unsupported_tensors << '\n'
                  << "Known tensor bytes: " << storage.known_tensor_bytes << '\n';
        for (const auto& issue : storage.issues) {
            std::cout << "  "
                      << (issue.severity == doryx::GgufStorageIssue::Severity::error ? "ERROR" : "WARNING")
                      << " " << issue.tensor_name << ": " << issue.message << '\n';
        }
        if (!storage.valid()) return 1;

        if (validate_dory2) {
            const auto metadata = doryx::read_dory2_metadata(model);
            const auto validation = doryx::validate_dory2_metadata(metadata);
            if (validation != doryx::Dory2MetadataError::none) {
                throw std::runtime_error("Dory2 metadata validation failed (error code " +
                    std::to_string(static_cast<int>(validation)) + ")");
            }
            const auto inventory = doryx::inspect_dory2_tensors(metadata, model);
            std::cout << "\nDory2 tensor inventory: "
                      << (inventory.complete() ? "complete" : "INCOMPLETE") << '\n'
                      << "Required tensors: " << inventory.required.size() << '\n'
                      << "Missing required: " << inventory.missing_required.size() << '\n'
                      << "Missing optional: " << inventory.missing_optional.size() << '\n'
                      << "Shape mismatches: " << inventory.shape_mismatches.size() << '\n';
            for (const auto& name : inventory.missing_required) std::cout << "  MISSING " << name << '\n';
            for (const auto& name : inventory.missing_optional) std::cout << "  optional " << name << '\n';
            for (const auto& mismatch : inventory.shape_mismatches) {
                std::cout << "  SHAPE " << mismatch.name << " expected [";
                for (std::size_t i = 0; i < mismatch.expected.size(); ++i) {
                    if (i != 0) std::cout << ", ";
                    std::cout << mismatch.expected[i];
                }
                std::cout << "] actual [";
                for (std::size_t i = 0; i < mismatch.actual.size(); ++i) {
                    if (i != 0) std::cout << ", ";
                    std::cout << mismatch.actual[i];
                }
                std::cout << "]\n";
            }
            if (!inventory.complete()) return 1;
        }

        if (decode_samples) validate_sampled_decoding(path, model);
        if (matvec_smoke) validate_real_matvec_smoke(path, model);

        std::cout << "\nMetadata\n";
        for (const auto& [key, value] : model.metadata) {
            std::cout << "  " << key << " = ";
            std::visit([](const auto& item) {
                using T = std::decay_t<decltype(item)>;
                if constexpr (std::is_same_v<T, std::string>) std::cout << '"' << item << '"';
                else if constexpr (std::is_same_v<T, bool>) std::cout << (item ? "true" : "false");
                else if constexpr (std::is_same_v<T, doryx::GgufArraySummary>) {
                    std::cout << "array(type=" << static_cast<std::uint32_t>(item.element_type)
                              << ", count=" << item.element_count << ')';
                } else std::cout << item;
            }, value);
            std::cout << '\n';
        }

        std::cout << "\nTensor inventory\n";
        for (const auto& tensor : model.tensors) {
            std::cout << "  " << tensor.name << " [";
            for (std::size_t i = 0; i < tensor.dimensions.size(); ++i) {
                if (i != 0) std::cout << ", ";
                std::cout << tensor.dimensions[i];
            }
            std::cout << "] type=" << tensor.tensor_type << " offset=" << tensor.offset << '\n';
        }
    } catch (const std::exception& error) {
        std::cerr << "GGUF inspection failed: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
