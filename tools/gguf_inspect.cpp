#include "doryx/dory2_gguf_adapter.hpp"
#include "doryx/dory2_metadata.hpp"
#include "doryx/dory2_tensor_inventory.hpp"
#include "doryx/gguf_reader.hpp"
#include "doryx/gguf_storage.hpp"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <string_view>
#include <type_traits>
#include <variant>

int main(int argc, char** argv) {
    const bool validate_dory2 = argc == 3 && std::string_view{argv[1]} == "--dory2";
    if ((!validate_dory2 && argc != 2) || (validate_dory2 && argc != 3)) {
        std::cerr << "Usage: doryx-gguf-inspect [--dory2] <model.gguf>\n";
        return 2;
    }

    const char* input_path = argv[validate_dory2 ? 2 : 1];
    try {
        const std::filesystem::path path{input_path};
        const auto file_size = std::filesystem::file_size(path);
        std::ifstream input(path, std::ios::binary);
        if (!input) {
            throw std::runtime_error("Unable to open input file");
        }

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
            for (const auto& name : inventory.missing_required) {
                std::cout << "  MISSING " << name << '\n';
            }
            for (const auto& name : inventory.missing_optional) {
                std::cout << "  optional " << name << '\n';
            }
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
            if (!inventory.complete()) {
                return 1;
            }
        }

        std::cout << "\nMetadata\n";
        for (const auto& [key, value] : model.metadata) {
            std::cout << "  " << key << " = ";
            std::visit([](const auto& item) {
                using T = std::decay_t<decltype(item)>;
                if constexpr (std::is_same_v<T, std::string>) {
                    std::cout << '"' << item << '"';
                } else if constexpr (std::is_same_v<T, bool>) {
                    std::cout << (item ? "true" : "false");
                } else if constexpr (std::is_same_v<T, doryx::GgufArraySummary>) {
                    std::cout << "array(type=" << static_cast<std::uint32_t>(item.element_type)
                              << ", count=" << item.element_count << ')';
                } else {
                    std::cout << item;
                }
            }, value);
            std::cout << '\n';
        }

        std::cout << "\nTensor inventory\n";
        for (const auto& tensor : model.tensors) {
            std::cout << "  " << tensor.name << " [";
            for (std::size_t i = 0; i < tensor.dimensions.size(); ++i) {
                if (i != 0) {
                    std::cout << ", ";
                }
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
