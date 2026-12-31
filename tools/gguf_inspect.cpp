#include "doryx/gguf_reader.hpp"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <type_traits>
#include <variant>

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "Usage: doryx-gguf-inspect <model.gguf>\n";
        return 2;
    }

    try {
        const std::filesystem::path path{argv[1]};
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
