#include "doryx/gguf_tensor_reader.hpp"

#include "doryx/gguf_storage.hpp"

#include <algorithm>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>

namespace doryx {

std::vector<std::byte> read_gguf_tensor_row(
    const std::filesystem::path& path,
    const GgufFile& file,
    const std::string_view tensor_name,
    const std::uint64_t row_index) {
    const auto found = std::find_if(file.tensors.begin(), file.tensors.end(),
        [tensor_name](const auto& tensor) { return tensor.name == tensor_name; });
    if (found == file.tensors.end()) {
        throw std::invalid_argument("GGUF tensor not found: " + std::string{tensor_name});
    }
    const auto& tensor = *found;
    if (tensor.dimensions.empty() ||
        std::any_of(tensor.dimensions.begin(), tensor.dimensions.end(),
                    [](const auto dimension) { return dimension == 0; })) {
        throw std::invalid_argument("GGUF tensor has invalid dimensions: " + tensor.name);
    }

    std::uint64_t row_count = 1;
    for (std::size_t i = 1; i < tensor.dimensions.size(); ++i) {
        if (row_count > std::numeric_limits<std::uint64_t>::max() / tensor.dimensions[i]) {
            throw std::overflow_error("GGUF tensor row count overflow: " + tensor.name);
        }
        row_count *= tensor.dimensions[i];
    }
    if (row_index >= row_count) {
        throw std::out_of_range("GGUF tensor row index out of range: " + tensor.name);
    }

    const auto row_bytes = ggml_row_size(tensor.tensor_type, tensor.dimensions.front());
    if (row_bytes > std::numeric_limits<std::size_t>::max() ||
        row_bytes > static_cast<std::uint64_t>(std::numeric_limits<std::streamsize>::max())) {
        throw std::overflow_error("GGUF tensor row is too large: " + tensor.name);
    }
    if (row_index != 0 && row_bytes >
        (std::numeric_limits<std::uint64_t>::max() - tensor.offset) / row_index) {
        throw std::overflow_error("GGUF tensor row offset overflow: " + tensor.name);
    }
    const auto relative_offset = tensor.offset + row_index * row_bytes;
    if (file.data_offset > std::numeric_limits<std::uint64_t>::max() - relative_offset) {
        throw std::overflow_error("GGUF tensor absolute offset overflow: " + tensor.name);
    }
    const auto absolute_offset = file.data_offset + relative_offset;

    std::error_code error;
    const auto file_size = std::filesystem::file_size(path, error);
    if (error) {
        throw std::runtime_error("GGUF: unable to determine file size: " + path.string());
    }
    if (absolute_offset > file_size || row_bytes > file_size - absolute_offset) {
        throw std::runtime_error("GGUF tensor row extends beyond end of file: " + tensor.name);
    }
    if (absolute_offset > static_cast<std::uint64_t>(std::numeric_limits<std::streamoff>::max())) {
        throw std::overflow_error("GGUF tensor offset exceeds stream limits: " + tensor.name);
    }

    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("GGUF: unable to open file: " + path.string());
    }
    input.seekg(static_cast<std::streamoff>(absolute_offset), std::ios::beg);
    if (!input) {
        throw std::runtime_error("GGUF: unable to seek to tensor row: " + tensor.name);
    }

    std::vector<std::byte> bytes(static_cast<std::size_t>(row_bytes));
    if (!bytes.empty()) {
        input.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        if (input.gcount() != static_cast<std::streamsize>(bytes.size())) {
            throw std::runtime_error("GGUF: incomplete tensor row read: " + tensor.name);
        }
    }
    return bytes;
}

} // namespace doryx
