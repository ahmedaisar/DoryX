#include "doryx/gguf_tensor_reader.hpp"

#include "doryx/gguf_storage.hpp"

#include <algorithm>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>

namespace doryx {

std::vector<std::byte> read_gguf_tensor_rows(
    const std::filesystem::path& path,
    const GgufFile& file,
    const std::string_view tensor_name,
    const std::uint64_t first_row,
    const std::uint64_t row_count) {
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
    if (row_count == 0) throw std::invalid_argument("GGUF row range must not be empty");

    std::uint64_t total_rows = 1;
    for (std::size_t i = 1; i < tensor.dimensions.size(); ++i) {
        if (total_rows > std::numeric_limits<std::uint64_t>::max() / tensor.dimensions[i]) {
            throw std::overflow_error("GGUF tensor row count overflow: " + tensor.name);
        }
        total_rows *= tensor.dimensions[i];
    }
    if (first_row >= total_rows || row_count > total_rows - first_row) {
        throw std::out_of_range("GGUF tensor row range out of bounds: " + tensor.name);
    }

    const auto row_bytes = ggml_row_size(tensor.tensor_type, tensor.dimensions.front());
    if (row_count > std::numeric_limits<std::uint64_t>::max() / row_bytes) {
        throw std::overflow_error("GGUF tensor row range size overflow: " + tensor.name);
    }
    const auto range_bytes = row_count * row_bytes;
    if (range_bytes > std::numeric_limits<std::size_t>::max() ||
        range_bytes > static_cast<std::uint64_t>(std::numeric_limits<std::streamsize>::max())) {
        throw std::overflow_error("GGUF tensor row range exceeds host limits: " + tensor.name);
    }
    if (first_row != 0 && row_bytes >
        (std::numeric_limits<std::uint64_t>::max() - tensor.offset) / first_row) {
        throw std::overflow_error("GGUF tensor row offset overflow: " + tensor.name);
    }
    const auto relative_offset = tensor.offset + first_row * row_bytes;
    if (file.data_offset > std::numeric_limits<std::uint64_t>::max() - relative_offset) {
        throw std::overflow_error("GGUF tensor absolute offset overflow: " + tensor.name);
    }
    const auto absolute_offset = file.data_offset + relative_offset;

    std::error_code error;
    const auto file_size = std::filesystem::file_size(path, error);
    if (error) throw std::runtime_error("GGUF: unable to determine file size: " + path.string());
    if (absolute_offset > file_size || range_bytes > file_size - absolute_offset) {
        throw std::runtime_error("GGUF tensor row range extends beyond end of file: " + tensor.name);
    }
    if (absolute_offset > static_cast<std::uint64_t>(std::numeric_limits<std::streamoff>::max())) {
        throw std::overflow_error("GGUF tensor offset exceeds stream limits: " + tensor.name);
    }

    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("GGUF: unable to open file: " + path.string());
    input.seekg(static_cast<std::streamoff>(absolute_offset), std::ios::beg);
    if (!input) throw std::runtime_error("GGUF: unable to seek to tensor rows: " + tensor.name);

    std::vector<std::byte> bytes(static_cast<std::size_t>(range_bytes));
    input.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (input.gcount() != static_cast<std::streamsize>(bytes.size())) {
        throw std::runtime_error("GGUF: incomplete tensor row range read: " + tensor.name);
    }
    return bytes;
}

std::vector<std::byte> read_gguf_tensor_row(
    const std::filesystem::path& path,
    const GgufFile& file,
    const std::string_view tensor_name,
    const std::uint64_t row_index) {
    return read_gguf_tensor_rows(path, file, tensor_name, row_index, 1);
}

} // namespace doryx
