#pragma once

#include "doryx/gguf_reader.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string_view>
#include <vector>

namespace doryx {

// Reads a contiguous range of GGML rows from a validated GGUF tensor.
// Row indices flatten dimensions [1..n); dimension 0 is the row width.
[[nodiscard]] std::vector<std::byte> read_gguf_tensor_rows(
    const std::filesystem::path& path,
    const GgufFile& file,
    std::string_view tensor_name,
    std::uint64_t first_row,
    std::uint64_t row_count);

// Convenience wrapper for a single row.
[[nodiscard]] std::vector<std::byte> read_gguf_tensor_row(
    const std::filesystem::path& path,
    const GgufFile& file,
    std::string_view tensor_name,
    std::uint64_t row_index);

} // namespace doryx
