#pragma once

#include "doryx/gguf_reader.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace doryx {

struct GgmlTypeLayout final {
    std::uint32_t type_id{0};
    const char* name{nullptr};
    std::uint32_t block_elements{0};
    std::uint32_t block_bytes{0};
};

struct GgufStorageIssue final {
    enum class Severity { warning, error };
    Severity severity{Severity::error};
    std::string tensor_name;
    std::string message;
};

struct GgufStorageReport final {
    std::uint64_t known_tensor_bytes{0};
    std::uint32_t validated_tensors{0};
    std::uint32_t unsupported_tensors{0};
    std::vector<GgufStorageIssue> issues;

    [[nodiscard]] bool valid() const noexcept;
};

[[nodiscard]] const GgmlTypeLayout* ggml_type_layout(std::uint32_t type_id) noexcept;
[[nodiscard]] std::uint64_t ggml_row_size(std::uint32_t type_id, std::uint64_t elements);
[[nodiscard]] GgufStorageReport validate_gguf_storage(const GgufFile& file, std::uint64_t file_size);

} // namespace doryx
