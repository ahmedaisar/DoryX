#pragma once

#include "doryx/gguf_reader.hpp"

#include <filesystem>
#include <span>
#include <string_view>
#include <vector>

namespace doryx {

// CPU reference RMSNorm. The weight vector must match the input width.
[[nodiscard]] std::vector<float> rms_norm(
    std::span<const float> input,
    std::span<const float> weight,
    float epsilon);

// CPU reference matrix-vector product for a rank-2 GGUF tensor.
// GGUF dimensions are [input_width, output_width]; optional bias is output_width.
[[nodiscard]] std::vector<float> gguf_matvec(
    const std::filesystem::path& path,
    const GgufFile& file,
    std::string_view tensor_name,
    std::span<const float> input,
    std::span<const float> bias = {});

} // namespace doryx
