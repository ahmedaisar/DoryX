#pragma once

#include "doryx/gguf_reader.hpp"

#include <cstdint>
#include <string_view>
#include <vector>

namespace doryx {

// Dequantizes one GGML tensor row to IEEE-754 float32.
// Supports F32/F16/BF16, Q4_0/Q4_1, Q5_0/Q5_1, Q8_0 and Q4_K/Q5_K/Q6_K.
// Other formats fail explicitly; no implicit fallback or approximate decoding.
[[nodiscard]] std::vector<float> dequantize_gguf_tensor_row(
    const GgufFile& file, std::string_view tensor_name,
    const std::vector<std::byte>& encoded_row);

} // namespace doryx
