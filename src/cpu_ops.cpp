#include "doryx/cpu_ops.hpp"

#include "doryx/gguf_dequantize.hpp"
#include "doryx/gguf_tensor_reader.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace doryx {

std::vector<float> residual_add(
    const std::span<const float> left,
    const std::span<const float> right) {
    if (left.empty() || left.size() != right.size()) {
        throw std::invalid_argument("Residual operands must have the same non-zero width");
    }
    std::vector<float> output(left.size());
    for (std::size_t i = 0; i < left.size(); ++i) {
        if (!std::isfinite(left[i]) || !std::isfinite(right[i])) {
            throw std::invalid_argument("Residual operand contains a non-finite value");
        }
        output[i] = left[i] + right[i];
        if (!std::isfinite(output[i])) {
            throw std::overflow_error("Residual addition produced a non-finite value");
        }
    }
    return output;
}

std::vector<float> gguf_embedding_lookup(
    const std::filesystem::path& path,
    const GgufFile& file,
    const std::string_view tensor_name,
    const std::uint32_t token_id) {
    const auto found = std::find_if(file.tensors.begin(), file.tensors.end(),
        [tensor_name](const auto& tensor) { return tensor.name == tensor_name; });
    if (found == file.tensors.end()) {
        throw std::invalid_argument("GGUF embedding tensor not found: " + std::string{tensor_name});
    }
    const auto& tensor = *found;
    if (tensor.dimensions.size() != 2 || tensor.dimensions[0] == 0 || tensor.dimensions[1] == 0) {
        throw std::invalid_argument("GGUF embedding lookup requires a non-empty rank-2 tensor: " + tensor.name);
    }
    if (static_cast<std::uint64_t>(token_id) >= tensor.dimensions[1]) {
        throw std::out_of_range("GGUF embedding token ID is outside vocabulary: " + tensor.name);
    }
    const auto encoded = read_gguf_tensor_row(path, file, tensor_name, token_id);
    auto output = dequantize_gguf_tensor_row(file, tensor_name, encoded);
    if (output.size() != tensor.dimensions[0]) {
        throw std::runtime_error("GGUF embedding row width mismatch: " + tensor.name);
    }
    for (const float value : output) {
        if (!std::isfinite(value)) {
            throw std::runtime_error("GGUF embedding row contains a non-finite value: " + tensor.name);
        }
    }
    return output;
}

std::vector<float> rms_norm(
    const std::span<const float> input,
    const std::span<const float> weight,
    const float epsilon) {
    if (input.empty() || input.size() != weight.size()) {
        throw std::invalid_argument("RMSNorm input and weight must have the same non-zero width");
    }
    if (!(epsilon > 0.0F) || !std::isfinite(epsilon)) {
        throw std::invalid_argument("RMSNorm epsilon must be finite and positive");
    }
    double sum_squares = 0.0;
    for (const float value : input) {
        if (!std::isfinite(value)) throw std::invalid_argument("RMSNorm input contains a non-finite value");
        sum_squares += static_cast<double>(value) * value;
    }
    const float inverse_rms = 1.0F / std::sqrt(
        static_cast<float>(sum_squares / static_cast<double>(input.size())) + epsilon);
    std::vector<float> output(input.size());
    for (std::size_t i = 0; i < input.size(); ++i) {
        if (!std::isfinite(weight[i])) throw std::invalid_argument("RMSNorm weight contains a non-finite value");
        output[i] = input[i] * inverse_rms * weight[i];
    }
    return output;
}

std::vector<float> gguf_matvec(
    const std::filesystem::path& path,
    const GgufFile& file,
    const std::string_view tensor_name,
    const std::span<const float> input,
    const std::span<const float> bias) {
    const auto found = std::find_if(file.tensors.begin(), file.tensors.end(),
        [tensor_name](const auto& tensor) { return tensor.name == tensor_name; });
    if (found == file.tensors.end()) {
        throw std::invalid_argument("GGUF tensor not found: " + std::string{tensor_name});
    }
    const auto& tensor = *found;
    if (tensor.dimensions.size() != 2 || tensor.dimensions[0] == 0 || tensor.dimensions[1] == 0) {
        throw std::invalid_argument("GGUF matvec requires a non-empty rank-2 tensor: " + tensor.name);
    }
    if (tensor.dimensions[0] != input.size()) {
        throw std::invalid_argument("GGUF matvec input width mismatch: " + tensor.name);
    }
    if (!bias.empty() && bias.size() != tensor.dimensions[1]) {
        throw std::invalid_argument("GGUF matvec bias width mismatch: " + tensor.name);
    }
    for (const float value : input) {
        if (!std::isfinite(value)) throw std::invalid_argument("GGUF matvec input contains a non-finite value");
    }
    for (const float value : bias) {
        if (!std::isfinite(value)) throw std::invalid_argument("GGUF matvec bias contains a non-finite value");
    }

    const auto output_rows = tensor.dimensions[1];
    if (output_rows > static_cast<std::uint64_t>(std::vector<float>{}.max_size())) {
        throw std::overflow_error("GGUF matvec output exceeds host limits: " + tensor.name);
    }
    std::vector<float> output(static_cast<std::size_t>(output_rows));
    constexpr std::uint64_t batch_capacity = 32;
    for (std::uint64_t first_row = 0; first_row < output_rows;) {
        const auto batch_rows = std::min(batch_capacity, output_rows - first_row);
        const auto encoded_rows = read_gguf_tensor_rows(
            path, file, tensor_name, first_row, batch_rows);
        const auto row_bytes = encoded_rows.size() / static_cast<std::size_t>(batch_rows);
        for (std::uint64_t local_row = 0; local_row < batch_rows; ++local_row) {
            const auto begin = encoded_rows.begin() +
                static_cast<std::ptrdiff_t>(local_row * row_bytes);
            const std::vector<std::byte> encoded(begin, begin + static_cast<std::ptrdiff_t>(row_bytes));
            const auto weights = dequantize_gguf_tensor_row(file, tensor_name, encoded);
            const auto output_row = first_row + local_row;
            double sum = bias.empty() ? 0.0 : static_cast<double>(bias[static_cast<std::size_t>(output_row)]);
            for (std::size_t column = 0; column < input.size(); ++column) {
                sum += static_cast<double>(weights[column]) * input[column];
            }
            output[static_cast<std::size_t>(output_row)] = static_cast<float>(sum);
        }
        first_row += batch_rows;
    }
    return output;
}

} // namespace doryx
