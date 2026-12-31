#include "doryx/cpu_ops.hpp"

#include "doryx/gguf_dequantize.hpp"
#include "doryx/gguf_tensor_reader.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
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

std::vector<float> relu2(const std::span<const float> input) {
    if (input.empty()) throw std::invalid_argument("ReLU2 input must be non-empty");
    std::vector<float> output(input.size());
    for (std::size_t i = 0; i < input.size(); ++i) {
        if (!std::isfinite(input[i])) throw std::invalid_argument("ReLU2 input contains a non-finite value");
        const float positive = std::max(input[i], 0.0F);
        output[i] = positive * positive;
        if (!std::isfinite(output[i])) throw std::overflow_error("ReLU2 produced a non-finite value");
    }
    return output;
}

std::vector<float> softmax(const std::span<const float> input) {
    if (input.empty()) throw std::invalid_argument("Softmax input must be non-empty");
    float maximum = -std::numeric_limits<float>::infinity();
    for (const float value : input) {
        if (!std::isfinite(value)) throw std::invalid_argument("Softmax input contains a non-finite value");
        maximum = std::max(maximum, value);
    }
    std::vector<float> output(input.size());
    double denominator = 0.0;
    for (std::size_t i = 0; i < input.size(); ++i) {
        output[i] = std::exp(input[i] - maximum);
        denominator += output[i];
    }
    if (!(denominator > 0.0) || !std::isfinite(denominator)) {
        throw std::runtime_error("Softmax normalization failed");
    }
    for (float& value : output) value = static_cast<float>(value / denominator);
    return output;
}

std::vector<float> apply_rope(
    const std::span<const float> input,
    const std::uint64_t position,
    const float theta,
    const bool interleaved) {
    if (input.empty() || input.size() % 2 != 0) {
        throw std::invalid_argument("RoPE input width must be non-zero and even");
    }
    if (!(theta > 0.0F) || !std::isfinite(theta)) {
        throw std::invalid_argument("RoPE theta must be finite and positive");
    }
    for (const float value : input) {
        if (!std::isfinite(value)) throw std::invalid_argument("RoPE input contains a non-finite value");
    }
    const std::size_t half = input.size() / 2;
    std::vector<float> output(input.begin(), input.end());
    for (std::size_t i = 0; i < half; ++i) {
        const std::size_t first = interleaved ? 2 * i : i;
        const std::size_t second = interleaved ? 2 * i + 1 : i + half;
        const double exponent = -2.0 * static_cast<double>(i) / static_cast<double>(input.size());
        const double angle = static_cast<double>(position) * std::pow(static_cast<double>(theta), exponent);
        const float cosine = static_cast<float>(std::cos(angle));
        const float sine = static_cast<float>(std::sin(angle));
        output[first] = input[first] * cosine - input[second] * sine;
        output[second] = input[first] * sine + input[second] * cosine;
    }
    return output;
}

std::vector<float> gqa_attention(
    const std::span<const float> query,
    const std::span<const float> keys,
    const std::span<const float> values,
    const std::size_t query_heads,
    const std::size_t kv_heads,
    const std::size_t head_dim,
    float scale) {
    if (query_heads == 0 || kv_heads == 0 || head_dim == 0 || query_heads % kv_heads != 0) {
        throw std::invalid_argument("GQA requires positive dimensions and query_heads divisible by kv_heads");
    }
    if (head_dim > std::numeric_limits<std::size_t>::max() / query_heads ||
        head_dim > std::numeric_limits<std::size_t>::max() / kv_heads) {
        throw std::overflow_error("GQA dimensions overflow host limits");
    }
    const std::size_t query_width = query_heads * head_dim;
    const std::size_t kv_width = kv_heads * head_dim;
    if (query.size() != query_width || keys.empty() || keys.size() != values.size() ||
        keys.size() % kv_width != 0) {
        throw std::invalid_argument("GQA tensor dimensions are inconsistent");
    }
    if (scale == 0.0F) scale = 1.0F / std::sqrt(static_cast<float>(head_dim));
    if (!(scale > 0.0F) || !std::isfinite(scale)) {
        throw std::invalid_argument("GQA scale must be finite and positive");
    }
    for (const float value : query) if (!std::isfinite(value)) throw std::invalid_argument("GQA query is non-finite");
    for (const float value : keys) if (!std::isfinite(value)) throw std::invalid_argument("GQA key is non-finite");
    for (const float value : values) if (!std::isfinite(value)) throw std::invalid_argument("GQA value is non-finite");

    const std::size_t sequence = keys.size() / kv_width;
    std::vector<float> output(query_width, 0.0F);
    std::vector<float> scores(sequence);
    const std::size_t queries_per_kv = query_heads / kv_heads;
    for (std::size_t qh = 0; qh < query_heads; ++qh) {
        const std::size_t kvh = qh / queries_per_kv;
        for (std::size_t token = 0; token < sequence; ++token) {
            double dot = 0.0;
            const std::size_t key_offset = token * kv_width + kvh * head_dim;
            const std::size_t query_offset = qh * head_dim;
            for (std::size_t d = 0; d < head_dim; ++d) {
                dot += static_cast<double>(query[query_offset + d]) * keys[key_offset + d];
            }
            scores[token] = static_cast<float>(dot * scale);
        }
        const auto probabilities = softmax(scores);
        for (std::size_t token = 0; token < sequence; ++token) {
            const std::size_t value_offset = token * kv_width + kvh * head_dim;
            for (std::size_t d = 0; d < head_dim; ++d) {
                output[qh * head_dim + d] += probabilities[token] * values[value_offset + d];
            }
        }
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
