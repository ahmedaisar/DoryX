#include "doryx/cpu_ops.hpp"

#include "doryx/gguf_dequantize.hpp"
#include "doryx/gguf_tensor_reader.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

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

std::vector<float> sigmoid(const std::span<const float> input) {
    if (input.empty()) throw std::invalid_argument("Sigmoid input must be non-empty");
    std::vector<float> output(input.size());
    for (std::size_t i = 0; i < input.size(); ++i) {
        const float x = input[i];
        if (!std::isfinite(x)) throw std::invalid_argument("Sigmoid input contains a non-finite value");
        if (x >= 0.0F) {
            output[i] = 1.0F / (1.0F + std::exp(-x));
        } else {
            const float exponential = std::exp(x);
            output[i] = exponential / (1.0F + exponential);
        }
    }
    return output;
}

std::vector<float> softplus(const std::span<const float> input) {
    if (input.empty()) throw std::invalid_argument("Softplus input must be non-empty");
    std::vector<float> output(input.size());
    for (std::size_t i = 0; i < input.size(); ++i) {
        if (!std::isfinite(input[i])) throw std::invalid_argument("Softplus input contains a non-finite value");
        output[i] = std::max(input[i], 0.0F) + std::log1p(std::exp(-std::abs(input[i])));
    }
    return output;
}

std::vector<float> l2_normalize_rows(
    const std::span<const float> input,
    const std::size_t rows,
    const std::size_t width,
    const float epsilon) {
    if (rows == 0 || width == 0 ||
        rows > std::numeric_limits<std::size_t>::max() / width ||
        input.size() != rows * width ||
        !(epsilon > 0.0F) || !std::isfinite(epsilon)) {
        throw std::invalid_argument("L2 normalization dimensions and epsilon are invalid");
    }
    std::vector<float> output(input.size());
    for (std::size_t row = 0; row < rows; ++row) {
        double sum_squares = 0.0;
        for (std::size_t column = 0; column < width; ++column) {
            const float value = input[row * width + column];
            if (!std::isfinite(value)) throw std::invalid_argument("L2 normalization input is non-finite");
            sum_squares += static_cast<double>(value) * value;
        }
        const float inverse_norm = static_cast<float>(
            1.0 / std::sqrt(sum_squares + static_cast<double>(epsilon)));
        for (std::size_t column = 0; column < width; ++column) {
            output[row * width + column] = input[row * width + column] * inverse_norm;
        }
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
    for (const float item : output) {
        if (!std::isfinite(item)) throw std::overflow_error("GQA attention produced a non-finite output");
    }
    return output;
}

CausalConv1DResult causal_conv1d(
    const std::span<const float> input,
    const std::span<const float> kernel,
    const std::span<const float> history,
    const std::size_t sequence,
    const std::size_t channels,
    const std::size_t kernel_size) {
    if (sequence == 0 || channels == 0 || kernel_size == 0 ||
        sequence > std::numeric_limits<std::size_t>::max() / channels ||
        kernel_size > std::numeric_limits<std::size_t>::max() / channels) {
        throw std::invalid_argument("Causal convolution dimensions must be positive and fit host limits");
    }
    const std::size_t input_size = sequence * channels;
    const std::size_t kernel_elements = kernel_size * channels;
    const std::size_t history_frames = kernel_size - 1;
    if (history_frames > std::numeric_limits<std::size_t>::max() / channels ||
        input.size() != input_size || kernel.size() != kernel_elements ||
        history.size() != history_frames * channels) {
        throw std::invalid_argument("Causal convolution tensor dimensions are inconsistent");
    }
    const auto require_finite = [](const std::span<const float> data, const char* label) {
        for (const float item : data) {
            if (!std::isfinite(item)) throw std::invalid_argument(std::string{"Causal convolution "} + label + " contains a non-finite value");
        }
    };
    require_finite(input, "input");
    require_finite(kernel, "kernel");
    require_finite(history, "history");

    if (history.size() > std::numeric_limits<std::size_t>::max() - input.size()) {
        throw std::overflow_error("Causal convolution combined input exceeds host limits");
    }
    std::vector<float> combined;
    combined.reserve(history.size() + input.size());
    combined.insert(combined.end(), history.begin(), history.end());
    combined.insert(combined.end(), input.begin(), input.end());

    CausalConv1DResult result;
    result.output.resize(input_size);
    for (std::size_t token = 0; token < sequence; ++token) {
        for (std::size_t channel = 0; channel < channels; ++channel) {
            float sum = 0.0F;
            for (std::size_t tap = 0; tap < kernel_size; ++tap) {
                sum += combined[(token + tap) * channels + channel] *
                    kernel[channel * kernel_size + tap];
            }
            result.output[token * channels + channel] = sum;
        }
    }
    const std::size_t new_history_size = history_frames * channels;
    result.history.assign(combined.end() - static_cast<std::ptrdiff_t>(new_history_size), combined.end());
    require_finite(result.output, "output");
    return result;
}

std::vector<float> silu(const std::span<const float> input) {
    if (input.empty()) throw std::invalid_argument("SiLU input must be non-empty");
    std::vector<float> output(input.size());
    for (std::size_t i = 0; i < input.size(); ++i) {
        const float x = input[i];
        if (!std::isfinite(x)) throw std::invalid_argument("SiLU input contains a non-finite value");
        if (x >= 0.0F) {
            output[i] = x / (1.0F + std::exp(-x));
        } else {
            const float exponential = std::exp(x);
            output[i] = x * exponential / (1.0F + exponential);
        }
    }
    return output;
}

GatedDeltaNetResult gated_delta_net_multihead(
    const std::span<const float> query,
    const std::span<const float> key,
    const std::span<const float> value,
    const std::span<const float> gate,
    const std::span<const float> beta,
    const std::span<const float> initial_state,
    const std::size_t sequence,
    const std::size_t key_heads,
    const std::size_t value_heads,
    const std::size_t key_dim,
    const std::size_t value_dim) {
    const auto product = [](const std::size_t a, const std::size_t b) {
        if (a == 0 || b == 0 || a > std::numeric_limits<std::size_t>::max() / b) {
            throw std::invalid_argument("Multi-head GDN dimensions must be positive and fit host limits");
        }
        return a * b;
    };
    if (key_heads == 0 || value_heads == 0 || value_heads % key_heads != 0) {
        throw std::invalid_argument("Multi-head GDN requires value_heads divisible by key_heads");
    }
    const std::size_t qk_width = product(sequence, product(key_heads, key_dim));
    const std::size_t value_width = product(sequence, product(value_heads, value_dim));
    const std::size_t state_width = product(value_heads, product(key_dim, value_dim));
    const std::size_t scalar_gate_width = product(sequence, value_heads);
    const std::size_t vector_gate_width = product(scalar_gate_width, key_dim);
    if (query.size() != qk_width || key.size() != qk_width ||
        value.size() != value_width || beta.size() != scalar_gate_width ||
        (gate.size() != scalar_gate_width && gate.size() != vector_gate_width) ||
        initial_state.size() != state_width) {
        throw std::invalid_argument("Multi-head GDN tensor dimensions are inconsistent");
    }

    const bool per_key_gate = gate.size() == vector_gate_width;
    GatedDeltaNetResult result;
    result.output.resize(value_width);
    result.state.resize(state_width);
    std::vector<float> head_query(product(sequence, key_dim));
    std::vector<float> head_key(head_query.size());
    std::vector<float> head_value(product(sequence, value_dim));
    std::vector<float> head_gate(per_key_gate ? product(sequence, key_dim) : sequence);
    std::vector<float> head_beta(sequence);
    std::vector<float> head_state(product(key_dim, value_dim));

    for (std::size_t head = 0; head < value_heads; ++head) {
        const std::size_t source_head = head % key_heads;
        for (std::size_t token = 0; token < sequence; ++token) {
            const auto q_offset = (token * key_heads + source_head) * key_dim;
            const auto v_offset = (token * value_heads + head) * value_dim;
            std::copy_n(query.begin() + static_cast<std::ptrdiff_t>(q_offset), key_dim,
                head_query.begin() + static_cast<std::ptrdiff_t>(token * key_dim));
            std::copy_n(key.begin() + static_cast<std::ptrdiff_t>(q_offset), key_dim,
                head_key.begin() + static_cast<std::ptrdiff_t>(token * key_dim));
            std::copy_n(value.begin() + static_cast<std::ptrdiff_t>(v_offset), value_dim,
                head_value.begin() + static_cast<std::ptrdiff_t>(token * value_dim));
            const std::size_t gate_offset = per_key_gate
                ? (token * value_heads + head) * key_dim
                : token * value_heads + head;
            const std::size_t gate_count = per_key_gate ? key_dim : 1;
            std::copy_n(gate.begin() + static_cast<std::ptrdiff_t>(gate_offset), gate_count,
                head_gate.begin() + static_cast<std::ptrdiff_t>(token * gate_count));
            head_beta[token] = beta[token * value_heads + head];
        }
        const std::size_t state_offset = head * key_dim * value_dim;
        std::copy_n(initial_state.begin() + static_cast<std::ptrdiff_t>(state_offset),
            head_state.size(), head_state.begin());
        const auto head_result = gated_delta_net(
            head_query, head_key, head_value, head_gate, head_beta, head_state,
            sequence, key_dim, value_dim);
        for (std::size_t token = 0; token < sequence; ++token) {
            const std::size_t destination = (token * value_heads + head) * value_dim;
            std::copy_n(head_result.output.begin() + static_cast<std::ptrdiff_t>(token * value_dim),
                value_dim, result.output.begin() + static_cast<std::ptrdiff_t>(destination));
        }
        std::copy(head_result.state.begin(), head_result.state.end(),
            result.state.begin() + static_cast<std::ptrdiff_t>(state_offset));
    }
    return result;
}

GatedDeltaNetResult dory2_gdp_core(
    const std::span<const float> convolved,
    const std::span<const float> z,
    const std::span<const float> alpha,
    const std::span<const float> a,
    const std::span<const float> beta_logits,
    const std::span<const float> initial_state,
    const std::span<const float> norm_weight,
    const std::size_t tokens,
    const std::size_t steps,
    const std::size_t key_heads,
    const std::size_t value_heads,
    const std::size_t key_head_dim,
    const std::size_t value_head_dim,
    const float rms_epsilon) {
    const auto product = [](const std::size_t x, const std::size_t y) {
        if (x == 0 || y == 0 || x > std::numeric_limits<std::size_t>::max() / y) {
            throw std::invalid_argument("Dory2 GDP dimensions must be positive and fit host limits");
        }
        return x * y;
    };
    if (tokens == 0 || steps == 0 || key_heads == 0 || value_heads == 0 ||
        key_head_dim == 0 || value_head_dim == 0 || value_heads % key_heads != 0 ||
        !(rms_epsilon > 0.0F) || !std::isfinite(rms_epsilon)) {
        throw std::invalid_argument("Dory2 GDP dimensions or RMS epsilon are invalid");
    }
    const std::size_t key_width = product(key_heads, key_head_dim);
    const std::size_t value_width = product(value_heads, value_head_dim);
    const std::size_t state_width = product(value_heads, product(key_head_dim, value_head_dim));
    const std::size_t stepped_key_width = product(steps, key_width);
    const std::size_t stepped_value_width = product(steps, value_width);
    const std::size_t maximum = std::numeric_limits<std::size_t>::max();
    if (stepped_key_width > maximum - key_width ||
        stepped_value_width > maximum - (stepped_key_width + key_width)) {
        throw std::overflow_error("Dory2 GDP convolution width exceeds host limits");
    }
    const std::size_t conv_width = stepped_value_width + stepped_key_width + key_width;
    const std::size_t sequence = product(tokens, steps);
    if (convolved.size() != product(tokens, conv_width) ||
        z.size() != product(tokens, value_width) ||
        alpha.size() != product(tokens, value_heads) || a.size() != value_heads ||
        beta_logits.size() != product(sequence, value_heads) ||
        initial_state.size() != state_width || norm_weight.size() != value_width) {
        throw std::invalid_argument("Dory2 GDP input tensor dimensions are inconsistent");
    }

    std::vector<float> query(product(tokens, key_width));
    std::vector<float> key(product(sequence, key_width));
    std::vector<float> value(product(sequence, value_width));
    std::vector<float> gate(product(sequence, value_heads), 0.0F);
    const auto beta = sigmoid(beta_logits);
    const auto alpha_positive = softplus(alpha);

    for (std::size_t token = 0; token < tokens; ++token) {
        const float* conv_row = convolved.data() + token * conv_width;
        std::copy_n(conv_row + stepped_value_width + stepped_key_width, key_width,
            query.begin() + static_cast<std::ptrdiff_t>(token * key_width));
        for (std::size_t step = 0; step < steps; ++step) {
            const std::size_t sequence_index = token * steps + step;
            std::copy_n(conv_row + step * value_width, value_width,
                value.begin() + static_cast<std::ptrdiff_t>(sequence_index * value_width));
            std::copy_n(conv_row + stepped_value_width + step * key_width, key_width,
                key.begin() + static_cast<std::ptrdiff_t>(sequence_index * key_width));
            if (step == 0) {
                for (std::size_t head = 0; head < value_heads; ++head) {
                    gate[sequence_index * value_heads + head] =
                        alpha_positive[token * value_heads + head] * a[head];
                }
            }
        }
    }

    query = l2_normalize_rows(query, tokens * key_heads, key_head_dim, 1e-6F);
    key = l2_normalize_rows(key, sequence * key_heads, key_head_dim, 1e-6F);
    // GGML recurrent cache layout is [key_dim, value_dim, heads], with
    // key_dim contiguous. Convert to the row-major [heads, key_dim, value_dim]
    // layout used by the standalone reference recurrence.
    std::vector<float> state_row_major(state_width);
    for (std::size_t head = 0; head < value_heads; ++head) {
        for (std::size_t key_index = 0; key_index < key_head_dim; ++key_index) {
            for (std::size_t value_index = 0; value_index < value_head_dim; ++value_index) {
                state_row_major[head * key_head_dim * value_head_dim + key_index * value_head_dim + value_index] =
                    initial_state[head * value_head_dim * key_head_dim + value_index * key_head_dim + key_index];
            }
        }
    }
    auto result = gated_delta_product(
        query, key, value, gate, beta, state_row_major, tokens, steps,
        key_heads, value_heads, key_head_dim, value_head_dim);

    const auto z_activation = silu(z);
    for (std::size_t i = 0; i < result.output.size(); ++i) {
        result.output[i] *= z_activation[i];
    }
    const std::size_t norm_group_width = value_width / key_heads;
    for (std::size_t token = 0; token < tokens; ++token) {
        for (std::size_t group = 0; group < key_heads; ++group) {
            const std::size_t offset = token * value_width + group * norm_group_width;
            const auto normalized = rms_norm(
                std::span<const float>{result.output.data() + offset, norm_group_width},
                std::span<const float>{norm_weight.data() + group * norm_group_width, norm_group_width},
                rms_epsilon);
            std::copy(normalized.begin(), normalized.end(),
                result.output.begin() + static_cast<std::ptrdiff_t>(offset));
        }
    }
    std::vector<float> state_ggml_layout(state_width);
    for (std::size_t head = 0; head < value_heads; ++head) {
        for (std::size_t key_index = 0; key_index < key_head_dim; ++key_index) {
            for (std::size_t value_index = 0; value_index < value_head_dim; ++value_index) {
                state_ggml_layout[head * value_head_dim * key_head_dim + value_index * key_head_dim + key_index] =
                    result.state[head * key_head_dim * value_head_dim + key_index * value_head_dim + value_index];
            }
        }
    }
    result.state = std::move(state_ggml_layout);
    return result;
}

GatedDeltaNetResult gated_delta_product(
    const std::span<const float> query,
    const std::span<const float> key,
    const std::span<const float> value,
    const std::span<const float> gate,
    const std::span<const float> beta,
    const std::span<const float> initial_state,
    const std::size_t tokens,
    const std::size_t substeps,
    const std::size_t key_heads,
    const std::size_t value_heads,
    const std::size_t key_dim,
    const std::size_t value_dim) {
    if (tokens == 0 || substeps == 0 ||
        tokens > std::numeric_limits<std::size_t>::max() / substeps) {
        throw std::invalid_argument("GDP token and substep dimensions must be positive and fit host limits");
    }
    const std::size_t sequence = tokens * substeps;
    if (key_heads == 0 || key_dim == 0 ||
        key_heads > std::numeric_limits<std::size_t>::max() / key_dim ||
        tokens > std::numeric_limits<std::size_t>::max() / (key_heads * key_dim)) {
        throw std::invalid_argument("GDP query dimensions exceed host limits");
    }
    const std::size_t row_width = key_heads * key_dim;
    const std::size_t query_width = tokens * row_width;
    if (sequence > std::numeric_limits<std::size_t>::max() / row_width) {
        throw std::invalid_argument("GDP expanded query dimensions exceed host limits");
    }
    if (query.size() != query_width) {
        throw std::invalid_argument("GDP query tensor dimensions are inconsistent");
    }
    std::vector<float> expanded_query(sequence * row_width);
    for (std::size_t token = 0; token < tokens; ++token) {
        for (std::size_t step = 0; step < substeps; ++step) {
            std::copy_n(query.begin() + static_cast<std::ptrdiff_t>(token * row_width),
                row_width, expanded_query.begin() +
                static_cast<std::ptrdiff_t>((token * substeps + step) * row_width));
        }
    }
    const auto all_steps = gated_delta_net_multihead(
        expanded_query, key, value, gate, beta, initial_state,
        sequence, key_heads, value_heads, key_dim, value_dim);
    const std::size_t output_width = value_heads * value_dim;
    GatedDeltaNetResult result;
    result.output.resize(tokens * output_width);
    for (std::size_t token = 0; token < tokens; ++token) {
        const std::size_t source = (token * substeps + substeps - 1) * output_width;
        std::copy_n(all_steps.output.begin() + static_cast<std::ptrdiff_t>(source),
            output_width, result.output.begin() +
            static_cast<std::ptrdiff_t>(token * output_width));
    }
    result.state = all_steps.state;
    return result;
}

GatedDeltaNetResult gated_delta_net(
    const std::span<const float> query,
    const std::span<const float> key,
    const std::span<const float> value,
    const std::span<const float> gate,
    const std::span<const float> beta,
    const std::span<const float> initial_state,
    const std::size_t sequence,
    const std::size_t key_dim,
    const std::size_t value_dim) {
    if (sequence == 0 || key_dim == 0 || value_dim == 0 ||
        key_dim > std::numeric_limits<std::size_t>::max() / sequence ||
        value_dim > std::numeric_limits<std::size_t>::max() / sequence ||
        key_dim > std::numeric_limits<std::size_t>::max() / value_dim) {
        throw std::invalid_argument("GDN dimensions must be positive and fit host limits");
    }
    const std::size_t sequence_keys = sequence * key_dim;
    const std::size_t sequence_values = sequence * value_dim;
    const std::size_t state_size = key_dim * value_dim;
    const bool per_key_gate = gate.size() == sequence * key_dim;
    if (query.size() != sequence_keys || key.size() != sequence_keys ||
        value.size() != sequence_values || beta.size() != sequence ||
        (!per_key_gate && gate.size() != sequence) || initial_state.size() != state_size) {
        throw std::invalid_argument("GDN tensor dimensions are inconsistent");
    }
    const auto require_finite = [](const std::span<const float> data, const char* label) {
        for (const float item : data) {
            if (!std::isfinite(item)) throw std::invalid_argument(std::string{"GDN "} + label + " contains a non-finite value");
        }
    };
    require_finite(query, "query");
    require_finite(key, "key");
    require_finite(value, "value");
    require_finite(gate, "gate");
    require_finite(beta, "beta");
    require_finite(initial_state, "initial state");

    GatedDeltaNetResult result;
    result.output.resize(sequence_values);
    result.state.assign(initial_state.begin(), initial_state.end());
    std::vector<float> delta(value_dim);
    const float scale = 1.0F / std::sqrt(static_cast<float>(key_dim));

    for (std::size_t token = 0; token < sequence; ++token) {
        if (per_key_gate) {
            for (std::size_t i = 0; i < key_dim; ++i) {
                const float decay = std::exp(gate[token * key_dim + i]);
                if (!std::isfinite(decay)) throw std::overflow_error("GDN gate exponential overflow");
                for (std::size_t j = 0; j < value_dim; ++j) {
                    result.state[i * value_dim + j] *= decay;
                }
            }
        } else {
            const float decay = std::exp(gate[token]);
            if (!std::isfinite(decay)) throw std::overflow_error("GDN gate exponential overflow");
            for (float& item : result.state) item *= decay;
        }

        const float* key_row = key.data() + token * key_dim;
        const float* value_row = value.data() + token * value_dim;
        const float* query_row = query.data() + token * key_dim;
        for (std::size_t j = 0; j < value_dim; ++j) {
            float prediction = 0.0F;
            for (std::size_t i = 0; i < key_dim; ++i) {
                prediction += result.state[i * value_dim + j] * key_row[i];
            }
            delta[j] = (value_row[j] - prediction) * beta[token];
        }
        for (std::size_t i = 0; i < key_dim; ++i) {
            for (std::size_t j = 0; j < value_dim; ++j) {
                result.state[i * value_dim + j] += key_row[i] * delta[j];
            }
        }
        for (std::size_t j = 0; j < value_dim; ++j) {
            float attended = 0.0F;
            for (std::size_t i = 0; i < key_dim; ++i) {
                attended += result.state[i * value_dim + j] * query_row[i];
            }
            result.output[token * value_dim + j] = attended * scale;
        }
    }
    require_finite(result.output, "output");
    require_finite(result.state, "final state");
    return result;
}

CausalConv1DResult gguf_causal_conv1d(
    const std::filesystem::path& path,
    const GgufFile& file,
    const std::string_view tensor_name,
    const std::span<const float> input,
    const std::span<const float> history,
    const std::size_t sequence,
    const std::size_t channels,
    const std::size_t kernel_size) {
    const auto found = std::find_if(file.tensors.begin(), file.tensors.end(),
        [tensor_name](const auto& tensor) { return tensor.name == tensor_name; });
    if (found == file.tensors.end()) {
        throw std::invalid_argument("GGUF convolution tensor not found: " + std::string{tensor_name});
    }
    if (found->dimensions.size() != 2 || found->dimensions[0] != kernel_size ||
        found->dimensions[1] != channels) {
        throw std::invalid_argument("GGUF convolution tensor must have dimensions [kernel_size, channels]");
    }
    if (channels == 0 || kernel_size == 0 ||
        channels > std::numeric_limits<std::size_t>::max() / kernel_size) {
        throw std::invalid_argument("GGUF convolution dimensions exceed host limits");
    }
    std::vector<float> kernel(channels * kernel_size);
    constexpr std::uint64_t batch_capacity = 32;
    for (std::uint64_t first_row = 0; first_row < channels;) {
        const auto batch_rows = std::min<std::uint64_t>(batch_capacity, channels - first_row);
        const auto encoded_rows = read_gguf_tensor_rows(
            path, file, tensor_name, first_row, batch_rows);
        const auto row_bytes = encoded_rows.size() / static_cast<std::size_t>(batch_rows);
        for (std::uint64_t local_row = 0; local_row < batch_rows; ++local_row) {
            const auto begin = encoded_rows.begin() +
                static_cast<std::ptrdiff_t>(local_row * row_bytes);
            const std::vector<std::byte> encoded(begin, begin + static_cast<std::ptrdiff_t>(row_bytes));
            const auto weights = dequantize_gguf_tensor_row(file, tensor_name, encoded);
            if (weights.size() != kernel_size) {
                throw std::runtime_error("GGUF convolution kernel row width mismatch");
            }
            std::copy(weights.begin(), weights.end(),
                kernel.begin() + static_cast<std::ptrdiff_t>((first_row + local_row) * kernel_size));
        }
        first_row += batch_rows;
    }
    return causal_conv1d(input, kernel, history, sequence, channels, kernel_size);
}

std::vector<float> gguf_matmul(
    const std::filesystem::path& path,
    const GgufFile& file,
    const std::string_view tensor_name,
    const std::span<const float> input,
    const std::size_t sequence,
    const std::span<const float> bias) {
    const auto found = std::find_if(file.tensors.begin(), file.tensors.end(),
        [tensor_name](const auto& tensor) { return tensor.name == tensor_name; });
    if (found == file.tensors.end()) {
        throw std::invalid_argument("GGUF tensor not found: " + std::string{tensor_name});
    }
    const auto& tensor = *found;
    if (tensor.dimensions.size() != 2 || tensor.dimensions[0] == 0 || tensor.dimensions[1] == 0) {
        throw std::invalid_argument("GGUF matmul requires a non-empty rank-2 tensor: " + tensor.name);
    }
    if (tensor.dimensions[0] > std::numeric_limits<std::size_t>::max() ||
        tensor.dimensions[1] > std::numeric_limits<std::size_t>::max()) {
        throw std::overflow_error("GGUF matmul dimensions exceed host limits: " + tensor.name);
    }
    const std::size_t input_width = static_cast<std::size_t>(tensor.dimensions[0]);
    const std::size_t output_width = static_cast<std::size_t>(tensor.dimensions[1]);
    if (sequence == 0 || sequence > std::numeric_limits<std::size_t>::max() / input_width ||
        input.size() != sequence * input_width ||
        (!bias.empty() && bias.size() != output_width) ||
        sequence > std::numeric_limits<std::size_t>::max() / output_width) {
        throw std::invalid_argument("GGUF matmul input, bias or sequence dimensions are inconsistent");
    }
    for (const float value : input) {
        if (!std::isfinite(value)) throw std::invalid_argument("GGUF matmul input contains a non-finite value");
    }
    for (const float value : bias) {
        if (!std::isfinite(value)) throw std::invalid_argument("GGUF matmul bias contains a non-finite value");
    }

    std::vector<float> output(sequence * output_width);
    constexpr std::uint64_t batch_capacity = 32;
    for (std::uint64_t first_row = 0; first_row < output_width;) {
        const auto batch_rows = std::min(batch_capacity, output_width - first_row);
        const auto encoded_rows = read_gguf_tensor_rows(
            path, file, tensor_name, first_row, batch_rows);
        const auto row_bytes = encoded_rows.size() / static_cast<std::size_t>(batch_rows);
        for (std::uint64_t local_row = 0; local_row < batch_rows; ++local_row) {
            const auto begin = encoded_rows.begin() +
                static_cast<std::ptrdiff_t>(local_row * row_bytes);
            const std::vector<std::byte> encoded(begin, begin + static_cast<std::ptrdiff_t>(row_bytes));
            const auto weights = dequantize_gguf_tensor_row(file, tensor_name, encoded);
            const std::size_t output_row = static_cast<std::size_t>(first_row + local_row);
            for (std::size_t token = 0; token < sequence; ++token) {
                double sum = bias.empty() ? 0.0 : static_cast<double>(bias[output_row]);
                const std::size_t input_offset = token * input_width;
                for (std::size_t column = 0; column < input_width; ++column) {
                    sum += static_cast<double>(weights[column]) * input[input_offset + column];
                }
                output[token * output_width + output_row] = static_cast<float>(sum);
                if (!std::isfinite(output[token * output_width + output_row])) {
                    throw std::overflow_error("GGUF matmul produced a non-finite output: " + tensor.name);
                }
            }
        }
        first_row += batch_rows;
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
