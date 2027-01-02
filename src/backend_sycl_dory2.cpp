#include "doryx/cpu_ops.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/backend/level_zero.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <new>
#include <stdexcept>
#include <utility>
#include <string>
#include <vector>

namespace doryx {
namespace {
sycl::device select_intel_gpu() {
    for (const auto& platform : sycl::platform::get_platforms()) {
        if (platform.get_backend() != sycl::backend::ext_oneapi_level_zero) continue;
        for (const auto& device : platform.get_devices()) {
            if (device.is_gpu() &&
                device.get_info<sycl::info::device::vendor>().find("Intel") != std::string::npos) {
                return device;
            }
        }
    }
    throw std::runtime_error("Dory2 GDP pipeline requires an Intel Level Zero GPU; CPU fallback is disabled");
}

std::size_t checked_sum(std::size_t a, std::size_t b) {
    if (b > std::numeric_limits<std::size_t>::max() - a) {
        throw std::overflow_error("Dory2 SYCL GDP dimensions overflow host limits");
    }
    return a + b;
}

std::size_t checked_product(std::size_t a, std::size_t b) {
    if (a == 0 || b == 0 || a > std::numeric_limits<std::size_t>::max() / b) {
        throw std::invalid_argument("Dory2 SYCL GDP dimensions must be positive and fit host limits");
    }
    return a * b;
}

template<class T> struct SharedUsm {
    sycl::queue& queue;
    std::vector<T*> allocations;
    explicit SharedUsm(sycl::queue& q) : queue(q) {}
    T* allocate(std::size_t count) {
        T* pointer = sycl::malloc_shared<T>(count, queue);
        if (!pointer) throw std::bad_alloc{};
        allocations.push_back(pointer);
        return pointer;
    }
    ~SharedUsm() { for (T* pointer : allocations) sycl::free(pointer, queue); }
};

std::vector<float> build_gates_sycl(
    std::span<const float> alpha_positive, std::span<const float> a,
    std::size_t tokens, std::size_t steps, std::size_t value_heads) {
    const std::size_t sequence = checked_product(tokens, steps);
    const std::size_t gate_count = checked_product(sequence, value_heads);
    if (alpha_positive.size() != checked_product(tokens, value_heads) || a.size() != value_heads) {
        throw std::invalid_argument("Dory2 SYCL GDP gate dimensions are inconsistent");
    }
    const auto device = select_intel_gpu();
    sycl::queue queue{device};
    SharedUsm<float> memory{queue};
    auto* alpha = memory.allocate<float>(alpha_positive.size());
    auto* decay = memory.allocate<float>(a.size());
    auto* gate = memory.allocate<float>(gate_count);
    std::copy(alpha_positive.begin(), alpha_positive.end(), alpha);
    std::copy(a.begin(), a.end(), decay);
    queue.parallel_for(sycl::range<1>{gate_count}, [=](sycl::id<1> id) {
        const std::size_t index = id[0];
        const std::size_t step = index / value_heads;
        const std::size_t token = step / steps;
        const std::size_t head = index % value_heads;
        gate[index] = (step % steps == 0) ? alpha[token * value_heads + head] * decay[head] : 0.0F;
    });
    queue.wait_and_throw();
    return std::vector<float>(gate, gate + gate_count);
}

std::vector<float> multiply_sycl(
    std::span<const float> left, std::span<const float> right) {
    if (left.empty() || left.size() != right.size()) {
        throw std::invalid_argument("Dory2 SYCL GDP elementwise multiply dimensions are inconsistent");
    }
    const auto device = select_intel_gpu();
    sycl::queue queue{device};
    SharedUsm<float> memory{queue};
    auto* a = memory.allocate<float>(left.size());
    auto* b = memory.allocate<float>(right.size());
    auto* output = memory.allocate<float>(left.size());
    std::copy(left.begin(), left.end(), a);
    std::copy(right.begin(), right.end(), b);
    queue.parallel_for(sycl::range<1>{left.size()}, [=](sycl::id<1> id) {
        output[id[0]] = a[id[0]] * b[id[0]];
    });
    queue.wait_and_throw();
    std::vector<float> result(output, output + left.size());
    for (float value : result) {
        if (!std::isfinite(value)) throw std::runtime_error("Dory2 SYCL GDP multiply produced a non-finite value");
    }
    return result;
}
} // namespace

GatedDeltaNetResult dory2_gdp_core_sycl(
    std::span<const float> convolved, std::span<const float> z,
    std::span<const float> alpha, std::span<const float> a,
    std::span<const float> beta_logits, std::span<const float> initial_state,
    std::span<const float> norm_weight, const std::size_t tokens,
    const std::size_t steps, const std::size_t key_heads,
    const std::size_t value_heads, const std::size_t key_head_dim,
    const std::size_t value_head_dim, const float rms_epsilon) {
    if (!tokens || !steps || !key_heads || !value_heads ||
        !key_head_dim || !value_head_dim || value_heads % key_heads ||
        !(rms_epsilon > 0.0F) || !std::isfinite(rms_epsilon)) {
        throw std::invalid_argument("Dory2 SYCL GDP dimensions or RMS epsilon are invalid");
    }
    const std::size_t key_width = checked_product(key_heads, key_head_dim);
    const std::size_t value_width = checked_product(value_heads, value_head_dim);
    const std::size_t state_width = checked_product(value_heads,
        checked_product(key_head_dim, value_head_dim));
    const std::size_t stepped_key_width = checked_product(steps, key_width);
    const std::size_t stepped_value_width = checked_product(steps, value_width);
    const std::size_t conv_width = checked_sum(checked_sum(stepped_value_width, stepped_key_width), key_width);
    const std::size_t sequence = checked_product(tokens, steps);
    if (convolved.size() != checked_product(tokens, conv_width) ||
        z.size() != checked_product(tokens, value_width) ||
        alpha.size() != checked_product(tokens, value_heads) || a.size() != value_heads ||
        beta_logits.size() != checked_product(sequence, value_heads) ||
        initial_state.size() != state_width || norm_weight.size() != value_width) {
        throw std::invalid_argument("Dory2 SYCL GDP tensor dimensions are inconsistent");
    }
    const auto finite = [](std::span<const float> values, const char* name) {
        for (float value : values) {
            if (!std::isfinite(value)) throw std::invalid_argument(std::string("Dory2 SYCL GDP ") + name + " is non-finite");
        }
    };
    finite(convolved, "convolution input"); finite(z, "z"); finite(alpha, "alpha");
    finite(a, "a"); finite(beta_logits, "beta logits"); finite(initial_state, "initial state");
    finite(norm_weight, "normalisation weight");

    std::vector<float> query(checked_product(tokens, key_width));
    std::vector<float> key(checked_product(sequence, key_width));
    std::vector<float> value(checked_product(sequence, value_width));
    for (std::size_t token = 0; token < tokens; ++token) {
        const float* row = convolved.data() + token * conv_width;
        std::copy_n(row + stepped_value_width + stepped_key_width, key_width,
            query.begin() + static_cast<std::ptrdiff_t>(token * key_width));
        for (std::size_t step = 0; step < steps; ++step) {
            const std::size_t index = token * steps + step;
            std::copy_n(row + step * value_width, value_width,
                value.begin() + static_cast<std::ptrdiff_t>(index * value_width));
            std::copy_n(row + stepped_value_width + step * key_width, key_width,
                key.begin() + static_cast<std::ptrdiff_t>(index * key_width));
        }
    }

    query = l2_normalize_rows_sycl(query, checked_product(tokens, key_heads), key_head_dim);
    key = l2_normalize_rows_sycl(key, checked_product(sequence, key_heads), key_head_dim);
    const auto beta = sigmoid_sycl(beta_logits);
    const auto alpha_positive = softplus_sycl(alpha);
    const auto gate = build_gates_sycl(alpha_positive, a, tokens, steps, value_heads);

    // Convert the persisted GGML [heads, value_dim, key_dim] cache to the
    // recurrence kernel's [heads, key_dim, value_dim] row-major layout.
    std::vector<float> state_row_major(state_width);
    for (std::size_t head = 0; head < value_heads; ++head) {
        for (std::size_t key_index = 0; key_index < key_head_dim; ++key_index) {
            for (std::size_t value_index = 0; value_index < value_head_dim; ++value_index) {
                state_row_major[head * key_head_dim * value_head_dim + key_index * value_head_dim + value_index] =
                    initial_state[head * value_head_dim * key_head_dim + value_index * key_head_dim + key_index];
            }
        }
    }
    auto result = gated_delta_product_sycl(query, key, value, gate, beta, state_row_major,
        tokens, steps, key_heads, value_heads, key_head_dim, value_head_dim);

    const auto z_activation = silu_sycl(z);
    result.output = multiply_sycl(result.output, z_activation);

    // Dory2 applies a separate RMSNorm weight vector to each value-head group.
    const std::size_t group_width = value_width / key_heads;
    std::vector<float> normalized(result.output.size());
    std::vector<float> group_input(checked_product(tokens, group_width));
    for (std::size_t group = 0; group < key_heads; ++group) {
        for (std::size_t token = 0; token < tokens; ++token) {
            std::copy_n(result.output.begin() + static_cast<std::ptrdiff_t>(token * value_width + group * group_width),
                group_width, group_input.begin() + static_cast<std::ptrdiff_t>(token * group_width));
        }
        const auto group_weight = norm_weight.subspan(group * group_width, group_width);
        const auto group_output = rms_norm_sycl(group_input, group_weight, tokens, group_width, rms_epsilon);
        for (std::size_t token = 0; token < tokens; ++token) {
            std::copy_n(group_output.begin() + static_cast<std::ptrdiff_t>(token * group_width),
                group_width, normalized.begin() + static_cast<std::ptrdiff_t>(token * value_width + group * group_width));
        }
    }
    result.output = std::move(normalized);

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

} // namespace doryx
