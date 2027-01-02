#include "doryx/cpu_ops.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/backend/level_zero.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <new>
#include <stdexcept>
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
    throw std::runtime_error("SYCL elementwise operation requires an Intel Level Zero GPU; CPU fallback is disabled");
}

struct UsmArena {
    sycl::queue& queue;
    std::vector<void*> allocations;
    explicit UsmArena(sycl::queue& q) : queue(q) {}
    template<class T> T* allocate(std::size_t count) {
        T* pointer = sycl::malloc_shared<T>(count, queue);
        if (!pointer) throw std::bad_alloc{};
        allocations.push_back(pointer);
        return pointer;
    }
    ~UsmArena() { for (void* pointer : allocations) sycl::free(pointer, queue); }
};

void require_finite(std::span<const float> values, const char* label) {
    for (float value : values) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument(std::string("SYCL ") + label + " contains a non-finite value");
        }
    }
}

std::vector<float> unary_sycl(std::span<const float> input, int operation) {
    if (input.empty()) throw std::invalid_argument("SYCL unary input must be non-empty");
    require_finite(input, "unary input");
    sycl::queue queue{select_intel_gpu()};
    UsmArena memory{queue};
    auto* source = memory.allocate<float>(input.size());
    auto* output = memory.allocate<float>(input.size());
    std::copy(input.begin(), input.end(), source);
    queue.parallel_for(sycl::range<1>{input.size()}, [=](sycl::id<1> id) {
        const float x = source[id[0]];
        float y = 0.0F;
        if (operation == 0) y = x >= 0.0F ? x * x : 0.0F;
        else if (operation == 1) y = x >= 0.0F
            ? x / (1.0F + sycl::exp(-x))
            : x * sycl::exp(x) / (1.0F + sycl::exp(x));
        else if (operation == 2) y = x >= 0.0F
            ? 1.0F / (1.0F + sycl::exp(-x))
            : sycl::exp(x) / (1.0F + sycl::exp(x));
        else y = x > 20.0F ? x : (x < -20.0F ? sycl::exp(x) : sycl::log(1.0F + sycl::exp(x)));
        output[id[0]] = y;
    });
    queue.wait_and_throw();
    std::vector<float> result(output, output + input.size());
    require_finite(result, "unary output");
    return result;
}
} // namespace

std::vector<float> relu2_sycl(std::span<const float> input) { return unary_sycl(input, 0); }
std::vector<float> silu_sycl(std::span<const float> input) { return unary_sycl(input, 1); }
std::vector<float> sigmoid_sycl(std::span<const float> input) { return unary_sycl(input, 2); }
std::vector<float> softplus_sycl(std::span<const float> input) { return unary_sycl(input, 3); }

std::vector<float> residual_add_sycl(
    std::span<const float> left, std::span<const float> right) {
    if (left.empty() || left.size() != right.size()) {
        throw std::invalid_argument("SYCL residual inputs must have equal non-zero sizes");
    }
    require_finite(left, "residual left input");
    require_finite(right, "residual right input");
    sycl::queue queue{select_intel_gpu()};
    UsmArena memory{queue};
    auto* a = memory.allocate<float>(left.size());
    auto* b = memory.allocate<float>(right.size());
    auto* output = memory.allocate<float>(left.size());
    std::copy(left.begin(), left.end(), a);
    std::copy(right.begin(), right.end(), b);
    queue.parallel_for(sycl::range<1>{left.size()}, [=](sycl::id<1> id) {
        output[id[0]] = a[id[0]] + b[id[0]];
    });
    queue.wait_and_throw();
    std::vector<float> result(output, output + left.size());
    require_finite(result, "residual output");
    return result;
}

std::vector<float> rms_norm_sycl(
    std::span<const float> input, std::span<const float> weight,
    const std::size_t rows, const std::size_t width, const float epsilon) {
    if (!rows || !width || rows > std::numeric_limits<std::size_t>::max() / width ||
        input.size() != rows * width || weight.size() != width ||
        !(epsilon > 0.0F) || !std::isfinite(epsilon)) {
        throw std::invalid_argument("SYCL RMSNorm dimensions or epsilon are invalid");
    }
    require_finite(input, "RMSNorm input");
    require_finite(weight, "RMSNorm weight");
    sycl::queue queue{select_intel_gpu()};
    UsmArena memory{queue};
    auto* x = memory.allocate<float>(input.size());
    auto* w = memory.allocate<float>(weight.size());
    auto* y = memory.allocate<float>(input.size());
    std::copy(input.begin(), input.end(), x);
    std::copy(weight.begin(), weight.end(), w);
    queue.parallel_for(sycl::range<1>{rows}, [=](sycl::id<1> id) {
        const std::size_t row = id[0];
        float sum = 0.0F;
        for (std::size_t column = 0; column < width; ++column) {
            const float value = x[row * width + column];
            sum += value * value;
        }
        const float inverse = sycl::rsqrt(sum / static_cast<float>(width) + epsilon);
        for (std::size_t column = 0; column < width; ++column) {
            y[row * width + column] = x[row * width + column] * inverse * w[column];
        }
    });
    queue.wait_and_throw();
    std::vector<float> result(y, y + input.size());
    require_finite(result, "RMSNorm output");
    return result;
}

std::vector<float> l2_normalize_rows_sycl(
    std::span<const float> input, const std::size_t rows,
    const std::size_t width, const float epsilon) {
    if (!rows || !width || rows > std::numeric_limits<std::size_t>::max() / width ||
        input.size() != rows * width || !(epsilon > 0.0F) || !std::isfinite(epsilon)) {
        throw std::invalid_argument("SYCL L2-normalization dimensions or epsilon are invalid");
    }
    require_finite(input, "L2-normalization input");
    sycl::queue queue{select_intel_gpu()};
    UsmArena memory{queue};
    auto* x = memory.allocate<float>(input.size());
    auto* y = memory.allocate<float>(input.size());
    std::copy(input.begin(), input.end(), x);
    queue.parallel_for(sycl::range<1>{rows}, [=](sycl::id<1> id) {
        const std::size_t row = id[0];
        float sum = 0.0F;
        for (std::size_t column = 0; column < width; ++column) {
            const float value = x[row * width + column];
            sum += value * value;
        }
        const float inverse = sycl::rsqrt(sum + epsilon);
        for (std::size_t column = 0; column < width; ++column) {
            y[row * width + column] = x[row * width + column] * inverse;
        }
    });
    queue.wait_and_throw();
    std::vector<float> result(y, y + input.size());
    require_finite(result, "L2-normalization output");
    return result;
}
} // namespace doryx
