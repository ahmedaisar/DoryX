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
std::vector<sycl::device> intel_level_zero_gpus() {
    std::vector<sycl::device> result;
    for (const auto& platform : sycl::platform::get_platforms()) {
        if (platform.get_backend() != sycl::backend::ext_oneapi_level_zero) continue;
        for (const auto& device : platform.get_devices()) {
            if (device.is_gpu() &&
                device.get_info<sycl::info::device::vendor>().find("Intel") != std::string::npos) {
                result.push_back(device);
            }
        }
    }
    return result;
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
} // namespace

CausalConv1DResult causal_conv1d_sycl(
    const std::span<const float> input,
    const std::span<const float> kernel,
    const std::span<const float> history,
    const std::size_t sequence,
    const std::size_t channels,
    const std::size_t kernel_size) {
    if (!sequence || !channels || !kernel_size ||
        sequence > std::numeric_limits<std::size_t>::max() / channels ||
        kernel_size > std::numeric_limits<std::size_t>::max() / channels) {
        throw std::invalid_argument("SYCL causal convolution dimensions must be positive and fit host limits");
    }
    const std::size_t input_count = sequence * channels;
    const std::size_t kernel_count = kernel_size * channels;
    const std::size_t history_frames = kernel_size - 1;
    if (history_frames > std::numeric_limits<std::size_t>::max() / channels ||
        input.size() != input_count || kernel.size() != kernel_count ||
        history.size() != history_frames * channels ||
        history.size() > std::numeric_limits<std::size_t>::max() - input.size()) {
        throw std::invalid_argument("SYCL causal convolution tensor dimensions are inconsistent");
    }
    const auto validate = [](std::span<const float> values, const char* label) {
        for (float value : values) {
            if (!std::isfinite(value)) {
                throw std::invalid_argument(std::string("SYCL causal convolution ") + label + " is non-finite");
            }
        }
    };
    validate(input, "input");
    validate(kernel, "kernel");
    validate(history, "history");

    const auto devices = intel_level_zero_gpus();
    if (devices.empty()) {
        throw std::runtime_error("SYCL causal convolution requires an Intel Level Zero GPU; CPU fallback is disabled");
    }
    sycl::queue queue{devices.front()};
    SharedUsm<float> memory{queue};
    const std::size_t combined_count = history.size() + input.size();
    auto* combined = memory.allocate(combined_count);
    auto* weights = memory.allocate(kernel_count);
    auto* output = memory.allocate(input_count);
    std::copy(history.begin(), history.end(), combined);
    std::copy(input.begin(), input.end(), combined + history.size());
    std::copy(kernel.begin(), kernel.end(), weights);

    queue.parallel_for(sycl::range<1>{input_count}, [=](sycl::id<1> id) {
        const std::size_t index = id[0];
        const std::size_t token = index / channels;
        const std::size_t channel = index % channels;
        float sum = 0.0F;
        for (std::size_t tap = 0; tap < kernel_size; ++tap) {
            sum += combined[(token + tap) * channels + channel] *
                weights[channel * kernel_size + tap];
        }
        output[index] = sum;
    });
    queue.wait_and_throw();

    CausalConv1DResult result;
    result.output.assign(output, output + input_count);
    result.history.assign(combined + combined_count - history.size(), combined + combined_count);
    validate(result.output, "output");
    return result;
}
} // namespace doryx
