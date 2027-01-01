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
} // namespace

std::vector<float> apply_rope_sycl(
    std::span<const float> input,
    const std::size_t tokens,
    const std::size_t heads,
    const std::size_t head_dim,
    const std::uint64_t position_offset,
    const float theta,
    const bool interleaved) {
    if (!tokens || !heads || head_dim < 2 || head_dim % 2 ||
        heads > std::numeric_limits<std::size_t>::max() / head_dim ||
        tokens > std::numeric_limits<std::size_t>::max() / (heads * head_dim) ||
        input.size() != tokens * heads * head_dim) {
        throw std::invalid_argument("SYCL RoPE dimensions are invalid");
    }
    if (!(theta > 0.0F) || !std::isfinite(theta) ||
        position_offset > std::numeric_limits<std::uint64_t>::max() - (tokens - 1)) {
        throw std::invalid_argument("SYCL RoPE theta or position range is invalid");
    }
    for (const float x : input) {
        if (!std::isfinite(x)) throw std::invalid_argument("SYCL RoPE input contains a non-finite value");
    }

    std::vector<sycl::device> devices;
    try { devices = intel_level_zero_gpus(); }
    catch (const sycl::exception& e) {
        throw std::runtime_error(std::string("SYCL Level Zero discovery failed: ") + e.what());
    }
    if (devices.empty()) {
        throw std::runtime_error("SYCL RoPE requires an Intel Level Zero GPU; CPU fallback is disabled");
    }

    sycl::queue queue{devices.front()};
    const std::size_t pair_count = tokens * heads * (head_dim / 2);
    float* device_input = sycl::malloc_shared<float>(input.size(), queue);
    float* device_output = sycl::malloc_shared<float>(input.size(), queue);
    if (!device_input || !device_output) {
        if (device_input) sycl::free(device_input, queue);
        if (device_output) sycl::free(device_output, queue);
        throw std::bad_alloc{};
    }
    std::copy(input.begin(), input.end(), device_input);
    queue.parallel_for(sycl::range<1>{pair_count}, [=](sycl::id<1> id) {
        const std::size_t pair = id[0];
        const std::size_t pair_in_head = pair % (head_dim / 2);
        const std::size_t head_token = pair / (head_dim / 2);
        const std::size_t token = head_token / heads;
        const std::size_t head_base = head_token * head_dim;
        const std::size_t first = head_base + (interleaved ? 2 * pair_in_head : pair_in_head);
        const std::size_t second = head_base + (interleaved ? 2 * pair_in_head + 1 : pair_in_head + head_dim / 2);
        const float exponent = -2.0F * static_cast<float>(pair_in_head) / static_cast<float>(head_dim);
        const float angle = static_cast<float>(position_offset + token) * sycl::pow(theta, exponent);
        const float c = sycl::cos(angle);
        const float s = sycl::sin(angle);
        const float x = device_input[first];
        const float y = device_input[second];
        device_output[first] = x * c - y * s;
        device_output[second] = x * s + y * c;
    });
    try {
        queue.wait_and_throw();
        std::vector<float> output(device_output, device_output + input.size());
        for (const float x : output) {
            if (!std::isfinite(x)) throw std::runtime_error("SYCL RoPE produced a non-finite output");
        }
        sycl::free(device_input, queue);
        sycl::free(device_output, queue);
        return output;
    } catch (...) {
        sycl::free(device_input, queue);
        sycl::free(device_output, queue);
        throw;
    }
}
} // namespace doryx
