#include "doryx/backend.hpp"
#include "doryx/cpu_ops.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/backend/level_zero.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>
#include <string>

namespace doryx {
namespace {

bool is_intel_level_zero_gpu(const sycl::device& device) {
    if (device.get_info<sycl::info::device::device_type>() != sycl::info::device_type::gpu ||
        device.get_backend() != sycl::backend::ext_oneapi_level_zero) {
        return false;
    }
    const auto vendor = device.get_info<sycl::info::device::vendor>();
    return vendor.find("Intel") != std::string::npos;
}

std::vector<sycl::device> intel_level_zero_devices() {
    std::vector<sycl::device> result;
    for (const auto& device : sycl::device::get_devices(sycl::info::device_type::gpu)) {
        if (is_intel_level_zero_gpu(device)) result.push_back(device);
    }
    return result;
}

} // namespace

std::vector<BackendInfo> discover_backends() {
    std::vector<BackendInfo> result{
        {BackendKind::cpu_reference, true, "CPU reference", "host", "", "Correctness/reference operators only"}
    };
    const auto devices = intel_level_zero_devices();
    if (devices.empty()) {
        result.push_back({
            BackendKind::sycl_level_zero, false, "Intel GPU (SYCL Level Zero)",
            "Intel", "", "No Intel GPU exposed through the SYCL Level Zero backend"
        });
        return result;
    }
    const auto& device = devices.front();
    result.push_back({
        BackendKind::sycl_level_zero,
        true,
        device.get_info<sycl::info::device::name>(),
        device.get_info<sycl::info::device::vendor>(),
        device.get_info<sycl::info::device::driver_version>(),
        "Device discovered; run --gpu-smoke to verify allocation, compute and GDP parity"
    });
    return result;
}

GatedDeltaNetResult gated_delta_product_sycl(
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
    const auto product = [](const std::size_t x, const std::size_t y) {
        if (x == 0 || y == 0 || x > std::numeric_limits<std::size_t>::max() / y) {
            throw std::invalid_argument("SYCL GDP dimensions must be positive and fit host limits");
        }
        return x * y;
    };
    if (tokens == 0 || substeps == 0 || key_heads == 0 || value_heads == 0 ||
        key_dim == 0 || value_dim == 0 || value_heads % key_heads != 0 ||
        tokens > std::numeric_limits<std::size_t>::max() / substeps) {
        throw std::invalid_argument("SYCL GDP dimensions are invalid");
    }
    const std::size_t sequence = tokens * substeps;
    const std::size_t key_width = product(key_heads, key_dim);
    const std::size_t value_width = product(value_heads, value_dim);
    const std::size_t query_size = product(tokens, key_width);
    const std::size_t key_size = product(sequence, key_width);
    const std::size_t value_size = product(sequence, value_width);
    const std::size_t gate_size = value_size / value_dim;
    const std::size_t state_size = product(value_heads, product(key_dim, value_dim));
    const std::size_t output_size = product(tokens, value_width);
    if (query.size() != query_size || key.size() != key_size ||
        value.size() != value_size || gate.size() != gate_size ||
        beta.size() != gate_size || initial_state.size() != state_size) {
        throw std::invalid_argument("SYCL GDP input tensor dimensions are inconsistent");
    }
    const auto validate_finite = [](const std::span<const float> values, const char* name) {
        for (const float item : values) {
            if (!std::isfinite(item)) {
                throw std::invalid_argument(std::string{"SYCL GDP "} + name + " contains a non-finite value");
            }
        }
    };
    validate_finite(query, "query");
    validate_finite(key, "key");
    validate_finite(value, "value");
    validate_finite(gate, "gate");
    validate_finite(beta, "beta");
    validate_finite(initial_state, "state");

    const auto devices = intel_level_zero_devices();
    if (devices.empty()) {
        throw std::runtime_error("SYCL GDP requires an Intel Level Zero GPU; CPU fallback is disabled");
    }
    sycl::queue queue{devices.front()};

    struct SharedAllocations {
        sycl::queue& queue;
        std::vector<float*> pointers;
        explicit SharedAllocations(sycl::queue& q) : queue(q) {}
        float* allocate(const std::size_t count) {
            float* pointer = sycl::malloc_shared<float>(count, queue);
            if (pointer == nullptr) throw std::bad_alloc{};
            pointers.push_back(pointer);
            return pointer;
        }
        ~SharedAllocations() {
            for (float* pointer : pointers) sycl::free(pointer, queue);
        }
    } allocations{queue};

    float* q_device = allocations.allocate(query_size);
    float* k_device = allocations.allocate(key_size);
    float* v_device = allocations.allocate(value_size);
    float* g_device = allocations.allocate(gate_size);
    float* beta_device = allocations.allocate(gate_size);
    float* state_device = allocations.allocate(state_size);
    float* output_device = allocations.allocate(output_size);
    std::copy(query.begin(), query.end(), q_device);
    std::copy(key.begin(), key.end(), k_device);
    std::copy(value.begin(), value.end(), v_device);
    std::copy(gate.begin(), gate.end(), g_device);
    std::copy(beta.begin(), beta.end(), beta_device);
    std::copy(initial_state.begin(), initial_state.end(), state_device);

    const float scale = 1.0F / std::sqrt(static_cast<float>(key_dim));
    queue.parallel_for(sycl::range<1>{value_width}, [=](sycl::id<1> index) {
        const std::size_t head = index[0] / value_dim;
        const std::size_t value_index = index[0] % value_dim;
        const std::size_t source_head = head % key_heads;
        for (std::size_t step_index = 0; step_index < sequence; ++step_index) {
            const std::size_t gate_index = step_index * value_heads + head;
            const float decay = sycl::exp(g_device[gate_index]);
            for (std::size_t i = 0; i < key_dim; ++i) {
                const std::size_t state_index =
                    head * key_dim * value_dim + i * value_dim + value_index;
                state_device[state_index] *= decay;
            }
            const std::size_t key_offset =
                (step_index * key_heads + source_head) * key_dim;
            float prediction = 0.0F;
            for (std::size_t i = 0; i < key_dim; ++i) {
                const std::size_t state_index =
                    head * key_dim * value_dim + i * value_dim + value_index;
                prediction += state_device[state_index] * k_device[key_offset + i];
            }
            const float delta =
                (v_device[step_index * value_width + head * value_dim + value_index] -
                 prediction) * beta_device[gate_index];
            for (std::size_t i = 0; i < key_dim; ++i) {
                const std::size_t state_index =
                    head * key_dim * value_dim + i * value_dim + value_index;
                state_device[state_index] += k_device[key_offset + i] * delta;
            }
            if ((step_index + 1) % substeps == 0) {
                const std::size_t token = step_index / substeps;
                const std::size_t query_offset =
                    (token * key_heads + source_head) * key_dim;
                float attended = 0.0F;
                for (std::size_t i = 0; i < key_dim; ++i) {
                    const std::size_t state_index =
                        head * key_dim * value_dim + i * value_dim + value_index;
                    attended += state_device[state_index] * q_device[query_offset + i];
                }
                output_device[token * value_width + head * value_dim + value_index] =
                    attended * scale;
            }
        }
    });
    queue.wait_and_throw();

    GatedDeltaNetResult result;
    result.output.assign(output_device, output_device + output_size);
    result.state.assign(state_device, state_device + state_size);
    validate_finite(result.output, "output");
    validate_finite(result.state, "result state");
    return result;
}

bool sycl_level_zero_smoke_test(std::string& detail) {
    const auto devices = intel_level_zero_devices();
    if (devices.empty()) {
        detail = "No Intel GPU available through SYCL Level Zero; CPU fallback is disabled";
        return false;
    }

    for (const auto& device : devices) {
        try {
            sycl::queue queue{device};
            {
                sycl::buffer<int, 1> buffer{sycl::range<1>{4}};
                queue.submit([&](sycl::handler& handler) {
                    auto values = buffer.get_access<sycl::access::mode::write>(handler);
                    handler.parallel_for(sycl::range<1>{4}, [=](sycl::id<1> index) {
                        values[index] = static_cast<int>(index[0]) + 1;
                    });
                });
                queue.wait_and_throw();

                auto values = buffer.get_host_access<sycl::access::mode::read>();
                for (std::size_t i = 0; i < 4; ++i) {
                    if (values[i] != static_cast<int>(i + 1)) {
                        detail = "Intel Level Zero compute smoke test returned an incorrect result";
                        return false;
                    }
                }
            }
            const std::array<float, 2> query{1.0F, 0.0F};
            const std::array<float, 4> keys{1.0F, 0.0F, 0.0F, 1.0F};
            const std::array<float, 4> values{2.0F, 4.0F, 3.0F, 5.0F};
            const std::array<float, 4> gates{0.0F, 0.0F, 0.0F, 0.0F};
            const std::array<float, 4> betas{1.0F, 1.0F, 1.0F, 1.0F};
            const std::array<float, 4> initial_state{0.0F, 0.0F, 0.0F, 0.0F};
            const auto cpu = gated_delta_product(
                query, keys, values, gates, betas, initial_state, 1, 2, 1, 2, 2, 1);
            const auto gpu = gated_delta_product_sycl(
                query, keys, values, gates, betas, initial_state, 1, 2, 1, 2, 2, 1);
            if (cpu.output.size() != gpu.output.size() ||
                cpu.state.size() != gpu.state.size()) {
                detail = "SYCL GDP smoke test returned incompatible output dimensions";
                return false;
            }
            for (std::size_t i = 0; i < cpu.output.size(); ++i) {
                if (std::abs(cpu.output[i] - gpu.output[i]) > 1e-5F) {
                    detail = "SYCL GDP output differs from the CPU reference";
                    return false;
                }
            }
            for (std::size_t i = 0; i < cpu.state.size(); ++i) {
                if (std::abs(cpu.state[i] - gpu.state[i]) > 1e-5F) {
                    detail = "SYCL GDP recurrent state differs from the CPU reference";
                    return false;
                }
            }
            detail = "SYCL Level Zero allocation, compute and GDP parity passed on " +
                device.get_info<sycl::info::device::name>() + " (driver " +
                device.get_info<sycl::info::device::driver_version>() + ")";
            return true;
        } catch (const sycl::exception& error) {
            detail = "Intel Level Zero device smoke test failed: " + std::string{error.what()};
        } catch (const std::exception& error) {
            detail = "Intel Level Zero GDP smoke test failed: " + std::string{error.what()};
        }
    }
    return false;
}

} // namespace doryx
