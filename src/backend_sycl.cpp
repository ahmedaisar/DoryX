#include "doryx/backend.hpp"
#include "doryx/cpu_ops.hpp"
#include "doryx/gguf_storage.hpp"
#include "doryx/gguf_tensor_reader.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/backend/level_zero.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <cstring>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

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

inline std::uint16_t device_load_u16(const std::uint8_t* p) {
    return static_cast<std::uint16_t>(p[0]) |
        static_cast<std::uint16_t>(static_cast<std::uint16_t>(p[1]) << 8U);
}

inline std::uint32_t device_load_u32(const std::uint8_t* p) {
    return static_cast<std::uint32_t>(p[0]) |
        (static_cast<std::uint32_t>(p[1]) << 8U) |
        (static_cast<std::uint32_t>(p[2]) << 16U) |
        (static_cast<std::uint32_t>(p[3]) << 24U);
}

inline float device_half_to_float(const std::uint16_t half) {
    const std::uint32_t sign = static_cast<std::uint32_t>(half & 0x8000U) << 16U;
    std::uint32_t exponent = (half >> 10U) & 0x1fU;
    std::uint32_t mantissa = half & 0x03ffU;
    std::uint32_t bits = 0;
    if (exponent == 0) {
        if (mantissa == 0) {
            bits = sign;
        } else {
            int shift = 0;
            while ((mantissa & 0x0400U) == 0) { mantissa <<= 1U; ++shift; }
            mantissa &= 0x03ffU;
            const auto exp32 = static_cast<std::uint32_t>(127 - 15 - shift + 1);
            bits = sign | (exp32 << 23U) | (mantissa << 13U);
        }
    } else if (exponent == 0x1fU) {
        bits = sign | 0x7f800000U | (mantissa << 13U);
    } else {
        exponent += 127U - 15U;
        bits = sign | (exponent << 23U) | (mantissa << 13U);
    }
    return sycl::bit_cast<float>(bits);
}

inline void device_get_scale_min_k4(
    const int index, const std::uint8_t* scales, std::uint8_t& scale, std::uint8_t& minimum) {
    if (index < 4) {
        scale = scales[index] & 63U;
        minimum = scales[index + 4] & 63U;
    } else {
        scale = (scales[index + 4] & 0x0fU) | ((scales[index - 4] >> 6U) << 4U);
        minimum = (scales[index + 4] >> 4U) | ((scales[index] >> 6U) << 4U);
    }
}

inline float decode_device_weight(
    const std::uint8_t* row, const std::size_t column, const std::uint32_t type) {
    if (type == 0) {
        return sycl::bit_cast<float>(device_load_u32(row + column * 4));
    }
    if (type == 1) {
        return device_half_to_float(device_load_u16(row + column * 2));
    }
    if (type == 30) {
        const std::uint32_t bits = static_cast<std::uint32_t>(device_load_u16(row + column * 2)) << 16U;
        return sycl::bit_cast<float>(bits);
    }
    if (type == 12) {
        const std::uint8_t* block = row + (column / 256) * 144;
        const float d = device_half_to_float(device_load_u16(block));
        const float dmin = device_half_to_float(device_load_u16(block + 2));
        const std::uint8_t* scales = block + 4;
        const std::uint8_t* quants = block + 16;
        const std::size_t within = column % 256;
        const int scale_index = static_cast<int>((within / 64) * 2 + ((within % 64) >= 32 ? 1 : 0));
        std::uint8_t scale{}, minimum{};
        device_get_scale_min_k4(scale_index, scales, scale, minimum);
        const std::uint8_t packed = quants[(within / 64) * 32 + (within % 32)];
        const std::uint8_t quant = (within % 64) < 32 ? (packed & 0x0fU) : (packed >> 4U);
        return d * static_cast<float>(scale) * static_cast<float>(quant) -
            dmin * static_cast<float>(minimum);
    }
    if (type == 14) {
        const std::uint8_t* block = row + (column / 256) * 210;
        const std::size_t within = column % 256;
        const std::size_t half_block = within / 128;
        const std::size_t local = within % 128;
        const std::size_t group = local / 32;
        const std::size_t lane = local % 32;
        const std::uint8_t* low = block + half_block * 64;
        const std::uint8_t* high = block + 128 + half_block * 32;
        const auto* scales = reinterpret_cast<const std::int8_t*>(block + 192 + half_block * 8);
        const std::uint8_t packed_low = (group == 1 || group == 3) ? low[lane + 32] : low[lane];
        const std::uint8_t packed_high = high[lane];
        int quant = 0;
        if (group == 0) quant = (packed_low & 0x0fU) | ((packed_high & 0x03U) << 4U);
        else if (group == 1) quant = (packed_low & 0x0fU) | (((packed_high >> 2U) & 0x03U) << 4U);
        else if (group == 2) quant = (packed_low >> 4U) | (((packed_high >> 4U) & 0x03U) << 4U);
        else quant = (packed_low >> 4U) | (((packed_high >> 6U) & 0x03U) << 4U);
        const int scale_index = static_cast<int>((lane / 16) + group * 2);
        const float d = device_half_to_float(device_load_u16(block + 208));
        return d * static_cast<float>(scales[scale_index]) * static_cast<float>(quant - 32);
    }
    return 0.0F;
}

struct SharedUsmArena {
    sycl::queue& queue;
    std::vector<void*> pointers;
    explicit SharedUsmArena(sycl::queue& value) : queue(value) {}
    template <typename T>
    T* allocate(const std::size_t count) {
        T* pointer = sycl::malloc_shared<T>(count, queue);
        if (pointer == nullptr) throw std::bad_alloc{};
        pointers.push_back(static_cast<void*>(pointer));
        return pointer;
    }
    ~SharedUsmArena() {
        for (void* pointer : pointers) sycl::free(pointer, queue);
    }
};

} // namespace

std::vector<BackendInfo> discover_backends() {
    std::vector<BackendInfo> result{
        {BackendKind::cpu_reference, true, "CPU reference", "host", "", "Correctness/reference operators only"}
    };
    std::vector<sycl::device> devices;
    try {
        devices = intel_level_zero_devices();
    } catch (const sycl::exception& error) {
        result.push_back({
            BackendKind::sycl_level_zero, false, "Intel GPU (SYCL Level Zero)",
            "Intel", "", std::string{"SYCL discovery failed: "} + error.what()
        });
        return result;
    }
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
        "Device discovered; run --gpu-smoke to verify GDP and quantized matmul parity"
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

std::vector<float> gguf_matmul_sycl(
    const std::filesystem::path& path,
    const GgufFile& file,
    const std::string_view tensor_name,
    const std::span<const float> input,
    const std::size_t sequence,
    const std::span<const float> bias) {
    const auto found = std::find_if(file.tensors.begin(), file.tensors.end(),
        [tensor_name](const auto& tensor) { return tensor.name == tensor_name; });
    if (found == file.tensors.end()) {
        throw std::invalid_argument("SYCL GGUF matmul tensor not found: " + std::string{tensor_name});
    }
    const auto& tensor = *found;
    if (tensor.dimensions.size() != 2 || tensor.dimensions[0] == 0 || tensor.dimensions[1] == 0 ||
        tensor.dimensions[0] > std::numeric_limits<std::size_t>::max() ||
        tensor.dimensions[1] > std::numeric_limits<std::size_t>::max()) {
        throw std::invalid_argument("SYCL GGUF matmul requires a valid rank-2 tensor");
    }
    const std::size_t input_width = static_cast<std::size_t>(tensor.dimensions[0]);
    const std::size_t output_width = static_cast<std::size_t>(tensor.dimensions[1]);
    const std::uint32_t type = tensor.tensor_type;
    if (type != 0 && type != 1 && type != 30 && type != 12 && type != 14) {
        throw std::invalid_argument("SYCL GGUF matmul does not support GGML type " + std::to_string(type));
    }
    if ((type == 12 || type == 14) && input_width % 256 != 0) {
        throw std::invalid_argument("SYCL K-quant matmul input width must be divisible by 256");
    }
    if (sequence == 0 ||
        sequence > std::numeric_limits<std::size_t>::max() / input_width ||
        sequence > std::numeric_limits<std::size_t>::max() / output_width ||
        input.size() != sequence * input_width ||
        (!bias.empty() && bias.size() != output_width)) {
        throw std::invalid_argument("SYCL GGUF matmul input or bias dimensions are inconsistent");
    }
    for (const float item : input) {
        if (!std::isfinite(item)) throw std::invalid_argument("SYCL GGUF matmul input contains a non-finite value");
    }
    for (const float item : bias) {
        if (!std::isfinite(item)) throw std::invalid_argument("SYCL GGUF matmul bias contains a non-finite value");
    }

    const std::uint64_t row_bytes_u64 = ggml_row_size(type, input_width);
    if (row_bytes_u64 > std::numeric_limits<std::size_t>::max() ||
        output_width > std::numeric_limits<std::size_t>::max() / static_cast<std::size_t>(row_bytes_u64)) {
        throw std::overflow_error("SYCL GGUF matmul encoded weight size exceeds host limits");
    }
    const std::size_t row_bytes = static_cast<std::size_t>(row_bytes_u64);
    const auto encoded = read_gguf_tensor_rows(path, file, tensor_name, 0, output_width);
    const std::size_t expected_bytes = output_width * row_bytes;
    if (encoded.size() != expected_bytes) {
        throw std::runtime_error("SYCL GGUF matmul encoded tensor byte count mismatch");
    }

    const auto devices = intel_level_zero_devices();
    if (devices.empty()) {
        throw std::runtime_error("SYCL GGUF matmul requires an Intel Level Zero GPU; CPU fallback is disabled");
    }
    sycl::queue queue{devices.front()};
    SharedUsmArena allocations{queue};
    auto* weights_device = allocations.allocate<std::uint8_t>(encoded.size());
    auto* input_device = allocations.allocate<float>(input.size());
    auto* bias_device = allocations.allocate<float>(output_width);
    auto* output_device = allocations.allocate<float>(sequence * output_width);
    std::copy(reinterpret_cast<const std::uint8_t*>(encoded.data()),
        reinterpret_cast<const std::uint8_t*>(encoded.data()) + encoded.size(), weights_device);
    std::copy(input.begin(), input.end(), input_device);
    for (std::size_t row = 0; row < output_width; ++row) {
        bias_device[row] = bias.empty() ? 0.0F : bias[row];
    }

    const std::size_t output_count = sequence * output_width;
    queue.parallel_for(sycl::range<1>{output_count}, [=](sycl::id<1> index) {
        const std::size_t token = index[0] / output_width;
        const std::size_t output_row = index[0] % output_width;
        const std::uint8_t* weight_row = weights_device + output_row * row_bytes;
        float sum = bias_device[output_row];
        const std::size_t input_offset = token * input_width;
        for (std::size_t column = 0; column < input_width; ++column) {
            sum += decode_device_weight(weight_row, column, type) *
                input_device[input_offset + column];
        }
        output_device[index[0]] = sum;
    });
    queue.wait_and_throw();

    std::vector<float> output(output_device, output_device + output_count);
    for (const float item : output) {
        if (!std::isfinite(item)) throw std::overflow_error("SYCL GGUF matmul produced a non-finite output");
    }
    return output;
}

bool sycl_level_zero_smoke_test(std::string& detail) {
    std::vector<sycl::device> devices;
    try {
        devices = intel_level_zero_devices();
    } catch (const sycl::exception& error) {
        detail = std::string{"SYCL device discovery failed: "} + error.what();
        return false;
    }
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

                sycl::host_accessor<int, 1, sycl::access::mode::read> values{buffer};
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
            {
                const std::array<float, 4> q{1.0F, 0.0F, 0.0F, 1.0F};
                const std::array<float, 8> k{1.0F, 0.0F, 0.0F, 1.0F, -1.0F, 0.0F, 0.0F, -1.0F};
                const std::array<float, 8> v{2.0F, 4.0F, 3.0F, 5.0F, 6.0F, 8.0F, 7.0F, 9.0F};
                const auto reference = gqa_attention(q, k, v, 2, 1, 2);
                const auto accelerated = gqa_attention_sycl(q, k, v, 1, 2, 2, 1, 2, 1, false);
                if (reference.size() != accelerated.size()) {
                    detail = "SYCL GQA attention returned incompatible dimensions";
                    return false;
                }
                for (std::size_t i = 0; i < reference.size(); ++i) {
                    if (std::abs(reference[i] - accelerated[i]) > 1e-4F) {
                        detail = "SYCL GQA attention differs from CPU reference";
                        return false;
                    }
                }
            }
            {
                const std::vector<float> input{
                    0.2F, -0.4F, 0.6F, -0.8F, 1.0F, -1.2F, 1.4F, -1.6F,
                    0.3F, -0.5F, 0.7F, -0.9F, 1.1F, -1.3F, 1.5F, -1.7F};
                for (const bool interleaved : {false, true}) {
                    std::vector<float> reference(input.size());
                    for (std::size_t token = 0; token < 2; ++token) {
                        for (std::size_t head = 0; head < 2; ++head) {
                            const std::size_t offset = (token * 2 + head) * 4;
                            const auto rotated = apply_rope(
                                std::span<const float>{input}.subspan(offset, 4),
                                17 + token, 10000.0F, interleaved);
                            std::copy(rotated.begin(), rotated.end(),
                                reference.begin() + static_cast<std::ptrdiff_t>(offset));
                        }
                    }
                    const auto accelerated = apply_rope_sycl(input, 2, 2, 4, 17, 10000.0F, interleaved);
                    if (reference.size() != accelerated.size()) {
                        detail = "SYCL RoPE returned incompatible dimensions";
                        return false;
                    }
                    for (std::size_t i = 0; i < reference.size(); ++i) {
                        if (std::abs(reference[i] - accelerated[i]) > 2e-4F) {
                            detail = "SYCL RoPE differs from CPU reference";
                            return false;
                        }
                    }
                }
            }
            {
                const std::vector<float> unary_input{-2.0F, -0.5F, 0.0F, 1.5F, 3.0F};
                const auto compare = [&](const std::vector<float>& reference,
                                         const std::vector<float>& accelerated,
                                         const char* label, const float tolerance = 2e-5F) {
                    if (reference.size() != accelerated.size()) {
                        detail = std::string("SYCL ") + label + " output size mismatch";
                        return false;
                    }
                    for (std::size_t i = 0; i < reference.size(); ++i) {
                        if (!std::isfinite(accelerated[i]) ||
                            std::abs(reference[i] - accelerated[i]) > tolerance) {
                            detail = std::string("SYCL ") + label + " differs from CPU reference";
                            return false;
                        }
                    }
                    return true;
                };
                if (!compare(relu2(unary_input), relu2_sycl(unary_input), "ReLU2") ||
                    !compare(silu(unary_input), silu_sycl(unary_input), "SiLU") ||
                    !compare(sigmoid(unary_input), sigmoid_sycl(unary_input), "sigmoid") ||
                    !compare(softplus(unary_input), softplus_sycl(unary_input), "softplus")) return false;

                const std::vector<float> norm_input{1.0F, 2.0F, 3.0F, -2.0F, 0.5F, 1.5F};
                const std::vector<float> norm_weight{1.0F, 0.5F, 2.0F};
                if (!compare(rms_norm(norm_input, norm_weight, 1e-5F),
                             rms_norm_sycl(norm_input, norm_weight, 2, 3, 1e-5F), "RMSNorm") ||
                    !compare(l2_normalize_rows(norm_input, 2, 3),
                             l2_normalize_rows_sycl(norm_input, 2, 3), "L2 normalization")) return false;
                const std::vector<float> residual_right{0.5F, -1.0F, 2.0F, 1.0F, 3.0F, -0.5F};
                if (!compare(residual_add(norm_input, residual_right),
                             residual_add_sycl(norm_input, residual_right), "residual addition")) return false;
            }
            {
                const std::vector<float> conv_input{3.0F, 4.0F, -2.0F, 5.0F, 1.5F, -3.0F};
                const std::vector<float> conv_kernel{
                    1.0F, 10.0F, 100.0F, -1.0F, 0.5F, 2.0F};
                const std::vector<float> conv_history{1.0F, 2.0F, -1.0F, 0.5F};
                const auto reference = causal_conv1d(conv_input, conv_kernel, conv_history, 3, 2, 3);
                const auto accelerated = causal_conv1d_sycl(
                    conv_input, conv_kernel, conv_history, 3, 2, 3);
                if (reference.output.size() != accelerated.output.size() ||
                    reference.history.size() != accelerated.history.size()) {
                    detail = "SYCL causal convolution returned incompatible dimensions";
                    return false;
                }
                for (std::size_t i = 0; i < reference.output.size(); ++i) {
                    if (std::abs(reference.output[i] - accelerated.output[i]) > 1e-5F) {
                        detail = "SYCL causal convolution output differs from CPU reference";
                        return false;
                    }
                }
                for (std::size_t i = 0; i < reference.history.size(); ++i) {
                    if (std::abs(reference.history[i] - accelerated.history[i]) > 0.0F) {
                        detail = "SYCL causal convolution history differs from CPU reference";
                        return false;
                    }
                }
            }
            {
                const std::array<float, 8> conv{
                    2.0F, 3.0F, 1.0F, 0.0F, 0.0F, 1.0F, 0.0F, 1.0F};
                const std::array<float, 1> z{1.0F}, alpha{0.0F}, a{-1.0F};
                const std::array<float, 2> beta{0.0F, 0.0F}, state{0.0F, 0.0F};
                const std::array<float, 1> norm{2.0F};
                const auto reference = dory2_gdp_core(
                    conv, z, alpha, a, beta, state, norm, 1, 2, 1, 1, 2, 1, 1e-6F);
                const auto accelerated = dory2_gdp_core_sycl(
                    conv, z, alpha, a, beta, state, norm, 1, 2, 1, 1, 2, 1, 1e-6F);
                if (reference.output.size() != accelerated.output.size() ||
                    reference.state.size() != accelerated.state.size()) {
                    detail = "SYCL Dory2 GDP pipeline returned incompatible dimensions";
                    return false;
                }
                for (std::size_t i = 0; i < reference.output.size(); ++i) {
                    if (std::abs(reference.output[i] - accelerated.output[i]) > 2e-4F) {
                        detail = "SYCL Dory2 GDP pipeline output differs from CPU reference";
                        return false;
                    }
                }
                for (std::size_t i = 0; i < reference.state.size(); ++i) {
                    if (std::abs(reference.state[i] - accelerated.state[i]) > 2e-4F) {
                        detail = "SYCL Dory2 GDP pipeline state differs from CPU reference";
                        return false;
                    }
                }
            }

            const auto check_matmul = [&](const std::string& name,
                const std::uint32_t type, const std::vector<std::uint64_t>& dimensions,
                const std::vector<std::byte>& encoded, const std::vector<float>& input,
                const std::vector<float>& bias, const std::vector<float>& expected) {
                const auto path = std::filesystem::temp_directory_path() / name;
                {
                    std::ofstream file_stream(path, std::ios::binary | std::ios::trunc);
                    file_stream.write(reinterpret_cast<const char*>(encoded.data()),
                        static_cast<std::streamsize>(encoded.size()));
                    if (!file_stream.good()) throw std::runtime_error("Unable to create SYCL matmul fixture");
                }
                GgufFile fixture;
                fixture.data_offset = 0;
                GgufTensorInfo tensor;
                tensor.name = "weight";
                tensor.dimensions = dimensions;
                tensor.tensor_type = type;
                tensor.offset = 0;
                fixture.tensors.push_back(tensor);
                const auto reference = gguf_matmul(path, fixture, "weight", input, 1, bias);
                const auto accelerated = gguf_matmul_sycl(path, fixture, "weight", input, 1, bias);
                std::filesystem::remove(path);
                if (reference.size() != expected.size() || accelerated.size() != expected.size()) return false;
                for (std::size_t i = 0; i < expected.size(); ++i) {
                    if (std::abs(reference[i] - expected[i]) > 1e-4F ||
                        std::abs(accelerated[i] - reference[i]) > 1e-3F) return false;
                }
                return true;
            };

            const std::array<float, 4> f32_weights{1.0F, 2.0F, 3.0F, 4.0F};
            std::vector<std::byte> f32_encoded(sizeof(f32_weights));
            std::memcpy(f32_encoded.data(), f32_weights.data(), sizeof(f32_weights));
            if (!check_matmul("doryx-sycl-f32-smoke.bin", 0, {2, 2}, f32_encoded,
                {1.0F, 2.0F}, {0.5F, -0.5F}, {5.5F, 10.5F})) {
                detail = "SYCL F32 matmul differs from the CPU reference";
                return false;
            }

            std::vector<std::byte> q4k_encoded(144, std::byte{0x88});
            q4k_encoded[0] = std::byte{0x00};
            q4k_encoded[1] = std::byte{0x3c};
            q4k_encoded[2] = std::byte{0x00};
            q4k_encoded[3] = std::byte{0x00};
            for (std::size_t i = 4; i < 16; ++i) q4k_encoded[i] = std::byte{1};
            const std::vector<float> ones(256, 1.0F);
            if (!check_matmul("doryx-sycl-q4k-smoke.bin", 12, {256, 1}, q4k_encoded,
                ones, {}, {2048.0F})) {
                detail = "SYCL Q4_K matmul differs from the CPU reference";
                return false;
            }

            std::vector<std::byte> q6k_encoded(210, std::byte{0});
            for (std::size_t i = 0; i < 128; ++i) q6k_encoded[i] = std::byte{0x11};
            for (std::size_t i = 128; i < 192; ++i) q6k_encoded[i] = std::byte{0xaa};
            for (std::size_t i = 192; i < 208; ++i) q6k_encoded[i] = std::byte{1};
            q6k_encoded[208] = std::byte{0x00};
            q6k_encoded[209] = std::byte{0x3c};
            if (!check_matmul("doryx-sycl-q6k-smoke.bin", 14, {256, 1}, q6k_encoded,
                ones, {}, {256.0F})) {
                detail = "SYCL Q6_K matmul differs from the CPU reference";
                return false;
            }

            detail = "SYCL Level Zero GDP and F32/Q4_K/Q6_K matmul parity passed on " +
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
