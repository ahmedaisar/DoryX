#include "doryx/gguf_dequantize.hpp"

#include "doryx/gguf_storage.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace doryx {
namespace {

std::uint16_t load_u16(const std::byte* p) {
    return static_cast<std::uint16_t>(std::to_integer<std::uint8_t>(p[0])) |
        static_cast<std::uint16_t>(std::to_integer<std::uint8_t>(p[1]) << 8U);
}
std::uint32_t load_u32(const std::byte* p) {
    return static_cast<std::uint32_t>(std::to_integer<std::uint8_t>(p[0])) |
        (static_cast<std::uint32_t>(std::to_integer<std::uint8_t>(p[1])) << 8U) |
        (static_cast<std::uint32_t>(std::to_integer<std::uint8_t>(p[2])) << 16U) |
        (static_cast<std::uint32_t>(std::to_integer<std::uint8_t>(p[3])) << 24U);
}

float half_to_float(const std::uint16_t h) {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000U) << 16U;
    std::uint32_t exponent = (h >> 10U) & 0x1fU;
    std::uint32_t mantissa = h & 0x03ffU;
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
        exponent = exponent + (127U - 15U);
        bits = sign | (exponent << 23U) | (mantissa << 13U);
    }
    return std::bit_cast<float>(bits);
}

void get_scale_min_k4(const int j, const std::byte* q, std::uint8_t& d, std::uint8_t& m) {
    if (j < 4) {
        d = std::to_integer<std::uint8_t>(q[j]) & 63U;
        m = std::to_integer<std::uint8_t>(q[j + 4]) & 63U;
    } else {
        d = (std::to_integer<std::uint8_t>(q[j + 4]) & 0x0fU) |
            ((std::to_integer<std::uint8_t>(q[j - 4]) >> 6U) << 4U);
        m = (std::to_integer<std::uint8_t>(q[j + 4]) >> 4U) |
            ((std::to_integer<std::uint8_t>(q[j]) >> 6U) << 4U);
    }
}

void require_size(const std::vector<std::byte>& row, const std::size_t expected,
                  const std::string& name) {
    if (row.size() != expected) {
        throw std::invalid_argument("encoded row byte count mismatch for tensor: " + name);
    }
}

} // namespace

std::vector<float> dequantize_gguf_tensor_row(
    const GgufFile& file, const std::string_view tensor_name,
    const std::vector<std::byte>& row) {
    const auto found = std::find_if(file.tensors.begin(), file.tensors.end(),
        [tensor_name](const auto& tensor) { return tensor.name == tensor_name; });
    if (found == file.tensors.end()) {
        throw std::invalid_argument("GGUF tensor not found: " + std::string{tensor_name});
    }
    const auto& tensor = *found;
    if (tensor.dimensions.empty()) {
        throw std::invalid_argument("GGUF tensor has no dimensions: " + tensor.name);
    }
    const auto width = tensor.dimensions.front();
    if (width > std::numeric_limits<std::size_t>::max()) {
        throw std::overflow_error("GGUF row element count exceeds host limits: " + tensor.name);
    }
    const auto count = static_cast<std::size_t>(width);
    require_size(row, static_cast<std::size_t>(ggml_row_size(tensor.tensor_type, width)), tensor.name);
    std::vector<float> output(count);

    switch (tensor.tensor_type) {
    case 0: // F32
        for (std::size_t i = 0; i < count; ++i) output[i] = std::bit_cast<float>(load_u32(row.data() + i * 4));
        break;
    case 1: // F16
        for (std::size_t i = 0; i < count; ++i) output[i] = half_to_float(load_u16(row.data() + i * 2));
        break;
    case 30: // BF16
        for (std::size_t i = 0; i < count; ++i) {
            const auto bits = static_cast<std::uint32_t>(load_u16(row.data() + i * 2)) << 16U;
            output[i] = std::bit_cast<float>(bits);
        }
        break;
    case 2: // Q4_0
        for (std::size_t base = 0; base < count; base += 32) {
            const float d = half_to_float(load_u16(row.data() + base / 32 * 18));
            const auto* qs = row.data() + base / 32 * 18 + 2;
            for (std::size_t j = 0; j < 16; ++j) {
                const auto packed = std::to_integer<std::uint8_t>(qs[j]);
                output[base + j] = d * (static_cast<int>(packed & 0x0fU) - 8);
                output[base + j + 16] = d * (static_cast<int>(packed >> 4U) - 8);
            }
        }
        break;
    case 3: // Q4_1
        for (std::size_t base = 0; base < count; base += 32) {
            const auto* block = row.data() + base / 32 * 20;
            const float d = half_to_float(load_u16(block));
            const float m = half_to_float(load_u16(block + 2));
            for (std::size_t j = 0; j < 16; ++j) {
                const auto packed = std::to_integer<std::uint8_t>(block[4 + j]);
                output[base + j] = d * (packed & 0x0fU) + m;
                output[base + j + 16] = d * (packed >> 4U) + m;
            }
        }
        break;
    case 6: // Q5_0
    case 7: // Q5_1
        for (std::size_t base = 0; base < count; base += 32) {
            const bool affine = tensor.tensor_type == 7;
            const auto* block = row.data() + base / 32 * (affine ? 24 : 22);
            const float d = half_to_float(load_u16(block));
            const float m = affine ? half_to_float(load_u16(block + 2)) : 0.0F;
            const std::size_t high_offset = affine ? 4 : 2;
            const std::size_t qs_offset = affine ? 8 : 6;
            const auto high = load_u32(block + high_offset);
            for (std::size_t j = 0; j < 16; ++j) {
                const auto packed = std::to_integer<std::uint8_t>(block[qs_offset + j]);
                const int lo = static_cast<int>(packed & 0x0fU) |
                    (static_cast<int>((high >> j) & 1U) << 4U);
                const int hi = static_cast<int>(packed >> 4U) |
                    (static_cast<int>((high >> (j + 16)) & 1U) << 4U);
                output[base + j] = d * (lo - (affine ? 0 : 16)) + m;
                output[base + j + 16] = d * (hi - (affine ? 0 : 16)) + m;
            }
        }
        break;
    case 12: // Q4_K
        for (std::size_t base = 0; base < count; base += 256) {
            const auto* block = row.data() + (base / 256) * 144;
            const float d = half_to_float(load_u16(block));
            const float dmin = half_to_float(load_u16(block + 2));
            const auto* scales = block + 4;
            const auto* qs = block + 16;
            int is = 0;
            for (int j = 0; j < 256; j += 64) {
                std::uint8_t sc1{}, mn1{}, sc2{}, mn2{};
                get_scale_min_k4(is, scales, sc1, mn1);
                get_scale_min_k4(is + 1, scales, sc2, mn2);
                const float d1 = d * sc1, m1 = dmin * mn1;
                const float d2 = d * sc2, m2 = dmin * mn2;
                for (int l = 0; l < 32; ++l) output[base + j + l] = d1 * (std::to_integer<std::uint8_t>(qs[l]) & 0x0fU) - m1;
                for (int l = 0; l < 32; ++l) output[base + j + 32 + l] = d2 * (std::to_integer<std::uint8_t>(qs[l]) >> 4U) - m2;
                qs += 32; is += 2;
            }
        }
        break;
    case 13: // Q5_K
        for (std::size_t base = 0; base < count; base += 256) {
            const auto* block = row.data() + (base / 256) * 176;
            const float d = half_to_float(load_u16(block));
            const float dmin = half_to_float(load_u16(block + 2));
            const auto* scales = block + 4;
            const auto* qh = block + 16;
            const auto* ql = block + 48;
            int is = 0;
            std::uint8_t u1 = 1, u2 = 2;
            for (int j = 0; j < 256; j += 64) {
                std::uint8_t sc1{}, mn1{}, sc2{}, mn2{};
                get_scale_min_k4(is, scales, sc1, mn1);
                get_scale_min_k4(is + 1, scales, sc2, mn2);
                const float d1 = d * sc1, m1 = dmin * mn1;
                const float d2 = d * sc2, m2 = dmin * mn2;
                for (int l = 0; l < 32; ++l) {
                    const auto low = std::to_integer<std::uint8_t>(ql[l]);
                    const auto high = std::to_integer<std::uint8_t>(qh[l]);
                    output[base + j + l] = d1 * ((low & 0x0fU) + ((high & u1) ? 16U : 0U)) - m1;
                    output[base + j + 32 + l] = d2 * ((low >> 4U) + ((high & u2) ? 16U : 0U)) - m2;
                }
                ql += 32; is += 2; u1 <<= 2U; u2 <<= 2U;
            }
        }
        break;
    case 14: // Q6_K
        for (std::size_t base = 0; base < count; base += 256) {
            const auto* block = row.data() + (base / 256) * 210;
            const auto* ql = block;
            const auto* qh = block + 128;
            const auto* scales = reinterpret_cast<const std::int8_t*>(block + 192);
            const float d = half_to_float(load_u16(block + 208));
            for (int n = 0; n < 256; n += 128) {
                for (int l = 0; l < 32; ++l) {
                    const int is = l / 16;
                    const int q1 = (std::to_integer<std::uint8_t>(ql[l]) & 0x0fU) |
                        (((std::to_integer<std::uint8_t>(qh[l]) >> 0U) & 3U) << 4U);
                    const int q2 = (std::to_integer<std::uint8_t>(ql[l + 32]) & 0x0fU) |
                        (((std::to_integer<std::uint8_t>(qh[l]) >> 2U) & 3U) << 4U);
                    const int q3 = (std::to_integer<std::uint8_t>(ql[l]) >> 4U) |
                        (((std::to_integer<std::uint8_t>(qh[l]) >> 4U) & 3U) << 4U);
                    const int q4 = (std::to_integer<std::uint8_t>(ql[l + 32]) >> 4U) |
                        (((std::to_integer<std::uint8_t>(qh[l]) >> 6U) & 3U) << 4U);
                    output[base + n + l] = d * scales[is] * (q1 - 32);
                    output[base + n + 32 + l] = d * scales[is + 2] * (q2 - 32);
                    output[base + n + 64 + l] = d * scales[is + 4] * (q3 - 32);
                    output[base + n + 96 + l] = d * scales[is + 6] * (q4 - 32);
                }
                ql += 64; qh += 32; scales += 8;
            }
        }
        break;
    case 8: // Q8_0
        for (std::size_t base = 0; base < count; base += 32) {
            const auto* block = row.data() + base / 32 * 34;
            const float d = half_to_float(load_u16(block));
            for (std::size_t j = 0; j < 32; ++j) {
                const auto q = static_cast<std::int8_t>(std::to_integer<std::uint8_t>(block[2 + j]));
                output[base + j] = d * static_cast<float>(q);
            }
        }
        break;
    default:
        throw std::invalid_argument("unsupported GGML dequantization type " +
                                    std::to_string(tensor.tensor_type) + " for " + tensor.name);
    }
    return output;
}

} // namespace doryx
