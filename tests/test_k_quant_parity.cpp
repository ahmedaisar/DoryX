#include "doryx/gguf_dequantize.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
std::uint8_t u8(const std::byte* p) { return std::to_integer<std::uint8_t>(*p); }
std::uint16_t u16(const std::byte* p) {
    return static_cast<std::uint16_t>(u8(p)) |
           static_cast<std::uint16_t>(static_cast<std::uint16_t>(u8(p + 1)) << 8U);
}
float fp16(std::uint16_t h) {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000U) << 16U;
    std::uint32_t exp = (h >> 10U) & 31U, mant = h & 1023U, bits{};
    if (exp == 0) {
        if (mant == 0) bits = sign;
        else {
            int shift = 0;
            do { mant <<= 1U; ++shift; } while ((mant & 1024U) == 0);
            mant &= 1023U;
            bits = sign | (static_cast<std::uint32_t>(113 - shift) << 23U) | (mant << 13U);
        }
    } else if (exp == 31) bits = sign | 0x7f800000U | (mant << 13U);
    else bits = sign | ((exp + 112U) << 23U) | (mant << 13U);
    return std::bit_cast<float>(bits);
}
void scale_min(int j, const std::byte* q, std::uint8_t& d, std::uint8_t& m) {
    if (j < 4) { d = u8(q + j) & 63U; m = u8(q + j + 4) & 63U; }
    else {
        d = (u8(q + j + 4) & 15U) | ((u8(q + j - 4) >> 6U) << 4U);
        m = (u8(q + j + 4) >> 4U) | ((u8(q + j) >> 6U) << 4U);
    }
}

// Independent test-only translations of the pinned llama.cpp dequantize_row_*_K
// reference layouts (shan18/llama.cpp@98738892f86939ae07284cf42bee617f5e3fa748).
std::vector<float> ref_q4k(const std::vector<std::byte>& row) {
    std::vector<float> out(row.size() / 144 * 256);
    for (std::size_t b = 0; b < row.size() / 144; ++b) {
        const auto* p = row.data() + b * 144;
        const float d = fp16(u16(p)), dm = fp16(u16(p + 2));
        const auto* s = p + 4; const auto* q = p + 16;
        int si = 0;
        for (int n = 0; n < 256; n += 64) {
            std::uint8_t s0{}, m0{}, s1{}, m1{};
            scale_min(si, s, s0, m0); scale_min(si + 1, s, s1, m1);
            const float d0 = d * s0, d1 = d * s1, mm0 = dm * m0, mm1 = dm * m1;
            for (int x = 0; x < 32; ++x) {
                out[b * 256 + n + x] = d0 * (u8(q + x) & 15U) - mm0;
                out[b * 256 + n + 32 + x] = d1 * (u8(q + x) >> 4U) - mm1;
            }
            q += 32; si += 2;
        }
    }
    return out;
}
std::vector<float> ref_q5k(const std::vector<std::byte>& row) {
    std::vector<float> out(row.size() / 176 * 256);
    for (std::size_t b = 0; b < row.size() / 176; ++b) {
        const auto* p = row.data() + b * 176;
        const float d = fp16(u16(p)), dm = fp16(u16(p + 2));
        const auto* s = p + 4; const auto* h = p + 16; const auto* l = p + 48;
        int si = 0; std::uint8_t mask0 = 1, mask1 = 2;
        for (int n = 0; n < 256; n += 64) {
            std::uint8_t s0{}, m0{}, s1{}, m1{};
            scale_min(si, s, s0, m0); scale_min(si + 1, s, s1, m1);
            const float d0 = d * s0, d1 = d * s1, mm0 = dm * m0, mm1 = dm * m1;
            for (int x = 0; x < 32; ++x) {
                const auto low = u8(l + x), high = u8(h + x);
                const int v0 = (low & 15U) | ((high & mask0) ? 16 : 0);
                const int v1 = (low >> 4U) | ((high & mask1) ? 16 : 0);
                out[b * 256 + n + x] = d0 * v0 - mm0;
                out[b * 256 + n + 32 + x] = d1 * v1 - mm1;
            }
            l += 32; si += 2; mask0 <<= 2U; mask1 <<= 2U;
        }
    }
    return out;
}
std::vector<float> ref_q6k(const std::vector<std::byte>& row) {
    std::vector<float> out(row.size() / 210 * 256);
    for (std::size_t b = 0; b < row.size() / 210; ++b) {
        const auto* p = row.data() + b * 210;
        const auto* ql = p; const auto* qh = p + 128;
        const auto* sc = p + 192; const float d = fp16(u16(p + 208));
        for (int n = 0; n < 256; n += 128) {
            for (int x = 0; x < 32; ++x) {
                const int si = x / 16;
                const int q1 = (u8(ql + x) & 15U) | (((u8(qh + x) >> 0U) & 3U) << 4U);
                const int q2 = (u8(ql + x + 32) & 15U) | (((u8(qh + x) >> 2U) & 3U) << 4U);
                const int q3 = (u8(ql + x) >> 4U) | (((u8(qh + x) >> 4U) & 3U) << 4U);
                const int q4 = (u8(ql + x + 32) >> 4U) | (((u8(qh + x) >> 6U) & 3U) << 4U);
                const auto signed_scale = [&](int index) { return static_cast<std::int8_t>(u8(sc + index)); };
                out[b * 256 + n + x] = d * signed_scale(si) * (q1 - 32);
                out[b * 256 + n + 32 + x] = d * signed_scale(si + 2) * (q2 - 32);
                out[b * 256 + n + 64 + x] = d * signed_scale(si + 4) * (q3 - 32);
                out[b * 256 + n + 96 + x] = d * signed_scale(si + 6) * (q4 - 32);
            }
            ql += 64; qh += 32; sc += 8;
        }
    }
    return out;
}
void compare(std::uint32_t type, std::size_t block_bytes,
             std::vector<float> (*reference)(const std::vector<std::byte>&),
             const char* name) {
    std::mt19937 rng(0xD02A2026U + type);
    std::uniform_int_distribution<unsigned int> bytes(0, 255);
    for (int trial = 0; trial < 256; ++trial) {
        std::vector<std::byte> encoded(block_bytes * 2);
        for (auto& v : encoded) v = static_cast<std::byte>(bytes(rng));
        // Keep half-precision global scales finite and bounded.
        encoded[0] = std::byte{0x00}; encoded[1] = std::byte{0x3c};
        encoded[2] = std::byte{0x00}; encoded[3] = std::byte{0x3c};
        encoded[block_bytes] = std::byte{0x00}; encoded[block_bytes + 1] = std::byte{0x3c};
        encoded[block_bytes + 2] = std::byte{0x00}; encoded[block_bytes + 3] = std::byte{0x3c};
        if (type == 14) {
            encoded[208] = std::byte{0x00}; encoded[209] = std::byte{0x3c};
            encoded[block_bytes + 208] = std::byte{0x00};
            encoded[block_bytes + 209] = std::byte{0x3c};
        }
        doryx::GgufFile file;
        file.tensors.push_back({ "weight", {512}, type, 0 });
        const auto actual = doryx::dequantize_gguf_tensor_row(file, "weight", encoded);
        const auto expected = reference(encoded);
        if (actual.size() != expected.size()) throw std::runtime_error("output size mismatch");
        for (std::size_t i = 0; i < actual.size(); ++i) {
            if (!(std::isfinite(actual[i]) && std::isfinite(expected[i])) ||
                std::abs(actual[i] - expected[i]) > 1e-6F * std::max(1.0F, std::abs(expected[i]))) {
                throw std::runtime_error(std::string(name) + " parity mismatch at trial " +
                                         std::to_string(trial) + ", element " + std::to_string(i));
            }
        }
    }
}
} // namespace

int main() {
    try {
        compare(12, 144, ref_q4k, "Q4_K");
        compare(13, 176, ref_q5k, "Q5_K");
        compare(14, 210, ref_q6k, "Q6_K");
        std::cout << "Q4_K/Q5_K/Q6_K reference parity passed (256 randomized two-block cases each).\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    return 0;
}
