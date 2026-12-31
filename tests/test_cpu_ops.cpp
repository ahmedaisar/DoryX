#include "doryx/cpu_ops.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
void close(float actual, float expected, float tolerance, const char* message) {
    if (std::abs(actual - expected) > tolerance) throw std::runtime_error(message);
}
void write_f32_le(std::ofstream& output, float value) {
    const auto bits = std::bit_cast<std::uint32_t>(value);
    const std::array<unsigned char, 4> bytes{
        static_cast<unsigned char>(bits & 0xffU),
        static_cast<unsigned char>((bits >> 8U) & 0xffU),
        static_cast<unsigned char>((bits >> 16U) & 0xffU),
        static_cast<unsigned char>((bits >> 24U) & 0xffU)};
    output.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
}
} // namespace

int main() {
    try {
        const std::array<float, 3> input{1.0F, 2.0F, 3.0F};
        const std::array<float, 3> norm_weight{1.0F, 1.0F, 1.0F};
        const auto normalized = doryx::rms_norm(input, norm_weight, 1e-5F);
        const float inv = 1.0F / std::sqrt((14.0F / 3.0F) + 1e-5F);
        close(normalized[0], inv, 1e-6F, "RMSNorm first element mismatch");
        close(normalized[1], 2.0F * inv, 1e-6F, "RMSNorm second element mismatch");
        close(normalized[2], 3.0F * inv, 1e-6F, "RMSNorm third element mismatch");

        bool rejected = false;
        try { (void)doryx::rms_norm(input, norm_weight, 0.0F); }
        catch (const std::invalid_argument&) { rejected = true; }
        require(rejected, "RMSNorm must reject non-positive epsilon");

        const auto path = std::filesystem::temp_directory_path() / "doryx-cpu-ops-test.gguf";
        {
            std::ofstream output(path, std::ios::binary | std::ios::trunc);
            require(static_cast<bool>(output), "Unable to create matvec fixture");
            for (const float value : std::array<float, 6>{1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F}) {
                write_f32_le(output, value);
            }
        }

        doryx::GgufFile file;
        file.data_offset = 0;
        file.tensors.push_back({"matrix", {3, 2}, 0, 0});
        const std::array<float, 3> vector{1.0F, 2.0F, 3.0F};
        const std::array<float, 2> bias{0.5F, -1.0F};
        const auto result = doryx::gguf_matvec(path, file, "matrix", vector, bias);
        require(result.size() == 2, "Matvec output width mismatch");
        close(result[0], 14.5F, 1e-6F, "Matvec first output mismatch");
        close(result[1], 31.0F, 1e-6F, "Matvec second output mismatch");

        std::filesystem::remove(path);
        std::cout << "CPU reference RMSNorm and GGUF matvec tests passed.\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
