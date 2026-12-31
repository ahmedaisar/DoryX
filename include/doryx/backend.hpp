#pragma once

#include <string>
#include <string_view>
#include <vector>

namespace doryx {

enum class BackendKind {
    none,
    cpu_reference,
    sycl_level_zero
};

[[nodiscard]] std::string_view to_string(BackendKind backend) noexcept;

struct BackendCapabilities {
    bool available{false};
    bool supports_quantized_matmul{false};
    bool supports_attention{false};
    bool supports_recurrent_state{false};
};

struct BackendInfo {
    BackendKind kind{BackendKind::none};
    bool available{false};
    std::string name;
    std::string vendor;
    std::string driver;
    std::string detail;
};

[[nodiscard]] std::vector<BackendInfo> discover_backends();
[[nodiscard]] BackendCapabilities backend_capabilities(BackendKind backend) noexcept;

// Runs a tiny allocation and compute operation on an explicitly selected
// Intel Level Zero GPU. Returns false rather than falling back to another device.
[[nodiscard]] bool sycl_level_zero_smoke_test(std::string& detail);

} // namespace doryx
