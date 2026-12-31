#pragma once

#include <string_view>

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

} // namespace doryx
