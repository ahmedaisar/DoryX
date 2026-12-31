#include "doryx/backend.hpp"

namespace doryx {

std::string_view to_string(const BackendKind backend) noexcept {
    switch (backend) {
    case BackendKind::none: return "none";
    case BackendKind::cpu_reference: return "cpu-reference";
    case BackendKind::sycl_level_zero: return "sycl-level-zero";
    }
    return "unknown";
}

} // namespace doryx
