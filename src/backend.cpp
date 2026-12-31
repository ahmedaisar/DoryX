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

#ifndef DORYX_ENABLE_SYCL
std::vector<BackendInfo> discover_backends() {
    return {
        {BackendKind::cpu_reference, true, "CPU reference", "host", "", "Correctness/reference operators only"},
        {BackendKind::sycl_level_zero, false, "Intel GPU (SYCL Level Zero)", "Intel", "", "Not compiled: configure with -DDORYX_ENABLE_SYCL=ON using Intel oneAPI DPC++"}
    };
}

bool sycl_level_zero_smoke_test(std::string& detail) {
    detail = "SYCL backend was not compiled into this build";
    return false;
}
#endif

BackendCapabilities backend_capabilities(const BackendKind backend) noexcept {
    switch (backend) {
    case BackendKind::cpu_reference:
        return {true, true, true, true};
    case BackendKind::sycl_level_zero:
#ifdef DORYX_ENABLE_SYCL
        return {true, false, false, false};
#else
        return {};
#endif
    case BackendKind::none:
        return {};
    }
    return {};
}

} // namespace doryx
