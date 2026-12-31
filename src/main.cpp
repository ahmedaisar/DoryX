#include "doryx/backend.hpp"

#include <iostream>
#include <string_view>

namespace {

int gpu_smoke() {
    std::string detail;
    if (!doryx::sycl_level_zero_smoke_test(detail)) {
        std::cerr << "GPU smoke failed: " << detail << '\n';
        return 2;
    }
    std::cout << detail << '\n';
    return 0;
}

} // namespace

int main(const int argc, char** argv) {
    if (argc > 1 && std::string_view{argv[1]} == "--version") {
        std::cout << "DoryX 0.1.0\n";
        return 0;
    }
    if (argc > 1 && std::string_view{argv[1]} == "--list-backends") {
        for (const auto& backend : doryx::discover_backends()) {
            std::cout << doryx::to_string(backend.kind) << ": "
                      << (backend.available ? "available" : "unavailable")
                      << " — " << backend.name << '\n';
            if (!backend.detail.empty()) std::cout << "  " << backend.detail << '\n';
            if (!backend.driver.empty()) std::cout << "  driver: " << backend.driver << '\n';
        }
        return 0;
    }
    if (argc > 1 && std::string_view{argv[1]} == "--gpu-smoke") {
        return gpu_smoke();
    }
    if (argc > 1 && std::string_view{argv[1]} == "--require-gpu") {
        const int status = gpu_smoke();
        if (status != 0) return status;
        std::cerr << "GPU detected, but DoryX inference kernels are not implemented yet. "
                     "Refusing CPU fallback.\n";
        return 3;
    }
    std::cout << "DoryX 0.1.0 — Dory2 inference research engine\n"
              << "Use --list-backends or --gpu-smoke. "
                 "GPU inference is not available until SYCL kernels are implemented.\n";
    return 0;
}
