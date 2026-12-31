#include "doryx/backend.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/backend/level_zero.hpp>

#include <algorithm>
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
        "Device discovered; run --require-gpu to verify allocation and compute"
    });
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
            detail = "SYCL Level Zero allocation and compute passed on " +
                device.get_info<sycl::info::device::name>() + " (driver " +
                device.get_info<sycl::info::device::driver_version>() + ")";
            return true;
        } catch (const sycl::exception& error) {
            detail = "Intel Level Zero device smoke test failed: " + std::string{error.what()};
        }
    }
    return false;
}

} // namespace doryx
