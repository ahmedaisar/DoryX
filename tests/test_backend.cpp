#include "doryx/backend.hpp"

#include <cassert>
#include <string_view>

int main() {
    using doryx::BackendKind;
    assert(doryx::to_string(BackendKind::none) == std::string_view{"none"});
    assert(doryx::to_string(BackendKind::cpu_reference) == std::string_view{"cpu-reference"});
    assert(doryx::to_string(BackendKind::sycl_level_zero) == std::string_view{"sycl-level-zero"});
}
