#include "doryx/backend.hpp"
#include "doryx/model_config.hpp"

#include <cassert>
#include <string_view>

int main() {
    using doryx::BackendKind;
    assert(doryx::to_string(BackendKind::none) == std::string_view{"none"});
    assert(doryx::to_string(BackendKind::cpu_reference) == std::string_view{"cpu-reference"});
    assert(doryx::to_string(BackendKind::sycl_level_zero) == std::string_view{"sycl-level-zero"});

    using Model = doryx::Dory2ModelConfig;
    assert(Model::valid_loop_count(1));
    assert(Model::valid_loop_count(4));
    assert(!Model::valid_loop_count(0));
    assert(!Model::valid_loop_count(5));
    assert(Model::effective_layer_visits(1) == 52);
    assert(Model::effective_layer_visits(2) == 76);
    assert(Model::effective_layer_visits(3) == 100);
    assert(Model::effective_layer_visits(4) == 124);
    assert(Model::maximum_context_tokens == 262144);
}
