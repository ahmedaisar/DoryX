#pragma once

#include <cstddef>
#include <string_view>
#include <vector>

namespace doryx {

enum class Dory2LayerKind { gdp, full_attention, mlp };
enum class Dory2ExecutionPhase { input, recurrent, output };

struct Dory2LayerVisit {
    std::size_t physical_layer{0};
    std::size_t loop_index{0}; // Zero-based; outer blocks use zero.
    Dory2ExecutionPhase phase{Dory2ExecutionPhase::input};
    Dory2LayerKind kind{Dory2LayerKind::mlp};
};

struct Dory2ScheduleConfig {
    std::string_view layer_pattern;
    std::size_t loop_count{1};
    std::size_t input_layers{14};
    std::size_t recurrent_layers{24};
    std::size_t output_layers{14};
    std::size_t expected_gdp_layers{23};
    std::size_t expected_attention_layers{6};
    std::size_t expected_mlp_layers{23};
};

// Expands the physical layer pattern into execution visits. The pattern is
// supplied by the model metadata; this function never invents layer ordering.
[[nodiscard]] std::vector<Dory2LayerVisit> build_dory2_execution_schedule(
    const Dory2ScheduleConfig& config);

} // namespace doryx
