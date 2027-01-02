#include "doryx/dory2_execution_plan.hpp"

#include <limits>
#include <stdexcept>

namespace doryx {
namespace {
Dory2LayerKind decode_layer(const char code) {
    switch (code) {
        case 'M': return Dory2LayerKind::gdp;
        case '*': return Dory2LayerKind::full_attention;
        case '-': return Dory2LayerKind::mlp;
        default: throw std::invalid_argument("Dory2 layer pattern contains an unknown code");
    }
}
} // namespace

std::vector<Dory2LayerVisit> build_dory2_execution_schedule(
    const Dory2ScheduleConfig& config) {
    if (config.loop_count < 1 || config.loop_count > 4 ||
        config.input_layers == 0 || config.recurrent_layers == 0 ||
        config.output_layers == 0) {
        throw std::invalid_argument("Dory2 schedule dimensions or loop count are invalid");
    }
    if (config.input_layers > std::numeric_limits<std::size_t>::max() - config.recurrent_layers ||
        config.input_layers + config.recurrent_layers >
            std::numeric_limits<std::size_t>::max() - config.output_layers) {
        throw std::overflow_error("Dory2 physical layer count overflows size_t");
    }
    const std::size_t physical_layers =
        config.input_layers + config.recurrent_layers + config.output_layers;
    if (config.layer_pattern.size() != physical_layers) {
        throw std::invalid_argument("Dory2 layer pattern length does not match physical layer blocks");
    }

    std::size_t gdp_count = 0;
    std::size_t attention_count = 0;
    std::size_t mlp_count = 0;
    for (const char code : config.layer_pattern) {
        switch (decode_layer(code)) {
            case Dory2LayerKind::gdp: ++gdp_count; break;
            case Dory2LayerKind::full_attention: ++attention_count; break;
            case Dory2LayerKind::mlp: ++mlp_count; break;
        }
    }
    if (gdp_count != config.expected_gdp_layers ||
        attention_count != config.expected_attention_layers ||
        mlp_count != config.expected_mlp_layers) {
        throw std::invalid_argument("Dory2 layer pattern counts do not match the model manifest");
    }
    if (config.recurrent_layers > (std::numeric_limits<std::size_t>::max() -
            config.input_layers - config.output_layers) / config.loop_count) {
        throw std::overflow_error("Dory2 expanded execution schedule overflows size_t");
    }
    const std::size_t visits = config.input_layers + config.output_layers +
        config.recurrent_layers * config.loop_count;
    std::vector<Dory2LayerVisit> result;
    result.reserve(visits);

    for (std::size_t layer = 0; layer < config.input_layers; ++layer) {
        result.push_back({layer, 0, Dory2ExecutionPhase::input,
                          decode_layer(config.layer_pattern[layer])});
    }
    for (std::size_t loop = 0; loop < config.loop_count; ++loop) {
        for (std::size_t offset = 0; offset < config.recurrent_layers; ++offset) {
            const std::size_t layer = config.input_layers + offset;
            result.push_back({layer, loop, Dory2ExecutionPhase::recurrent,
                              decode_layer(config.layer_pattern[layer])});
        }
    }
    const std::size_t output_start = config.input_layers + config.recurrent_layers;
    for (std::size_t offset = 0; offset < config.output_layers; ++offset) {
        const std::size_t layer = output_start + offset;
        result.push_back({layer, 0, Dory2ExecutionPhase::output,
                          decode_layer(config.layer_pattern[layer])});
    }
    return result;
}

} // namespace doryx
