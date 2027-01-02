#include "doryx/dory2_execution_plan.hpp"

#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
}

int main() {
    try {
        // Synthetic ordering: counts are model facts; ordering is deliberately caller-provided.
        std::string pattern(23, 'M');
        pattern += std::string(6, '*');
        pattern += std::string(23, '-');
        doryx::Dory2ScheduleConfig config{pattern};
        const auto one_loop = doryx::build_dory2_execution_schedule(config);
        require(one_loop.size() == 52, "One-loop visit count mismatch");
        require(one_loop.front().phase == doryx::Dory2ExecutionPhase::input,
            "First visit must belong to the input block");
        require(one_loop[14].phase == doryx::Dory2ExecutionPhase::recurrent &&
                one_loop[14].physical_layer == 14 && one_loop[14].loop_index == 0,
            "Recurrent block start mismatch");
        require(one_loop[38].phase == doryx::Dory2ExecutionPhase::output &&
                one_loop[38].physical_layer == 38,
            "Output block start mismatch");

        config.loop_count = 4;
        const auto four_loops = doryx::build_dory2_execution_schedule(config);
        require(four_loops.size() == 124, "Four-loop visit count mismatch");
        require(four_loops[14].loop_index == 0 &&
                four_loops[38].loop_index == 1 &&
                four_loops[86].loop_index == 3,
            "Recurrent loop expansion order mismatch");
        require(four_loops[110].phase == doryx::Dory2ExecutionPhase::output,
            "Output block must execute after all recurrent loops");

        bool rejected = false;
        config.loop_count = 0;
        try { (void)doryx::build_dory2_execution_schedule(config); }
        catch (const std::invalid_argument&) { rejected = true; }
        require(rejected, "Schedule must reject zero loops");

        config.loop_count = 2;
        const std::string wrong_counts(52, 'M');
        config.layer_pattern = wrong_counts;
        rejected = false;
        try { (void)doryx::build_dory2_execution_schedule(config); }
        catch (const std::invalid_argument&) { rejected = true; }
        require(rejected, "Schedule must reject incorrect layer-kind counts");

        const std::string wrong_length(51, '-');
        config.layer_pattern = wrong_length;
        rejected = false;
        try { (void)doryx::build_dory2_execution_schedule(config); }
        catch (const std::invalid_argument&) { rejected = true; }
        require(rejected, "Schedule must reject incorrect pattern length");

        const std::string unknown_code = std::string(23, 'M') + std::string(6, '*') +
            std::string(22, '-') + "?";
        config.layer_pattern = unknown_code;
        rejected = false;
        try { (void)doryx::build_dory2_execution_schedule(config); }
        catch (const std::invalid_argument&) { rejected = true; }
        require(rejected, "Schedule must reject unknown layer codes");

        std::cout << "Dory2 execution schedule tests passed.\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
