#pragma once

#include "doryx/dory2_metadata.hpp"
#include "doryx/gguf_reader.hpp"

#include <string>
#include <vector>

namespace doryx {

struct Dory2TensorInventory final {
    std::vector<std::string> required;
    std::vector<std::string> optional;
    std::vector<std::string> missing_required;
    std::vector<std::string> missing_optional;

    [[nodiscard]] bool complete() const noexcept {
        return missing_required.empty();
    }
};

// Builds the required/optional tensor-name manifest from the physical layer pattern
// and compares it with the descriptors parsed from a GGUF file.
[[nodiscard]] Dory2TensorInventory inspect_dory2_tensors(
    const Dory2Metadata& metadata,
    const GgufFile& file);

} // namespace doryx
