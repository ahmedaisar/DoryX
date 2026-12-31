#pragma once

#include "doryx/dory2_metadata.hpp"
#include "doryx/gguf_reader.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace doryx {

struct Dory2TensorShapeMismatch final {
    std::string name;
    std::vector<std::uint64_t> expected;
    std::vector<std::uint64_t> actual;
};

struct Dory2TensorInventory final {
    std::vector<std::string> required;
    std::vector<std::string> optional;
    std::vector<std::string> missing_required;
    std::vector<std::string> missing_optional;
    std::vector<Dory2TensorShapeMismatch> shape_mismatches;
    std::unordered_map<std::string, std::vector<std::uint64_t>> expected_dimensions;

    [[nodiscard]] bool complete() const noexcept {
        return missing_required.empty() && shape_mismatches.empty();
    }
};

// Builds the required/optional tensor manifest and validates exact GGML dimensions.
// Requires tokenizer.ggml.tokens metadata to determine vocabulary size.
[[nodiscard]] Dory2TensorInventory inspect_dory2_tensors(
    const Dory2Metadata& metadata,
    const GgufFile& file);

} // namespace doryx
