#pragma once

#include "doryx/dory2_metadata.hpp"
#include "doryx/gguf_reader.hpp"

namespace doryx {

// Maps the Dory2 metadata keys emitted by the pinned reference converter.
// Throws std::runtime_error when the architecture or a required key/type is invalid.
[[nodiscard]] Dory2Metadata read_dory2_metadata(const GgufFile& file);

} // namespace doryx
