#pragma once

#include <cstdint>
#include <istream>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

namespace doryx {

enum class GgufValueType : std::uint32_t {
    uint8 = 0,
    int8 = 1,
    uint16 = 2,
    int16 = 3,
    uint32 = 4,
    int32 = 5,
    float32 = 6,
    boolean = 7,
    string = 8,
    array = 9,
    uint64 = 10,
    int64 = 11,
    float64 = 12
};

struct GgufArraySummary final {
    GgufValueType element_type{};
    std::uint64_t element_count{0};
};

using GgufMetadataValue =
    std::variant<std::uint64_t, std::int64_t, double, bool, std::string, GgufArraySummary>;

struct GgufTensorInfo final {
    std::string name;
    std::vector<std::uint64_t> dimensions;
    std::uint32_t tensor_type{0};
    std::uint64_t offset{0};
};

struct GgufFile final {
    std::uint32_t version{0};
    std::uint32_t alignment{32};
    std::uint64_t data_offset{0};
    std::unordered_map<std::string, GgufMetadataValue> metadata;
    std::vector<GgufTensorInfo> tensors;
};

class GgufReader final {
public:
    // Reads GGUF v2/v3 metadata and tensor descriptors without loading tensor data.
    // The caller supplies the exact stream size so every read/skip can be bounds-checked.
    [[nodiscard]] static GgufFile read(std::istream& input, std::uint64_t file_size);
};

} // namespace doryx
