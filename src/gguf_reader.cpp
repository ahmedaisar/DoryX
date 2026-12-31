#include "doryx/gguf_reader.hpp"

#include <array>
#include <bit>
#include <limits>
#include <stdexcept>
#include <unordered_set>
#include <type_traits>
#include <utility>

namespace doryx {
namespace {

constexpr std::uint64_t kMaxMetadataEntries = 1'000'000;
constexpr std::uint64_t kMaxTensorEntries = 1'000'000;
constexpr std::uint64_t kMaxStringBytes = 64ULL * 1024ULL * 1024ULL;
constexpr std::uint32_t kMaxTensorDimensions = 4;

std::uint64_t position(std::istream& input) {
    const auto current = input.tellg();
    if (current < 0) {
        throw std::runtime_error("GGUF: unable to determine stream position");
    }
    return static_cast<std::uint64_t>(current);
}

void require_bytes(std::istream& input, std::uint64_t file_size, std::uint64_t count) {
    const auto current = position(input);
    if (current > file_size || count > file_size - current) {
        throw std::runtime_error("GGUF: truncated file");
    }
}

template <typename T>
T read_little_endian(std::istream& input, std::uint64_t file_size) {
    static_assert(std::is_integral_v<T> || std::is_floating_point_v<T>);
    using Bits = std::conditional_t<(sizeof(T) <= 4), std::uint32_t, std::uint64_t>;
    require_bytes(input, file_size, sizeof(T));
    std::array<unsigned char, sizeof(T)> bytes{};
    input.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (!input) {
        throw std::runtime_error("GGUF: failed to read scalar");
    }

    Bits bits = 0;
    for (std::size_t i = 0; i < bytes.size(); ++i) {
        bits |= static_cast<Bits>(bytes[i]) << (i * 8U);
    }
    if constexpr (std::is_floating_point_v<T>) {
        return std::bit_cast<T>(bits);
    } else {
        return std::bit_cast<T>(static_cast<std::make_unsigned_t<T>>(bits));
    }
}

void skip_bytes(std::istream& input, std::uint64_t file_size, std::uint64_t count) {
    require_bytes(input, file_size, count);
    if (count > static_cast<std::uint64_t>(std::numeric_limits<std::streamoff>::max())) {
        throw std::runtime_error("GGUF: skip length is too large");
    }
    input.seekg(static_cast<std::streamoff>(count), std::ios::cur);
    if (!input) {
        throw std::runtime_error("GGUF: failed to skip bytes");
    }
}

std::string read_string(std::istream& input, std::uint64_t file_size) {
    const auto length = read_little_endian<std::uint64_t>(input, file_size);
    if (length > kMaxStringBytes || length > std::numeric_limits<std::size_t>::max()) {
        throw std::runtime_error("GGUF: string exceeds configured size limit");
    }
    require_bytes(input, file_size, length);
    std::string value(static_cast<std::size_t>(length), '\0');
    if (length != 0) {
        input.read(value.data(), static_cast<std::streamsize>(length));
        if (!input) {
            throw std::runtime_error("GGUF: failed to read string");
        }
    }
    return value;
}

std::uint64_t fixed_type_size(const GgufValueType type) {
    switch (type) {
    case GgufValueType::uint8:
    case GgufValueType::int8:
    case GgufValueType::boolean:
        return 1;
    case GgufValueType::uint16:
    case GgufValueType::int16:
        return 2;
    case GgufValueType::uint32:
    case GgufValueType::int32:
    case GgufValueType::float32:
        return 4;
    case GgufValueType::uint64:
    case GgufValueType::int64:
    case GgufValueType::float64:
        return 8;
    case GgufValueType::string:
    case GgufValueType::array:
        break;
    }
    throw std::runtime_error("GGUF: invalid fixed-width value type");
}

GgufValueType read_value_type(std::istream& input, std::uint64_t file_size) {
    const auto raw = read_little_endian<std::uint32_t>(input, file_size);
    if (raw > static_cast<std::uint32_t>(GgufValueType::float64)) {
        throw std::runtime_error("GGUF: unknown metadata value type");
    }
    return static_cast<GgufValueType>(raw);
}

void skip_array_elements(
    std::istream& input,
    std::uint64_t file_size,
    const GgufValueType element_type,
    const std::uint64_t count) {
    if (element_type == GgufValueType::array) {
        throw std::runtime_error("GGUF: nested metadata arrays are not supported");
    }
    if (element_type == GgufValueType::string) {
        if (count > kMaxMetadataEntries) {
            throw std::runtime_error("GGUF: array element count exceeds configured limit");
        }
        for (std::uint64_t i = 0; i < count; ++i) {
            const auto length = read_little_endian<std::uint64_t>(input, file_size);
            if (length > kMaxStringBytes) {
                throw std::runtime_error("GGUF: array string exceeds configured size limit");
            }
            skip_bytes(input, file_size, length);
        }
        return;
    }
    if (element_type == GgufValueType::boolean || fixed_type_size(element_type) != 0) {
        const auto width = fixed_type_size(element_type);
        if (count > std::numeric_limits<std::uint64_t>::max() / width) {
            throw std::runtime_error("GGUF: array byte size overflow");
        }
        skip_bytes(input, file_size, count * width);
        return;
    }
    throw std::runtime_error("GGUF: unsupported metadata array type");
}

GgufMetadataValue read_metadata_value(
    std::istream& input,
    std::uint64_t file_size,
    const GgufValueType type) {
    switch (type) {
    case GgufValueType::uint8:
        return static_cast<std::uint64_t>(read_little_endian<std::uint8_t>(input, file_size));
    case GgufValueType::int8:
        return static_cast<std::int64_t>(read_little_endian<std::int8_t>(input, file_size));
    case GgufValueType::uint16:
        return static_cast<std::uint64_t>(read_little_endian<std::uint16_t>(input, file_size));
    case GgufValueType::int16:
        return static_cast<std::int64_t>(read_little_endian<std::int16_t>(input, file_size));
    case GgufValueType::uint32:
        return static_cast<std::uint64_t>(read_little_endian<std::uint32_t>(input, file_size));
    case GgufValueType::int32:
        return static_cast<std::int64_t>(read_little_endian<std::int32_t>(input, file_size));
    case GgufValueType::float32:
        return static_cast<double>(read_little_endian<float>(input, file_size));
    case GgufValueType::boolean: {
        const auto value = read_little_endian<std::uint8_t>(input, file_size);
        if (value > 1) {
            throw std::runtime_error("GGUF: invalid boolean value");
        }
        return value != 0;
    }
    case GgufValueType::string:
        return read_string(input, file_size);
    case GgufValueType::array: {
        const auto element_type = read_value_type(input, file_size);
        const auto count = read_little_endian<std::uint64_t>(input, file_size);
        if (count > kMaxMetadataEntries) {
            throw std::runtime_error("GGUF: array element count exceeds configured limit");
        }
        skip_array_elements(input, file_size, element_type, count);
        return GgufArraySummary{element_type, count};
    }
    case GgufValueType::uint64:
        return read_little_endian<std::uint64_t>(input, file_size);
    case GgufValueType::int64:
        return read_little_endian<std::int64_t>(input, file_size);
    case GgufValueType::float64:
        return read_little_endian<double>(input, file_size);
    }
    throw std::runtime_error("GGUF: unsupported metadata value type");
}

std::uint64_t align_up(const std::uint64_t value, const std::uint32_t alignment) {
    if (alignment == 0 || (alignment & (alignment - 1U)) != 0) {
        throw std::runtime_error("GGUF: alignment must be a non-zero power of two");
    }
    const auto mask = static_cast<std::uint64_t>(alignment - 1U);
    if (value > std::numeric_limits<std::uint64_t>::max() - mask) {
        throw std::runtime_error("GGUF: aligned offset overflow");
    }
    return (value + mask) & ~mask;
}

} // namespace

GgufFile GgufReader::read(std::istream& input, const std::uint64_t file_size) {
    input.clear();
    input.seekg(0, std::ios::beg);
    if (!input) {
        throw std::runtime_error("GGUF: input stream is not seekable");
    }

    require_bytes(input, file_size, 24);
    std::array<char, 4> magic{};
    input.read(magic.data(), static_cast<std::streamsize>(magic.size()));
    if (!input || magic != std::array<char, 4>{'G', 'G', 'U', 'F'}) {
        throw std::runtime_error("GGUF: invalid magic");
    }

    GgufFile result;
    result.version = read_little_endian<std::uint32_t>(input, file_size);
    if (result.version != 2 && result.version != 3) {
        throw std::runtime_error("GGUF: only versions 2 and 3 are supported");
    }

    const auto tensor_count = read_little_endian<std::uint64_t>(input, file_size);
    const auto metadata_count = read_little_endian<std::uint64_t>(input, file_size);
    if (tensor_count > kMaxTensorEntries || metadata_count > kMaxMetadataEntries) {
        throw std::runtime_error("GGUF: header entry count exceeds configured limit");
    }

    for (std::uint64_t i = 0; i < metadata_count; ++i) {
        auto key = read_string(input, file_size);
        if (key.empty() || key.size() > 65535 || key.find('\\0') != std::string::npos) {
            throw std::runtime_error("GGUF: invalid metadata key length");
        }
        const auto type = read_value_type(input, file_size);
        auto value = read_metadata_value(input, file_size, type);
        if (!result.metadata.emplace(std::move(key), std::move(value)).second) {
            throw std::runtime_error("GGUF: duplicate metadata key");
        }
    }

    const auto alignment_entry = result.metadata.find("general.alignment");
    if (alignment_entry != result.metadata.end()) {
        const auto* alignment = std::get_if<std::uint64_t>(&alignment_entry->second);
        if (alignment == nullptr || *alignment > std::numeric_limits<std::uint32_t>::max()) {
            throw std::runtime_error("GGUF: general.alignment must be an unsigned integer");
        }
        result.alignment = static_cast<std::uint32_t>(*alignment);
    }
    if (result.alignment == 0 || (result.alignment & (result.alignment - 1U)) != 0) {
        throw std::runtime_error("GGUF: alignment must be a non-zero power of two");
    }

    result.tensors.reserve(static_cast<std::size_t>(tensor_count));
    std::unordered_set<std::string> tensor_names;
    for (std::uint64_t i = 0; i < tensor_count; ++i) {
        GgufTensorInfo tensor;
        tensor.name = read_string(input, file_size);
        if (tensor.name.empty() || tensor.name.find('\\0') != std::string::npos ||
            !tensor_names.emplace(tensor.name).second) {
            throw std::runtime_error("GGUF: tensor name is empty, invalid, or duplicated");
        }
        const auto dimension_count = read_little_endian<std::uint32_t>(input, file_size);
        if (dimension_count > kMaxTensorDimensions) {
            throw std::runtime_error("GGUF: invalid tensor dimension count");
        }
        tensor.dimensions.reserve(dimension_count);
        for (std::uint32_t dimension = 0; dimension < dimension_count; ++dimension) {
            const auto size = read_little_endian<std::int64_t>(input, file_size);
            if (size < 0) {
                throw std::runtime_error("GGUF: tensor dimensions cannot be negative");
            }
            tensor.dimensions.push_back(static_cast<std::uint64_t>(size));
        }
        tensor.tensor_type = read_little_endian<std::uint32_t>(input, file_size);
        tensor.offset = read_little_endian<std::uint64_t>(input, file_size);
        result.tensors.push_back(std::move(tensor));
    }

    result.data_offset = align_up(position(input), result.alignment);
    if (result.data_offset > file_size) {
        throw std::runtime_error("GGUF: tensor data section starts beyond end of file");
    }
    for (const auto& tensor : result.tensors) {
        if (tensor.offset > file_size - result.data_offset ||
            tensor.offset % result.alignment != 0) {
            throw std::runtime_error("GGUF: tensor offset is unaligned or beyond end of file");
        }
    }
    return result;
}

} // namespace doryx
