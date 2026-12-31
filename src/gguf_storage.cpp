#include "doryx/gguf_storage.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <tuple>

namespace doryx {
namespace {

// Pinned to shan18/llama.cpp commit 98738892f86939ae07284cf42bee617f5e3fa748.
// Values mirror ggml_get_type_traits(): block element count and bytes per block.
constexpr GgmlTypeLayout kLayouts[] = {
    {0, "F32", 1, 4}, {1, "F16", 1, 2},
    {2, "Q4_0", 32, 18}, {3, "Q4_1", 32, 20},
    {6, "Q5_0", 32, 22}, {7, "Q5_1", 32, 24},
    {8, "Q8_0", 32, 34}, {9, "Q8_1", 32, 36},
    {10, "Q2_K", 256, 84}, {11, "Q3_K", 256, 110},
    {12, "Q4_K", 256, 144}, {13, "Q5_K", 256, 176},
    {14, "Q6_K", 256, 210}, {15, "Q8_K", 256, 292},
    {16, "IQ2_XXS", 256, 66}, {17, "IQ2_XS", 256, 74},
    {18, "IQ3_XXS", 256, 98}, {19, "IQ1_S", 256, 50},
    {20, "IQ4_NL", 32, 18}, {21, "IQ3_S", 256, 110},
    {22, "IQ2_S", 256, 98}, {23, "IQ4_XS", 256, 136},
    {24, "I8", 1, 1}, {25, "I16", 1, 2},
    {26, "I32", 1, 4}, {27, "I64", 1, 8},
    {28, "F64", 1, 8}, {29, "IQ1_M", 256, 56},
    {30, "BF16", 1, 2},
    {34, "TQ1_0", 256, 54}, {35, "TQ2_0", 256, 66},
    {39, "MXFP4", 32, 17}, {40, "NVFP4", 64, 36},
    {41, "Q1_0", 128, 18}, {42, "Q2_0", 64, 18},
    {43, "F8_E4M3", 1, 1}, {143, "PTQ1_0", 128, 28},
};

struct TensorRange final {
    std::uint64_t begin;
    std::uint64_t end;
    std::string name;
};

void add_issue(GgufStorageReport& report, const GgufStorageIssue::Severity severity,
               const std::string& name, std::string message) {
    report.issues.push_back({severity, name, std::move(message)});
}

} // namespace

bool GgufStorageReport::valid() const noexcept {
    return std::none_of(issues.begin(), issues.end(), [](const auto& issue) {
        return issue.severity == GgufStorageIssue::Severity::error;
    });
}

const GgmlTypeLayout* ggml_type_layout(const std::uint32_t type_id) noexcept {
    const auto found = std::find_if(std::begin(kLayouts), std::end(kLayouts),
        [type_id](const auto& layout) { return layout.type_id == type_id; });
    return found == std::end(kLayouts) ? nullptr : &*found;
}

std::uint64_t ggml_row_size(const std::uint32_t type_id, const std::uint64_t elements) {
    const auto* layout = ggml_type_layout(type_id);
    if (layout == nullptr) {
        throw std::invalid_argument("unsupported GGML tensor type " + std::to_string(type_id));
    }
    if (elements % layout->block_elements != 0) {
        throw std::invalid_argument(std::string{layout->name} +
            " row width is not divisible by block element count " +
            std::to_string(layout->block_elements));
    }
    const auto blocks = elements / layout->block_elements;
    if (blocks > std::numeric_limits<std::uint64_t>::max() / layout->block_bytes) {
        throw std::overflow_error("GGML row byte size overflow");
    }
    return blocks * layout->block_bytes;
}

GgufStorageReport validate_gguf_storage(const GgufFile& file, const std::uint64_t file_size) {
    GgufStorageReport report;
    if (file.data_offset > file_size) {
        add_issue(report, GgufStorageIssue::Severity::error, {},
                  "tensor data section starts beyond end of file");
        return report;
    }

    std::vector<TensorRange> ranges;
    ranges.reserve(file.tensors.size());
    const auto data_size = file_size - file.data_offset;

    for (const auto& tensor : file.tensors) {
        if (tensor.dimensions.empty()) {
            add_issue(report, GgufStorageIssue::Severity::error, tensor.name,
                      "tensor has no dimensions");
            continue;
        }
        if (tensor.offset % file.alignment != 0) {
            add_issue(report, GgufStorageIssue::Severity::error, tensor.name,
                      "tensor offset is not aligned to general.alignment");
            continue;
        }

        const auto* layout = ggml_type_layout(tensor.tensor_type);
        if (layout == nullptr) {
            ++report.unsupported_tensors;
            add_issue(report, GgufStorageIssue::Severity::warning, tensor.name,
                      "unsupported or unverified GGML type " +
                      std::to_string(tensor.tensor_type) + "; byte range not validated");
            continue;
        }

        try {
            const auto row_bytes = ggml_row_size(tensor.tensor_type, tensor.dimensions[0]);
            std::uint64_t rows = 1;
            for (std::size_t i = 1; i < tensor.dimensions.size(); ++i) {
                const auto dimension = tensor.dimensions[i];
                if (dimension != 0 && rows > std::numeric_limits<std::uint64_t>::max() / dimension) {
                    throw std::overflow_error("tensor row count overflow");
                }
                rows *= dimension;
            }
            if (row_bytes != 0 && rows > std::numeric_limits<std::uint64_t>::max() / row_bytes) {
                throw std::overflow_error("tensor byte size overflow");
            }
            const auto bytes = row_bytes * rows;
            if (tensor.offset > data_size || bytes > data_size - tensor.offset) {
                add_issue(report, GgufStorageIssue::Severity::error, tensor.name,
                          "tensor data range extends beyond end of GGUF file");
                continue;
            }
            if (bytes > std::numeric_limits<std::uint64_t>::max() - report.known_tensor_bytes) {
                add_issue(report, GgufStorageIssue::Severity::error, tensor.name,
                          "aggregate tensor byte count overflow");
                continue;
            }
            report.known_tensor_bytes += bytes;
            ++report.validated_tensors;
            ranges.push_back({tensor.offset, tensor.offset + bytes, tensor.name});
        } catch (const std::exception& error) {
            add_issue(report, GgufStorageIssue::Severity::error, tensor.name, error.what());
        }
    }

    std::sort(ranges.begin(), ranges.end(), [](const auto& lhs, const auto& rhs) {
        return std::tie(lhs.begin, lhs.end) < std::tie(rhs.begin, rhs.end);
    });
    for (std::size_t i = 1; i < ranges.size(); ++i) {
        if (ranges[i].begin < ranges[i - 1].end) {
            add_issue(report, GgufStorageIssue::Severity::error, ranges[i].name,
                      "tensor data overlaps " + ranges[i - 1].name);
        }
    }
    return report;
}

} // namespace doryx
