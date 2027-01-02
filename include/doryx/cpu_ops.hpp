#pragma once

#include "doryx/gguf_reader.hpp"

#include <filesystem>
#include <span>
#include <string_view>
#include <vector>

namespace doryx {

// CPU reference RMSNorm. The weight vector must match the input width.
[[nodiscard]] std::vector<float> rms_norm(
    std::span<const float> input,
    std::span<const float> weight,
    float epsilon);

// CPU reference residual addition with explicit shape and finite-value checks.
[[nodiscard]] std::vector<float> residual_add(
    std::span<const float> left,
    std::span<const float> right);

// Looks up one token row from a GGUF embedding tensor laid out as
// [embedding_width, vocabulary_size].
[[nodiscard]] std::vector<float> gguf_embedding_lookup(
    const std::filesystem::path& path,
    const GgufFile& file,
    std::string_view tensor_name,
    std::uint32_t token_id);

// Element-wise squared ReLU activation used by Dory2 MLP blocks.
[[nodiscard]] std::vector<float> relu2(std::span<const float> input);

// Stable sigmoid and softplus activations.
[[nodiscard]] std::vector<float> sigmoid(std::span<const float> input);
[[nodiscard]] std::vector<float> softplus(std::span<const float> input);

// L2-normalize row-major vectors independently, using sqrt(sum(x*x) + epsilon).
[[nodiscard]] std::vector<float> l2_normalize_rows(
    std::span<const float> input,
    std::size_t rows,
    std::size_t width,
    float epsilon = 1e-6F);

// Numerically stable softmax over one non-empty vector.
[[nodiscard]] std::vector<float> softmax(std::span<const float> input);

// Apply rotary position embedding to one head vector. Split-half mode pairs
// the first and second halves; interleaved mode pairs adjacent elements.
[[nodiscard]] std::vector<float> apply_rope(
    std::span<const float> input,
    std::uint64_t position,
    float theta = 10000.0F,
    bool interleaved = false);

// Single-token grouped-query attention. Keys and values are flattened as
// [sequence, kv_heads, head_dim]; query is [query_heads, head_dim].
[[nodiscard]] std::vector<float> gqa_attention(
    std::span<const float> query,
    std::span<const float> keys,
    std::span<const float> values,
    std::size_t query_heads,
    std::size_t kv_heads,
    std::size_t head_dim,
    float scale = 0.0F);

struct CausalConv1DResult {
    std::vector<float> output;  // [sequence, channels]
    std::vector<float> history; // [kernel_size - 1, channels], oldest to newest
};

// Depthwise causal cross-correlation. Kernel layout is [channels, kernel_size];
// history contains the preceding kernel_size-1 frames.
[[nodiscard]] CausalConv1DResult causal_conv1d(
    std::span<const float> input,
    std::span<const float> kernel,
    std::span<const float> history,
    std::size_t sequence,
    std::size_t channels,
    std::size_t kernel_size);

// Numerically stable SiLU activation.
[[nodiscard]] std::vector<float> silu(std::span<const float> input);

struct GatedDeltaNetResult {
    std::vector<float> output; // [sequence, value_dim]
    std::vector<float> state;  // [key_dim, value_dim]
};

// Multi-head GDN wrapper. Query/key heads are broadcast by modulo mapping
// across value heads, matching the pinned ggml operator's head indexing.
[[nodiscard]] GatedDeltaNetResult gated_delta_net_multihead(
    std::span<const float> query,
    std::span<const float> key,
    std::span<const float> value,
    std::span<const float> gate,
    std::span<const float> beta,
    std::span<const float> initial_state,
    std::size_t sequence,
    std::size_t key_heads,
    std::size_t value_heads,
    std::size_t key_dim,
    std::size_t value_dim);

// Execute several recurrent product substeps per token and retain only the
// final substep output for each token, matching Dory2's GDP graph slicing.
[[nodiscard]] GatedDeltaNetResult gated_delta_product(
    std::span<const float> query,
    std::span<const float> key,
    std::span<const float> value,
    std::span<const float> gate,
    std::span<const float> beta,
    std::span<const float> initial_state,
    std::size_t tokens,
    std::size_t substeps,
    std::size_t key_heads,
    std::size_t value_heads,
    std::size_t key_dim,
    std::size_t value_dim);

// Dory2 GDP core over post-convolution, post-SiLU channels. conv layout per token is
// [steps * value_heads * value_head_dim, steps * key_heads * key_head_dim,
//  key_heads * key_head_dim]. z and norm_weight use [value_heads, value_head_dim].
// initial_state and returned state use GGML cache order [value_heads, value_head_dim, key_head_dim].
[[nodiscard]] GatedDeltaNetResult dory2_gdp_core(
    std::span<const float> convolved,
    std::span<const float> z,
    std::span<const float> alpha,
    std::span<const float> a,
    std::span<const float> beta_logits,
    std::span<const float> initial_state,
    std::span<const float> norm_weight,
    std::size_t tokens,
    std::size_t steps,
    std::size_t key_heads,
    std::size_t value_heads,
    std::size_t key_head_dim,
    std::size_t value_head_dim,
    float rms_epsilon);

#ifdef DORYX_ENABLE_SYCL
// Complete Dory2 GDP core pipeline on Intel Level Zero, including projection-channel
// unpacking, normalisation, gate/beta transforms, recurrence, z gating and grouped RMSNorm.
// All numerical operators execute on the Intel GPU; CPU fallback is disabled.
[[nodiscard]] GatedDeltaNetResult dory2_gdp_core_sycl(
    std::span<const float> convolved, std::span<const float> z,
    std::span<const float> alpha, std::span<const float> a,
    std::span<const float> beta_logits, std::span<const float> initial_state,
    std::span<const float> norm_weight, std::size_t tokens, std::size_t steps,
    std::size_t key_heads, std::size_t value_heads, std::size_t key_head_dim,
    std::size_t value_head_dim, float rms_epsilon);
#endif

#ifdef DORYX_ENABLE_SYCL
// Explicit Intel Level Zero implementation of the multi-substep GDP recurrence.
// Requires an Intel GPU; it never dispatches to the CPU reference.
[[nodiscard]] GatedDeltaNetResult gated_delta_product_sycl(
    std::span<const float> query,
    std::span<const float> key,
    std::span<const float> value,
    std::span<const float> gate,
    std::span<const float> beta,
    std::span<const float> initial_state,
    std::size_t tokens,
    std::size_t substeps,
    std::size_t key_heads,
    std::size_t value_heads,
    std::size_t key_dim,
    std::size_t value_dim);
#endif

#ifdef DORYX_ENABLE_SYCL
// Explicit Intel Level Zero RoPE over [tokens, heads, head_dim]. Positions are
// contiguous from position_offset; split-half and interleaved layouts match apply_rope.
[[nodiscard]] std::vector<float> apply_rope_sycl(
    std::span<const float> input,
    std::size_t tokens,
    std::size_t heads,
    std::size_t head_dim,
    std::uint64_t position_offset,
    float theta = 10000.0F,
    bool interleaved = false);
#endif

#ifdef DORYX_ENABLE_SYCL
// GPU-only Intel Level Zero elementwise and row-normalisation primitives.
[[nodiscard]] std::vector<float> rms_norm_sycl(
    std::span<const float> input, std::span<const float> weight,
    std::size_t rows, std::size_t width, float epsilon);
[[nodiscard]] std::vector<float> residual_add_sycl(
    std::span<const float> left, std::span<const float> right);
[[nodiscard]] std::vector<float> silu_sycl(std::span<const float> input);
[[nodiscard]] std::vector<float> sigmoid_sycl(std::span<const float> input);
[[nodiscard]] std::vector<float> softplus_sycl(std::span<const float> input);
[[nodiscard]] std::vector<float> relu2_sycl(std::span<const float> input);
[[nodiscard]] std::vector<float> l2_normalize_rows_sycl(
    std::span<const float> input, std::size_t rows, std::size_t width,
    float epsilon = 1e-6F);
#endif

#ifdef DORYX_ENABLE_SYCL
// Explicit Intel Level Zero depthwise causal Conv1D. Input/output are [sequence, channels],
// kernel is [channels, kernel_size], and history is [kernel_size-1, channels].
// Requires an Intel GPU and never falls back to the CPU reference.
[[nodiscard]] CausalConv1DResult causal_conv1d_sycl(
    std::span<const float> input,
    std::span<const float> kernel,
    std::span<const float> history,
    std::size_t sequence,
    std::size_t channels,
    std::size_t kernel_size);
#endif

#ifdef DORYX_ENABLE_SYCL
// Explicit Intel Level Zero grouped-query attention. Supports causal prefill and
// cached decode/chunked prefill through query_position_offset; never falls back to CPU.
[[nodiscard]] std::vector<float> gqa_attention_sycl(
    std::span<const float> query,
    std::span<const float> keys,
    std::span<const float> values,
    std::size_t query_tokens,
    std::size_t kv_tokens,
    std::size_t query_heads,
    std::size_t kv_heads,
    std::size_t head_dim,
    std::size_t query_position_offset,
    bool causal,
    float scale = 0.0F);
#endif

#ifdef DORYX_ENABLE_SYCL
// Explicit Level Zero GGUF matrix multiplication. Supports F32, F16, BF16,
// Q4_K and Q6_K weight rows; unsupported formats fail without CPU fallback.
[[nodiscard]] std::vector<float> gguf_matmul_sycl(
    const std::filesystem::path& path,
    const GgufFile& file,
    std::string_view tensor_name,
    std::span<const float> input,
    std::size_t sequence,
    std::span<const float> bias = {});
#endif

// Single-head rectangular Gated Delta Net reference recurrence. Gates are
// either scalar per token [sequence] or per-key-dimension [sequence, key_dim].
// State is row-major [key_dim, value_dim]. Outputs use post-update state.
[[nodiscard]] GatedDeltaNetResult gated_delta_net(
    std::span<const float> query,
    std::span<const float> key,
    std::span<const float> value,
    std::span<const float> gate,
    std::span<const float> beta,
    std::span<const float> initial_state,
    std::size_t sequence,
    std::size_t key_dim,
    std::size_t value_dim);

// Load a depthwise causal-convolution kernel from a GGUF tensor laid out
// as [kernel_size, channels], then execute it with explicit rolling history.
[[nodiscard]] CausalConv1DResult gguf_causal_conv1d(
    const std::filesystem::path& path,
    const GgufFile& file,
    std::string_view tensor_name,
    std::span<const float> input,
    std::span<const float> history,
    std::size_t sequence,
    std::size_t channels,
    std::size_t kernel_size);

// CPU reference matrix multiplication for GGUF weights. Input/output layouts
// are [sequence, input_width] and [sequence, output_width].
[[nodiscard]] std::vector<float> gguf_matmul(
    const std::filesystem::path& path,
    const GgufFile& file,
    std::string_view tensor_name,
    std::span<const float> input,
    std::size_t sequence,
    std::span<const float> bias = {});

// CPU reference matrix-vector product for a rank-2 GGUF tensor.
// GGUF dimensions are [input_width, output_width]; optional bias is output_width.
[[nodiscard]] std::vector<float> gguf_matvec(
    const std::filesystem::path& path,
    const GgufFile& file,
    std::string_view tensor_name,
    std::span<const float> input,
    std::span<const float> bias = {});

} // namespace doryx
