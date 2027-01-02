#include "doryx/cpu_ops.hpp"
#include "doryx/memory_plan.hpp"
#include "doryx/gguf_tensor_reader.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
void close(float actual, float expected, float tolerance, const char* message) {
    if (std::abs(actual - expected) > tolerance) throw std::runtime_error(message);
}
void write_f32_le(std::ofstream& output, float value) {
    const auto bits = std::bit_cast<std::uint32_t>(value);
    const std::array<unsigned char, 4> bytes{
        static_cast<unsigned char>(bits & 0xffU),
        static_cast<unsigned char>((bits >> 8U) & 0xffU),
        static_cast<unsigned char>((bits >> 16U) & 0xffU),
        static_cast<unsigned char>((bits >> 24U) & 0xffU)};
    output.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
}
} // namespace

int main() {
    try {
        const std::array<float, 3> input{1.0F, 2.0F, 3.0F};
        const std::array<float, 3> norm_weight{1.0F, 1.0F, 1.0F};
        const auto normalized = doryx::rms_norm(input, norm_weight, 1e-5F);
        const float inv = 1.0F / std::sqrt((14.0F / 3.0F) + 1e-5F);
        close(normalized[0], inv, 1e-6F, "RMSNorm first element mismatch");
        close(normalized[1], 2.0F * inv, 1e-6F, "RMSNorm second element mismatch");
        close(normalized[2], 3.0F * inv, 1e-6F, "RMSNorm third element mismatch");

        bool rejected = false;
        try { (void)doryx::rms_norm(input, norm_weight, 0.0F); }
        catch (const std::invalid_argument&) { rejected = true; }
        require(rejected, "RMSNorm must reject non-positive epsilon");

        const std::array<float, 3> residual_left{1.0F, -2.0F, 3.5F};
        const std::array<float, 3> residual_right{4.0F, 2.0F, -0.5F};
        const auto residual = doryx::residual_add(residual_left, residual_right);
        close(residual[0], 5.0F, 0.0F, "Residual first element mismatch");
        close(residual[1], 0.0F, 0.0F, "Residual second element mismatch");
        close(residual[2], 3.0F, 0.0F, "Residual third element mismatch");
        rejected = false;
        try { (void)doryx::residual_add(residual_left, std::span<const float>{residual_right.data(), 2}); }
        catch (const std::invalid_argument&) { rejected = true; }
        require(rejected, "Residual addition must reject mismatched widths");

        const auto embedding_path = std::filesystem::temp_directory_path() / "doryx-embedding-test.gguf";
        {
            std::ofstream output(embedding_path, std::ios::binary | std::ios::trunc);
            require(static_cast<bool>(output), "Unable to create embedding fixture");
            for (const float value : std::array<float, 6>{1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F}) {
                write_f32_le(output, value);
            }
        }
        doryx::GgufFile embedding_file;
        embedding_file.data_offset = 0;
        embedding_file.tensors.push_back({"embedding", {3, 2}, 0, 0});
        const auto embedding = doryx::gguf_embedding_lookup(embedding_path, embedding_file, "embedding", 1);
        require(embedding.size() == 3, "Embedding width mismatch");
        close(embedding[0], 4.0F, 0.0F, "Embedding first value mismatch");
        close(embedding[1], 5.0F, 0.0F, "Embedding second value mismatch");
        close(embedding[2], 6.0F, 0.0F, "Embedding third value mismatch");
        rejected = false;
        try { (void)doryx::gguf_embedding_lookup(embedding_path, embedding_file, "embedding", 2); }
        catch (const std::out_of_range&) { rejected = true; }
        require(rejected, "Embedding lookup must reject token IDs outside vocabulary");
        std::filesystem::remove(embedding_path);

        const std::array<float, 4> activation_input{-2.0F, -0.5F, 1.5F, 3.0F};
        const auto activated = doryx::relu2(activation_input);
        close(activated[0], 0.0F, 0.0F, "ReLU2 negative mismatch");
        close(activated[1], 0.0F, 0.0F, "ReLU2 negative fractional mismatch");
        close(activated[2], 2.25F, 0.0F, "ReLU2 positive mismatch");
        close(activated[3], 9.0F, 0.0F, "ReLU2 large positive mismatch");

        const std::array<float, 3> activation_logits{-100.0F, 0.0F, 100.0F};
        const auto sigmoid_values = doryx::sigmoid(activation_logits);
        close(sigmoid_values[0], 0.0F, 1e-6F, "Sigmoid negative saturation mismatch");
        close(sigmoid_values[1], 0.5F, 1e-6F, "Sigmoid midpoint mismatch");
        close(sigmoid_values[2], 1.0F, 1e-6F, "Sigmoid positive saturation mismatch");
        const auto softplus_values = doryx::softplus(activation_logits);
        close(softplus_values[0], 0.0F, 1e-6F, "Softplus negative saturation mismatch");
        close(softplus_values[1], std::log(2.0F), 1e-6F, "Softplus midpoint mismatch");
        close(softplus_values[2], 100.0F, 1e-6F, "Softplus positive linear regime mismatch");

        const std::array<float, 4> l2_input{3.0F, 4.0F, 0.0F, 2.0F};
        const auto l2 = doryx::l2_normalize_rows(l2_input, 2, 2);
        close(l2[0], 0.6F, 1e-6F, "L2 first row first value mismatch");
        close(l2[1], 0.8F, 1e-6F, "L2 first row second value mismatch");
        close(l2[2], 0.0F, 1e-6F, "L2 second row first value mismatch");
        close(l2[3], 1.0F, 1e-6F, "L2 second row second value mismatch");

        const std::array<float, 2> logits{1000.0F, 1001.0F};
        const auto probabilities = doryx::softmax(logits);
        close(probabilities[0], 0.26894143F, 1e-6F, "Softmax first probability mismatch");
        close(probabilities[1], 0.7310586F, 1e-6F, "Softmax second probability mismatch");

        const std::array<float, 2> rope_input{1.0F, 0.0F};
        const auto rotated = doryx::apply_rope(rope_input, 1);
        close(rotated[0], std::cos(1.0F), 1e-6F, "RoPE cosine mismatch");
        close(rotated[1], std::sin(1.0F), 1e-6F, "RoPE sine mismatch");
        const auto unrotated = doryx::apply_rope(rope_input, 0);
        close(unrotated[0], 1.0F, 1e-6F, "RoPE position-zero identity mismatch");
        close(unrotated[1], 0.0F, 1e-6F, "RoPE position-zero identity mismatch");

        const std::array<float, 4> query{1.0F, 0.0F, 0.0F, 1.0F};
        const std::array<float, 4> keys{1.0F, 0.0F, 0.0F, 1.0F};
        const std::array<float, 4> values{10.0F, 0.0F, 0.0F, 20.0F};
        const auto attended = doryx::gqa_attention(query, keys, values, 2, 1, 2, 1.0F);
        require(attended.size() == 4, "GQA output width mismatch");
        close(attended[0], 7.310586F, 1e-5F, "GQA first head first value mismatch");
        close(attended[1], 5.378828F, 1e-5F, "GQA first head second value mismatch");
        close(attended[2], 2.689414F, 1e-5F, "GQA second head first value mismatch");
        close(attended[3], 14.621172F, 1e-5F, "GQA second head second value mismatch");

        const std::array<float, 4> gdn_query{1.0F, 0.0F, 0.0F, 1.0F};
        const std::array<float, 4> gdn_key{1.0F, 0.0F, 0.0F, 1.0F};
        const std::array<float, 2> gdn_value{2.0F, 3.0F};
        const std::array<float, 2> gdn_gate{0.0F, 0.0F};
        const std::array<float, 2> gdn_beta{1.0F, 1.0F};
        const std::array<float, 2> gdn_state{0.0F, 0.0F};
        const auto gdn = doryx::gated_delta_net(
            gdn_query, gdn_key, gdn_value, gdn_gate, gdn_beta, gdn_state, 2, 2, 1);
        close(gdn.output[0], 1.41421356F, 1e-6F, "GDN first token output mismatch");
        close(gdn.output[1], 2.12132034F, 1e-6F, "GDN second token output mismatch");
        close(gdn.state[0], 2.0F, 1e-6F, "GDN final state first element mismatch");
        close(gdn.state[1], 3.0F, 1e-6F, "GDN final state second element mismatch");

        const std::array<float, 2> rectangular_query{1.0F, 0.0F};
        const std::array<float, 2> rectangular_key{0.0F, 1.0F};
        const std::array<float, 2> rectangular_value{0.0F, 0.0F};
        const std::array<float, 2> rectangular_gate{std::log(2.0F), std::log(0.5F)};
        const std::array<float, 1> rectangular_beta{0.0F};
        const std::array<float, 4> rectangular_state{1.0F, 2.0F, 3.0F, 4.0F};
        const auto rectangular = doryx::gated_delta_net(
            rectangular_query, rectangular_key, rectangular_value,
            rectangular_gate, rectangular_beta, rectangular_state, 1, 2, 2);
        close(rectangular.state[0], 2.0F, 1e-6F, "GDN per-key decay mismatch");
        close(rectangular.state[1], 4.0F, 1e-6F, "GDN per-key decay mismatch");
        close(rectangular.state[2], 1.5F, 1e-6F, "GDN rectangular state mismatch");
        close(rectangular.state[3], 2.0F, 1e-6F, "GDN rectangular state mismatch");

        const std::array<float, 2> conv_input{3.0F, 4.0F};
        const std::array<float, 3> conv_kernel{1.0F, 10.0F, 100.0F};
        const std::array<float, 2> conv_history{1.0F, 2.0F};
        const auto conv = doryx::causal_conv1d(
            conv_input, conv_kernel, conv_history, 2, 1, 3);
        close(conv.output[0], 321.0F, 0.0F, "Causal convolution first output mismatch");
        close(conv.output[1], 432.0F, 0.0F, "Causal convolution second output mismatch");
        close(conv.history[0], 3.0F, 0.0F, "Causal convolution history mismatch");
        close(conv.history[1], 4.0F, 0.0F, "Causal convolution history mismatch");

        const std::array<float, 3> silu_input{-1.0F, 0.0F, 1.0F};
        const auto silu_output = doryx::silu(silu_input);
        close(silu_output[0], -0.26894143F, 1e-6F, "SiLU negative value mismatch");
        close(silu_output[1], 0.0F, 0.0F, "SiLU zero mismatch");
        close(silu_output[2], 0.7310586F, 1e-6F, "SiLU positive value mismatch");

        const std::array<float, 2> multi_qk{1.0F, 0.0F};
        const std::array<float, 2> multi_value{2.0F, 3.0F};
        const std::array<float, 2> multi_gate{0.0F, 0.0F};
        const std::array<float, 2> multi_beta{1.0F, 1.0F};
        const std::array<float, 4> multi_state{0.0F, 0.0F, 0.0F, 0.0F};
        const auto multi = doryx::gated_delta_net_multihead(
            multi_qk, multi_qk, multi_value, multi_gate, multi_beta,
            multi_state, 1, 1, 2, 2, 1);
        close(multi.output[0], 1.41421356F, 1e-6F, "Multi-head GDN first head mismatch");
        close(multi.output[1], 2.12132034F, 1e-6F, "Multi-head GDN second head mismatch");
        close(multi.state[0], 2.0F, 1e-6F, "Multi-head GDN first state mismatch");
        close(multi.state[2], 3.0F, 1e-6F, "Multi-head GDN second state mismatch");

        const std::array<float, 2> product_query{0.0F, 1.0F};
        const std::array<float, 4> product_key{1.0F, 0.0F, 0.0F, 1.0F};
        const std::array<float, 2> product_value{2.0F, 3.0F};
        const std::array<float, 2> product_gate{0.0F, 0.0F};
        const std::array<float, 2> product_beta{1.0F, 1.0F};
        const std::array<float, 2> product_state{0.0F, 0.0F};
        const auto product = doryx::gated_delta_product(
            product_query, product_key, product_value, product_gate, product_beta,
            product_state, 1, 2, 1, 1, 2, 1);
        require(product.output.size() == 1, "GDP output must retain one result per token");
        close(product.output[0], 2.12132034F, 1e-6F, "GDP final substep output mismatch");
        close(product.state[0], 2.0F, 1e-6F, "GDP final state mismatch");
        close(product.state[1], 3.0F, 1e-6F, "GDP final state mismatch");

        const std::array<float, 8> dory2_conv{
            2.0F, 3.0F, 1.0F, 0.0F, 0.0F, 1.0F, 0.0F, 1.0F};
        const std::array<float, 1> dory2_z{1.0F};
        const std::array<float, 1> dory2_alpha{0.0F};
        const std::array<float, 1> dory2_a{-1.0F};
        const std::array<float, 2> dory2_beta{0.0F, 0.0F};
        const std::array<float, 2> dory2_state{0.0F, 0.0F};
        const std::array<float, 1> dory2_norm_weight{2.0F};
        const auto dory2_core = doryx::dory2_gdp_core(
            dory2_conv, dory2_z, dory2_alpha, dory2_a, dory2_beta,
            dory2_state, dory2_norm_weight, 1, 2, 1, 1, 2, 1, 1e-6F);
        close(dory2_core.state[0], 1.0F, 1e-6F, "Dory2 GDP first state element mismatch");
        close(dory2_core.state[1], 1.5F, 1e-6F, "Dory2 GDP second state element mismatch");
        close(dory2_core.output[0], 2.0F, 1e-4F, "Dory2 GDP output normalization mismatch");

        const std::array<float, 6> state_layout_conv{
            0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
        const std::array<float, 2> state_layout_z{0.0F, 0.0F};
        const std::array<float, 1> state_layout_alpha{0.0F};
        const std::array<float, 1> state_layout_a{0.0F};
        const std::array<float, 1> state_layout_beta{-100.0F};
        const std::array<float, 4> state_layout_initial{1.0F, 2.0F, 3.0F, 4.0F};
        const std::array<float, 2> state_layout_norm{1.0F, 1.0F};
        const auto state_layout_result = doryx::dory2_gdp_core(
            state_layout_conv, state_layout_z, state_layout_alpha, state_layout_a,
            state_layout_beta, state_layout_initial, state_layout_norm,
            1, 1, 1, 1, 2, 2, 1e-6F);
        for (std::size_t i = 0; i < state_layout_initial.size(); ++i) {
            close(state_layout_result.state[i], state_layout_initial[i], 1e-6F,
                "Dory2 GDP recurrent cache layout round-trip mismatch");
        }

        const auto conv_path = std::filesystem::temp_directory_path() / "doryx-gguf-conv-test.gguf";
        {
            std::ofstream output(conv_path, std::ios::binary | std::ios::trunc);
            require(static_cast<bool>(output), "Unable to create GGUF convolution fixture");
            for (const float value : std::array<float, 3>{1.0F, 10.0F, 100.0F}) {
                write_f32_le(output, value);
            }
        }
        doryx::GgufFile conv_file;
        conv_file.data_offset = 0;
        conv_file.tensors.push_back({"conv", {3, 1}, 0, 0});
        const auto gguf_conv = doryx::gguf_causal_conv1d(
            conv_path, conv_file, "conv", conv_input, conv_history, 2, 1, 3);
        close(gguf_conv.output[0], 321.0F, 0.0F, "GGUF convolution first output mismatch");
        close(gguf_conv.output[1], 432.0F, 0.0F, "GGUF convolution second output mismatch");
        std::filesystem::remove(conv_path);

        const auto path = std::filesystem::temp_directory_path() / "doryx-cpu-ops-test.gguf";
        {
            std::ofstream output(path, std::ios::binary | std::ios::trunc);
            require(static_cast<bool>(output), "Unable to create matvec fixture");
            for (std::uint32_t row = 1; row <= 35; ++row) {
                const float factor = static_cast<float>(row);
                write_f32_le(output, factor);
                write_f32_le(output, 2.0F * factor);
                write_f32_le(output, 3.0F * factor);
            }
        }

        doryx::GgufFile file;
        file.data_offset = 0;
        file.tensors.push_back({"matrix", {3, 35}, 0, 0});
        const std::array<float, 3> vector{1.0F, 2.0F, 3.0F};
        const std::vector<float> bias(35, 0.5F);
        const auto tail = doryx::read_gguf_tensor_rows(path, file, "matrix", 30, 5);
        require(tail.size() == 60, "Batched row reader byte count mismatch");
        const auto result = doryx::gguf_matvec(path, file, "matrix", vector, bias);
        require(result.size() == 35, "Matvec output width mismatch");
        close(result.front(), 14.5F, 1e-6F, "Matvec first output mismatch");
        close(result.back(), 490.5F, 1e-6F, "Matvec last output mismatch");
        const std::array<float, 6> batch_input{1.0F, 2.0F, 3.0F, 2.0F, 0.0F, 1.0F};
        const auto batch_output = doryx::gguf_matmul(path, file, "matrix", batch_input, 2, bias);
        require(batch_output.size() == 70, "Matmul output size mismatch");
        close(batch_output[0], 14.5F, 1e-6F, "Matmul first token first row mismatch");
        close(batch_output[35], 5.5F, 1e-6F, "Matmul second token first row mismatch");
        close(batch_output[34], 490.5F, 1e-6F, "Matmul first token last row mismatch");
        close(batch_output[69], 175.5F, 1e-6F, "Matmul second token last row mismatch");


        doryx::Dory2MemoryConfig memory_config;
        memory_config.context_tokens = 131072;
        memory_config.loop_count = 4;
        memory_config.cache_policy = doryx::KvCachePolicy::per_loop;
        memory_config.weight_bytes = 2700000000ULL;
        memory_config.scratch_bytes = 512ULL * 1024ULL * 1024ULL;
        const auto expanded_memory = doryx::estimate_dory2_memory(memory_config);
        require(expanded_memory.kv_cache_bytes == 8053063680ULL,
            "Four-loop KV cache estimate mismatch");
        require(expanded_memory.recurrent_state_bytes == 144703488ULL,
            "GDP recurrent-state estimate mismatch");
        require(expanded_memory.total_bytes ==
            expanded_memory.weight_bytes + expanded_memory.kv_cache_bytes +
            expanded_memory.recurrent_state_bytes + expanded_memory.scratch_bytes,
            "Memory estimate total mismatch");
        memory_config.cache_policy = doryx::KvCachePolicy::last_loop;
        const auto reused_memory = doryx::estimate_dory2_memory(memory_config);
        require(reused_memory.kv_cache_bytes == 3221225472ULL,
            "Last-loop KV cache reuse estimate mismatch");
        require(reused_memory.kv_cache_bytes < expanded_memory.kv_cache_bytes,
            "Last-loop cache reuse must reduce KV memory");
        memory_config.memory_budget_bytes = reused_memory.total_bytes - 1;
        require(!doryx::estimate_dory2_memory(memory_config).fits_budget,
            "Memory planner must reject a budget below estimated demand");
        memory_config.context_tokens = 0;
        rejected = false;
        try { (void)doryx::estimate_dory2_memory(memory_config); }
        catch (const std::invalid_argument&) { rejected = true; }
        require(rejected, "Memory planner must reject a zero context");
        memory_config.context_tokens = 131072;
        memory_config.kv_element_bytes = 0;
        rejected = false;
        try { (void)doryx::estimate_dory2_memory(memory_config); }
        catch (const std::invalid_argument&) { rejected = true; }
        require(rejected, "Memory planner must reject a zero KV element size");

        std::filesystem::remove(path);
        std::cout << "CPU reference transformer, GDN and GGUF operator tests passed.\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
