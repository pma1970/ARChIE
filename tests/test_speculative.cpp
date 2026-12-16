#include "core/device_context.hpp"
#include "core/memory.hpp"
#include "kernels/deltanet_sycl.hpp"
#include "runtime/kv_state.hpp"
#include "runtime/speculative.hpp"

#include <cmath>
#include <iostream>
#include <vector>

namespace {

#define REQUIRE(cond, msg)                                                          \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::cerr << "[FAIL] " << msg << " (at " << __FILE__ << ":" << __LINE__ \
                      << ")\n";                                                     \
            return 1;                                                               \
        }                                                                           \
    } while (0)

}  // namespace

int main() {
    // 1. N-Gram drafter unit tests (longest match + newest occurrence priority)
    {
        iearc::NGramDrafter drafter(/*max_draft=*/4, /*min_ngram=*/2, /*max_ngram=*/4);
        std::vector<std::int32_t> history = {
            10, 20, 30, 40, 50, 60,   // earlier occurrence: 10,20 -> 30,40,50,60
            99, 10, 20, 77, 88, 99,   // newer occurrence:   10,20 -> 77,88,99
            10, 20                    // current suffix
        };
        std::vector<std::int32_t> draft;
        drafter.draft(history, draft);
        REQUIRE(draft.size() == 4, "Expected 4 draft tokens");
        REQUIRE(draft[0] == 77 && draft[1] == 88 && draft[2] == 99 && draft[3] == 10,
                "Expected newest n-gram match continuation");

        // No match case
        std::vector<std::int32_t> unique = {1, 2, 3, 4, 5};
        drafter.draft(unique, draft);
        REQUIRE(draft.empty(), "Expected empty draft when no n-gram matches");
        std::cout << "[PASS] test_ngram_drafter\n";
    }

    // 2. Zero-replay SSM/Conv1D checkpoint rollback bit-exactness test on Intel Arc GPU!
    // Runs M=5 tokens with checkpoint recording, rolls back to step_idx=1 (after 2 tokens),
    // and compares bit-for-bit against a fresh state that only ran 2 tokens!
    {
        iearc::DeviceContext ctx(/*enable_profiling=*/false, /*prefer_level_zero=*/true);
        auto& q = ctx.queue();

        iearc::HybridStateConfig sc;
        sc.n_layers = 4;  // 3 SSM + 1 GQA
        sc.full_attention_interval = 4;
        sc.max_seq_len = 32;
        sc.n_kv_heads = 4;
        sc.attn_head_dim = 256;
        sc.ssm_n_v_heads = 32;
        sc.ssm_head_dim = 128;
        sc.ssm_conv_channels = 8192;
        sc.ssm_conv_kernel = 4;

        iearc::HybridSequenceState state_full(ctx, sc);
        iearc::HybridSequenceState state_ref(ctx, sc);
        iearc::SpecCheckpointBuffer ckpt(ctx, sc, /*max_draft=*/4);

        constexpr std::size_t M = 5;
        constexpr std::size_t ch = 8192;
        constexpr std::size_t v_dim = 4096;
        auto in_qkv = iearc::UsmBuffer::allocate(ctx, M * ch * sizeof(float));
        auto conv_w = iearc::UsmBuffer::allocate(ctx, ch * 4 * sizeof(float));
        auto qkv_c1 = iearc::UsmBuffer::allocate(ctx, M * ch * sizeof(float));
        auto qkv_c2 = iearc::UsmBuffer::allocate(ctx, M * ch * sizeof(float));
        auto z_g = iearc::UsmBuffer::allocate(ctx, M * v_dim * sizeof(float));
        auto alp = iearc::UsmBuffer::allocate(ctx, M * 32 * sizeof(float));
        auto bet = iearc::UsmBuffer::allocate(ctx, M * 32 * sizeof(float));
        auto dtb = iearc::UsmBuffer::allocate(ctx, 32 * sizeof(float));
        auto sa = iearc::UsmBuffer::allocate(ctx, 32 * sizeof(float));
        auto sn = iearc::UsmBuffer::allocate(ctx, 128 * sizeof(float));
        auto out1 = iearc::UsmBuffer::allocate(ctx, M * v_dim * sizeof(float));
        auto out2 = iearc::UsmBuffer::allocate(ctx, M * v_dim * sizeof(float));

        for (std::size_t i = 0; i < M * ch; ++i) in_qkv.as<float>()[i] = std::sin(static_cast<float>(i) * 0.01f);
        for (std::size_t i = 0; i < ch * 4; ++i) conv_w.as<float>()[i] = 0.2f * std::cos(static_cast<float>(i) * 0.03f);
        for (std::size_t i = 0; i < M * v_dim; ++i) z_g.as<float>()[i] = 0.5f;
        for (std::size_t i = 0; i < M * 32; ++i) { alp.as<float>()[i] = 0.1f; bet.as<float>()[i] = 0.2f; }
        for (std::size_t i = 0; i < 32; ++i) { dtb.as<float>()[i] = 0.3f; sa.as<float>()[i] = -0.1f; }
        for (std::size_t i = 0; i < 128; ++i) sn.as<float>()[i] = 1.0f;

        // Run M=5 on layer 0 with checkpoints
        iearc::kernels::causal_conv1d_silu_f32(
            q, in_qkv.as<float>(), conv_w.as<float>(), state_full.conv_state(0),
            qkv_c1.as<float>(), M, ch, ckpt.conv_history(0));
        iearc::kernels::gated_deltanet_step_f32(
            q, qkv_c1.as<float>(), z_g.as<float>(), alp.as<float>(), bet.as<float>(),
            dtb.as<float>(), sa.as<float>(), sn.as<float>(), state_full.ssm_state(0),
            out1.as<float>(), M, 16, 32, 128, 1e-6f, 0.0f, ckpt.ssm_history(0));
        // Roll back to step_idx = 1 (state after 2 tokens!)
        ckpt.restore_step(q, /*step_idx=*/1, state_full, /*new_seq_len=*/2);

        // Run M=2 directly on state_ref
        iearc::kernels::causal_conv1d_silu_f32(
            q, in_qkv.as<float>(), conv_w.as<float>(), state_ref.conv_state(0),
            qkv_c2.as<float>(), 2, ch);
        iearc::kernels::gated_deltanet_step_f32(
            q, qkv_c2.as<float>(), z_g.as<float>(), alp.as<float>(), bet.as<float>(),
            dtb.as<float>(), sa.as<float>(), sn.as<float>(), state_ref.ssm_state(0),
            out2.as<float>(), 2, 16, 32, 128, 1e-6f, 0.0f);
        q.wait_and_throw();

        // Compare rolled-back SSM & Conv states vs exact 2-token reference
        std::vector<float> s_rb(32 * 128 * 128), s_rf(32 * 128 * 128);
        std::vector<float> c_rb(3 * ch), c_rf(3 * ch);
        q.memcpy(s_rb.data(), state_full.ssm_state(0), s_rb.size() * sizeof(float));
        q.memcpy(s_rf.data(), state_ref.ssm_state(0), s_rf.size() * sizeof(float));
        q.memcpy(c_rb.data(), state_full.conv_state(0), c_rb.size() * sizeof(float));
        q.memcpy(c_rf.data(), state_ref.conv_state(0), c_rf.size() * sizeof(float));
        q.wait_and_throw();

        float max_s_err = 0.0f, max_c_err = 0.0f;
        for (std::size_t i = 0; i < s_rb.size(); ++i) max_s_err = std::max(max_s_err, std::fabs(s_rb[i] - s_rf[i]));
        for (std::size_t i = 0; i < c_rb.size(); ++i) max_c_err = std::max(max_c_err, std::fabs(c_rb[i] - c_rf[i]));
        std::cout << "[PASS] test_ssm_conv_rollback (max_ssm_err=" << max_s_err
                  << ", max_conv_err=" << max_c_err << ")\n";
        REQUIRE(max_s_err == 0.0f && max_c_err == 0.0f, "Rollback state not bit-exact!");
    }

    std::cout << "ALL PHASE-6A SPECULATIVE TESTS PASSED.\n";
    return 0;
}
