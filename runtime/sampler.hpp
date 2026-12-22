#pragma once

#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

namespace iearc {

struct SamplingParams {
    float temperature = 0.0f;         // <= 0.0f -> greedy argmax
    int top_k = 40;                   // <= 0 -> disabled
    float top_p = 0.95f;              // >= 1.0f -> disabled
    float min_p = 0.0f;               // <= 0.0f -> disabled (e.g. 0.05 keeps tokens >= 5% of top prob)
    float repetition_penalty = 1.0f;  // 1.0f -> disabled
    float presence_penalty = 0.0f;    // 0.0f -> disabled (subtracts penalty from logits of seen tokens)
    std::uint64_t seed = 42;
};

class Sampler {
public:
    explicit Sampler(const SamplingParams& params = {});

    const SamplingParams& params() const noexcept { return params_; }

    std::int32_t sample(
        const float* logits,
        std::size_t vocab_size,
        const std::vector<std::int32_t>* recent_tokens = nullptr);

    // Fast path for GPU-filtered candidates (penalties already applied on GPU).
    std::int32_t sample_candidates(
        const float* vals,
        const std::int32_t* ids,
        std::size_t n_cands);

private:
    std::int32_t finalize_cands();

    SamplingParams params_;
    std::mt19937 rng_;
    // Reusable scratch buffers (zero heap allocation during decode!)
    std::vector<float> work_;
    std::vector<std::uint8_t> seen_;
    std::vector<std::pair<float, std::int32_t>> cands_;
};

}  // namespace iearc
