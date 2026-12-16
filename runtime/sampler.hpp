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
    float repetition_penalty = 1.0f;  // 1.0f -> disabled
    std::uint64_t seed = 42;
};

class Sampler {
public:
    explicit Sampler(const SamplingParams& params = {});

    std::int32_t sample(
        const float* logits,
        std::size_t vocab_size,
        const std::vector<std::int32_t>* recent_tokens = nullptr);

private:
    SamplingParams params_;
    std::mt19937 rng_;
};

}  // namespace iearc
