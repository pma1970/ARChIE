#include "runtime/sampler.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <utility>

namespace iearc {

Sampler::Sampler(const SamplingParams& params)
    : params_(params),
      rng_(static_cast<std::uint32_t>(params.seed)) {}

std::int32_t Sampler::sample(
    const float* logits,
    std::size_t vocab_size,
    const std::vector<std::int32_t>* recent_tokens) {
    if (vocab_size == 0) return 0;

    // Fast greedy path (no penalty or with penalty applied on copy only if needed)
    if (params_.temperature <= 0.0f && params_.repetition_penalty == 1.0f) {
        std::size_t best_id = 0;
        float best_val = -std::numeric_limits<float>::infinity();
        for (std::size_t i = 0; i < vocab_size; ++i) {
            if (logits[i] > best_val) {
                best_val = logits[i];
                best_id = i;
            }
        }
        return static_cast<std::int32_t>(best_id);
    }

    std::vector<float> work(logits, logits + vocab_size);

    if (params_.repetition_penalty != 1.0f && recent_tokens != nullptr) {
        const float rp = params_.repetition_penalty;
        for (std::int32_t tid : *recent_tokens) {
            if (tid >= 0 && static_cast<std::size_t>(tid) < vocab_size) {
                float& v = work[static_cast<std::size_t>(tid)];
                v = (v > 0.0f) ? (v / rp) : (v * rp);
            }
        }
    }

    if (params_.temperature <= 0.0f) {
        const auto it = std::max_element(work.begin(), work.end());
        return static_cast<std::int32_t>(std::distance(work.begin(), it));
    }

    std::vector<std::pair<float, std::int32_t>> cands;
    cands.reserve(vocab_size);
    const float inv_t = 1.0f / params_.temperature;
    for (std::size_t i = 0; i < vocab_size; ++i) {
        cands.emplace_back(work[i] * inv_t, static_cast<std::int32_t>(i));
    }

    // Top-K pruning via O(V) nth_element
    if (params_.top_k > 0 && static_cast<std::size_t>(params_.top_k) < cands.size()) {
        const std::size_t k = static_cast<std::size_t>(params_.top_k);
        std::nth_element(
            cands.begin(),
            cands.begin() + static_cast<std::ptrdiff_t>(k),
            cands.end(),
            [](const auto& a, const auto& b) { return a.first > b.first; });
        cands.resize(k);
    }

    std::sort(cands.begin(), cands.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });

    const float max_l = cands.front().first;
    float sum_p = 0.0f;
    for (auto& c : cands) {
        c.first = std::exp(c.first - max_l);
        sum_p += c.first;
    }

    // Top-P (nucleus) pruning
    if (params_.top_p > 0.0f && params_.top_p < 1.0f) {
        const float cutoff = params_.top_p * sum_p;
        float cum = 0.0f;
        std::size_t keep = 1;
        for (std::size_t i = 0; i < cands.size(); ++i) {
            cum += cands[i].first;
            keep = i + 1;
            if (cum >= cutoff) break;
        }
        cands.resize(keep);
        sum_p = cum;
    }

    std::uniform_real_distribution<float> dist(0.0f, sum_p);
    const float r = dist(rng_);
    float cum = 0.0f;
    for (const auto& c : cands) {
        cum += c.first;
        if (cum >= r) return c.second;
    }
    return cands.back().second;
}

}  // namespace iearc
