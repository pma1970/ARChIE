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

    // Fast greedy path (no penalties active)
    const bool has_penalties =
        (params_.repetition_penalty != 1.0f || params_.presence_penalty != 0.0f) &&
        (recent_tokens != nullptr && !recent_tokens->empty());
    if (params_.temperature <= 0.0f && !has_penalties) {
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

    work_.assign(logits, logits + vocab_size);

    if (has_penalties) {
        if (seen_.size() < vocab_size) seen_.assign(vocab_size, 0);
        const float rp = params_.repetition_penalty;
        const float pp = params_.presence_penalty;
        for (std::int32_t tid : *recent_tokens) {
            if (tid >= 0 && static_cast<std::size_t>(tid) < vocab_size) {
                const std::size_t idx = static_cast<std::size_t>(tid);
                if (!seen_[idx]) {
                    seen_[idx] = 1;
                    float& v = work_[idx];
                    if (rp != 1.0f) {
                        v = (v > 0.0f) ? (v / rp) : (v * rp);
                    }
                    if (pp != 0.0f) {
                        v -= pp;
                    }
                }
            }
        }
        for (std::int32_t tid : *recent_tokens) {
            if (tid >= 0 && static_cast<std::size_t>(tid) < vocab_size) {
                seen_[static_cast<std::size_t>(tid)] = 0;
            }
        }
    }

    if (params_.temperature <= 0.0f) {
        const auto it = std::max_element(work_.begin(), work_.end());
        return static_cast<std::int32_t>(std::distance(work_.begin(), it));
    }

    cands_.clear();
    if (cands_.capacity() < vocab_size) cands_.reserve(vocab_size);
    const float inv_t = 1.0f / params_.temperature;
    for (std::size_t i = 0; i < vocab_size; ++i) {
        cands_.emplace_back(work_[i] * inv_t, static_cast<std::int32_t>(i));
    }

    return finalize_cands();
}

std::int32_t Sampler::sample_candidates(
    const float* vals,
    const std::int32_t* ids,
    std::size_t n_cands) {
    if (n_cands == 0) return 0;
    if (params_.temperature <= 0.0f) {
        std::size_t best = 0;
        for (std::size_t i = 1; i < n_cands; ++i) {
            if (vals[i] > vals[best] || (vals[i] == vals[best] && ids[i] < ids[best])) {
                best = i;
            }
        }
        return ids[best];
    }

    cands_.clear();
    if (cands_.capacity() < n_cands) cands_.reserve(n_cands);
    const float inv_t = 1.0f / params_.temperature;
    for (std::size_t i = 0; i < n_cands; ++i) {
        cands_.emplace_back(vals[i] * inv_t, ids[i]);
    }
    return finalize_cands();
}

std::int32_t Sampler::finalize_cands() {
    // Top-K pruning via O(N) nth_element
    if (params_.top_k > 0 && static_cast<std::size_t>(params_.top_k) < cands_.size()) {
        const std::size_t k = static_cast<std::size_t>(params_.top_k);
        std::nth_element(
            cands_.begin(),
            cands_.begin() + static_cast<std::ptrdiff_t>(k),
            cands_.end(),
            [](const auto& a, const auto& b) { return a.first > b.first; });
        cands_.resize(k);
    }

    std::sort(cands_.begin(), cands_.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });

    const float max_l = cands_.front().first;
    float sum_p = 0.0f;
    for (auto& c : cands_) {
        c.first = std::exp(c.first - max_l);
        sum_p += c.first;
    }

    // Min-P pruning: keep tokens with prob >= min_p * max_prob (cands_[0].first == 1.0)
    if (params_.min_p > 0.0f && params_.min_p < 1.0f) {
        float new_sum = 0.0f;
        std::size_t keep = 1;
        for (std::size_t i = 0; i < cands_.size(); ++i) {
            if (i > 0 && cands_[i].first < params_.min_p) break;
            new_sum += cands_[i].first;
            keep = i + 1;
        }
        cands_.resize(keep);
        sum_p = new_sum;
    }

    // Top-P (nucleus) pruning
    if (params_.top_p > 0.0f && params_.top_p < 1.0f) {
        const float cutoff = params_.top_p * sum_p;
        float cum = 0.0f;
        std::size_t keep = 1;
        for (std::size_t i = 0; i < cands_.size(); ++i) {
            cum += cands_[i].first;
            keep = i + 1;
            if (cum >= cutoff) break;
        }
        cands_.resize(keep);
        sum_p = cum;
    }

    std::uniform_real_distribution<float> dist(0.0f, sum_p);
    const float r = dist(rng_);
    float cum = 0.0f;
    for (const auto& c : cands_) {
        cum += c.first;
        if (cum >= r) return c.second;
    }
    return cands_.back().second;
}

}  // namespace iearc
