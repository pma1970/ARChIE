#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace iearc {

struct SpeculativeStats {
    std::uint64_t verify_steps = 0;
    std::uint64_t drafted_tokens = 0;
    std::uint64_t accepted_tokens = 0;
    std::uint64_t fallback_m1_steps = 0;

    double acceptance_rate() const noexcept {
        return drafted_tokens > 0
            ? static_cast<double>(accepted_tokens) / static_cast<double>(drafted_tokens)
            : 0.0;
    }
};

// Zero-memory-overhead N-Gram Prompt-Lookup Drafter tailored for coding workloads
// (code edits, refactoring, symbol reuse, XML/JSON tool calls).
// Searches the token history newest-first for the longest matching suffix n-gram
// (max_ngram down to min_ngram) and proposes up to `max_draft` continuation tokens.
class NGramDrafter {
public:
    NGramDrafter(
        std::size_t max_draft = 4,
        std::size_t min_ngram = 2,
        std::size_t max_ngram = 4)
        : max_draft_(max_draft),
          min_ngram_(min_ngram),
          max_ngram_(max_ngram) {}

    // Populates `out_draft` with 0..max_draft candidate tokens following `history.back()`.
    void draft(const std::vector<std::int32_t>& history, std::vector<std::int32_t>& out_draft) const;

    std::size_t max_draft() const noexcept { return max_draft_; }

private:
    std::size_t max_draft_ = 4;
    std::size_t min_ngram_ = 2;
    std::size_t max_ngram_ = 4;
};

}  // namespace iearc
