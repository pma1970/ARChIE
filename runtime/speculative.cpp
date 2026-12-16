#include "runtime/speculative.hpp"

#include <algorithm>

namespace iearc {

void NGramDrafter::draft(
    const std::vector<std::int32_t>& history,
    std::vector<std::int32_t>& out_draft) const {
    out_draft.clear();
    const std::size_t len = history.size();
    if (len < min_ngram_ + 1 || max_draft_ == 0) {
        return;
    }

    const std::size_t max_n = std::min(max_ngram_, len - 1);
    const std::int32_t last_tok = history[len - 1];

    // Prefer longer n-grams first (higher precision) and newest occurrences first (higher locality)
    for (std::size_t n = max_n; n >= min_ngram_; --n) {
        const std::size_t suffix_start = len - n;
        // Candidate match starts at `pos` where `pos + n < len` (must have at least 1 continuation token)
        const std::size_t max_pos = len - n - 1;
        for (std::size_t rev = 0; rev <= max_pos; ++rev) {
            const std::size_t pos = max_pos - rev;
            if (history[pos + n - 1] != last_tok) {
                continue;
            }
            bool match = true;
            for (std::size_t k = 0; k + 1 < n; ++k) {
                if (history[pos + k] != history[suffix_start + k]) {
                    match = false;
                    break;
                }
            }
            if (match) {
                const std::size_t avail = len - (pos + n);
                const std::size_t count = std::min(max_draft_, avail);
                out_draft.reserve(count);
                for (std::size_t d = 0; d < count; ++d) {
                    out_draft.push_back(history[pos + n + d]);
                }
                return;
            }
        }
    }
}

}  // namespace iearc
