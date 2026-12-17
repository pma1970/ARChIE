#include "model/tokenizer.hpp"
#include "runtime/sampler.hpp"

#include <iostream>
#include <string>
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
    // 1. Synthetic GPT-2 BPE tokenizer unit test (special tokens + merges + byte round-trip)
    const std::string tok_json = R"({
        "eos_token_id": 10,
        "padding_token_id": 11,
        "tokens": [
            "h", "e", "l", "o", "\u0120", "w", "r", "d",
            "he", "ll", "<|im_end|>", "<|pad|>", "<|im_start|>",
            "hello", "\u0120world", "\u010a"
        ],
        "token_type": [
            1, 1, 1, 1, 1, 1, 1, 1,
            1, 1, 3, 3, 3,
            1, 1, 1
        ],
        "merges": [
            "h e",
            "l l",
            "he ll",
            "hell o",
            "\u0120 w"
        ]
    })";

    auto tok = iearc::BpeTokenizer::from_json(tok_json);
    REQUIRE(tok.vocab_size() == 16, "Vocab size mismatch");
    REQUIRE(tok.is_eos(10), "EOS token check failed");

    const std::string input = "<|im_start|>hello world\n<|im_end|>";
    const auto ids = tok.encode(input, true);
    REQUIRE(!ids.empty(), "Empty encode output");
    REQUIRE(ids.front() == 12, "Expected <|im_start|> id=12 at start");
    REQUIRE(ids.back() == 10, "Expected <|im_end|> id=10 at end");

    const std::string decoded = tok.decode(ids, false);
    REQUIRE(decoded == input, "BPE encode/decode round-trip mismatch: got '" + decoded + "'");
    std::cout << "[PASS] test_bpe_tokenizer_roundtrip\n";

    // 2. Sampler tests (greedy, repetition penalty, stochastic top-k/top-p)
    {
        std::vector<float> logits = {-1.0f, 2.5f, 5.0f, 1.0f};
        iearc::SamplingParams p_greedy{};
        p_greedy.temperature = 0.0f;
        iearc::Sampler s_greedy(p_greedy);
        REQUIRE(s_greedy.sample(logits.data(), logits.size()) == 2, "Greedy argmax failed");

        iearc::SamplingParams p_rep{};
        p_rep.temperature = 0.0f;
        p_rep.repetition_penalty = 3.0f;
        iearc::Sampler s_rep(p_rep);
        std::vector<std::int32_t> recent = {2};
        // 5.0 / 3.0 = 1.66 < 2.5 -> should pick index 1
        REQUIRE(s_rep.sample(logits.data(), logits.size(), &recent) == 1, "Repetition penalty failed");

        iearc::SamplingParams p_stoch{};
        p_stoch.temperature = 0.7f;
        p_stoch.top_k = 2;
        p_stoch.top_p = 0.9f;
        p_stoch.seed = 123;
        iearc::Sampler s_stoch(p_stoch);
        const auto pick = s_stoch.sample(logits.data(), logits.size());
        REQUIRE(pick == 1 || pick == 2, "Top-K=2 sampled out-of-range token");

        // Presence penalty applied ONCE per unique token: 5.0 - 2.0 = 3.0 > 2.5 (still picks 2!)
        iearc::SamplingParams pp_once{};
        pp_once.temperature = 0.0f;
        pp_once.presence_penalty = 2.0f;
        iearc::Sampler s_pp_once(pp_once);
        std::vector<std::int32_t> hist = {2, 2, 2};
        REQUIRE(s_pp_once.sample(logits.data(), logits.size(), &hist) == 2, "Presence penalty applied multiple times");

        // Presence penalty 3.0 shifts 5.0 -> 2.0 < 2.5 (picks 1)
        iearc::SamplingParams pp{};
        pp.temperature = 0.0f;
        pp.presence_penalty = 3.0f;
        iearc::Sampler s_pp(pp);
        REQUIRE(s_pp.sample(logits.data(), logits.size(), &hist) == 1, "Presence penalty failed");

        // Min-P should prune low-probability tail tokens (exp(-2.5)=0.082 < 0.25)
        iearc::SamplingParams mp{};
        mp.temperature = 1.0f;
        mp.top_k = 0;
        mp.top_p = 1.0f;
        mp.min_p = 0.25f;
        mp.seed = 99;
        iearc::Sampler s_mp(mp);
        for (int i = 0; i < 16; ++i) {
            REQUIRE(s_mp.sample(logits.data(), logits.size()) == 2, "Min-P failed to prune tail");
        }
    }
    std::cout << "[PASS] test_sampler\n";
    return 0;
}
