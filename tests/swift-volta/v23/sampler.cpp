// Build via sampler.sh. Use real sampler chains with synthetic model outputs.
#include "sampling.h"
#include "llama-checked-topk.h"
#include "reasoning-budget.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>

static struct {
    int                 n_vocab = 512;
    int                 suppressed = 0;
    llama_token         eog = -1;
    std::vector<float>  dense[4];
    float               scores[4 * 64];
    llama_token         ids[4 * 64];
} fixture;

static int32_t top64(llama_context *, int32_t i, const llama_token ** ids, const float ** scores) {
    assert(i >= 0 && i < 4);
    *ids    = fixture.ids + i * 64;
    *scores = fixture.scores + i * 64;
    return 64;
}

// No model or backend is constructed. Keep all sampling, accept and RNG code.
static const auto * vocab = reinterpret_cast<const llama_vocab *>(&fixture);
#define llama_get_model(ctx)                         nullptr
#define llama_model_get_vocab(model)                 (::vocab)
#define llama_vocab_n_tokens(v)                      fixture.n_vocab
#define llama_vocab_get_suppress_tokens(v, n)        (*(n) = fixture.suppressed, nullptr)
#define llama_vocab_is_eog(v, id)                    ((id) == fixture.eog)
#define llama_synchronize(ctx)                       ((void) 0)
#define llama_get_logits_ith(ctx, i)                 fixture.dense[i].data()
#define llama_get_logits_topk_ith                    top64
#define llama_get_sampled_token_ith(ctx, i)          LLAMA_TOKEN_NULL
#define llama_get_sampled_logits_ith(ctx, i)         nullptr
#define llama_get_sampled_probs_ith(ctx, i)          nullptr
#define llama_get_sampled_candidates_ith(ctx, i)     nullptr
#include "../../../common/sampling.cpp"
#include "sampler-server.inc"
#define common_token_to_piece(v, token, special) ((token) == 5 ? "\xc2" : "x")
#include "../../../common/reasoning-budget.cpp"

using sampler_ptr = std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)>;

struct sampler {
    sampler_ptr    chain{llama_sampler_chain_init(llama_sampler_chain_default_params()), llama_sampler_free};
    common_sampler s{{}, nullptr, nullptr, chain.get(), ring_buffer<llama_token>(512), {}, {}, {}};

    sampler(int k, unsigned seed, float penalty, const std::vector<llama_logit_bias> & bias) {
        auto & p = s.params;
        p.top_k = k;
        p.temp = 0.5f;
        p.penalty_present = penalty;
        p.logit_bias = bias;
        if (penalty > 0) {
            p.penalty_repeat = seed % 2 ? 1.13f : 1.f;
            p.penalty_freq   = seed % 3 ? 0.075f : 0.f;
            llama_sampler_chain_add(s.chain, llama_sampler_init_penalties(fixture.n_vocab, p.penalty_last_n,
                                                                         p.penalty_repeat, p.penalty_freq, penalty));
        }
        if (!bias.empty()) {
            s.n_logit_bans = std::all_of(bias.begin(), bias.end(), [](auto b) { return b.bias == -INFINITY; })
                                 ? int(bias.size()) : -1;
            llama_sampler_chain_add(s.chain, llama_sampler_init_logit_bias(fixture.n_vocab, int(bias.size()), bias.data()));
        }
        llama_sampler_chain_add(s.chain, llama_sampler_init_top_k(k));
        llama_sampler_chain_add(s.chain, llama_sampler_init_top_p(0.95f, 1));
        llama_sampler_chain_add(s.chain, llama_sampler_init_min_p(0.005f, 1));
        llama_sampler_chain_add(s.chain, llama_sampler_init_temp(p.temp));
        llama_sampler_chain_add(s.chain, llama_sampler_init_dist(seed));
    }
};

static void eligibility() {
    float upper = -1.f;
    sampler soft(20, 1, 0, {{0, 0.25f}, {1, -0.5f}});
    auto & p = soft.s.params;
    const auto bias = [&] { return swift18_soft(&soft.s, vocab, upper); };
    assert(!common_sampler_can_sparse_reject(&soft.s));
    assert(bias() == llama_sampler_chain_get(soft.s.chain, 0) && upper == 0.25f);
    assert(!swift18_soft(&soft.s, nullptr, upper));
    fixture.suppressed = 1;
    assert(!bias());
    fixture.suppressed = 0;
    for (auto b : std::vector<llama_logit_bias>{{-1, 1}, {512, 1}, {1, 0}, {0, 101}, {0, -101},
                                                {0, NAN}, {0, -INFINITY}, {0, INFINITY}}) {
        p.logit_bias[0] = b;
        assert(!bias());
    }
    p.logit_bias.clear();
    assert(!bias());
    for (int i = 0; i < 32; ++i) {
        p.logit_bias.push_back({i, -100.f});
    }
    assert(bias() && upper == 0.f);
    p.logit_bias.push_back({32, 0.f});
    assert(!bias());
    p.logit_bias.pop_back();
    p.penalty_freq = 0.1f;
    assert(!bias());

    sampler penalties(20, 1, 0.1f, {});
    auto & q = penalties.s.params;
    const auto pen = [&] { return swift17_penalties(&penalties.s); };
    assert(pen() == llama_sampler_chain_get(penalties.s.chain, 0));
    for (int n : {-1, 0, 513}) {
        q.penalty_last_n = n;
        assert(!pen());
    }
    q.penalty_last_n = 512;
    for (float repeat : {0.9f, 8.1f, NAN}) {
        q.penalty_repeat = repeat;
        assert(!pen());
    }
    q.penalty_repeat = 8.f;
    q.penalty_freq = -0.1f;
    assert(!pen());
    q.penalty_freq = 16.f;
    q.penalty_present = 16.f;
    assert(pen());
    q.penalty_present = 16.1f;
    assert(!pen());
    q.penalty_present = 0.1f;
    penalties.s.n_logit_bans = 1;
    assert(!pen());
    penalties.s.n_logit_bans = 0;
    q.top_k = 64;
    assert(!pen());
    q.top_k = 20;
    q.backend_sampling = true;
    assert(!pen());
    q.backend_sampling = false;
    q.n_probs = 1;
    assert(!pen());
    q.n_probs = 0;
    assert(pen());
}

static void boundaries() {
    float scores[128];
    llama_token ids[128];
    for (int j = 0; j < 128; ++j) {
        ids[j] = j % 64;
        scores[j] = float(100 - ids[j]);
    }
    assert(llama_topk_row_is_unique(scores, 64, 63, 1.f));
    assert(!llama_topk_row_is_unique(scores, 64, 64, 1.f));
    assert(!llama_topk_row_is_unique(scores, 64, 0, 1.f));
    assert(!llama_topk_row_is_unique(scores, 64, 2, NAN));
    assert(!llama_topk_row_is_unique(scores, 64, 2, INFINITY));
    scores[2] = scores[1];
    assert(!llama_topk_row_is_unique(scores, 64, 2, 1.f));
    scores[2] = 98.f;

    // Accepting ID 0 in the clone creates a tie only in the second row.
    sampler penalty(2, 6, 1.f, {});
    llama_tokens draft{0};
    swift17_round check{swift17_penalties(&penalty.s), &draft, 2};
    assert(!check.valid(&check, scores, ids, 64, 2));
    scores[64] = 100.5f;
    assert(check.valid(&check, scores, ids, 64, 2));
    assert(!check.valid(&check, scores, ids, 63, 2));
    assert(!check.valid(&check, scores, ids, 64, 3));
    assert(!check.valid(&check, scores, ids, 64, 1));
    scores[64 + 63] = 0.f;
    assert(!check.valid(&check, scores, ids, 64, 2));
    scores[64 + 63] = 37.f;

    // A discarded token may tie or displace rank two after a positive bias.
    for (float bias : {61.5f, 62.f, 63.f}) {
        sampler soft(2, 1, 0, {{200, bias}});
        float upper = 0;
        auto * modifier = swift18_soft(&soft.s, vocab, upper);
        assert(modifier && upper == bias);
        swift17_round r{modifier, &draft, 2, upper};
        assert(r.valid(&r, scores, ids, 64, 2) == (bias < 62.f));
    }
}

static bool passthrough(common_sampler & s) {
    llama_token_data buf[] = {{0, 1.f, 0.f}, {1, 2.f, 0.f}};
    llama_token_data_array row{buf, 2, -1, false};
    llama_sampler_apply(s.rbudget, &row);
    return !grammar_should_apply(&s) && buf[0].logit == 1.f && buf[1].logit == 2.f &&
           common_reasoning_budget_get_state(s.rbudget) != REASONING_BUDGET_WAITING_UTF8;
}

static void budgets() {
    sampler fixture_sampler(20, 1, 0, {});
    auto & s = fixture_sampler.s;
    int passed = 0, blocked = 0, lazy = 0;
    for (int grammar = 0; grammar < 2; ++grammar) {
        s.grmr = grammar ? s.chain : nullptr;
        s.params.grammar_lazy = true;
        for (int limit = 0; limit <= 6; ++limit) {
            for (int initial = 0; initial <= REASONING_BUDGET_DONE; ++initial) {
                for (int prefix = -1; prefix < 7; ++prefix) {
                    sampler_ptr start(common_reasoning_budget_init(vocab, {{1, 2}}, {{3, 4}, {6}}, {3, 4}, limit,
                                                                  common_reasoning_budget_state(initial)),
                                      llama_sampler_free);
                    if (prefix >= 0) {
                        llama_sampler_accept(start.get(), prefix);
                    }
                    s.rbudget = start.get();
                    assert(!common_sampler_can_sparse_reject(&s));
                    assert(!swift_budget17_safe(&s, {}));
                    assert(!swift_budget17_safe(&s, {-1}));
                    assert(!swift_budget17_safe(&s, {1, 2, 3, 4}));
                    for (int v = 0; v < 343; ++v) {
                        const llama_tokens draft{v % 7, v / 7 % 7, v / 49};
                        sampler_ptr budget(llama_sampler_clone(start.get()), llama_sampler_free);
                        s.rbudget = budget.get();
                        const auto & state = *static_cast<common_reasoning_budget_ctx *>(s.rbudget->ctx);
                        const auto snapshot = state;
                        const bool ok = swift_budget17_safe(&s, draft);
                        assert(state.state == snapshot.state && state.remaining == snapshot.remaining &&
                               state.force_pos == snapshot.force_pos && state.end_match == snapshot.end_match &&
                               state.start_matcher.state == snapshot.start_matcher.state &&
                               state.end_matcher.state == snapshot.end_matcher.state);
                        bool expected = passthrough(s);
                        for (auto id : draft) {
                            llama_sampler_accept(s.rbudget, id);
                            expected = expected && passthrough(s);
                        }
                        assert(ok == expected);
                        if (ok) {
                            ++passed;
                            lazy += grammar;
                        } else {
                            ++blocked;
                        }
                    }
                }
            }
        }
    }
    s.rbudget = s.chain;
    s.params.grammar_lazy = false;
    assert(!swift_budget17_eligible(&s));
    s.grmr = nullptr;
    assert(swift_budget17_eligible(&s));
    s.params.reasoning_control = true;
    assert(!swift_budget17_eligible(&s));
    assert(passed && blocked && lazy && passed + blocked == 192080);
    std::printf("Budgets: %d allowed (%d with lazy grammar), %d fallbacks.\n", passed, lazy, blocked);
}

static void make_rows(std::mt19937 & rng, int n) {
    fixture.n_vocab = n;
    fixture.eog = -1;
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    for (int row = 0; row < 4; ++row) {
        std::shuffle(order.begin(), order.end(), rng);
        fixture.dense[row].resize(n);
        for (int j = 0; j < n; ++j) {
            const float score = (row % 2 ? 1.f : -0.23f) - float(j) * 0.00719f;
            fixture.dense[row][order[j]] = score;
            if (j < 64) {
                fixture.scores[64 * row + j] = score;
                fixture.ids[64 * row + j] = order[j];
            }
        }
    }
}

static void parity() {
    std::mt19937 rng(122021);
    int matched[3] = {}, rejected[3] = {}, full_vocab = 0, tokens = 0;
    for (int trial = 0; trial < 1536; ++trial) {
        const int n = trial < 18 ? 248320 : 1536;
        make_rows(rng, n);
        const int k = trial % 7 == 0 ? 60 : 1 + rng() % 45;
        const int mode = trial % 3;
        const auto * ids = fixture.ids;
        std::vector<llama_logit_bias> bias;
        float penalty = 0.f;
        if (mode == 0) {
            bias = {{ids[0], -INFINITY}, {ids[1], -INFINITY}, {ids[2], -INFINITY}};
        } else if (mode == 1) {
            penalty = trial % 2 ? 0.15f : 0.42f;
        } else {
            bias = {{ids[5], 0.05f}, {ids[2], -0.12f}, {ids[12], trial % 4 ? 0.1f : 100.f}};
        }
        sampler full(k, trial, penalty, bias), fast(k, trial, penalty, bias), teacher(k, trial, penalty, bias);
        for (int i = 0; i < 96; ++i) {
            const int id = trial % 4 == 0 ? ids[i % 64] : ids[rng() % 256];
            for (auto * s : {&full.s, &fast.s, &teacher.s}) {
                common_sampler_accept(s, id, true);
            }
        }
        const int depth = 1 + (trial / 3) % 3;
        llama_tokens draft;
        for (int i = 0; i < depth; ++i) {
            const auto t = common_sampler_sample(&teacher.s, nullptr, i, false);
            common_sampler_accept(&teacher.s, t, true);
            draft.push_back(trial % 4 == i ? (t + 1) % n : t);
            if (trial % 13 == i) {
                fixture.eog = t;
            }
        }
        const int width = mode == 0 ? common_sampler_sparse_k(&fast.s) : k;
        assert(width == k + (mode == 0 ? 3 : 0));
        for (int i = 0; i <= depth; ++i) {
            assert(llama_topk_row_is_unique(fixture.scores + 64 * i, 64, width, 1.f));
        }
        if (mode != 0) {
            float upper = 0;
            auto * modifier = mode == 1 ? swift17_penalties(&fast.s) : swift18_soft(&fast.s, vocab, upper);
            assert(modifier);
            swift17_round probe{modifier, &draft, k, upper};
            if (!probe.valid(&probe, fixture.scores, ids, 64, depth + 1)) {
                ++rejected[mode];
                continue;
            }
        }
        std::vector<int32_t> idx(depth + 1);
        std::iota(idx.begin(), idx.end(), 0);
        const auto expected = common_sampler_sample_and_accept_n(&full.s, nullptr, idx, draft, false);
        const auto actual = swift_checked_sample(&fast.s, nullptr, idx, draft);
        assert(expected == actual && full.s.prev.to_vector() == fast.s.prev.to_vector());
        // Subsequent draws detect consumption of the live sampler during probing.
        for (int i = 0; i < 4; ++i) {
            const auto a = common_sampler_sample(&full.s, nullptr, i, false);
            const auto b = common_sampler_sample(&fast.s, nullptr, i, false);
            assert(a == b && full.s.cur_p.size == fast.s.cur_p.size);
            for (size_t j = 0; j < full.s.cur_p.size; ++j) {
                const auto & x = full.s.cur_p.data[j];
                const auto & y = fast.s.cur_p.data[j];
                assert(x.id == y.id && x.logit == y.logit && x.p == y.p);
            }
        }
        tokens += int(actual.size());
        ++matched[mode];
        full_vocab += n == 248320;
    }
    assert(matched[0] == 512 && matched[1] > 100 && matched[2] > 100);
    assert(rejected[1] > 0 && rejected[2] > 0 && full_vocab > 0);
    std::printf("Identical draws: bans %d, penalties %d, bias %d (%d tokens, %d rounds at 248320 entries). "
                "Fallbacks: penalties %d, bias %d.\n", matched[0], matched[1], matched[2], tokens, full_vocab,
                rejected[1], rejected[2]);
}

int main() {
    eligibility();
    boundaries();
    budgets();
    parity();
}
