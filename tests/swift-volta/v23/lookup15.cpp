// Exercise the actual prefix matcher without constructing a model. check.sh
// drops the unused inference code at link time.
#include "../../../common/speculative.cpp"

#include <cassert>
#include <cstdio>
#include <random>

// Exhaustive search, including the sampled token, with nearest-match tie break.
static int reference(const llama_tokens & hist, llama_token last) {
    if (last < 0) {
        return -1;
    }
    const int n = int(hist.size());
    int best = 23, source = -1;
    for (int end = n - 4; end >= std::max(0, n - 8192); --end) {
        if (hist[end] != last || hist[end + 1] < 0 || hist[end + 2] < 0 || hist[end + 3] < 0) {
            continue;
        }
        int length = 1;
        while (length < 64 && length <= end && hist[end - length] == hist[n - length]) {
            ++length;
        }
        if (length > best) {
            best = length;
            source = end + 1;
        }
    }
    return source;
}

int main() {
    const auto lookup = common_speculative_impl_draft_mtp_v100::swift15_source;
    assert(lookup({}, 0) == -1);
    assert(lookup(llama_tokens(26, 5), 5) == -1);
    assert(lookup(llama_tokens(27, 5), 5) == 24);
    assert(lookup(llama_tokens(80, 5), 5) == 77);
    assert(lookup(llama_tokens(80, 5), -1) == -1);

    // An older longer match wins unless both lengths reach the cap.
    llama_tokens history(256, 1);
    history[70] = history[190] = 9;
    history[150] = 2;
    assert(lookup(history, 9) == 71);
    history[150] = 1;
    assert(lookup(history, 9) == 191);
    history[193] = -1;
    assert(lookup(history, 9) == 71);
    history.resize(190);
    assert(lookup(history, 9) == 71);

    history.assign(8300, 1);
    history[108] = 9;
    assert(lookup(history, 9) == 109);
    history.push_back(1);
    assert(lookup(history, 9) == -1);

    std::mt19937 rng(173);
    for (int trial = 0; trial < 4096; ++trial) {
        const int n = 160 + rng() % 600;
        history.resize(n);
        for (auto & id : history) {
            id = rng() % 11;
        }
        const int end = 70 + rng() % (n - 150);
        const int count = rng() % 70;
        std::copy_n(history.begin() + end - count, count, history.end() - count);
        if (trial % 8 == 0) {
            history[end + 1 + rng() % 3] = -1;
        }
        const auto last = history[end];
        assert(lookup(history, last) == reference(history, last));
    }
    std::puts("Swift lookup15 passed boundary cases and 4096 comparisons.");
}
