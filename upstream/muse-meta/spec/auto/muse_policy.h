#pragma once
#include <cstdint>

namespace rad {
// Engine-owned. Observe only steady decode steps, never combine histories across waves.
struct MuseLoad {
    int active = 0, longest = 0, emitted = 0;
    uint64_t signature = 0;
    bool decode_only = true;
};

struct MusePolicy {
    int rows = 0, warm = 0, samples = 0, tokens = 0, last_n = 0;
    uint64_t history = 0;
    int64_t since = 0, elapsed = 0;
    double baseline = 0;
    bool probing = false, decided = false;

    static int prior(int n, int context, int previous) {
        if (n <= 0) return 16;
        if (n >= 24 || (previous == 2 && n >= 21)) return 2;
        if (n >= 6 || (previous == 4 && n >= 5)) return 4;
        if (n >= 3 || context >= 49152) return 8;
        return 16;
    }

    int choose(MuseLoad load, int64_t now, bool feedback) {
        const int n = load.active;
        const int base = prior(n, load.longest, rows);
        const bool stable = load.decode_only && n > 0 && n == last_n &&
                            load.signature == history && now > since && now - since < 500000;
        const int64_t dt = now - since;
        last_n = n;
        history = load.signature;
        since = now;
        // One bounded 7-proposal trial for slow, low-yield solo work.
        // Ignore two pipelined steps on entry and after switching.
        if (!stable || !feedback || n != 1 || base != 16) {
            warm = samples = tokens = 0;
            elapsed = 0;
            probing = decided = false;
            return rows = base;
        }
        if (load.emitted < 1 || decided || warm++ < 2) return rows;
        elapsed += dt;
        tokens += load.emitted;
        if (++samples < 12) return rows;
        const double cost = double(elapsed) / tokens;
        if (!probing && tokens < 42 && cost > 6000) {
            baseline = cost;
            probing = true;
            samples = warm = tokens = 0;
            elapsed = 0;
            return rows = 8;
        }
        decided = true;
        return rows = probing && cost < 0.95 * baseline ? 8 : base;
    }
};
}
