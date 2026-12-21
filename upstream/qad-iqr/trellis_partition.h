// Whole-run partition for stacked row-parallel gate/up and column-parallel down.
// The caller validates the encoding and includes every layer sharing one workspace.
#pragma once
#include <cstdint>
#include <numeric>
#include <limits>

namespace qad {
struct Span {
    int64_t first, end;
    int64_t size() const { return end - first; }
};

class Partition {
    int64_t width_, quantum_ = 1;
    bool valid_;
public:
    explicit Partition(int64_t width) : width_(width), valid_(width > 0) {}

    // Combine input-column group, rotation and trellis row multiples.
    // A terminal partial run in a stacked matrix can join two logical parts.
    bool require(int64_t multiple) {
        if (!valid_ || multiple <= 0 || width_ % multiple) return valid_ = false;
        // Both factors divide width_, hence the LCM cannot overflow it.
        quantum_ = quantum_ / std::gcd(quantum_, multiple) * multiple;
        return true;
    }
    bool span(int world, int rank, Span& out) const {
        const auto units = width_ / quantum_;
        if (!valid_ || world <= 0 || rank < 0 || rank >= world || units < world)
            return false;
        const auto base = units / world, extra = units % world;
        const auto start = base * rank + (rank < extra ? rank : extra);
        out = {start * quantum_, (start + base + (rank < extra)) * quantum_};
        return true;
    }
};
}  // namespace qad
