// CPU smoke test. Run with a fresh empty scratch directory as cwd.
#include "lq_hess.h"
#include <cassert>
#include <fstream>
#include <unistd.h>

int main() {
    using lq::calib_file_id;
    std::ofstream("gram.r0.a.bin").put('a');
    assert(calib_file_id(".", "a").empty());
    assert(link("gram.r0.a.bin", "gram.r0.b.bin") == 0);
    const auto id = calib_file_id(".", "a");
    assert(!id.empty() && id == calib_file_id(".", "b"));
    for (auto file : {"gram.r0.b.part.bin", "gram.r1.b.bin", "gram.r15.b.part.bin",
                      "gram.r12.b.bin"}) {
        std::ofstream(file).put('x');
        assert(calib_file_id(".", "b").empty());
        assert(calib_file_id(".", "a") == id);
        assert(unlink(file) == 0);
    }
    assert(calib_file_id(".", "missing").empty());
    assert(calib_file_id(nullptr, "a").empty());
}
