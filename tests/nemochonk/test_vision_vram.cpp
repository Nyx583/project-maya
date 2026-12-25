// Project Maya - nemochonk
// CPU-only admission policy tests. No GPU runtime, environment mutation, or model fixtures.
// Build with C++17 and -I src/nemochonk/gpu, then run the resulting executable.
#include "nc_vision_vram.h"

#include <cassert>
#include <cstddef>
#include <iostream>
#include <limits>
#include <string>

int main() {
    constexpr size_t MiB = size_t{1} << 20;
    size_t keep = 0;
    assert(nc::vision_keep_free_bytes(nullptr, keep));
    assert(keep == 32 * MiB);
    assert(nc::vision_keep_free_bytes("2048", keep));
    assert(keep == 2048 * MiB);
    assert(nc::vision_keep_free_bytes("32", keep));
    assert(keep == 32 * MiB);
    assert(nc::vision_keep_free_bytes("0002048", keep));
    assert(keep == 2048 * MiB);
    const size_t max_mib = std::numeric_limits<size_t>::max() >> 20;
    assert(nc::vision_keep_free_bytes(std::to_string(max_mib).c_str(), keep));
    assert(keep == max_mib * MiB);
    // MiB-to-bytes conversion and decimal accumulation must never wrap to a small floor.
    assert(!nc::vision_keep_free_bytes(std::to_string(max_mib + 1).c_str(), keep));
    const std::string too_large = std::to_string(std::numeric_limits<size_t>::max()) + "2048";
    assert(!nc::vision_keep_free_bytes(too_large.c_str(), keep));
    for (const char * invalid : {"", "0", "1", "31", "-1", "+2048", " 2048", "2048 ",
                                 "2048\n", "2048MiB", "2.5", "2e3", "0x800", "nan", "inf",
                                 "18446744073709553664", "999999999999999999999999999999999999"}) {
        keep = 2048 * MiB;
        assert(!nc::vision_keep_free_bytes(invalid, keep));
        assert(keep == 2048 * MiB);  // Rejection does not replace an owner floor with the default.
    }
    assert(nc::vision_keep_free_bytes(nullptr, keep));
    const size_t need = 512 * MiB;
    assert(nc::vision_vram_admits(need + keep, need, keep));
    assert(!nc::vision_vram_admits(need + keep - 1, need, keep));
    assert(nc::vision_keep_free_bytes("2048", keep));
    assert(!nc::vision_vram_admits(need + 32 * MiB, need, keep));
    assert(!nc::vision_vram_admits(need + keep - 1, need, keep));
    assert(nc::vision_vram_admits(need + keep, need, keep));
    assert(nc::vision_vram_admits(need + keep + 1, need, keep));
    const size_t max_bytes = std::numeric_limits<size_t>::max();
    assert(!nc::vision_vram_admits(max_bytes, max_bytes - keep + 1, keep));
    assert(!nc::vision_vram_admits(max_bytes, max_bytes, keep));
    assert(!nc::vision_vram_admits(keep - 1, max_bytes, keep));
    assert(!nc::vision_vram_admits(keep - 1, 0, keep));
    assert(nc::vision_vram_admits(keep, 0, keep));
    assert(nc::vision_vram_admits(max_bytes, max_bytes - keep, keep));
    assert(nc::vision_keep_free_bytes(std::to_string(max_mib).c_str(), keep));
    assert(nc::vision_vram_admits(max_bytes, max_bytes - keep, keep));
    assert(!nc::vision_vram_admits(max_bytes, max_bytes - keep + 1, keep));
    std::cout << "vision VRAM admission tests passed\n";
}
