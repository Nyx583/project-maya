// Project Maya - nemochonk
// Pure CPU policy shared with on-demand GPU vision admission.
#pragma once

#include <cstddef>
#include <limits>

namespace nc {

// MAYA_NC_VISION_KEEP_FREE_MIB: unset preserves the 32 MiB minimum; an explicit
// value must be decimal MiB in [32, SIZE_MAX >> 20]. Invalid (including empty)
// values fail closed so a typo cannot silently weaken an owner's VRAM floor.
inline bool vision_keep_free_bytes(const char * value, size_t & bytes) {
    if (value == nullptr) {
        bytes = size_t{32} << 20;
        return true;
    }
    size_t mib = 0;
    for (const char * p = value; *p; ++p) {
        if (*p < '0' || *p > '9') { return false; }
        const size_t digit = static_cast<size_t>(*p - '0');
        const size_t max_mib = std::numeric_limits<size_t>::max() >> 20;
        if (mib > (max_mib - digit) / 10) { return false; }
        mib = mib * 10 + digit;
    }
    if (mib < 32) { return false; }
    bytes = mib << 20;
    return true;
}

// Subtract only after checking the floor: need + keep may overflow size_t.
inline bool vision_vram_admits(size_t free_bytes, size_t need_bytes, size_t keep_free_bytes) {
    return free_bytes >= keep_free_bytes && need_bytes <= free_bytes - keep_free_bytes;
}

}  // namespace nc
