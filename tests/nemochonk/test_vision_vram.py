"""Offline GPU-vision admission checks; no device access or inference."""

import os
from pathlib import Path
import re
import shlex
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[2]


def test_cpu_vision_vram_policy():
    with tempfile.TemporaryDirectory(prefix="nc-vision-vram-", dir=os.environ.get("TMPDIR")) as td:
        binary = Path(td) / "test_vision_vram"
        subprocess.run(
            [*shlex.split(os.environ.get("CXX", "c++")), "-std=c++17", "-Wall", "-Wextra",
             "-Werror", "-pedantic", "-I", str(ROOT / "src/nemochonk/gpu"),
             str(ROOT / "tests/nemochonk/test_vision_vram.cpp"), "-o", str(binary)],
            check=True,
        )
        subprocess.run([str(binary)], check=True)


def test_gpu_admission_is_wired_before_allocations():
    # Source-level integration guard only; hardware execution belongs to the rollout owner.
    source = (ROOT / "src/nemochonk/gpu/nc_vision_gpu.cu").read_text()
    admission = source[source.index("// Decide GPU vs CPU"):source.index("VisGpuArena arena(")]
    assert '#include "nc_vision_vram.h"' in source
    assert re.search(
        r'if \(!vision_keep_free_bytes\(std::getenv\("MAYA_NC_VISION_KEEP_FREE_MIB"\), headroom\)\)'
        r'\s*\{[^}]*return false;', admission
    ), "invalid env must reject GPU admission, not use a smaller default"
    assert re.search(r'if \(me != cudaSuccess \|\| total_b == 0\)\s*\{[^}]*return false;', admission)
    assert re.search(r'if \(!vision_vram_admits\(free_b, need_bytes, headroom\)\)\s*\{[^}]*return false;', admission)
    assert "need_bytes + headroom" not in admission, "avoid size_t wrap even in diagnostics"
    assert "if (overflow_bytes > 0u)" not in admission, "enforce the floor even when shared scratch covers all allocations"
