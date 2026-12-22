#!/usr/bin/env python3
"""Build or verify third_party/delta_fg/DeltaWarp7423.spv from DeltaWarp.comp (-DOPTICAL).

Pipeline:
  1. glslangValidator -V --target-env vulkan1.3 -g0 -DOPTICAL
  2. spirv-opt -O (MUST run before exact_fma so optimizer cannot contract FMA)
  3. exact_fma: decorate every OpExtInst GLSL.std.450 Fma with NoContraction
  4. Static 16-binding remap (Delta-FG bindings -> fork xvk bindings for program 7423)
  5. spirv-val --target-env vulkan1.3
  6. Write/verify third_party/delta_fg/DeltaWarp7423.spv and manifest.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

PROGRAM_ID = 7423
DXIL_SHA256 = "4d0dee8aaa33801a863bd9b531a6713e770d33d2168dbf9dcb7d06ef31301b26"
SOURCE_COMMIT = "e8aaf00"
PUSH_CONSTANT_BYTES = 204
LOCAL_SIZE = "8x16x1"

# Static 16-binding remap: Delta-FG binding -> fork xvk binding (row 7423 in programs.tsv)
BINDING_REMAP: dict[int, int] = {
    0: 0,      # t0  optical flow SSBO
    2: 2,      # t2  frame A sampled image
    3: 3,      # t3  frame B sampled image
    4: 4,      # t4  motion vector sampled image
    5: 5,      # t5  depth sampled image
    6: 6,      # t6  noise/threshold sampled image
    8: 8,      # t8  projected MV SSBO
    20: 64,    # u0  U-Net input storage image
    21: 65,    # u1  optical flow warp A storage image
    22: 66,    # u2  optical flow warp B storage image
    23: 67,    # u3  MV warp A storage image
    24: 68,    # u4  MV warp B storage image
    41: 130,   # b2  weights UBO
    42: 131,   # b3  scale UBO
    43: 132,   # b4  bias UBO
    30: 192,   # s0  sampler
}

EXPECTED_FORK_BINDINGS: list[int] = sorted(BINDING_REMAP.values())

OP_EXT_INST = 12
OP_DECORATE = 71
DECORATION_BINDING = 33
DECORATION_NO_CONTRACTION = 42
GLSL_STD_450_FMA = 50
SPIRV_MAGIC = 0x07230203


def exact_fma(words: list[int]) -> tuple[list[int], int]:
    """Decorate every GLSL.std.450 Fma instruction with NoContraction (matches Delta-FG build_optical.py)."""
    fma_ids: list[int] = []
    first_decorate: int | None = None
    i = 5
    while i < len(words):
        op = words[i] & 0xFFFF
        count = words[i] >> 16
        if count <= 0 or i + count > len(words):
            raise ValueError(f"Malformed SPIR-V instruction at word {i}")
        if op == OP_DECORATE and first_decorate is None:
            first_decorate = i
        if op == OP_EXT_INST and count >= 5 and words[i + 4] == GLSL_STD_450_FMA:
            fma_ids.append(words[i + 2])
        i += count
    if first_decorate is None:
        raise ValueError("SPIR-V module has no OpDecorate section")
    decorations = [w for fid in fma_ids for w in ((3 << 16) | OP_DECORATE, fid, DECORATION_NO_CONTRACTION)]
    return words[:first_decorate] + decorations + words[first_decorate:], len(fma_ids)


def remap_bindings(words: list[int]) -> list[int]:
    """Rewrite OpDecorate Binding using BINDING_REMAP and verify exact 16-binding coverage."""
    out = list(words)
    seen_src: list[int] = []
    seen_dst: list[int] = []
    i = 5
    while i < len(out):
        op = out[i] & 0xFFFF
        count = out[i] >> 16
        if count <= 0 or i + count > len(out):
            raise ValueError(f"Malformed SPIR-V instruction at word {i}")
        if op == OP_DECORATE and count == 4 and out[i + 2] == DECORATION_BINDING:
            src = out[i + 3]
            if src not in BINDING_REMAP:
                raise ValueError(f"Unexpected unmapped DeltaWarp binding {src}")
            dst = BINDING_REMAP[src]
            out[i + 3] = dst
            seen_src.append(src)
            seen_dst.append(dst)
        i += count
    if sorted(seen_src) != sorted(BINDING_REMAP.keys()):
        raise ValueError(f"Source bindings mismatch: got {sorted(seen_src)}, expected {sorted(BINDING_REMAP.keys())}")
    if sorted(seen_dst) != EXPECTED_FORK_BINDINGS:
        raise ValueError(f"Mapped bindings mismatch: got {sorted(seen_dst)}, expected {EXPECTED_FORK_BINDINGS}")
    return out


def inspect_bindings(spv_bytes: bytes) -> list[int]:
    if len(spv_bytes) < 20 or (len(spv_bytes) % 4) != 0:
        raise ValueError(f"Invalid SPIR-V size: {len(spv_bytes)}")
    words = [w for (w,) in struct.iter_unpack("<I", spv_bytes)]
    if words[0] != SPIRV_MAGIC:
        raise ValueError(f"Bad SPIR-V magic: 0x{words[0]:08x}")
    bindings: list[int] = []
    i = 5
    while i < len(words):
        op = words[i] & 0xFFFF
        count = words[i] >> 16
        if count <= 0 or i + count > len(words):
            raise ValueError(f"Malformed SPIR-V instruction at word {i}")
        if op == OP_DECORATE and count == 4 and words[i + 2] == DECORATION_BINDING:
            bindings.append(words[i + 3])
        i += count
    return sorted(bindings)


def compile_delta_warp(comp_path: Path) -> tuple[bytes, int]:
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "raw.spv"
        opt = Path(tmp) / "opt.spv"
        final = Path(tmp) / "final.spv"
        subprocess.run(
            ["glslangValidator", "--quiet", "-V", "--target-env", "vulkan1.3", "-g0", "-DOPTICAL",
             "-o", str(raw), str(comp_path)],
            check=True,
        )
        subprocess.run(["spirv-opt", "-O", str(raw), "-o", str(opt)], check=True)
        words = [w for (w,) in struct.iter_unpack("<I", opt.read_bytes())]
        words, fma_count = exact_fma(words)
        words = remap_bindings(words)
        data = struct.pack(f"<{len(words)}I", *words)
        final.write_bytes(data)
        subprocess.run(["spirv-val", "--target-env", "vulkan1.3", str(final)], check=True)
        return data, fma_count


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def verify_artifacts(delta_dir: Path) -> int:
    spv_path = delta_dir / "DeltaWarp7423.spv"
    manifest_path = delta_dir / "manifest.json"
    if not spv_path.is_file():
        print(f"ERROR: missing {spv_path}", file=sys.stderr)
        return 1
    if not manifest_path.is_file():
        print(f"ERROR: missing {manifest_path}", file=sys.stderr)
        return 1
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    data = spv_path.read_bytes()
    actual_sha = sha256_hex(data)
    actual_bindings = inspect_bindings(data)
    if manifest.get("program") != PROGRAM_ID:
        print(f"ERROR: manifest program {manifest.get('program')} != {PROGRAM_ID}", file=sys.stderr)
        return 1
    if manifest.get("dxil_sha256") != DXIL_SHA256:
        print("ERROR: manifest dxil_sha256 mismatch", file=sys.stderr)
        return 1
    if manifest.get("spv_sha256") != actual_sha:
        print(f"ERROR: spv sha256 mismatch: manifest={manifest.get('spv_sha256')} actual={actual_sha}", file=sys.stderr)
        return 1
    if manifest.get("bytes") != len(data):
        print(f"ERROR: spv bytes mismatch: manifest={manifest.get('bytes')} actual={len(data)}", file=sys.stderr)
        return 1
    if actual_bindings != EXPECTED_FORK_BINDINGS:
        print(f"ERROR: spv bindings mismatch: {actual_bindings} != {EXPECTED_FORK_BINDINGS}", file=sys.stderr)
        return 1
    print(f"OK: DeltaWarp7423.spv ({len(data)} B, sha256={actual_sha[:16]}..., 16 bindings verified)")
    return 0


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Build or verify DeltaWarp7423.spv")
    parser.add_argument("--dir", type=Path, default=repo_root / "third_party" / "delta_fg",
                        help="Directory containing DeltaWarp.comp and outputs")
    parser.add_argument("--check", action="store_true", help="Verify existing DeltaWarp7423.spv against manifest.json")
    args = parser.parse_args()

    delta_dir = args.dir.resolve()
    if args.check:
        return verify_artifacts(delta_dir)

    comp_path = delta_dir / "DeltaWarp.comp"
    if not comp_path.is_file():
        print(f"ERROR: missing {comp_path}", file=sys.stderr)
        return 1

    data, fma_count = compile_delta_warp(comp_path)
    digest = sha256_hex(data)
    spv_path = delta_dir / "DeltaWarp7423.spv"
    spv_path.write_bytes(data)

    manifest = {
        "program": PROGRAM_ID,
        "dxil_sha256": DXIL_SHA256,
        "spv_file": "DeltaWarp7423.spv",
        "spv_sha256": digest,
        "bytes": len(data),
        "push_constant_bytes": PUSH_CONSTANT_BYTES,
        "local_size": LOCAL_SIZE,
        "source_repo": "Valarck82/Delta-FG",
        "source_commit": SOURCE_COMMIT,
        "defines": ["OPTICAL"],
        "fma_no_contraction_count": fma_count,
        "binding_remap": {str(k): v for k, v in sorted(BINDING_REMAP.items())},
        "bindings": EXPECTED_FORK_BINDINGS,
    }
    manifest_path = delta_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"BUILT: {spv_path.name} ({len(data)} B, sha256={digest}, exact_fma={fma_count})")
    return verify_artifacts(delta_dir)


if __name__ == "__main__":
    raise SystemExit(main())
