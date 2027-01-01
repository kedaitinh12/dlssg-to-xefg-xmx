#!/usr/bin/env python3
"""Build or verify Delta-FG warp artifacts:
  - W1  (Vulkan): third_party/delta_fg/DeltaWarp7423.spv from DeltaWarp.comp (-DOPTICAL)
  - W1b (D3D12):  third_party/delta_fg/DeltaWarp4d0dee8a.dxil from DeltaWarp.hlsl (cs_6_4)

Vulkan pipeline:
  1. glslangValidator -V --target-env vulkan1.3 -g0 -DOPTICAL
  2. spirv-opt -O (MUST run before exact_fma so optimizer cannot contract FMA)
  3. exact_fma: decorate every OpExtInst GLSL.std.450 Fma with NoContraction
  4. Static 16-binding remap (Delta-FG bindings -> fork xvk bindings for program 7423)
  5. spirv-val --target-env vulkan1.3

D3D12 pipeline:
  1. Verify dxil.dll (Windows) or libdxil.so (Linux) is present beside dxc so DXIL is signed
  2. dxc -T cs_6_4 -E main -O3 -opt-disable aggressive-reassociation -Fo DeltaWarp4d0dee8a.dxil DeltaWarp.hlsl
  3. Verify DXBC magic, non-zero 16-byte digest, DXIL/PSV0/RTS0 parts, RTS0 v1.1 layout,
     PSV0 numthreads (8, 16, 1), and SHA-256 against manifest.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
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
DXIL_FILE = "DeltaWarp4d0dee8a.dxil"
DXIL_DXC_VERSION = "v1.10.2611"
# Without that one dxc works a * b * c out as (a * c) * b. XeFG's shaders keep the order, and where the output is exactly 1.5 times the
# motion vectors (Quality at 1080p and 4K) a pixel right between two of them takes the other one. Found by Valarck82/Delta-FG, build 70.
DXC_ORDER = ["-opt-disable", "aggressive-reassociation"]
DXIL_DXC_CMD = "dxc -T cs_6_4 -E main -O3 -opt-disable aggressive-reassociation -Fo DeltaWarp4d0dee8a.dxil DeltaWarp.hlsl"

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

# Expected RTS0 v1.1 layout of 4d0dee8a (7 params, flags 0, 1 static sampler s0):
# Range tuple: (range_type, num_descriptors, base_reg, space, flags)
# range_type: 0=SRV, 1=UAV, 2=CBV
EXPECTED_RTS0_BYTES = 604
EXPECTED_RTS0_TABLES: dict[int, list[tuple[int, int, int, int, int]]] = {
    0: [
        (0, 1, 0, 0, 0),
        (0, 1, 8, 0, 0),
        (1, 1, 0, 0, 0),
        (1, 1, 1, 0, 0),
        (1, 1, 2, 0, 0),
        (1, 1, 3, 0, 0),
        (1, 1, 4, 0, 0),
    ],
    1: [(0, 1, 2, 0, 0)],
    2: [(0, 1, 3, 0, 0)],
    3: [(0, 1, 4, 0, 0)],
    4: [(0, 1, 5, 0, 0)],
    5: [
        (2, 1, 1, 0, 0),
        (2, 1, 2, 0, 0),
        (2, 1, 3, 0, 0),
        (2, 1, 4, 0, 0),
        (0, 1, 6, 0, 0),
    ],
}
EXPECTED_RTS0_CONSTS = (6, 0, 51)  # b6, space 0, 51 32-bit constants
# Static sampler s0: MIN_MAG_MIP_LINEAR(0x15), CLAMP(3), CLAMP(3), WRAP(1),
# maxAniso=16, LESS_EQUAL(4), OPAQUE_WHITE(2), minLOD=0.0, s0 space 0
EXPECTED_RTS0_SAMPLER = {
    "filter": 0x15,
    "address_u": 3,
    "address_v": 3,
    "address_w": 1,
    "max_anisotropy": 16,
    "comparison_func": 4,
    "border_color": 2,
    "shader_register": 0,
    "register_space": 0,
}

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


def parse_dxbc_parts(dxil_bytes: bytes) -> tuple[bytes, dict[str, bytes]]:
    if len(dxil_bytes) < 32:
        raise ValueError(f"DXIL too small: {len(dxil_bytes)} B")
    if dxil_bytes[:4] != b"DXBC":
        raise ValueError(f"Bad DXBC magic: {dxil_bytes[:4]!r}")
    digest = dxil_bytes[4:20]
    _ver, total_sz, part_count = struct.unpack_from("<III", dxil_bytes, 20)
    if total_sz != len(dxil_bytes):
        raise ValueError(f"DXBC total_size mismatch: header={total_sz} actual={len(dxil_bytes)}")
    if 32 + part_count * 4 > len(dxil_bytes):
        raise ValueError(f"DXBC part table truncated: count={part_count}")
    offsets = struct.unpack_from(f"<{part_count}I", dxil_bytes, 32)
    parts: dict[str, bytes] = {}
    for off in offsets:
        if off + 8 > len(dxil_bytes):
            raise ValueError(f"DXBC part offset out of range: {off}")
        fourcc = dxil_bytes[off:off + 4].decode("ascii", "replace")
        sz, = struct.unpack_from("<I", dxil_bytes, off + 4)
        if off + 8 + sz > len(dxil_bytes):
            raise ValueError(f"DXBC part {fourcc} truncated: off={off} sz={sz}")
        parts[fourcc] = dxil_bytes[off + 8:off + 8 + sz]
    return digest, parts


def verify_rts0(rts: bytes) -> None:
    if len(rts) < 24:
        raise ValueError(f"RTS0 too small: {len(rts)} B")
    rs_ver, num_params, params_off, num_samplers, samplers_off, rs_flags = struct.unpack_from("<IIIIII", rts, 0)
    if rs_ver != 2:
        raise ValueError(f"RTS0 version {rs_ver} != 2 (v1.1)")
    if rs_flags != 0:
        raise ValueError(f"RTS0 root flags 0x{rs_flags:x} != 0")
    if num_params != 7:
        raise ValueError(f"RTS0 param count {num_params} != 7")
    if num_samplers != 1:
        raise ValueError(f"RTS0 static sampler count {num_samplers} != 1")

    for idx in range(num_params):
        ptype, _pvis, poff = struct.unpack_from("<III", rts, params_off + idx * 12)
        if idx in EXPECTED_RTS0_TABLES:
            if ptype != 0:
                raise ValueError(f"RTS0 param[{idx}] type {ptype} != 0 (DESCRIPTOR_TABLE)")
            nranges, roff = struct.unpack_from("<II", rts, poff)
            actual_ranges: list[tuple[int, int, int, int, int]] = []
            for j in range(nranges):
                rtype, ndesc, breg, space, rflags, _off_in_table = struct.unpack_from("<IIIIII", rts, roff + j * 24)
                actual_ranges.append((rtype, ndesc, breg, space, rflags))
            if actual_ranges != EXPECTED_RTS0_TABLES[idx]:
                raise ValueError(f"RTS0 param[{idx}] mismatch: actual={actual_ranges} expected={EXPECTED_RTS0_TABLES[idx]}")
        elif idx == 6:
            if ptype != 1:
                raise ValueError(f"RTS0 param[6] type {ptype} != 1 (32BIT_CONSTANTS)")
            sreg, space, nvals = struct.unpack_from("<III", rts, poff)
            if (sreg, space, nvals) != EXPECTED_RTS0_CONSTS:
                raise ValueError(f"RTS0 param[6] consts {(sreg, space, nvals)} != {EXPECTED_RTS0_CONSTS}")

    (flt, au, av, aw, _miplod, aniso, cmpf, border, minlod, maxlod, sreg, space, _svis) = struct.unpack_from(
        "<IIIIfIIIffIII", rts, samplers_off
    )
    actual_smp = {
        "filter": flt,
        "address_u": au,
        "address_v": av,
        "address_w": aw,
        "max_anisotropy": aniso,
        "comparison_func": cmpf,
        "border_color": border,
        "shader_register": sreg,
        "register_space": space,
    }
    if actual_smp != EXPECTED_RTS0_SAMPLER:
        raise ValueError(f"RTS0 sampler[0] mismatch: actual={actual_smp} expected={EXPECTED_RTS0_SAMPLER}")
    if minlod != 0.0 or maxlod < 1e30:
        raise ValueError(f"RTS0 sampler[0] LOD mismatch: min={minlod} max={maxlod}")


def verify_psv0(psv: bytes) -> tuple[int, int, int]:
    if len(psv) < 52:
        raise ValueError(f"PSV0 too small: {len(psv)} B")
    info_sz, = struct.unpack_from("<I", psv, 0)
    if info_sz < 48 or 4 + info_sz > len(psv):
        raise ValueError(f"PSV0 info_size invalid: {info_sz} (len={len(psv)})")
    # PSVRuntimeInfo2 NumThreadsX/Y/Z sit at byte offset 36 inside PSVRuntimeInfo
    tx, ty, tz = struct.unpack_from("<III", psv, 4 + 36)
    if (tx, ty, tz) != (8, 16, 1):
        raise ValueError(f"PSV0 NumThreads {(tx, ty, tz)} != (8, 16, 1)")
    return tx, ty, tz


def parse_psv0_resources(psv: bytes) -> tuple[int, list[tuple[int, ...]]]:
    """Parse PSV0 resource binding table (PSVResourceBindInfo0=16B or PSVResourceBindInfo1=24B)."""
    if len(psv) < 12:
        raise ValueError(f"PSV0 too small: {len(psv)} B")
    info_sz, = struct.unpack_from("<I", psv, 0)
    off = 4 + info_sz
    if off + 4 > len(psv):
        raise ValueError(f"PSV0 truncated before resource_count (info_sz={info_sz}, len={len(psv)})")
    res_count, = struct.unpack_from("<I", psv, off)
    off += 4
    if res_count == 0:
        return 0, []
    if off + 4 > len(psv):
        raise ValueError(f"PSV0 truncated before resource_size (res_count={res_count})")
    res_size, = struct.unpack_from("<I", psv, off)
    off += 4
    if res_size < 16 or (res_size % 4) != 0 or off + res_count * res_size > len(psv):
        raise ValueError(f"PSV0 invalid resource table: count={res_count} size={res_size} len={len(psv)}")
    nwords = min(res_size // 4, 6)
    entries: list[tuple[int, ...]] = []
    for i in range(res_count):
        entries.append(struct.unpack_from(f"<{nwords}I", psv, off + i * res_size))
    return res_size, entries


def compare_against_orig(dxil_bytes: bytes, orig_bytes: bytes) -> dict[str, object]:
    """Compare RTS0 byte-for-byte and PSV0 resource binding table against original 4d0dee8a DXBC."""
    _, cur_parts = parse_dxbc_parts(dxil_bytes)
    _, orig_parts = parse_dxbc_parts(orig_bytes)
    for req in ("RTS0", "PSV0"):
        if req not in cur_parts:
            raise ValueError(f"Override DXIL missing {req}")
        if req not in orig_parts:
            raise ValueError(f"Original DXBC missing {req}")

    cur_rts = cur_parts["RTS0"]
    orig_rts = orig_parts["RTS0"]
    if len(cur_rts) != EXPECTED_RTS0_BYTES or len(orig_rts) != EXPECTED_RTS0_BYTES:
        raise ValueError(
            f"RTS0 byte length mismatch: override={len(cur_rts)} B, orig={len(orig_rts)} B, expected={EXPECTED_RTS0_BYTES} B"
        )
    if cur_rts != orig_rts:
        first_diff = next((i for i, (a, b) in enumerate(zip(cur_rts, orig_rts)) if a != b), -1)
        raise ValueError(
            f"RTS0 byte-for-byte mismatch at offset {first_diff} "
            f"(override=0x{cur_rts[first_diff]:02x}, orig=0x{orig_rts[first_diff]:02x})"
        )

    cur_rsz, cur_res = parse_psv0_resources(cur_parts["PSV0"])
    orig_rsz, orig_res = parse_psv0_resources(orig_parts["PSV0"])
    cmp_words = min(cur_rsz, orig_rsz) // 4 if (cur_res and orig_res) else 4
    cur_norm = sorted(r[:cmp_words] for r in cur_res)
    orig_norm = sorted(r[:cmp_words] for r in orig_res)
    if cur_norm != orig_norm:
        only_cur = [r for r in cur_norm if r not in orig_norm]
        only_orig = [r for r in orig_norm if r not in cur_norm]
        raise ValueError(
            f"PSV0 resource table mismatch (override={len(cur_res)}, orig={len(orig_res)}): "
            f"only_in_override={only_cur} only_in_orig={only_orig}"
        )
    return {
        "rts0_bytes": len(cur_rts),
        "psv0_resources": len(cur_res),
        "psv0_cmp_words": cmp_words,
    }


def verify_dxil_binary(dxil_bytes: bytes) -> dict[str, object]:
    digest, parts = parse_dxbc_parts(dxil_bytes)
    if not any(digest):
        raise ValueError("DXIL digest (bytes 4..19) is all zeros (unsigned DXIL; dxil.dll / libdxil.so missing?)")
    for req in ("DXIL", "PSV0", "RTS0"):
        if req not in parts:
            raise ValueError(f"DXIL missing required part {req} (found {sorted(parts.keys())})")
    if len(parts["RTS0"]) != EXPECTED_RTS0_BYTES:
        raise ValueError(f"RTS0 size {len(parts['RTS0'])} B != {EXPECTED_RTS0_BYTES} B")
    verify_rts0(parts["RTS0"])
    threads = verify_psv0(parts["PSV0"])
    return {
        "digest": digest.hex(),
        "parts": sorted(parts.keys()),
        "rts0_bytes": len(parts["RTS0"]),
        "numthreads": threads,
    }


def check_dxc_signer(dxc_path: Path) -> None:
    """Verify dxil.dll (Windows) or libdxil.so (Linux) is present beside dxc so DXIL will be signed."""
    dxc_resolved = dxc_path.resolve()
    if os.name == "nt" or dxc_resolved.suffix.lower() == ".exe":
        signer = dxc_resolved.parent / "dxil.dll"
        if not signer.is_file():
            raise FileNotFoundError(f"Missing dxil.dll next to {dxc_resolved} (required to sign DXIL)")
    else:
        candidates = [
            dxc_resolved.parent.parent / "lib" / "libdxil.so",
            dxc_resolved.parent / "libdxil.so",
        ]
        # Also honor LD_LIBRARY_PATH if user runs dxc via a wrapper script
        for lp in os.environ.get("LD_LIBRARY_PATH", "").split(":"):
            if lp:
                candidates.append(Path(lp) / "libdxil.so")
        if not any(c.is_file() for c in candidates):
            raise FileNotFoundError(
                f"Missing libdxil.so next to libdxcompiler.so for {dxc_resolved} "
                f"(checked {[str(c) for c in candidates]})"
            )


def compile_delta_warp_spv(comp_path: Path) -> tuple[bytes, int]:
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


def compile_delta_warp_dxil(hlsl_path: Path, dxc_path: Path, out_dxil: Path) -> bytes:
    if not os.environ.get("XEFG_SKIP_SIGNER_PATH_CHECK"):
        check_dxc_signer(dxc_path)
    subprocess.run(
        [str(dxc_path), "-T", "cs_6_4", "-E", "main", "-O3", *DXC_ORDER, "-Fo", str(out_dxil), str(hlsl_path)],
        check=True,
    )
    data = out_dxil.read_bytes()
    verify_dxil_binary(data)
    return data


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def verify_artifacts(delta_dir: Path, orig_path: Path | None = None, require_warp_variants_dxil: bool = False,
                     required_sets: set[str] = frozenset()) -> int:
    spv_path = delta_dir / "DeltaWarp7423.spv"
    dxil_path = delta_dir / DXIL_FILE
    manifest_path = delta_dir / "manifest.json"
    if not spv_path.is_file():
        print(f"ERROR: missing {spv_path}", file=sys.stderr)
        return 1
    if not dxil_path.is_file():
        print(f"ERROR: missing {dxil_path}", file=sys.stderr)
        return 1
    if not manifest_path.is_file():
        print(f"ERROR: missing {manifest_path}", file=sys.stderr)
        return 1
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # --- W1 SPIR-V verification ---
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

    # --- W1b DXIL verification ---
    dxil_data = dxil_path.read_bytes()
    actual_dxil_sha = sha256_hex(dxil_data)
    try:
        info = verify_dxil_binary(dxil_data)
    except ValueError as exc:
        print(f"ERROR: {DXIL_FILE} validation failed: {exc}", file=sys.stderr)
        return 1
    if manifest.get("dxil_file") != DXIL_FILE:
        print(f"ERROR: manifest dxil_file {manifest.get('dxil_file')!r} != {DXIL_FILE!r}", file=sys.stderr)
        return 1
    if manifest.get("dxil_override_sha256") != actual_dxil_sha:
        print(
            f"ERROR: dxil sha256 mismatch: manifest={manifest.get('dxil_override_sha256')} actual={actual_dxil_sha}",
            file=sys.stderr,
        )
        return 1
    if manifest.get("dxil_bytes") != len(dxil_data):
        print(
            f"ERROR: dxil bytes mismatch: manifest={manifest.get('dxil_bytes')} actual={len(dxil_data)}",
            file=sys.stderr,
        )
        return 1
    if not isinstance(manifest.get("d3d12_warp_verified"), bool):
        print("ERROR: manifest d3d12_warp_verified must be a JSON boolean", file=sys.stderr)
        return 1

    print(f"OK: DeltaWarp7423.spv ({len(data)} B, sha256={actual_sha[:16]}..., 16 bindings verified)")
    print(
        f"OK: {DXIL_FILE} ({len(dxil_data)} B, sha256={actual_dxil_sha[:16]}..., "
        f"digest={info['digest']}, RTS0 v1.1 ({info['rts0_bytes']} B) + PSV0 {info['numthreads']} verified, "
        f"d3d12_warp_verified={manifest['d3d12_warp_verified']})"
    )
    if orig_path is not None:
        if not orig_path.is_file():
            print(f"ERROR: missing --orig file {orig_path}", file=sys.stderr)
            return 1
        try:
            cmp_info = compare_against_orig(dxil_data, orig_path.read_bytes())
        except ValueError as exc:
            print(f"ERROR: --orig comparison failed: {exc}", file=sys.stderr)
            return 1
        print(
            f"OK: --orig match ({orig_path.name}: RTS0 byte-for-byte {cmp_info['rts0_bytes']} B, "
            f"PSV0 {cmp_info['psv0_resources']} resources matched on {cmp_info['psv0_cmp_words']} fields)"
        )
    if verify_optical_artifacts(delta_dir, manifest) != 0:
        return 1
    for kind in D3D12_SETS:
        if verify_d3d12_set_artifacts(kind, delta_dir, manifest, require_files=kind in required_sets) != 0:
            return 1
    if verify_warp_variants_artifacts(delta_dir, manifest, require_dxil=require_warp_variants_dxil) != 0:
        return 1
    return 0


OPTICAL_SOURCE_COMMIT = "2aab793"

# W1c OpticalCompose + motion map + quad composition shaders (Spec r3 §3–§4)
OPTICAL_SHADERS: list[dict] = [
    {
        "name": "DeltaWarpMotion",
        "spv_file": "DeltaWarpMotion.spv",
        "source": "DeltaWarp.comp",
        "defines": [],
        "push_constant_bytes": 204,
        "local_size": "8x16x1",
        "binding_remap": {
            0: 0, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 8: 8,
            20: 64, 23: 67, 24: 68,
            41: 130, 42: 131, 43: 132, 30: 192,
        },
    },
    {
        "name": "DeltaMotionMap",
        "spv_file": "DeltaMotionMap.spv",
        "source": "DeltaMotionMap.comp",
        "defines": [],
        "push_constant_bytes": 204,
        "local_size": "16x16x1",
        "binding_remap": {
            4: 4, 5: 5, 8: 8, 31: 95, 32: 96,
        },
    },
    {
        "name": "DeltaWarpMap",
        "spv_file": "DeltaWarpMap.spv",
        "source": "DeltaWarpMap.comp",
        "defines": [],
        "push_constant_bytes": 128,
        "local_size": "8x16x1",
        "binding_remap": {
            0: 0, 2: 2, 3: 3, 4: 4, 6: 6, 27: 27, 28: 28,
            20: 64, 41: 130, 42: 131, 43: 132, 30: 192,
        },
    },
    {
        "name": "DeltaWarpMapHdr",
        "spv_file": "DeltaWarpMapHdr.spv",
        "source": "DeltaWarpMap.comp",
        "defines": ["HDR"],
        "push_constant_bytes": 128,
        "local_size": "8x16x1",
        "binding_remap": {
            0: 0, 2: 2, 3: 3, 4: 4, 6: 6, 27: 27, 28: 28,
            20: 64, 41: 130, 42: 131, 43: 132, 30: 192,
        },
    },
    {
        "name": "DeltaCompose",
        "spv_file": "DeltaCompose.spv",
        "source": "DeltaOptical.comp",
        "defines": [],
        "push_constant_bytes": 160,
        "local_size": "8x8x1",
        "binding_remap": {
            0: 0, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8, 9: 9, 10: 10, 11: 11, 12: 12,
            14: 64, 17: 17, 20: 20, 21: 21, 19: 192,
        },
    },
    {
        "name": "DeltaComposeMap",
        "spv_file": "DeltaComposeMap.spv",
        "source": "DeltaOptical.comp",
        "defines": ["MAP"],
        "push_constant_bytes": 192,
        "local_size": "8x8x1",
        "binding_remap": {
            0: 0, 5: 5, 6: 6, 7: 7, 8: 8, 9: 9, 10: 10, 11: 11, 12: 12,
            14: 64, 17: 17, 20: 20, 21: 21, 27: 27, 28: 28, 29: 29, 31: 31, 19: 192,
        },
    },
    {
        "name": "DeltaComposeQuads",
        "spv_file": "DeltaComposeQuads.spv",
        "source": "DeltaCompositionQuads.comp",
        "defines": [],
        "push_constant_bytes": 192,
        "local_size": "8x8x1",
        "binding_remap": {
            0: 0, 5: 5, 6: 6, 7: 7, 11: 11, 12: 12,
            14: 64, 17: 17, 20: 20, 21: 21, 27: 27, 28: 28, 29: 29, 31: 31, 19: 192,
        },
    },
    {
        "name": "DeltaComposeMapRounded",
        "spv_file": "DeltaComposeMapRounded.spv",
        "source": "DeltaOptical.comp",
        "defines": ["MAP", "ROUNDED"],
        "push_constant_bytes": 192,
        "local_size": "8x8x1",
        "binding_remap": {
            0: 0, 5: 5, 6: 6, 7: 7, 8: 8, 9: 9, 10: 10, 11: 11, 12: 12,
            14: 64, 17: 17, 20: 20, 21: 21, 27: 27, 28: 28, 29: 29, 31: 31, 19: 192,
        },
    },
    {
        "name": "DeltaSplatInverted",
        "spv_file": "DeltaSplatInverted.spv",
        "source": "DeltaSplat.comp",
        "defines": [],
        "push_constant_bytes": 40,
        "local_size": "16x8x1",
        "binding_remap": {
            0: 0, 1: 1, 2: 64,
        },
    },
    {
        "name": "DeltaSplatStandard",
        "spv_file": "DeltaSplatStandard.spv",
        "source": "DeltaSplat.comp",
        "defines": ["STANDARD_DEPTH"],
        "push_constant_bytes": 40,
        "local_size": "16x8x1",
        "binding_remap": {
            0: 0, 1: 1, 2: 64,
        },
    },
    {
        "name": "DeltaMotionMapColumns",
        "spv_file": "DeltaMotionMapColumns.spv",
        "source": "DeltaMotionMap.comp",
        "defines": ["COLUMNS"],
        "push_constant_bytes": 204,
        "local_size": "16x16x1",
        "binding_remap": {
            4: 4, 5: 5, 8: 8, 31: 95, 32: 96,
        },
    },
]

COLUMN_SPLAT_NAMES = {"DeltaSplatInverted", "DeltaSplatStandard", "DeltaMotionMapColumns"}

# Sharper motion and Cleaner UI on Vulkan: Delta-FG build 80's compositions by quads and Cleaner UI's passes, as they are in its build 95 (v17,
# github.com/Valarck82/xefg-FakeMichau-tuned-by-Valarck, where the files begin with Tuned), from its own sources in build80/. Only their
# binding numbers change: its images to write to and its sampler go where XeFG's programs have theirs.
SHARP_HUD_SOURCE_COMMIT = "2de78a5"
# The compositions by the mask and by the layer, which build 95 no longer has compiled: as they are in its build 91 (v15). They're for when the
# pictures without interface can't be made here
SHARP_HUD_OLDER_COMMIT = "6956bfb"
# The mask and the layer are those of its build 96 (v18)
SHARP_HUD_NEWER_COMMIT = "ca63177"
SHARP_HUD_NEWER = {"DeltaHudMask", "DeltaHudLayer"}
# How far the interface went is of its build 121 (v23.1)
SHARP_HUD_SWAY_COMMIT = "17c905b"
# What the game draws in its picture without interface as well, as the lines of a scope, is found and taken out as in its build 123 (v24 beta 2)
SHARP_HUD_DRAWN_COMMIT = "6bb4edb"
SHARP_HUD_DRAWN = {"DeltaHudTilesBare", "DeltaQuadsDrawn", "DeltaQuadsMarks"}
# And when all of the tiles are looked at for it, as in the commit after that beta
SHARP_HUD_LOOKS_COMMIT = "a98f93a"
SHARP_HUD_LOOKS = {"DeltaHudBare"}
# That a scope's pixels are known one pair before is of its v25 (build 127, whose package names no commit)
SHARP_HUD_SOONER_COMMIT = "v25"
SHARP_HUD_SOONER = {"DeltaHudDrawn"}
SHARP_HUD_OLDER = {"DeltaSharpQuadsHud", "DeltaSharpColumnsHud", "DeltaSharpFullHud", "DeltaQuadsHud", "DeltaQuadsLayer", "DeltaHudTiles"}


def _sharp_hud(name: str, source: str, array: str, bindings: list[int], defines: list[str] = [], local_size: str = "8x8x1") -> dict:
    return {
        "name": name,
        "spv_file": f"{name}.spv",
        "source": f"build80/{source}.comp",
        "source_commit": SHARP_HUD_OLDER_COMMIT if name in SHARP_HUD_OLDER else
            SHARP_HUD_NEWER_COMMIT if name in SHARP_HUD_NEWER else
            SHARP_HUD_DRAWN_COMMIT if name in SHARP_HUD_DRAWN else
            SHARP_HUD_LOOKS_COMMIT if name in SHARP_HUD_LOOKS else
            SHARP_HUD_SOONER_COMMIT if name in SHARP_HUD_SOONER else
            SHARP_HUD_SWAY_COMMIT if source == "DeltaHudSway" else SHARP_HUD_SOURCE_COMMIT,
        "defines": defines,
        "push_constant_bytes": 192,
        "local_size": local_size,
        "binding_remap": {b: {14: 64, 16: 80, 33: 97, 19: 192}.get(b, b) for b in bindings},
        "header": f"{source}Spv.h",  # where Delta-FG has it compiled, and the array's name
        "array": array,
    }


_QUADS = [0, 5, 6, 7, 11, 12, 14, 17, 19, 20, 21, 27, 28, 29, 31]
_SHARP = _QUADS + [18]
SHARP_HUD_SHADERS: list[dict] = [
    _sharp_hud("DeltaSharpQuads", "DeltaSharpQuads", "SharpComposition", _SHARP),
    _sharp_hud("DeltaSharpColumns", "DeltaSharpQuads", "SharpColumns", _SHARP, ["COLUMNS"]),
    _sharp_hud("DeltaSharpQuadsHudless", "DeltaSharpQuads", "SharpHudless", _SHARP + [8, 10], ["HUDLESS"]),
    _sharp_hud("DeltaSharpColumnsHudless", "DeltaSharpQuads", "SharpColumnsHudless", _SHARP + [8, 10], ["COLUMNS", "HUDLESS"]),
    _sharp_hud("DeltaSharpQuadsList", "DeltaSharpQuads", "SharpCompositionList", _SHARP + [32], ["LIST=PlainTiles"]),
    _sharp_hud("DeltaSharpColumnsList", "DeltaSharpQuads", "SharpColumnsList", _SHARP + [32], ["COLUMNS", "LIST=PlainTiles"]),
    _sharp_hud("DeltaSharpQuadsHud", "DeltaSharpQuads", "SharpCompositionHud", _SHARP + [13, 32], ["HUD", "LIST=MaskTiles"]),
    _sharp_hud("DeltaSharpColumnsHud", "DeltaSharpQuads", "SharpColumnsHud", _SHARP + [13, 32], ["COLUMNS", "HUD", "LIST=MaskTiles"]),
    _sharp_hud("DeltaQuadsList", "DeltaCompositionQuads", "QuadCompositionList", _QUADS + [32], ["LIST=PlainTiles"]),
    _sharp_hud("DeltaQuadsHud", "DeltaCompositionQuads", "QuadCompositionHud", _QUADS + [13, 32], ["HUD", "LIST=MaskTiles"]),
    _sharp_hud("DeltaQuadsLayer", "DeltaCompositionQuads", "QuadCompositionLayer", _QUADS + [2, 3, 4, 13, 32], ["HUD", "LAYER", "LIST=LayerTiles"]),
    _sharp_hud("DeltaHudMask", "DeltaHud", "HudMaskSmall", [8, 13, 14, 16, 19, 20, 21, 29, 32], ["SMALL"]),
    _sharp_hud("DeltaHudGrow", "DeltaHudGrow", "HudGrow", [8, 11, 13, 14, 15, 19, 32]),
    _sharp_hud("DeltaHudNear", "DeltaHudNear", "HudNear", [11, 13, 16, 32]),
    _sharp_hud("DeltaHudLayer", "DeltaHudLayer", "HudLayer", [8, 11, 13, 14, 15, 16, 19, 20, 21, 29, 32, 33], local_size="16x16x1"),
    _sharp_hud("DeltaHudTiles", "DeltaHudTiles", "HudTiles", [11, 15, 17, 19, 27, 32]),
]
# For XeFG's other warps, build 80's as well: the motion map for depth that isn't reversed and for motion vectors of the output's size, and
# Sharper motion's compositions for the latter. What the mod asks of them goes in their specialization constants, from 0 on: the map's
# NORMAL, FULL and COLUMNS, and the compositions' COLUMNS
SHARP_HUD_SHADERS += [
    _sharp_hud("DeltaMotionMapOthers", "DeltaMotionMap", "MotionMapOthers", [4, 5, 8, 31, 32], ["OTHERS"])
    | {"push_constant_bytes": 204, "binding_remap": {4: 4, 5: 5, 8: 8, 31: 95, 32: 96}},
    _sharp_hud("DeltaSharpFull", "DeltaSharpQuads", "SharpFull", _SHARP, ["FULL"]),
    _sharp_hud("DeltaSharpFullHudless", "DeltaSharpQuads", "SharpFullHudless", _SHARP + [8, 10], ["FULL", "HUDLESS"]),
    _sharp_hud("DeltaSharpFullList", "DeltaSharpQuads", "SharpFullList", _SHARP + [32], ["FULL", "LIST=PlainTiles"]),
    _sharp_hud("DeltaSharpFullHud", "DeltaSharpQuads", "SharpFullHud", _SHARP + [13, 32], ["FULL", "HUD", "LIST=MaskTiles"]),
]
# Cleaner UI by the image without interface that a game gives
SHARP_HUD_SHADERS += [
    _sharp_hud("DeltaHudBare", "DeltaHudBare", "HudBare", [3, 4, 11, 14, 16, 20, 21, 32]),
    _sharp_hud("DeltaHudSwayCoarse", "DeltaHudSway", "SwayCoarse", [8, 9, 14, 27, 28, 32], ["COARSE"]),
    _sharp_hud("DeltaHudSwayFine", "DeltaHudSway", "SwayFine", [3, 4, 8, 9, 13, 14, 15, 19, 20, 21, 32], ["FINE"]),
    _sharp_hud("DeltaHudSwaySpread", "DeltaHudSway", "SwaySpread", [13, 14, 15, 32], ["SPREAD"]),
    _sharp_hud("DeltaHudTilesBare", "DeltaHudTiles", "HudTilesBare", [8, 9, 13, 15, 17, 19, 27, 28, 32], ["BARE"]),
    _sharp_hud("DeltaQuadsBare", "DeltaCompositionQuads", "QuadCompositionBare", _QUADS + [3, 4, 32], ["BARE", "LIST=LayerTiles"]),
    _sharp_hud("DeltaQuadsSway", "DeltaCompositionQuads", "QuadCompositionSway", _QUADS + [3, 4, 13, 32], ["BARE", "SWAY", "LIST=MaskTiles"]),
    _sharp_hud("DeltaQuadsReads", "DeltaCompositionQuads", "QuadCompositionReads", _QUADS + [3, 4, 32], ["BARE", "READS", "LIST=ReadTiles"]),
    # What it draws in that one too, as the lines of a scope
    _sharp_hud("DeltaHudDrawn", "DeltaHudDrawn", "HudDrawn", [3, 4, 19, 20, 21, 27, 28, 32]),
    _sharp_hud("DeltaQuadsDrawn", "DeltaCompositionQuads", "QuadCompositionDrawn", _QUADS + [3, 4, 32], ["BARE", "DRAWN", "LIST=DrawnTiles"]),
    _sharp_hud("DeltaQuadsMarks", "DeltaCompositionQuads", "QuadCompositionMarks", _QUADS + [32], ["BARE", "DRAWN", "MARKS", "LIST=MarkTiles"]),
]
# And by the ones that are made here where the game gives none, from what the layer has learnt
SHARP_HUD_SHADERS += [
    _sharp_hud("DeltaHudMadeRaw", "DeltaHudMade", "HudMadeRaw", [14, 21], ["RAW"]),
    _sharp_hud("DeltaHudMade", "DeltaHudMade", "HudMade", [9, 10, 14, 15, 19, 20, 21, 29, 32, 33], local_size="16x16x1"),
    _sharp_hud("DeltaHudMadeOlder", "DeltaHudMade", "HudMadeOlder", [8, 9, 10, 14, 15, 19, 20, 21, 29, 32, 33], ["FIX"], local_size="16x16x1"),
    _sharp_hud("DeltaHudBareMade", "DeltaHudBare", "HudBareMade", [2, 3, 4, 11, 14, 16, 19, 20, 21, 32], ["MADE"]),
    _sharp_hud("DeltaQuadsMade", "DeltaCompositionQuads", "QuadCompositionMade", _QUADS + [3, 4, 32], ["BARE", "MADE", "LIST=LayerTiles"]),
    _sharp_hud("DeltaQuadsReadsMade", "DeltaCompositionQuads", "QuadCompositionReadsMade", _QUADS + [3, 4, 32], ["BARE", "MADE", "READS", "LIST=ReadTiles"]),
]
OPTICAL_SHADERS += SHARP_HUD_SHADERS

# For XeFG's model 16, as D12FlowMap and the MODEL16 variants on D3D12: its optical flow worked out once per cell, and the same shaders reading
# that. Delta-FG has none of them: they're compiled from the sources here
MODEL16_VARIANTS: dict[str, str] = {
    "DeltaWarpMap16": "DeltaWarpMap",
    "DeltaWarpMap16Hdr": "DeltaWarpMapHdr",
    "DeltaComposeMap16": "DeltaComposeMap",
    "DeltaSharpQuads16": "DeltaSharpQuads",
    "DeltaSharpQuads16Hudless": "DeltaSharpQuadsHudless",
    "DeltaSharpQuads16List": "DeltaSharpQuadsList",
    "DeltaSharpQuads16Hud": "DeltaSharpQuadsHud",
    "DeltaQuads16List": "DeltaQuadsList",
    "DeltaQuads16Hud": "DeltaQuadsHud",
    "DeltaQuads16Layer": "DeltaQuadsLayer",
    "DeltaHudTiles16": "DeltaHudTiles",
    "DeltaHudTiles16Bare": "DeltaHudTilesBare",
    "DeltaQuads16Bare": "DeltaQuadsBare",
    "DeltaQuads16Sway": "DeltaQuadsSway",
    "DeltaQuads16Made": "DeltaQuadsMade",
    "DeltaQuads16Drawn": "DeltaQuadsDrawn",
    "DeltaQuads16Marks": "DeltaQuadsMarks",
    "DeltaQuads16Reads": "DeltaQuadsReads",
    "DeltaQuads16ReadsMade": "DeltaQuadsReadsMade",
}
_model18 = {spec["name"]: spec for spec in OPTICAL_SHADERS}
MODEL16_SHADERS: list[dict] = [
    {
        "name": "DeltaFlowMap",
        "spv_file": "DeltaFlowMap.spv",
        "source": "DeltaFlowMap.comp",
        "defines": [],
        "push_constant_bytes": 24,
        "local_size": "8x8x1",
        "binding_remap": {0: 0, 9: 9, 16: 80},
    },
    _sharp_hud("DeltaQuads16", "DeltaCompositionQuads", "", _QUADS, ["MODEL16"]),
] + [
    _model18[of] | {"name": name, "spv_file": f"{name}.spv", "defines": ["MODEL16"] + _model18[of]["defines"]}
    for name, of in MODEL16_VARIANTS.items()
]
OPTICAL_SHADERS += MODEL16_SHADERS

# The warps by the motion map and all the compositions that read it once more, along the camera's turn (DeltaTurn.glsl): only with that option on,
# so that without it nothing is another shader than before. Compiled from the sources here as well
TURN_SHADERS: list[dict] = [
    spec | {"name": f"{spec['name']}Turn", "spv_file": f"{spec['name']}Turn.spv", "defines": ["TURNS"] + spec["defines"]}
    for spec in OPTICAL_SHADERS
    if spec["source"].split("/")[-1] in ("DeltaWarpMap.comp", "DeltaCompositionQuads.comp", "DeltaSharpQuads.comp") or
    spec["name"] in ("DeltaComposeMap", "DeltaComposeMap16")
]
OPTICAL_SHADERS += TURN_SHADERS

# The compositions by a picture without interface that is made here
MADE_SHADERS: list[dict] = [spec for spec in OPTICAL_SHADERS if "MADE" in spec["defines"] and spec["source"].split("/")[-1] == "DeltaCompositionQuads.comp"]

# Sharper motion's compositions in the form for AMD's Windows driver. Each one goes in place of the one with its name but for the Straight. What
# the others have files of their own for goes in its specialization constants: 0 is COLUMNS and 1 is TURNS
STRAIGHT_SHADERS: list[dict] = [
    spec | {"name": f"{spec['name']}Straight", "spv_file": f"{spec['name']}Straight.spv", "defines": ["STRAIGHT", "TURNS"] + spec["defines"]}
    for spec in OPTICAL_SHADERS
    if spec["source"].split("/")[-1] == "DeltaSharpQuads.comp" and not {"COLUMNS", "TURNS"} & set(spec["defines"])
]
OPTICAL_SHADERS += STRAIGHT_SHADERS


def sharp_hud_from_header(src_dir: Path, spec: dict) -> tuple[bytes, int]:
    """A shader as Delta-FG's own headers have it compiled, by the same commands as compile_optical_spv: xefg/src, and since its build 88
    src/shaders/tuned, where they begin with Tuned."""
    header = src_dir / spec["header"]
    if not header.is_file():
        header = src_dir / spec["header"].replace("Delta", "Tuned", 1)
    text = header.read_text(encoding="ascii")
    match = re.search(rf"uint32_t {spec['array']}\[\] = \{{(.*?)\}};", text, re.S)
    if not match:
        raise ValueError(f"{spec['header']} has no {spec['array']}")
    words = [int(word, 16) for word in re.findall(r"0x[0-9a-f]+", match[1])]
    fma_count, i = 0, 5
    while i < len(words):
        fma_count += words[i] & 0xFFFF == OP_EXT_INST and words[i + 4] == GLSL_STD_450_FMA
        i += words[i] >> 16
    words = remap_bindings_table(words, spec["binding_remap"])
    return struct.pack(f"<{len(words)}I", *words), fma_count


def remap_bindings_table(words: list[int], table: dict[int, int]) -> list[int]:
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
            if src not in table:
                raise ValueError(f"Unexpected unmapped binding {src}")
            dst = table[src]
            out[i + 3] = dst
            seen_src.append(src)
            seen_dst.append(dst)
        i += count
    if sorted(seen_src) != sorted(table.keys()):
        raise ValueError(f"Source bindings mismatch: got {sorted(seen_src)}, expected {sorted(table.keys())}")
    expected_dst = sorted(table.values())
    if sorted(seen_dst) != expected_dst:
        raise ValueError(f"Mapped bindings mismatch: got {sorted(seen_dst)}, expected {expected_dst}")
    return out


def compile_optical_spv(delta_dir: Path, spec: dict) -> tuple[bytes, int]:
    src_path = delta_dir / spec["source"]
    if not src_path.is_file():
        raise FileNotFoundError(f"Missing shader source {src_path}")
    with tempfile.TemporaryDirectory() as tmp:
        raw_spv = Path(tmp) / "raw.spv"
        opt_spv = Path(tmp) / "opt.spv"
        out_spv = Path(tmp) / "out.spv"
        cmd = ["glslangValidator", "-V", "--target-env", "vulkan1.3", "-g0", "-I" + str(delta_dir)]
        for d in spec["defines"]:
            cmd.append(f"-D{d}")
        cmd += [str(src_path), "-o", str(raw_spv)]
        subprocess.run(cmd, check=True)
        subprocess.run(["spirv-opt", "-O", str(raw_spv), "-o", str(opt_spv)], check=True)
        opt_bytes = opt_spv.read_bytes()
        words = [w for (w,) in struct.iter_unpack("<I", opt_bytes)]
        words, fma_count = exact_fma(words)
        words = remap_bindings_table(words, spec["binding_remap"])
        final_bytes = struct.pack(f"<{len(words)}I", *words)
        out_spv.write_bytes(final_bytes)
        subprocess.run(["spirv-val", "--target-env", "vulkan1.3", str(out_spv)], check=True)
        return final_bytes, fma_count


def verify_optical_artifacts(delta_dir: Path, manifest: dict) -> int:
    opt_map = manifest.get("optical_shaders")
    if not isinstance(opt_map, dict):
        print("ERROR: manifest missing optical_shaders object", file=sys.stderr)
        return 1
    if not isinstance(manifest.get("optical_gpu_verified"), bool):
        print("ERROR: manifest optical_gpu_verified must be a JSON boolean", file=sys.stderr)
        return 1
    for spec in OPTICAL_SHADERS:
        name = spec["name"]
        entry = opt_map.get(name)
        if not isinstance(entry, dict):
            print(f"ERROR: manifest missing optical_shaders.{name}", file=sys.stderr)
            return 1
        spv_path = delta_dir / spec["spv_file"]
        if not spv_path.is_file():
            print(f"ERROR: missing {spv_path}", file=sys.stderr)
            return 1
        data = spv_path.read_bytes()
        actual_sha = sha256_hex(data)
        if entry.get("spv_sha256") != actual_sha:
            print(f"ERROR: {name} sha256 mismatch: manifest={entry.get('spv_sha256')} actual={actual_sha}", file=sys.stderr)
            return 1
        if entry.get("bytes") != len(data):
            print(f"ERROR: {name} byte size mismatch: manifest={entry.get('bytes')} actual={len(data)}", file=sys.stderr)
            return 1
        if entry.get("push_constant_bytes") != spec["push_constant_bytes"]:
            print(f"ERROR: {name} push_constant_bytes mismatch", file=sys.stderr)
            return 1
        expected_bindings = sorted(spec["binding_remap"].values())
        actual_bindings = inspect_bindings(data)
        if actual_bindings != expected_bindings or entry.get("bindings") != expected_bindings:
            print(f"ERROR: {name} bindings mismatch: actual={actual_bindings} expected={expected_bindings}", file=sys.stderr)
            return 1
        print(f"OK: {spec['spv_file']} ({len(data)} B, sha256={actual_sha[:16]}..., push={spec['push_constant_bytes']} B, {len(actual_bindings)} bindings)")
    print(f"OK: optical_gpu_verified={manifest['optical_gpu_verified']}")
    return 0


D3D12_OPTICAL_SHADERS: list[dict] = [
    {
        "name": "D12MotionMap",
        "dxil_file": "D12MotionMap.dxil",
        "source": "DeltaMotionMap.hlsl",
        "defines": [],
        "local_size": "8x8x1",
        "numthreads": (8, 8, 1),
        "layout": "warp",
    },
    {
        "name": "D12WarpMap",
        "dxil_file": "D12WarpMap.dxil",
        "source": "DeltaWarpMap.hlsl",
        "defines": [],
        "local_size": "8x16x1",
        "numthreads": (8, 16, 1),
        "layout": "warp",
    },
    {
        "name": "D12WarpMapHdr",
        "dxil_file": "D12WarpMapHdr.dxil",
        "source": "DeltaWarpMap.hlsl",
        "defines": ["HDR"],
        "local_size": "8x16x1",
        "numthreads": (8, 16, 1),
        "layout": "warp",
    },
    {
        "name": "D12ComposeMap",
        "dxil_file": "D12ComposeMap.dxil",
        "source": "DeltaCompose.hlsl",
        "defines": [],
        "local_size": "8x8x1",
        "numthreads": (8, 8, 1),
        "layout": "compose",
    },
    {
        "name": "D12ComposeQuads",
        "dxil_file": "D12ComposeQuads.dxil",
        "source": "DeltaCompositionQuads.hlsl",
        "defines": [],
        "local_size": "8x8x1",
        "numthreads": (8, 8, 1),
        "layout": "compose",
    },
    # For the rest of XeFG's warps: depth that isn't inverted, motion vectors of the output's size, and model 16
    {
        "name": "D12MotionMapNormal",
        "dxil_file": "D12MotionMapNormal.dxil",
        "source": "DeltaMotionMap.hlsl",
        "defines": ["NORMAL_DEPTH"],
        "local_size": "8x8x1",
        "numthreads": (8, 8, 1),
        "layout": "warp",
    },
    {
        "name": "D12MotionMapFull",
        "dxil_file": "D12MotionMapFull.dxil",
        "source": "DeltaMotionMap.hlsl",
        "defines": ["FULL_MOTION"],
        "local_size": "8x8x1",
        "numthreads": (8, 8, 1),
        "layout": "warp",
    },
    {
        "name": "D12FlowMap",
        "dxil_file": "D12FlowMap.dxil",
        "source": "DeltaFlowMap.hlsl",
        "defines": [],
        "local_size": "8x8x1",
        "numthreads": (8, 8, 1),
        "layout": "flow",
    },
    {
        "name": "D12WarpMap16",
        "dxil_file": "D12WarpMap16.dxil",
        "source": "DeltaWarpMap.hlsl",
        "defines": ["MODEL16"],
        "local_size": "8x16x1",
        "numthreads": (8, 16, 1),
        "layout": "warp",
    },
    {
        "name": "D12WarpMap16Hdr",
        "dxil_file": "D12WarpMap16Hdr.dxil",
        "source": "DeltaWarpMap.hlsl",
        "defines": ["MODEL16", "HDR"],
        "local_size": "8x16x1",
        "numthreads": (8, 16, 1),
        "layout": "warp",
    },
]

# Expected RTS0 v1.1 layouts for W1d D3D12 OpticalCompose shaders
# Descriptor range tuple: (range_type, num_descriptors, base_reg, space, flags, offset_in_table)
# D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND = 0xFFFFFFFF; DATA_VOLATILE = 0x2
EXPECTED_D12_WARP_TABLES: dict[int, list[tuple[int, int, int, int, int, int]]] = {
    0: [
        (0, 1, 0, 0, 2, 0xFFFFFFFF),  # t0 DATA_VOLATILE
        (0, 1, 8, 0, 2, 0xFFFFFFFF),  # t8 DATA_VOLATILE
    ],
    1: [(0, 1, 2, 0, 0, 0xFFFFFFFF)],
    2: [(0, 1, 3, 0, 0, 0xFFFFFFFF)],
    3: [(0, 1, 4, 0, 0, 0xFFFFFFFF)],
    4: [(0, 1, 5, 0, 0, 0xFFFFFFFF)],
    5: [
        (2, 1, 1, 0, 0, 0xFFFFFFFF),
        (2, 1, 2, 0, 0, 0xFFFFFFFF),
        (2, 1, 3, 0, 0, 0xFFFFFFFF),
        (2, 1, 4, 0, 0, 0xFFFFFFFF),
        (0, 1, 6, 0, 0, 0xFFFFFFFF),
    ],
}
EXPECTED_D12_WARP1_TABLES: dict[int, list[tuple[int, int, int, int, int, int]]] = {
    **EXPECTED_D12_WARP_TABLES,
    9: [(1, 1, 0, 0, 0, 0xFFFFFFFF)],  # u0 (NO u1..u4), of its own: model 16 has t9 before it
}
# Root descriptor tuple: (ptype, shader_reg, space, flags)  ptype: 2=CBV, 3=SRV, 4=UAV
_D12_WARP_ROOT_DESCS: dict[int, tuple[int, int, int, int]] = {
    6: (2, 6, 0, 2),   # CBV b6 DATA_VOLATILE
    7: (4, 10, 0, 2),  # UAV u10 DATA_VOLATILE
    8: (4, 11, 0, 2),  # UAV u11 DATA_VOLATILE
}
EXPECTED_D12_WARP1_ROOT_DESCS: dict[int, tuple[int, int, int, int]] = {
    **_D12_WARP_ROOT_DESCS,
    10: (3, 17, 0, 2),  # SRV t17 DATA_VOLATILE (D12FlowMap's flow)
}
EXPECTED_D12_FLOW_TABLES: dict[int, list[tuple[int, int, int, int, int, int]]] = {
    0: [(0, 1, reg, 0, 2, 0xFFFFFFFF) for reg in (0, 8, 9)],  # t0, t8, t9 DATA_VOLATILE
}
EXPECTED_D12_FLOW_ROOT_DESCS: dict[int, tuple[int, int, int, int]] = {
    1: (2, 6, 0, 2),   # CBV b6 DATA_VOLATILE
    2: (4, 12, 0, 2),  # UAV u12 DATA_VOLATILE
}

EXPECTED_D12_COMPOSE_TABLES: dict[int, list[tuple[int, int, int, int, int, int]]] = {
    0: [(0, 5, 0, 0, 0, 0xFFFFFFFF)],   # t0..t4
    1: [(0, 3, 5, 0, 0, 0xFFFFFFFF)],   # t5..t7
    2: [(1, 1, 0, 0, 0, 0xFFFFFFFF)],   # u0
    3: [(0, 1, 8, 0, 0, 0xFFFFFFFF)],   # t8
    4: [(0, 1, 9, 0, 0, 0xFFFFFFFF)],   # t9
    5: [(0, 1, 10, 0, 0, 0xFFFFFFFF)],  # t10
    6: [(0, 1, 11, 0, 0, 0xFFFFFFFF)],  # t11
    7: [(0, 1, 12, 0, 0, 0xFFFFFFFF)],  # t12
    9: [(0, 1, 20, 0, 0, 0xFFFFFFFF)],  # t20 (warp table 1)
    10: [(0, 1, 21, 0, 0, 0xFFFFFFFF)], # t21 (warp table 2)
    11: [(0, 1, 29, 0, 0, 0xFFFFFFFF)], # t29 (warp table 3)
    12: [(0, 1, 31, 0, 0, 4)],          # t31 offset=4 (warp table 5)
}
EXPECTED_D12_COMPOSE_ROOT_DESCS: dict[int, tuple[int, int, int, int]] = {
    8: (3, 17, 0, 2),   # SRV t17 DATA_VOLATILE (the flow)
    13: (2, 0, 0, 2),   # CBV b0 DATA_VOLATILE
    14: (4, 10, 0, 2),  # UAV u10 DATA_VOLATILE
    15: (4, 11, 0, 2),  # UAV u11 DATA_VOLATILE
}

D3D12_COLUMN_SHARP_SHADERS: list[dict] = [
    {
        "name": "D12SplatClear",
        "dxil_file": "D12SplatClear.dxil",
        "source": "DeltaSplatClear.hlsl",
        "defines": [],
        "local_size": "64x1x1",
        "numthreads": (64, 1, 1),
        "layout": "splat",
    },
    {
        "name": "D12SplatInverted",
        "dxil_file": "D12SplatInverted.dxil",
        "source": "DeltaSplat.hlsl",
        "defines": [],
        "local_size": "16x8x1",
        "numthreads": (16, 8, 1),
        "layout": "splat",
    },
    {
        "name": "D12SplatStandard",
        "dxil_file": "D12SplatStandard.dxil",
        "source": "DeltaSplat.hlsl",
        "defines": ["STANDARD_DEPTH"],
        "local_size": "16x8x1",
        "numthreads": (16, 8, 1),
        "layout": "splat",
    },
    {
        "name": "D12MotionMapColumns",
        "dxil_file": "D12MotionMapColumns.dxil",
        "source": "DeltaMotionMap.hlsl",
        "defines": ["COLUMNS"],
        "local_size": "8x8x1",
        "numthreads": (8, 8, 1),
        "layout": "warp2",
    },
    {
        "name": "D12MotionMapColumnsNormal",
        "dxil_file": "D12MotionMapColumnsNormal.dxil",
        "source": "DeltaMotionMap.hlsl",
        "defines": ["COLUMNS", "NORMAL_DEPTH"],
        "local_size": "8x8x1",
        "numthreads": (8, 8, 1),
        "layout": "warp2",
    },
    {
        "name": "D12SharpQuads",
        "dxil_file": "D12SharpQuads.dxil",
        "source": "DeltaSharpQuads.hlsl",
        "defines": ["COLUMNS"],
        "local_size": "8x8x1",
        "numthreads": (8, 8, 1),
        "layout": "compose2",
    },
    {
        "name": "D12SharpQuadsHudless",
        "dxil_file": "D12SharpQuadsHudless.dxil",
        "source": "DeltaSharpQuads.hlsl",
        "defines": ["COLUMNS", "HUDLESS"],
        "local_size": "8x8x1",
        "numthreads": (8, 8, 1),
        "layout": "compose2",
    },
    # Without a splat of this mod's: from the one that XeFG's warp reads. The last two for motion vectors of the output's size
    {
        "name": "D12SharpXefg",
        "dxil_file": "D12SharpXefg.dxil",
        "source": "DeltaSharpQuads.hlsl",
        "defines": [],
        "local_size": "8x8x1",
        "numthreads": (8, 8, 1),
        "layout": "compose2_xefg",
    },
    {
        "name": "D12SharpXefgHudless",
        "dxil_file": "D12SharpXefgHudless.dxil",
        "source": "DeltaSharpQuads.hlsl",
        "defines": ["HUDLESS"],
        "local_size": "8x8x1",
        "numthreads": (8, 8, 1),
        "layout": "compose2_xefg",
    },
    {
        "name": "D12SharpFull",
        "dxil_file": "D12SharpFull.dxil",
        "source": "DeltaSharpQuads.hlsl",
        "defines": ["FULL"],
        "local_size": "8x8x1",
        "numthreads": (8, 8, 1),
        "layout": "compose2_xefg",
    },
    {
        "name": "D12SharpFullHudless",
        "dxil_file": "D12SharpFullHudless.dxil",
        "source": "DeltaSharpQuads.hlsl",
        "defines": ["FULL", "HUDLESS"],
        "local_size": "8x8x1",
        "numthreads": (8, 8, 1),
        "layout": "compose2_xefg",
    },
]

EXPECTED_D12_SPLAT_TABLES: dict[int, list[tuple[int, int, int, int, int, int]]] = {
    0: [(0, 1, 0, 0, 0, 0xFFFFFFFF)],  # t0 motion
    1: [(0, 1, 1, 0, 0, 0xFFFFFFFF)],  # t1 depth
}
# Root constants tuple: (ptype=1, shader_reg, space, num_32bit_values)
EXPECTED_D12_SPLAT_CONSTS: dict[int, tuple[int, int, int, int]] = {
    2: (1, 0, 0, 12),  # b0, 12 DWORDs
}
EXPECTED_D12_SPLAT_ROOT_DESCS: dict[int, tuple[int, int, int, int]] = {
    3: (4, 12, 0, 2),  # UAV u12 DATA_VOLATILE
}

EXPECTED_D12_WARP2_ROOT_DESCS: dict[int, tuple[int, int, int, int]] = {
    **_D12_WARP_ROOT_DESCS,
    **{9 + i: (4, 12 + i, 0, 2) for i in range(12)},  # u12..u23 DATA_VOLATILE
}
EXPECTED_D12_COMPOSE2_ROOT_DESCS: dict[int, tuple[int, int, int, int]] = {
    **EXPECTED_D12_COMPOSE_ROOT_DESCS,
    **{16 + i: (4, 12 + i, 0, 2) for i in range(6)},  # u12..u17 DATA_VOLATILE
}

D3D12_TIER4_SHADERS: list[dict] = [
    {
        "name": "D12HudResetLists",
        "dxil_file": "D12HudResetLists.dxil",
        "source": "DeltaHudResetLists.hlsl",
        "defines": [],
        "local_size": "28x1x1",
        "numthreads": (28, 1, 1),
        "layout": "hud_reset",
    },
    {
        "name": "D12HudMask",
        "dxil_file": "D12HudMask.dxil",
        "source": "DeltaHudMask.hlsl",
        "defines": [],
        "local_size": "8x8x1",
        "numthreads": (8, 8, 1),
        "layout": "hud_warp",
    },
    {
        "name": "D12HudTiles",
        "dxil_file": "D12HudTiles.dxil",
        "source": "DeltaHudTiles.hlsl",
        "defines": [],
        "local_size": "8x8x1",
        "numthreads": (8, 8, 1),
        "layout": "hud_warp",
    },
    {
        "name": "D12HudTilesStats",
        "dxil_file": "D12HudTilesStats.dxil",
        "source": "DeltaHudTiles.hlsl",
        "defines": ["STATS"],
        "local_size": "8x8x1",
        "numthreads": (8, 8, 1),
        "layout": "hud_warp",
    },
    {
        "name": "D12HudGrow",
        "dxil_file": "D12HudGrow.dxil",
        "source": "DeltaHudGrow.hlsl",
        "defines": [],
        "local_size": "8x8x1",
        "numthreads": (8, 8, 1),
        "layout": "hud_warp",
    },
    {
        "name": "D12HudNear",
        "dxil_file": "D12HudNear.dxil",
        "source": "DeltaHudNear.hlsl",
        "defines": [],
        "local_size": "8x8x1",
        "numthreads": (8, 8, 1),
        "layout": "hud_warp",
    },
    {
        "name": "D12HudLayer",
        "dxil_file": "D12HudLayer.dxil",
        "source": "DeltaHudLayer.hlsl",
        "defines": [],
        "local_size": "16x16x1",
        "numthreads": (16, 16, 1),
        "layout": "hud_warp",
    },
    {
        "name": "D12ComposeQuadsList",
        "dxil_file": "D12ComposeQuadsList.dxil",
        "source": "DeltaCompositionQuads.hlsl",
        "defines": ["LIST=0"],
        "local_size": "8x8x1",
        "numthreads": (8, 8, 1),
        "layout": "hud_compose",
    },
    {
        "name": "D12ComposeQuadsHud",
        "dxil_file": "D12ComposeQuadsHud.dxil",
        "source": "DeltaCompositionQuads.hlsl",
        "defines": ["HUD", "LIST=1"],
        "local_size": "8x8x1",
        "numthreads": (8, 8, 1),
        "layout": "hud_compose",
    },
    {
        "name": "D12ComposeQuadsLayer",
        "dxil_file": "D12ComposeQuadsLayer.dxil",
        "source": "DeltaCompositionQuads.hlsl",
        "defines": ["HUD", "LAYER", "LIST=2"],
        "local_size": "8x8x1",
        "numthreads": (8, 8, 1),
        "layout": "hud_compose",
    },
    {
        "name": "D12SharpQuadsList",
        "dxil_file": "D12SharpQuadsList.dxil",
        "source": "DeltaSharpQuads.hlsl",
        "defines": ["COLUMNS", "LIST=0"],
        "local_size": "8x8x1",
        "numthreads": (8, 8, 1),
        "layout": "hud_compose",
    },
    {
        "name": "D12SharpQuadsHud",
        "dxil_file": "D12SharpQuadsHud.dxil",
        "source": "DeltaSharpQuads.hlsl",
        "defines": ["COLUMNS", "HUD", "LIST=1"],
        "local_size": "8x8x1",
        "numthreads": (8, 8, 1),
        "layout": "hud_compose",
    },
    {
        "name": "D12SharpXefgList",
        "dxil_file": "D12SharpXefgList.dxil",
        "source": "DeltaSharpQuads.hlsl",
        "defines": ["LIST=0"],
        "local_size": "8x8x1",
        "numthreads": (8, 8, 1),
        "layout": "hud_compose_xefg",
    },
    {
        "name": "D12SharpXefgHud",
        "dxil_file": "D12SharpXefgHud.dxil",
        "source": "DeltaSharpQuads.hlsl",
        "defines": ["HUD", "LIST=1"],
        "local_size": "8x8x1",
        "numthreads": (8, 8, 1),
        "layout": "hud_compose_xefg",
    },
    {
        "name": "D12SharpFullList",
        "dxil_file": "D12SharpFullList.dxil",
        "source": "DeltaSharpQuads.hlsl",
        "defines": ["FULL", "LIST=0"],
        "local_size": "8x8x1",
        "numthreads": (8, 8, 1),
        "layout": "hud_compose_xefg",
    },
    {
        "name": "D12SharpFullHud",
        "dxil_file": "D12SharpFullHud.dxil",
        "source": "DeltaSharpQuads.hlsl",
        "defines": ["FULL", "HUD", "LIST=1"],
        "local_size": "8x8x1",
        "numthreads": (8, 8, 1),
        "layout": "hud_compose_xefg",
    },
]
# Cleaner UI by the picture without interface that a game gives
D3D12_TIER4_SHADERS += [
    {
        "name": name,
        "dxil_file": f"{name}.dxil",
        "source": source,
        "defines": defines.split(),
        "local_size": "8x8x1",
        "numthreads": (8, 8, 1),
        "layout": layout,
    }
    for name, source, defines, layout in (
        ("D12HudBare", "DeltaHudBare.hlsl", "", "hud_warp"),
        ("D12HudSwayCoarse", "DeltaHudSway.hlsl", "COARSE", "hud_warp"),
        ("D12HudSwayFine", "DeltaHudSway.hlsl", "FINE", "hud_warp"),
        ("D12HudSwaySpread", "DeltaHudSway.hlsl", "SPREAD", "hud_warp"),
        ("D12HudTilesBare", "DeltaHudTiles.hlsl", "BARE", "hud_warp"),
        ("D12ComposeQuadsBare", "DeltaCompositionQuads.hlsl", "BARE LIST=2", "hud_compose"),
        ("D12ComposeQuadsSway", "DeltaCompositionQuads.hlsl", "BARE SWAY LIST=1", "hud_compose"),
        ("D12ComposeQuadsReads", "DeltaCompositionQuads.hlsl", "BARE READS LIST=6", "hud_compose"),
        ("D12HudDrawn", "DeltaHudDrawn.hlsl", "", "hud_warp"),
        ("D12ComposeQuadsDrawn", "DeltaCompositionQuads.hlsl", "BARE DRAWN LIST=4", "hud_compose"),
        ("D12ComposeQuadsMarks", "DeltaCompositionQuads.hlsl", "BARE DRAWN MARKS LIST=5", "hud_compose"),
        # And by pictures that are made here, for a game that gives none
        ("D12HudMadeRaw", "DeltaHudMade.hlsl", "RAW", "hud_warp"),
        ("D12HudBareMade", "DeltaHudBare.hlsl", "MADE", "hud_warp"),
        ("D12ComposeQuadsMade", "DeltaCompositionQuads.hlsl", "BARE MADE LIST=2", "hud_compose"),
        ("D12ComposeQuadsReadsMade", "DeltaCompositionQuads.hlsl", "BARE MADE READS LIST=6", "hud_compose"),
    )
]
D3D12_TIER4_SHADERS += [
    {
        "name": name,
        "dxil_file": f"{name}.dxil",
        "source": "DeltaHudMade.hlsl",
        "defines": defines.split(),
        "local_size": "16x16x1",
        "numthreads": (16, 16, 1),
        "layout": "hud_warp",
    }
    for name, defines in (("D12HudMade", ""), ("D12HudMadeOlder", "FIX"))
]

# DX-W: the compositions of Sharper motion and Cleaner UI in waves of 32, which is what [WaveSize] of shader model 6.6 is for.
# Same HLSL, same root signature, same image. Only for RDNA 2, whose driver may choose 64.
D3D12_WAVE32_SHADERS: list[dict] = [
    {
        **next(s for s in (*D3D12_COLUMN_SHARP_SHADERS, *D3D12_TIER4_SHADERS) if s["name"] == name),
        "name": f"{name}W32",
        "dxil_file": f"{name}W32.dxil",
        "extra_defines": ["COMPOSE_WAVE=32"],
        "wave_size": 32,
    }
    for name in ("D12SharpQuads", "D12SharpQuadsHudless", "D12SharpQuadsList", "D12SharpQuadsHud", "D12ComposeQuadsLayer")
]

# Delta-FG's faster kernels for DP4A Performance on RDNA 2 (its Builds 59 and 73): src/MfgPort/Dp4aFastKernels.h has the same numbers.
# The flow nets' are FakeMichau's shader split another way, the U-Net's are Delta-FG's version of his.
NETWORK_DXC_FLAGS = ["-HV", "2021", "-enable-16bit-types", "-Qstrip_debug", "-Qstrip_reflect"]
_NET_CONV = "../../src/MfgPort/Dp4aShaders/src/PortConvDot.hlsl"
_NET_UP = "POOL=0 IN_TEX=0 UP=1 LO=0 LANES=32 OC=16 PX=2 WAVES=4 BSPLIT=1 OSPLIT=1 PATCH=1 TW=16"
D3D12_NETWORK_SHADERS: list[dict] = [
    {
        "name": name,
        "dxil_file": f"{name}.dxil",
        "source": source,
        "defines": defines.split(),
        "local_size": f"{threads}x1x1",
        "numthreads": (threads, 1, 1),
        "layout": layout,
        "wave_size": 32,
        "dxc_flags": NETWORK_DXC_FLAGS,
    }
    for name, source, layout, threads, defines in (
        ("D12NetCoarseDown", _NET_CONV, "net_conv", 192,
         "CIN=112 COUT=224 STRIDE=2 LANES=32 OC=32 PX=1 WAVES=6 KSPLIT=3 BSPLIT=1 UNROLL=1"),
        ("D12NetRefineDown", _NET_CONV, "net_conv", 32,
         "CIN=32 COUT=64 STRIDE=2 LANES=32 OC=32 PX=1 WAVES=1 KSPLIT=1 BSPLIT=1 UNROLL=2"),
        ("D12NetRefineConv", _NET_CONV, "net_conv", 256,
         "CIN=64 COUT=64 STRIDE=1 LANES=32 OC=16 PX=1 WAVES=8 KSPLIT=1 BSPLIT=4 UNROLL=1"),
        ("D12NetUNet0", "DeltaUNetConvDot.hlsl", "net_unet_in", 128,
         "CIN=16 COUT=16 POOL=1 IN_TEX=1 OUT_TEX=0 UP=0 SKIP_TEX=0 LO=0 LANES=32 OC=16 PX=1 WAVES=4 BSPLIT=1 OSPLIT=1 PATCH=1 TW=0"),
        ("D12NetUNet7", "DeltaUNetConvDot.hlsl", "net_unet_up", 128, f"CIN=32 COUT=32 OUT_TEX=0 SKIP_TEX=0 {_NET_UP}"),
        ("D12NetUNet9", "DeltaUNetConvDot.hlsl", "net_unet_up", 128, f"CIN=16 COUT=16 OUT_TEX=0 SKIP_TEX=0 {_NET_UP}"),
        ("D12NetUNet11", "DeltaUNetConvDot.hlsl", "net_unet_out", 128, f"CIN=16 COUT=16 OUT_TEX=1 SKIP_TEX=1 {_NET_UP}"),
    )
]

# The motion networks' three again, with the loop over the taps left a loop (LOOPS in PortConvDot.hlsl). On an RX 6000 AMD's compiler writes it out otherwise:
# 5197, 4273 and 1558 instructions become 2419, 1161 and 716 (RGA, gfx1030), and 32 KB is all that its instruction cache holds
D3D12_LOOP_SHADERS: list[dict] = [
    {
        **spec,
        "name": spec["name"].replace("D12Net", "D12NetLoops"),
        "dxil_file": spec["dxil_file"].replace("D12Net", "D12NetLoops"),
        "defines": [*(d for d in spec["defines"] if not d.startswith("UNROLL=")), "UNROLL=1", "LOOPS=1"],
    }
    for spec in D3D12_NETWORK_SHADERS if spec["layout"] == "net_conv"
]

EXPECTED_D12_HUD_RESET_ROOT_DESCS: dict[int, tuple[int, int, int, int]] = {
    0: (4, 12, 0, 2),  # UAV u12 DATA_VOLATILE
    1: (4, 17, 0, 2),  # UAV u17 DATA_VOLATILE (the counts)
}
EXPECTED_D12_HUD_WARP_ROOT_DESCS: dict[int, tuple[int, int, int, int]] = {
    **EXPECTED_D12_WARP2_ROOT_DESCS,
    21: (3, 32, 0, 2),  # SRV t32 DATA_VOLATILE (listsRead)
    22: (4, 24, 0, 2),  # UAV u24 DATA_VOLATILE (scenes)
    23: (3, 17, 0, 2),  # SRV t17 DATA_VOLATILE (the flow)
}
EXPECTED_D12_HUD_COMPOSE_ROOT_DESCS: dict[int, tuple[int, int, int, int]] = {
    **EXPECTED_D12_COMPOSE2_ROOT_DESCS,
    22: (3, 32, 0, 2),  # SRV t32 DATA_VOLATILE (listsRead)
}
_D12_XEFG_SPLAT = {16: (3, 33, 0, 2)}  # SRV t33 DATA_VOLATILE (XeFG's splat) in place of u12


# The network kernels: b0 and root descriptors with the default flags, which is what the port sets
_D12_NET_UNET_DESCS = {1: (4, 1, 0, 0), 2: (3, 1, 0, 0), 3: (3, 2, 0, 0), 4: (3, 3, 0, 0), 5: (4, 0, 0, 0)}
EXPECTED_D12_NET_LAYOUTS: dict[str, tuple[dict, dict]] = {  # tables, root descriptors
    "net_conv": ({}, {1: (4, 1, 0, 0), 2: (3, 1, 0, 0), 3: (3, 2, 0, 0), 4: (4, 0, 0, 0)}),
    "net_unet_in": ({6: [(0, 1, 4, 0, 0, 0xFFFFFFFF)]}, _D12_NET_UNET_DESCS),
    "net_unet_up": ({}, {**_D12_NET_UNET_DESCS, 6: (4, 2, 0, 0)}),
    "net_unet_out": ({6: [(0, 1, 4, 0, 0, 0xFFFFFFFF)], 7: [(1, 1, 3, 0, 0, 0xFFFFFFFF)]}, _D12_NET_UNET_DESCS),
}


def verify_d3d12_optical_rts0(rts: bytes, layout: str) -> None:
    if len(rts) < 24:
        raise ValueError(f"RTS0 too small: {len(rts)} B")
    rs_ver, num_params, params_off, num_samplers, samplers_off, rs_flags = struct.unpack_from("<IIIIII", rts, 0)
    if rs_ver != 2:
        raise ValueError(f"RTS0 version {rs_ver} != 2 (v1.1)")
    if rs_flags != 0:
        raise ValueError(f"RTS0 root flags 0x{rs_flags:x} != 0")
    exp_consts: dict[int, tuple[int, int, int, int]] = {}
    exp_samplers = 1
    if layout == "warp":
        exp_tables = EXPECTED_D12_WARP1_TABLES
        exp_descs = EXPECTED_D12_WARP1_ROOT_DESCS
        exp_count = 11
    elif layout == "flow":
        exp_tables = EXPECTED_D12_FLOW_TABLES
        exp_descs = EXPECTED_D12_FLOW_ROOT_DESCS
        exp_count = 3
        exp_samplers = 0
    elif layout == "warp2":
        exp_tables = EXPECTED_D12_WARP_TABLES
        exp_descs = EXPECTED_D12_WARP2_ROOT_DESCS
        exp_count = 21
    elif layout == "compose":
        exp_tables = EXPECTED_D12_COMPOSE_TABLES
        exp_descs = EXPECTED_D12_COMPOSE_ROOT_DESCS
        exp_count = 16
    elif layout == "compose2":
        exp_tables = EXPECTED_D12_COMPOSE_TABLES
        exp_descs = EXPECTED_D12_COMPOSE2_ROOT_DESCS
        exp_count = 22
    elif layout == "compose2_xefg":
        exp_tables = EXPECTED_D12_COMPOSE_TABLES
        exp_descs = {**EXPECTED_D12_COMPOSE2_ROOT_DESCS, **_D12_XEFG_SPLAT}
        exp_count = 22
    elif layout == "splat":
        exp_tables = EXPECTED_D12_SPLAT_TABLES
        exp_consts = EXPECTED_D12_SPLAT_CONSTS
        exp_descs = EXPECTED_D12_SPLAT_ROOT_DESCS
        exp_count = 4
        exp_samplers = 0
    elif layout == "hud_reset":
        exp_tables = {}
        exp_descs = EXPECTED_D12_HUD_RESET_ROOT_DESCS
        exp_count = 2
        exp_samplers = 0
    elif layout == "hud_warp":
        exp_tables = EXPECTED_D12_WARP_TABLES
        exp_descs = EXPECTED_D12_HUD_WARP_ROOT_DESCS
        exp_count = 24
    elif layout == "hud_compose":
        exp_tables = EXPECTED_D12_COMPOSE_TABLES
        exp_descs = EXPECTED_D12_HUD_COMPOSE_ROOT_DESCS
        exp_count = 23
    elif layout == "hud_compose_xefg":
        exp_tables = EXPECTED_D12_COMPOSE_TABLES
        exp_descs = {**EXPECTED_D12_HUD_COMPOSE_ROOT_DESCS, **_D12_XEFG_SPLAT}
        exp_count = 23
    elif layout in EXPECTED_D12_NET_LAYOUTS:
        exp_tables, exp_descs = EXPECTED_D12_NET_LAYOUTS[layout]
        exp_consts = {0: (1, 0, 0, 12)}
        exp_count = 1 + len(exp_tables) + len(exp_descs)
        exp_samplers = 0
    else:
        raise ValueError(f"Unknown D3D12 optical layout {layout!r}")

    if num_samplers != exp_samplers:
        raise ValueError(f"RTS0 static sampler count {num_samplers} != {exp_samplers} for layout {layout}")

    if num_params != exp_count:
        raise ValueError(f"RTS0 param count {num_params} != {exp_count} for layout {layout}")

    for idx in range(num_params):
        ptype, _pvis, poff = struct.unpack_from("<III", rts, params_off + idx * 12)
        if idx in exp_tables:
            if ptype != 0:
                raise ValueError(f"RTS0 param[{idx}] type {ptype} != 0 (DESCRIPTOR_TABLE)")
            nranges, roff = struct.unpack_from("<II", rts, poff)
            actual_ranges: list[tuple[int, int, int, int, int, int]] = []
            for j in range(nranges):
                rtype, ndesc, breg, space, rflags, off_in_table = struct.unpack_from("<IIIIII", rts, roff + j * 24)
                actual_ranges.append((rtype, ndesc, breg, space, rflags, off_in_table))
            if actual_ranges != exp_tables[idx]:
                raise ValueError(f"RTS0 param[{idx}] mismatch: actual={actual_ranges} expected={exp_tables[idx]}")
        elif idx in exp_consts:
            exp_ptype, exp_reg, exp_space, exp_num32 = exp_consts[idx]
            if ptype != exp_ptype:
                raise ValueError(f"RTS0 param[{idx}] type {ptype} != {exp_ptype}")
            sreg, space, num32 = struct.unpack_from("<III", rts, poff)
            if (sreg, space, num32) != (exp_reg, exp_space, exp_num32):
                raise ValueError(
                    f"RTS0 param[{idx}] consts {(sreg, space, num32)} != {(exp_reg, exp_space, exp_num32)}"
                )
        elif idx in exp_descs:
            exp_ptype, exp_reg, exp_space, exp_flags = exp_descs[idx]
            if ptype != exp_ptype:
                raise ValueError(f"RTS0 param[{idx}] type {ptype} != {exp_ptype}")
            sreg, space, dflags = struct.unpack_from("<III", rts, poff)
            if (sreg, space, dflags) != (exp_reg, exp_space, exp_flags):
                raise ValueError(
                    f"RTS0 param[{idx}] desc {(sreg, space, dflags)} != {(exp_reg, exp_space, exp_flags)}"
                )

    if exp_samplers == 0:
        return
    (flt, au, av, aw, _miplod, aniso, cmpf, border, minlod, maxlod, sreg, space, _svis) = struct.unpack_from(
        "<IIIIfIIIffIII", rts, samplers_off
    )
    actual_smp = {
        "filter": flt,
        "address_u": au,
        "address_v": av,
        "address_w": aw,
        "max_anisotropy": aniso,
        "comparison_func": cmpf,
        "border_color": border,
        "shader_register": sreg,
        "register_space": space,
    }
    if actual_smp != EXPECTED_RTS0_SAMPLER:
        raise ValueError(f"RTS0 sampler[0] mismatch: actual={actual_smp} expected={EXPECTED_RTS0_SAMPLER}")
    if minlod != 0.0 or maxlod < 1e30:
        raise ValueError(f"RTS0 sampler[0] LOD mismatch: min={minlod} max={maxlod}")


def verify_psv0_threads(psv: bytes, expected_threads: tuple[int, int, int]) -> tuple[int, int, int]:
    if len(psv) < 52:
        raise ValueError(f"PSV0 too small: {len(psv)} B")
    info_sz, = struct.unpack_from("<I", psv, 0)
    if info_sz < 48 or 4 + info_sz > len(psv):
        raise ValueError(f"PSV0 info_size invalid: {info_sz} (len={len(psv)})")
    tx, ty, tz = struct.unpack_from("<III", psv, 4 + 36)
    if (tx, ty, tz) != expected_threads:
        raise ValueError(f"PSV0 NumThreads {(tx, ty, tz)} != {expected_threads}")
    return tx, ty, tz


# How the shader reads each buffer must match the views XeFG makes: PSVResourceType 4 = raw SRV, 5 = structured SRV,
# 7 = raw UAV. A wrong kind compiles and passes on some drivers, and reads garbage or nothing on others.
D3D12_OPTICAL_BUFFER_KINDS = {
    "warp": {("t", 0): 4, ("t", 8): 4, ("t", 17): 4, ("u", 10): 7, ("u", 11): 7},
    "flow": {("t", 0): 4, ("t", 9): 4, ("u", 12): 7},
    "warp2": {("t", 0): 4, ("u", 10): 7, ("u", 11): 7, ("u", 12): 7},
    "compose": {("t", 5): 5, ("t", 6): 5, ("t", 7): 5, ("t", 17): 4, ("u", 10): 7, ("u", 11): 7},
    "compose2": {("t", 5): 5, ("t", 6): 5, ("t", 7): 5, ("t", 17): 4, ("u", 10): 7, ("u", 11): 7, ("u", 12): 7},
    "splat": {("u", 12): 7},
    "hud_reset": {("u", 12): 7, ("u", 17): 7},
    "hud_warp": {("t", 17): 4, ("t", 32): 4, **{("u", r): 7 for r in range(10, 25)}},
    "hud_compose": {("t", 5): 5, ("t", 6): 5, ("t", 7): 5, ("t", 17): 4, ("t", 32): 4, **{("u", r): 7 for r in range(10, 18)}},
    "compose2_xefg": {("t", 5): 5, ("t", 6): 5, ("t", 7): 5, ("t", 17): 4, ("t", 33): 4, ("u", 10): 7, ("u", 11): 7},
    "hud_compose_xefg": {("t", 5): 5, ("t", 6): 5, ("t", 7): 5, ("t", 17): 4, ("t", 32): 4, ("t", 33): 4,
                         **{("u", r): 7 for r in (10, 11, *range(13, 18))}},
    "net_conv": {("t", 1): 5, ("t", 2): 4, ("u", 0): 7, ("u", 1): 7},
    "net_unet_in": {("t", 1): 5, ("t", 2): 4, ("t", 3): 4, ("t", 4): 3, ("u", 0): 7},
    "net_unet_up": {("t", 1): 5, ("t", 2): 4, ("t", 3): 4, ("u", 0): 7, ("u", 1): 7, ("u", 2): 7},
    "net_unet_out": {("t", 1): 5, ("t", 2): 4, ("t", 3): 4, ("t", 4): 3, ("u", 1): 7, ("u", 3): 6},
}
# What every shader of a layout reads
D3D12_OPTICAL_BUFFERS_NEEDED = {
    **{layout: set(D3D12_OPTICAL_BUFFER_KINDS[layout])
       for layout in ("compose", "compose2", "compose2_xefg", "flow", "splat", "hud_reset", *EXPECTED_D12_NET_LAYOUTS)},
    "hud_compose": {("t", 5), ("t", 6), ("t", 7), ("t", 17), ("t", 32), ("u", 10), ("u", 11)},
    "hud_compose_xefg": {("t", 5), ("t", 6), ("t", 7), ("t", 17), ("t", 32), ("t", 33), ("u", 10), ("u", 11)},
}


def verify_d3d12_optical_kinds(psv: bytes, layout: str) -> None:
    expected = D3D12_OPTICAL_BUFFER_KINDS[layout]
    seen = set()
    for entry in parse_psv0_resources(psv)[1]:
        rtype, _space, reg = entry[0], entry[1], entry[2]
        key = ("t" if rtype in (3, 4, 5) else "u" if rtype >= 6 else "", reg)
        if key not in expected:
            continue
        seen.add(key)
        if rtype != expected[key]:
            raise ValueError(f"PSV0 {key[0]}{key[1]} has resource type {rtype}, expected {expected[key]}")
    missing = D3D12_OPTICAL_BUFFERS_NEEDED.get(layout, set()) - seen
    if missing:
        raise ValueError(f"PSV0 is missing buffers: {sorted(missing)}")


def verify_model_and_waves(dxil: bytes, psv: bytes, wave_size: int | None) -> None:
    """cs_6_4 with the wave size left to the driver, or cs_6_6 with one wave size"""
    version, = struct.unpack_from("<I", dxil, 0)
    expected = 0x50066 if wave_size else 0x50064  # kind 5: compute
    if version != expected:
        raise ValueError(f"DXIL program version 0x{version:x} != 0x{expected:x}")
    waves = struct.unpack_from("<II", psv, 4 + 16)
    if waves != ((wave_size, wave_size) if wave_size else (0, 0xFFFFFFFF)):
        raise ValueError(f"PSV0 wave lane count {waves}, expected {wave_size or 'any'}")


def verify_d3d12_optical_dxil(dxil_bytes: bytes, spec: dict) -> dict[str, object]:
    digest, parts = parse_dxbc_parts(dxil_bytes)
    if not any(digest):
        raise ValueError("DXIL digest (bytes 4..19) is all zeros (unsigned DXIL; dxil.dll missing?)")
    for req in ("DXIL", "PSV0", "RTS0"):
        if req not in parts:
            raise ValueError(f"DXIL missing required part {req} (found {sorted(parts.keys())})")
    verify_d3d12_optical_rts0(parts["RTS0"], spec["layout"])
    threads = verify_psv0_threads(parts["PSV0"], spec["numthreads"])
    verify_model_and_waves(parts["DXIL"], parts["PSV0"], spec.get("wave_size"))
    verify_d3d12_optical_kinds(parts["PSV0"], spec["layout"])
    return {
        "digest": digest.hex(),
        "rts0_bytes": len(parts["RTS0"]),
        "numthreads": threads,
    }


def compile_d3d12_optical_dxil(delta_dir: Path, spec: dict, dxc_path: Path, out_dxil: Path) -> bytes:
    if not os.environ.get("XEFG_SKIP_SIGNER_PATH_CHECK"):
        check_dxc_signer(dxc_path)
    src_path = delta_dir / spec["source"]
    if not src_path.is_file():
        raise FileNotFoundError(f"Missing HLSL source {src_path}")
    wave_size = spec.get("wave_size")
    cmd = [str(dxc_path), "-T", "cs_6_6" if wave_size else "cs_6_4", "-E", "main", "-O3", *spec.get("dxc_flags", DXC_ORDER), "-I", str(delta_dir)]
    for d in (*spec["defines"], *spec.get("extra_defines", ())):
        cmd.append(f"-D{d}")
    cmd += ["-Fo", str(out_dxil), str(src_path)]
    subprocess.run(cmd, check=True)
    data = out_dxil.read_bytes()
    verify_d3d12_optical_dxil(data, spec)
    return data


# The sets of D3D12 shaders. The manifest has each as d3d12_<name>_shaders and d3d12_<name>_verified, and this script a
# --build-d3d12-<name>, --check-d3d12-<name>-dir and --require-d3d12-<name>.
D3D12_SETS: dict[str, dict] = {
    "optical": {"specs": D3D12_OPTICAL_SHADERS, "what": "W1d D3D12 optical", "commit": "build64"},
    "column_sharp": {"specs": D3D12_COLUMN_SHARP_SHADERS, "what": "DX-A D3D12 ColumnSplat/SharpMotion", "commit": "build69"},
    "tier4": {"specs": D3D12_TIER4_SHADERS, "what": "DX-F D3D12 Tier 4 Cleaner UI", "commit": "build80"},
    "wave32": {"specs": D3D12_WAVE32_SHADERS, "what": "DX-W D3D12 wave32", "commit": "build71"},
    "networks": {"specs": D3D12_NETWORK_SHADERS, "what": "D3D12 faster network", "commit": "build73"},
    "loops": {"specs": D3D12_LOOP_SHADERS, "what": "D3D12 network with loops", "commit": "build73"},
}


def describe_d3d12(spec: dict, data: bytes, info: dict) -> str:
    return (
        f"OK: {spec['dxil_file']} ({len(data)} B, sha256={sha256_hex(data)[:16]}..., "
        f"digest={info['digest']}, RTS0 {info['rts0_bytes']} B, PSV0 {info['numthreads']}"
        + (f", wave {spec['wave_size']}" if spec.get("wave_size") else "") + ")"
    )


def verify_d3d12_set_dir(kind: str, dxil_dir: Path) -> int:
    """Verify every DXIL file of a set in a directory (RTS0, PSV0, shader model, digest)."""
    for spec in D3D12_SETS[kind]["specs"]:
        dxil_path = dxil_dir / spec["dxil_file"]
        if not dxil_path.is_file():
            print(f"ERROR: missing {dxil_path}", file=sys.stderr)
            return 1
        data = dxil_path.read_bytes()
        try:
            info = verify_d3d12_optical_dxil(data, spec)
        except ValueError as exc:
            print(f"ERROR: {spec['dxil_file']} validation failed: {exc}", file=sys.stderr)
            return 1
        print(describe_d3d12(spec, data, info))
    return 0


def verify_d3d12_set_artifacts(kind: str, delta_dir: Path, manifest: dict, require_files: bool = False) -> int:
    shaders, verified = f"d3d12_{kind}_shaders", f"d3d12_{kind}_verified"
    if not isinstance(manifest.get(verified), bool):
        print(f"ERROR: manifest {verified} must be a JSON boolean", file=sys.stderr)
        return 1
    d12_map = manifest.get(shaders)
    if not isinstance(d12_map, dict):
        print(f"ERROR: manifest missing {shaders} object", file=sys.stderr)
        return 1
    specs = D3D12_SETS[kind]["specs"]
    pending = 0
    for spec in specs:
        name = spec["name"]
        entry = d12_map.get(name)
        if not isinstance(entry, dict):
            print(f"ERROR: manifest missing {shaders}.{name}", file=sys.stderr)
            return 1
        if (entry.get("dxil_file") != spec["dxil_file"] or entry.get("layout") != spec["layout"]
                or entry.get("wave_size") != spec.get("wave_size")):
            print(f"ERROR: manifest {shaders}.{name} metadata mismatch", file=sys.stderr)
            return 1
        dxil_path = delta_dir / spec["dxil_file"]
        if not dxil_path.is_file():
            if not require_files and entry.get("dxil_sha256") == "" and entry.get("bytes") == 0:
                pending += 1
                continue
            print(f"ERROR: missing {dxil_path}", file=sys.stderr)
            return 1
        data = dxil_path.read_bytes()
        actual_sha = sha256_hex(data)
        try:
            info = verify_d3d12_optical_dxil(data, spec)
        except ValueError as exc:
            print(f"ERROR: {spec['dxil_file']} validation failed: {exc}", file=sys.stderr)
            return 1
        if entry.get("dxil_sha256") != actual_sha:
            print(f"ERROR: {name} sha256 mismatch: manifest={entry.get('dxil_sha256')} actual={actual_sha}", file=sys.stderr)
            return 1
        if entry.get("bytes") != len(data):
            print(f"ERROR: {name} bytes mismatch: manifest={entry.get('bytes')} actual={len(data)}", file=sys.stderr)
            return 1
        print(describe_d3d12(spec, data, info))
    if pending > 0:
        print(f"INFO: {pending}/{len(specs)} {D3D12_SETS[kind]['what']} DXIL files pending Windows DXC 1.10.2611 build")
    print(f"OK: {verified}={manifest[verified]}")
    return 0


def build_d3d12_set(kind: str, delta_dir: Path, manifest: dict, dxc: Path) -> None:
    entries: dict[str, dict] = {}
    for spec in D3D12_SETS[kind]["specs"]:
        data = compile_d3d12_optical_dxil(delta_dir, spec, dxc, delta_dir / spec["dxil_file"])
        digest = sha256_hex(data)
        entries[spec["name"]] = {
            "dxil_file": spec["dxil_file"],
            "dxil_sha256": digest,
            "bytes": len(data),
            "local_size": spec["local_size"],
            "layout": spec["layout"],
            "source": spec["source"],
            "source_commit": D3D12_SETS[kind]["commit"],
            "defines": spec["defines"],
            "dxc_version": DXIL_DXC_VERSION,
        }
        if spec.get("wave_size"):
            entries[spec["name"]] |= {"shader_model": "6_6", "wave_size": spec["wave_size"]}
        print(f"BUILT: {spec['dxil_file']} ({len(data)} B, sha256={digest})")
    manifest[f"d3d12_{kind}_verified"] = manifest.get(f"d3d12_{kind}_verified", False)
    manifest[f"d3d12_{kind}_shaders"] = entries


# W16: 7 additional depth-enabled warp variants (model 18 + model 16)
EXPECTED_RTS0_M16_BYTES = 628
EXPECTED_RTS0_M16_TABLES: dict[int, list[tuple[int, int, int, int, int]]] = {
    0: [
        (0, 1, 0, 0, 0),
        (0, 1, 8, 0, 0),
        (0, 1, 9, 0, 0),
        (1, 1, 0, 0, 0),
        (1, 1, 1, 0, 0),
        (1, 1, 2, 0, 0),
        (1, 1, 3, 0, 0),
        (1, 1, 4, 0, 0),
    ],
    1: [(0, 1, 2, 0, 0)],
    2: [(0, 1, 3, 0, 0)],
    3: [(0, 1, 4, 0, 0)],
    4: [(0, 1, 6, 0, 0)],
    5: [
        (2, 1, 1, 0, 0),
        (2, 1, 2, 0, 0),
        (2, 1, 3, 0, 0),
        (2, 1, 4, 0, 0),
        (0, 1, 7, 0, 0),
    ],
}

def _warp_binding_remap(model16: bool, packed: bool) -> dict[int, int]:
    m = {
        0: 0, 2: 2, 3: 3, 4: 4, 8: 8,
        20: 64, 21: 65, 22: 66, 23: 67,
        41: 130, 42: 131, 43: 132, 30: 192,
    }
    if model16:
        m[6] = 6
        m[7] = 7
        m[9] = 9
    else:
        m[5] = 5
        m[6] = 6
    if not packed:
        m[24] = 68
    return m

WARP_VARIANTS: list[dict] = [
    {
        "program": 7417,
        "dxil_sha256": "4008095b006a59498f5b2837a27de6b0dad86c149d2092eb95e50602d57bdc9f",
        "model": 18, "packed": False, "hole_minus": True,
        "defines": ["OPTICAL", "HOLE_MINUS"],
        "hlsl_defines": ["HOLE_MINUS"],
        "spv_file": "DeltaWarp7417.spv",
        "dxil_file": "DeltaWarp4008095b.dxil",
        "binding_remap": _warp_binding_remap(False, False),
    },
    {
        "program": 7444,
        "dxil_sha256": "8c72d23e11db839d7b34941e2db85118003aeaa69f26b7b5cc201b14ad4ccd96",
        "model": 18, "packed": True, "hole_minus": False,
        "defines": ["OPTICAL", "PACKED"],
        "hlsl_defines": ["PACKED"],
        "spv_file": "DeltaWarp7444.spv",
        "dxil_file": "DeltaWarp8c72d23e.dxil",
        "binding_remap": _warp_binding_remap(False, True),
    },
    {
        "program": 7420,
        "dxil_sha256": "41fdd0aa080e72f044820d6a11579033443ba06a5263847de24ac163a4f08df6",
        "model": 18, "packed": True, "hole_minus": True,
        "defines": ["OPTICAL", "PACKED", "HOLE_MINUS"],
        "hlsl_defines": ["PACKED", "HOLE_MINUS"],
        "spv_file": "DeltaWarp7420.spv",
        "dxil_file": "DeltaWarp41fdd0aa.dxil",
        "binding_remap": _warp_binding_remap(False, True),
    },
    {
        "program": 7472,
        "dxil_sha256": "e6800a53087cd6cae5818f27645dbbac203c61ca016b2d4e928204e4fd9dd877",
        "model": 16, "packed": False, "hole_minus": False,
        "defines": ["OPTICAL", "MODEL16"],
        "hlsl_defines": ["MODEL16"],
        "spv_file": "DeltaWarp7472.spv",
        "dxil_file": "DeltaWarpe6800a53.dxil",
        "binding_remap": _warp_binding_remap(True, False),
    },
    {
        "program": 7445,
        "dxil_sha256": "8cb7e938320fb1f189d62959e2d937eb24f9a7a1e0041d45d16b2243db6ea776",
        "model": 16, "packed": False, "hole_minus": True,
        "defines": ["OPTICAL", "MODEL16", "HOLE_MINUS"],
        "hlsl_defines": ["MODEL16", "HOLE_MINUS"],
        "spv_file": "DeltaWarp7445.spv",
        "dxil_file": "DeltaWarp8cb7e938.dxil",
        "binding_remap": _warp_binding_remap(True, False),
    },
    {
        "program": 7440,
        "dxil_sha256": "8bde7db0638cb99e399b6d250b2c0ce5174d28085e25ee8bd4b534c85f96ec9b",
        "model": 16, "packed": True, "hole_minus": False,
        "defines": ["OPTICAL", "MODEL16", "PACKED"],
        "hlsl_defines": ["MODEL16", "PACKED"],
        "spv_file": "DeltaWarp7440.spv",
        "dxil_file": "DeltaWarp8bde7db0.dxil",
        "binding_remap": _warp_binding_remap(True, True),
    },
    {
        "program": 7478,
        "dxil_sha256": "f5326c8b3443b6d62911e30012de1497e5d039f8310c0164fd56d1b456d0434a",
        "model": 16, "packed": True, "hole_minus": True,
        "defines": ["OPTICAL", "MODEL16", "PACKED", "HOLE_MINUS"],
        "hlsl_defines": ["MODEL16", "PACKED", "HOLE_MINUS"],
        "spv_file": "DeltaWarp7478.spv",
        "dxil_file": "DeltaWarpf5326c8b.dxil",
        "binding_remap": _warp_binding_remap(True, True),
    },
]


def verify_rts0_for_model(rts: bytes, model: int) -> None:
    if len(rts) < 24:
        raise ValueError(f"RTS0 too small: {len(rts)} B")
    rs_ver, num_params, params_off, num_samplers, samplers_off, rs_flags = struct.unpack_from("<IIIIII", rts, 0)
    if rs_ver != 2 or rs_flags != 0 or num_params != 7 or num_samplers != 1:
        raise ValueError(f"RTS0 header mismatch: ver={rs_ver} flags={rs_flags} params={num_params} smp={num_samplers}")
    exp_tables = EXPECTED_RTS0_M16_TABLES if model == 16 else EXPECTED_RTS0_TABLES
    for idx in range(num_params):
        ptype, _pvis, poff = struct.unpack_from("<III", rts, params_off + idx * 12)
        if idx in exp_tables:
            if ptype != 0:
                raise ValueError(f"RTS0 param[{idx}] type {ptype} != 0")
            nranges, roff = struct.unpack_from("<II", rts, poff)
            actual_ranges = []
            for j in range(nranges):
                rtype, ndesc, breg, space, rflags, _off = struct.unpack_from("<IIIIII", rts, roff + j * 24)
                actual_ranges.append((rtype, ndesc, breg, space, rflags))
            if actual_ranges != exp_tables[idx]:
                raise ValueError(f"RTS0 param[{idx}] mismatch: actual={actual_ranges} expected={exp_tables[idx]}")
        elif idx == 6:
            if ptype != 1:
                raise ValueError(f"RTS0 param[6] type {ptype} != 1")
            sreg, space, nvals = struct.unpack_from("<III", rts, poff)
            if (sreg, space, nvals) != EXPECTED_RTS0_CONSTS:
                raise ValueError(f"RTS0 param[6] consts {(sreg, space, nvals)} != {EXPECTED_RTS0_CONSTS}")
    (flt, au, av, aw, _miplod, aniso, cmpf, border, minlod, maxlod, sreg, space, _svis) = struct.unpack_from(
        "<IIIIfIIIffIII", rts, samplers_off
    )
    actual_smp = {
        "filter": flt, "address_u": au, "address_v": av, "address_w": aw,
        "max_anisotropy": aniso, "comparison_func": cmpf, "border_color": border,
        "shader_register": sreg, "register_space": space,
    }
    if actual_smp != EXPECTED_RTS0_SAMPLER:
        raise ValueError(f"RTS0 sampler[0] mismatch: actual={actual_smp} expected={EXPECTED_RTS0_SAMPLER}")
    if minlod != 0.0 or maxlod < 1e30:
        raise ValueError(f"RTS0 sampler[0] LOD mismatch: min={minlod} max={maxlod}")


def verify_warp_variant_dxil(dxil_bytes: bytes, spec: dict) -> dict[str, object]:
    digest, parts = parse_dxbc_parts(dxil_bytes)
    if not any(digest):
        raise ValueError("DXIL digest (bytes 4..19) is all zeros (unsigned DXIL; dxil.dll missing?)")
    for req in ("DXIL", "PSV0", "RTS0"):
        if req not in parts:
            raise ValueError(f"DXIL missing required part {req}")
    verify_rts0_for_model(parts["RTS0"], spec["model"])
    threads = verify_psv0(parts["PSV0"])
    return {"digest": digest.hex(), "rts0_bytes": len(parts["RTS0"]), "numthreads": threads}


def compile_warp_variant_spv(comp_path: Path, spec: dict) -> tuple[bytes, int]:
    bmap = spec["binding_remap"]
    exp_bindings = sorted(bmap.values())
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "raw.spv"
        opt = Path(tmp) / "opt.spv"
        final = Path(tmp) / "final.spv"
        cmd = ["glslangValidator", "--quiet", "-V", "--target-env", "vulkan1.3", "-g0"]
        for d in spec["defines"]:
            cmd.append(f"-D{d}")
        cmd += ["-o", str(raw), str(comp_path)]
        subprocess.run(cmd, check=True)
        subprocess.run(["spirv-opt", "-O", str(raw), "-o", str(opt)], check=True)
        words = [w for (w,) in struct.iter_unpack("<I", opt.read_bytes())]
        words, fma_count = exact_fma(words)
        seen = []
        i = 5
        while i < len(words):
            op = words[i] & 0xFFFF
            count = words[i] >> 16
            if count <= 0 or i + count > len(words):
                raise ValueError(f"Malformed SPIR-V instruction at word {i}")
            if op == OP_DECORATE and count == 4 and words[i + 2] == DECORATION_BINDING:
                src = words[i + 3]
                if src not in bmap:
                    raise ValueError(f"Unexpected unmapped DeltaWarp binding {src} for program {spec['program']}")
                words[i + 3] = bmap[src]
                seen.append(bmap[src])
            i += count
        if sorted(seen) != exp_bindings:
            raise ValueError(f"Mapped bindings mismatch for {spec['program']}: got {sorted(seen)}, expected {exp_bindings}")
        data = struct.pack(f"<{len(words)}I", *words)
        final.write_bytes(data)
        subprocess.run(["spirv-val", "--target-env", "vulkan1.3", str(final)], check=True)
        return data, fma_count


def compile_warp_variant_dxil(hlsl_path: Path, spec: dict, dxc_path: Path, out_dxil: Path) -> bytes:
    if not os.environ.get("XEFG_SKIP_SIGNER_PATH_CHECK"):
        check_dxc_signer(dxc_path)
    cmd = [str(dxc_path), "-T", "cs_6_4", "-E", "main", "-O3", *DXC_ORDER]
    for d in spec["hlsl_defines"]:
        cmd.append(f"-D{d}")
    cmd += ["-Fo", str(out_dxil), str(hlsl_path)]
    subprocess.run(cmd, check=True)
    data = out_dxil.read_bytes()
    verify_warp_variant_dxil(data, spec)
    return data


def verify_warp_variants_dxil_dir(dxil_dir: Path) -> int:
    for spec in WARP_VARIANTS:
        dxil_path = dxil_dir / spec["dxil_file"]
        if not dxil_path.is_file():
            print(f"ERROR: missing {dxil_path}", file=sys.stderr)
            return 1
        data = dxil_path.read_bytes()
        try:
            info = verify_warp_variant_dxil(data, spec)
        except ValueError as exc:
            print(f"ERROR: {spec['dxil_file']} validation failed: {exc}", file=sys.stderr)
            return 1
        print(
            f"OK: {spec['dxil_file']} (prog {spec['program']}, M{spec['model']}, {len(data)} B, "
            f"sha256={sha256_hex(data)[:16]}..., digest={info['digest']}, RTS0 {info['rts0_bytes']} B, PSV0 {info['numthreads']})"
        )
    return 0


def verify_warp_variants_artifacts(delta_dir: Path, manifest: dict, require_dxil: bool = False) -> int:
    wv_map = manifest.get("warp_variants")
    if not isinstance(wv_map, dict):
        print("ERROR: manifest missing warp_variants object", file=sys.stderr)
        return 1
    pending_dxil = 0
    for spec in WARP_VARIANTS:
        key = str(spec["program"])
        entry = wv_map.get(key)
        if not isinstance(entry, dict):
            print(f"ERROR: manifest missing warp_variants.{key}", file=sys.stderr)
            return 1
        if entry.get("dxil_sha256") != spec["dxil_sha256"]:
            print(f"ERROR: warp_variants.{key} dxil_sha256 mismatch", file=sys.stderr)
            return 1
        spv_path = delta_dir / spec["spv_file"]
        if not spv_path.is_file():
            print(f"ERROR: missing {spv_path}", file=sys.stderr)
            return 1
        spv_data = spv_path.read_bytes()
        spv_sha = sha256_hex(spv_data)
        actual_bindings = inspect_bindings(spv_data)
        exp_bindings = sorted(spec["binding_remap"].values())
        if entry.get("spv_sha256") != spv_sha or entry.get("bytes") != len(spv_data):
            print(f"ERROR: warp_variants.{key} spv sha/bytes mismatch", file=sys.stderr)
            return 1
        if actual_bindings != exp_bindings:
            print(f"ERROR: warp_variants.{key} bindings {actual_bindings} != {exp_bindings}", file=sys.stderr)
            return 1
        dxil_path = delta_dir / spec["dxil_file"]
        if not dxil_path.is_file():
            if not require_dxil and entry.get("dxil_override_sha256", "") == "" and entry.get("dxil_bytes", 0) == 0:
                pending_dxil += 1
            else:
                print(f"ERROR: missing {dxil_path}", file=sys.stderr)
                return 1
        else:
            dxil_data = dxil_path.read_bytes()
            dxil_sha = sha256_hex(dxil_data)
            try:
                verify_warp_variant_dxil(dxil_data, spec)
            except ValueError as exc:
                print(f"ERROR: {spec['dxil_file']} validation failed: {exc}", file=sys.stderr)
                return 1
            if entry.get("dxil_override_sha256") != dxil_sha or entry.get("dxil_bytes") != len(dxil_data):
                print(f"ERROR: warp_variants.{key} dxil sha/bytes mismatch", file=sys.stderr)
                return 1
        print(f"OK: {spec['spv_file']} (M{spec['model']}, {len(spv_data)} B, sha256={spv_sha[:16]}..., {len(actual_bindings)} bindings)")
    if pending_dxil > 0:
        print(f"INFO: {pending_dxil}/7 W16 D3D12 warp variant DXIL files pending Windows DXC 1.10.2611 build")
    return 0

def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Build or verify DeltaWarp7423.spv and DeltaWarp4d0dee8a.dxil")
    parser.add_argument("--dir", type=Path, default=repo_root / "third_party" / "delta_fg",
                        help="Directory containing DeltaWarp shaders and manifest.json")
    parser.add_argument("--check", action="store_true", help="Verify existing artifacts against manifest.json")
    parser.add_argument("--build-dxil", action="store_true", help="Rebuild DeltaWarp4d0dee8a.dxil using --dxc")
    parser.add_argument("--build-columns", action="store_true", help="Build only the 3 ColumnSplat SPIR-V shaders without rebuilding existing W1c SPVs")
    parser.add_argument("--build-optical", action="store_true", help="Rebuild all optical SPIR-V shaders")
    parser.add_argument("--build-model16", action="store_true", help="Build only the SPIR-V shaders for XeFG's model 16")
    parser.add_argument("--build-turns", action="store_true", help="Build only the SPIR-V shaders that go along the camera's turn")
    parser.add_argument("--build-straight", action="store_true", help="Build only Sharper motion's SPIR-V shaders for AMD's Windows driver")
    parser.add_argument("--build-made", action="store_true", help="Build only Cleaner UI's compositions by a picture that is made here")
    parser.add_argument("--sharp-hud-from", type=Path, default=None, metavar="XEFG_SRC",
                        help="Take Sharper motion's and Cleaner UI's SPIR-V shaders from the headers of a Delta-FG checkout (its xefg/src)")
    for kind, d3d12_set in D3D12_SETS.items():
        flag, what = kind.replace("_", "-"), f"all {len(d3d12_set['specs'])} {d3d12_set['what']} DXIL files"
        parser.add_argument(f"--build-d3d12-{flag}", action="store_true", help=f"Compile {what} using --dxc")
        parser.add_argument(f"--require-d3d12-{flag}", action="store_true", help=f"Require {what} during --check")
        parser.add_argument(f"--check-d3d12-{flag}-dir", type=Path, default=None, help=f"Verify RTS0/PSV0/shader model/digest of {what} in a directory")
    parser.add_argument("--build-warp-variants", action="store_true", help="Build the 7 W16 SPIR-V warp variants without touching 7423")
    parser.add_argument("--build-warp-variants-dxil", action="store_true", help="Build the 7 W16 DXIL warp variants using --dxc")
    parser.add_argument("--check-warp-variants-dxil-dir", type=Path, default=None, help="Verify RTS0/PSV0/digest of all 7 W16 DXIL files in a directory")
    parser.add_argument("--require-warp-variants-dxil", action="store_true", help="Require all 7 W16 DXIL files during --check")
    parser.add_argument("--dxc", type=Path, default=None, help="Path to dxc executable (for --build-dxil)")
    parser.add_argument("--orig", type=Path, default=None,
                        help="Original 4d0dee8a DXBC to compare RTS0 byte-for-byte and PSV0 resource bindings")
    args = parser.parse_args()

    delta_dir = args.dir.resolve()
    orig_path = args.orig.resolve() if args.orig is not None else None
    for kind in D3D12_SETS:
        if (dxil_dir := getattr(args, f"check_d3d12_{kind}_dir")) is not None:
            return verify_d3d12_set_dir(kind, dxil_dir.resolve())
    if args.check_warp_variants_dxil_dir is not None:
        return verify_warp_variants_dxil_dir(args.check_warp_variants_dxil_dir.resolve())
    if args.check:
        return verify_artifacts(
            delta_dir, orig_path=orig_path,
            require_warp_variants_dxil=args.require_warp_variants_dxil,
            required_sets={kind for kind in D3D12_SETS if getattr(args, f"require_d3d12_{kind}")},
        )

    manifest_path = delta_dir / "manifest.json"
    existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}

    if args.build_warp_variants:
        comp_path = delta_dir / "DeltaWarp.comp"
        wv_entries: dict[str, dict] = dict(existing_manifest.get("warp_variants", {}))
        for spec in WARP_VARIANTS:
            data, fma_count = compile_warp_variant_spv(comp_path, spec)
            digest = sha256_hex(data)
            (delta_dir / spec["spv_file"]).write_bytes(data)
            prev = wv_entries.get(str(spec["program"]), {})
            wv_entries[str(spec["program"])] = {
                "program": spec["program"],
                "dxil_sha256": spec["dxil_sha256"],
                "model": spec["model"],
                "packed": spec["packed"],
                "hole_minus": spec["hole_minus"],
                "spv_file": spec["spv_file"],
                "spv_sha256": digest,
                "bytes": len(data),
                "push_constant_bytes": PUSH_CONSTANT_BYTES,
                "local_size": LOCAL_SIZE,
                "defines": spec["defines"],
                "fma_no_contraction_count": fma_count,
                "bindings": sorted(spec["binding_remap"].values()),
                "dxil_file": spec["dxil_file"],
                "dxil_override_sha256": prev.get("dxil_override_sha256", ""),
                "dxil_bytes": prev.get("dxil_bytes", 0),
                "dxil_dxc_version": DXIL_DXC_VERSION,
                "hlsl_defines": spec["hlsl_defines"],
            }
            print(f"BUILT: {spec['spv_file']} (M{spec['model']}, {len(data)} B, sha256={digest[:16]}..., exact_fma={fma_count})")
        existing_manifest["warp_variants"] = wv_entries
        manifest_path.write_text(json.dumps(existing_manifest, indent=2) + "\n", encoding="utf-8")
        return verify_artifacts(delta_dir, orig_path=orig_path)

    if args.build_warp_variants_dxil:
        if args.dxc is None:
            print("ERROR: --build-warp-variants-dxil requires --dxc <path>", file=sys.stderr)
            return 1
        hlsl_path = delta_dir / "DeltaWarp.hlsl"
        wv_entries = dict(existing_manifest.get("warp_variants", {}))
        for spec in WARP_VARIANTS:
            out_path = delta_dir / spec["dxil_file"]
            data = compile_warp_variant_dxil(hlsl_path, spec, args.dxc, out_path)
            digest = sha256_hex(data)
            entry = dict(wv_entries.get(str(spec["program"]), {}))
            entry["dxil_file"] = spec["dxil_file"]
            entry["dxil_override_sha256"] = digest
            entry["dxil_bytes"] = len(data)
            entry["dxil_dxc_version"] = DXIL_DXC_VERSION
            wv_entries[str(spec["program"])] = entry
            print(f"BUILT: {spec['dxil_file']} (M{spec['model']}, {len(data)} B, sha256={digest})")
        existing_manifest["warp_variants"] = wv_entries
        manifest_path.write_text(json.dumps(existing_manifest, indent=2) + "\n", encoding="utf-8")
        return verify_artifacts(delta_dir, orig_path=orig_path, require_warp_variants_dxil=True)

    if args.build_columns:
        opt_entries: dict[str, dict] = dict(existing_manifest.get("optical_shaders", {}))
        for spec in OPTICAL_SHADERS:
            if spec["name"] not in COLUMN_SPLAT_NAMES:
                continue
            data, fma_count = compile_optical_spv(delta_dir, spec)
            digest = sha256_hex(data)
            (delta_dir / spec["spv_file"]).write_bytes(data)
            opt_entries[spec["name"]] = {
                "spv_file": spec["spv_file"],
                "spv_sha256": digest,
                "bytes": len(data),
                "push_constant_bytes": spec["push_constant_bytes"],
                "local_size": spec["local_size"],
                "source": spec["source"],
                "source_commit": "build64",
                "defines": spec["defines"],
                "fma_no_contraction_count": fma_count,
                "bindings": sorted(spec["binding_remap"].values()),
            }
            print(f"BUILT: {spec['spv_file']} ({len(data)} B, sha256={digest[:16]}..., push={spec['push_constant_bytes']} B, exact_fma={fma_count})")
        existing_manifest["optical_gpu_verified"] = existing_manifest.get("optical_gpu_verified", False)
        existing_manifest["optical_shaders"] = opt_entries
        manifest_path.write_text(json.dumps(existing_manifest, indent=2) + "\n", encoding="utf-8")
        return verify_artifacts(delta_dir, orig_path=orig_path)

    if args.build_optical or args.build_model16 or args.build_turns or args.build_straight or args.build_made or args.sharp_hud_from is not None:
        opt_entries: dict[str, dict] = {} if args.build_optical else dict(existing_manifest.get("optical_shaders", {}))
        compiled = OPTICAL_SHADERS if args.build_optical else MODEL16_SHADERS if args.build_model16 else TURN_SHADERS if args.build_turns else STRAIGHT_SHADERS if args.build_straight else MADE_SHADERS if args.build_made else None
        for spec in SHARP_HUD_SHADERS if compiled is None else compiled:
            if compiled is None and spec["name"] in SHARP_HUD_OLDER and spec["name"] in opt_entries:
                continue  # these stay as they are
            data, fma_count = sharp_hud_from_header(args.sharp_hud_from, spec) if compiled is None else compile_optical_spv(delta_dir, spec)
            digest = sha256_hex(data)
            (delta_dir / spec["spv_file"]).write_bytes(data)
            opt_entries[spec["name"]] = {
                "spv_file": spec["spv_file"],
                "spv_sha256": digest,
                "bytes": len(data),
                "push_constant_bytes": spec["push_constant_bytes"],
                "local_size": spec["local_size"],
                "source": spec["source"],
                "source_commit": spec.get("source_commit", OPTICAL_SOURCE_COMMIT),
                "defines": spec["defines"],
                "fma_no_contraction_count": fma_count,
                "bindings": sorted(spec["binding_remap"].values()),
            }
            print(f"BUILT: {spec['spv_file']} ({len(data)} B, sha256={digest[:16]}..., push={spec['push_constant_bytes']} B, exact_fma={fma_count})")
        existing_manifest["optical_gpu_verified"] = existing_manifest.get("optical_gpu_verified", False)
        existing_manifest["optical_shaders"] = opt_entries
        manifest_path.write_text(json.dumps(existing_manifest, indent=2) + "\n", encoding="utf-8")
        return verify_artifacts(delta_dir, orig_path=orig_path)

    for kind in D3D12_SETS:
        if not getattr(args, f"build_d3d12_{kind}"):
            continue
        if args.dxc is None:
            print(f"ERROR: --build-d3d12-{kind.replace('_', '-')} requires --dxc <path>", file=sys.stderr)
            return 1
        build_d3d12_set(kind, delta_dir, existing_manifest, args.dxc)
        manifest_path.write_text(json.dumps(existing_manifest, indent=2) + "\n", encoding="utf-8")
        return verify_artifacts(delta_dir, orig_path=orig_path, required_sets={kind})

    if args.build_dxil:
        if args.dxc is None:
            print("ERROR: --build-dxil requires --dxc <path>", file=sys.stderr)
            return 1
        hlsl_path = delta_dir / "DeltaWarp.hlsl"
        if not hlsl_path.is_file():
            print(f"ERROR: missing {hlsl_path}", file=sys.stderr)
            return 1
        dxil_path = delta_dir / DXIL_FILE
        dxil_data = compile_delta_warp_dxil(hlsl_path, args.dxc, dxil_path)
        existing_manifest["dxil_file"] = DXIL_FILE
        existing_manifest["dxil_override_sha256"] = sha256_hex(dxil_data)
        existing_manifest["dxil_bytes"] = len(dxil_data)
        existing_manifest["dxil_dxc_version"] = DXIL_DXC_VERSION
        existing_manifest["dxil_dxc_cmd"] = DXIL_DXC_CMD
        existing_manifest.setdefault("d3d12_warp_verified", False)
        manifest_path.write_text(json.dumps(existing_manifest, indent=2) + "\n", encoding="utf-8")
        print(f"BUILT: {DXIL_FILE} ({len(dxil_data)} B, sha256={existing_manifest['dxil_override_sha256']})")
        return verify_artifacts(delta_dir, orig_path=orig_path)

    comp_path = delta_dir / "DeltaWarp.comp"
    if not comp_path.is_file():
        print(f"ERROR: missing {comp_path}", file=sys.stderr)
        return 1

    data, fma_count = compile_delta_warp_spv(comp_path)
    digest = sha256_hex(data)
    spv_path = delta_dir / "DeltaWarp7423.spv"
    spv_path.write_bytes(data)

    manifest = dict(existing_manifest)
    manifest.update({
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
    })
    manifest.setdefault("d3d12_warp_verified", False)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"BUILT: {spv_path.name} ({len(data)} B, sha256={digest}, exact_fma={fma_count})")
    return verify_artifacts(delta_dir)


if __name__ == "__main__":
    raise SystemExit(main())
