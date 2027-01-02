#!/usr/bin/env python3
"""Precompile embedded HLSL compute shaders from src/HudTierPass.cpp, src/FrameGenerator.cpp, src/HudlessMatch.cpp, src/HudByAlpha.cpp,
src/HudPanels.cpp, src/CleanTrails.cpp, src/hudless/FindHudless.cpp and src/rr/RrShaders.h.

Extracts each shader constant directly from the C++ source (single source of truth),
compiles it with Windows SDK fxc.exe, and writes obj/generated/HudShadersPrecompiled.h
with FNV-1a 64-bit source+entry+target+flags hashes so runtime can verify exact parity
and fall back to D3DCompile on any mismatch.
"""

from __future__ import annotations

import argparse
import ast
import glob
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import NamedTuple


D3DCOMPILE_OPTIMIZATION_LEVEL3 = 1 << 15  # 0x8000


class ShaderSpec(NamedTuple):
    rel_path: str
    const_name: str
    entry: str
    target: str
    flags_name: str
    flags_value: int


# Authoritative table of every embedded HUD / depth-resample compute shader.
# Keep in 1-to-1 sync with CompileCs / ResampleDepthToMvSize calls (enforced by --check).
SHADER_TABLE: tuple[ShaderSpec, ...] = (
    # src/HudTierPass.cpp — core HUD tier pipelines
    ShaderSpec("src/HudTierPass.cpp", "kHudTierHlsl", "HudDiffGuardCS", "cs_5_0", "D3DCOMPILE_OPTIMIZATION_LEVEL3", D3DCOMPILE_OPTIMIZATION_LEVEL3),
    ShaderSpec("src/HudTierPass.cpp", "kHudTierHlsl", "HudDiffCompositeCS", "cs_5_0", "D3DCOMPILE_OPTIMIZATION_LEVEL3", D3DCOMPILE_OPTIMIZATION_LEVEL3),
    ShaderSpec("src/HudTierPass.cpp", "kHudTierHlsl", "SplitCompareCS", "cs_5_0", "D3DCOMPILE_OPTIMIZATION_LEVEL3", D3DCOMPILE_OPTIMIZATION_LEVEL3),
    ShaderSpec("src/HudTierPass.cpp", "kStaticHudUpdateHlsl", "StaticHudUpdateCS", "cs_5_0", "D3DCOMPILE_OPTIMIZATION_LEVEL3", D3DCOMPILE_OPTIMIZATION_LEVEL3),
    ShaderSpec("src/HudTierPass.cpp", "kStaticHudCompositeHlsl", "StaticHudCompositeCS", "cs_5_0", "D3DCOMPILE_OPTIMIZATION_LEVEL3", D3DCOMPILE_OPTIMIZATION_LEVEL3),
    ShaderSpec("src/HudTierPass.cpp", "kHudAlphaHlsl", "HudAlphaUavCS", "cs_5_1", "D3DCOMPILE_OPTIMIZATION_LEVEL3", D3DCOMPILE_OPTIMIZATION_LEVEL3),
    ShaderSpec("src/HudTierPass.cpp", "kHudAlphaHlsl", "HudAlphaCopyCS", "cs_5_1", "D3DCOMPILE_OPTIMIZATION_LEVEL3", D3DCOMPILE_OPTIMIZATION_LEVEL3),
    ShaderSpec("src/HudTierPass.cpp", "kUnjitterMVecsHlsl", "UnjitterMVecs2CS", "cs_5_0", "D3DCOMPILE_OPTIMIZATION_LEVEL3", D3DCOMPILE_OPTIMIZATION_LEVEL3),
    ShaderSpec("src/HudTierPass.cpp", "kUnjitterMVecsHlsl", "UnjitterMVecs4CS", "cs_5_0", "D3DCOMPILE_OPTIMIZATION_LEVEL3", D3DCOMPILE_OPTIMIZATION_LEVEL3),
    ShaderSpec("src/HudTierPass.cpp", "kMvEdgeFixHlsl", "MvEdgeFix2CS", "cs_5_0", "D3DCOMPILE_OPTIMIZATION_LEVEL3", D3DCOMPILE_OPTIMIZATION_LEVEL3),
    ShaderSpec("src/HudTierPass.cpp", "kMvEdgeFixHlsl", "MvEdgeFix4CS", "cs_5_0", "D3DCOMPILE_OPTIMIZATION_LEVEL3", D3DCOMPILE_OPTIMIZATION_LEVEL3),
    ShaderSpec("src/HudTierPass.cpp", "kHybridHudCompositeHlsl", "HybridHudCompositeCS", "cs_5_0", "D3DCOMPILE_OPTIMIZATION_LEVEL3", D3DCOMPILE_OPTIMIZATION_LEVEL3),
    ShaderSpec("src/HudTierPass.cpp", "kHudGrainHlsl", "HudGrainLookCS", "cs_5_0", "D3DCOMPILE_OPTIMIZATION_LEVEL3", D3DCOMPILE_OPTIMIZATION_LEVEL3),
    # src/HudTierPass.cpp — Tier 4 Bilateral-Grid Tone-Map Matcher (async)
    ShaderSpec("src/HudTierPass.cpp", "kBilateralToneMatchHlsl", "BilateralClearCS", "cs_5_0", "D3DCOMPILE_OPTIMIZATION_LEVEL3", D3DCOMPILE_OPTIMIZATION_LEVEL3),
    ShaderSpec("src/HudTierPass.cpp", "kBilateralToneMatchHlsl", "BilateralAccumCS", "cs_5_0", "D3DCOMPILE_OPTIMIZATION_LEVEL3", D3DCOMPILE_OPTIMIZATION_LEVEL3),
    ShaderSpec("src/HudTierPass.cpp", "kBilateralToneMatchHlsl", "BilateralSolveCS", "cs_5_0", "D3DCOMPILE_OPTIMIZATION_LEVEL3", D3DCOMPILE_OPTIMIZATION_LEVEL3),
    ShaderSpec("src/HudTierPass.cpp", "kBilateralToneMatchHlsl", "BilateralApplyCS", "cs_5_0", "D3DCOMPILE_OPTIMIZATION_LEVEL3", D3DCOMPILE_OPTIMIZATION_LEVEL3),
    # src/HudTierPass.cpp — Tier 4 256-bin Tone-Map Matcher (async)
    ShaderSpec("src/HudTierPass.cpp", "kToneMatchHlsl", "clear", "cs_5_0", "D3DCOMPILE_OPTIMIZATION_LEVEL3", D3DCOMPILE_OPTIMIZATION_LEVEL3),
    ShaderSpec("src/HudTierPass.cpp", "kToneMatchHlsl", "accumulate", "cs_5_0", "D3DCOMPILE_OPTIMIZATION_LEVEL3", D3DCOMPILE_OPTIMIZATION_LEVEL3),
    ShaderSpec("src/HudTierPass.cpp", "kToneMatchHlsl", "median", "cs_5_0", "D3DCOMPILE_OPTIMIZATION_LEVEL3", D3DCOMPILE_OPTIMIZATION_LEVEL3),
    ShaderSpec("src/HudTierPass.cpp", "kToneMatchHlsl", "fill", "cs_5_0", "D3DCOMPILE_OPTIMIZATION_LEVEL3", D3DCOMPILE_OPTIMIZATION_LEVEL3),
    ShaderSpec("src/HudTierPass.cpp", "kToneMatchHlsl", "apply", "cs_5_0", "D3DCOMPILE_OPTIMIZATION_LEVEL3", D3DCOMPILE_OPTIMIZATION_LEVEL3),
    # src/FrameGenerator.cpp — depth resample pass (flags 0 -> fxc default /O1)
    ShaderSpec("src/FrameGenerator.cpp", "kDepthResampleHlsl", "main", "cs_5_0", "0", 0),
    # src/HudlessMatch.cpp: Cleaner UI's picture without interface with the shown one's colors
    ShaderSpec("src/HudlessMatch.cpp", "kHudlessColorsHlsl", "TakeCS", "cs_5_0", "D3DCOMPILE_OPTIMIZATION_LEVEL3", D3DCOMPILE_OPTIMIZATION_LEVEL3),
    ShaderSpec("src/HudlessMatch.cpp", "kHudlessColorsHlsl", "MatchCS", "cs_5_0", "D3DCOMPILE_OPTIMIZATION_LEVEL3", D3DCOMPILE_OPTIMIZATION_LEVEL3),
    # src/HudByAlpha.cpp: Cleaner UI's picture without interface by the shown one's alpha
    ShaderSpec("src/HudByAlpha.cpp", "kHudByAlphaHlsl", "AlphaCountCS", "cs_5_0", "D3DCOMPILE_OPTIMIZATION_LEVEL3", D3DCOMPILE_OPTIMIZATION_LEVEL3),
    ShaderSpec("src/HudByAlpha.cpp", "kHudByAlphaHlsl", "AlphaPictureCS", "cs_5_0", "D3DCOMPILE_OPTIMIZATION_LEVEL3", D3DCOMPILE_OPTIMIZATION_LEVEL3),
    # src/hudless/FindHudless.cpp: what the shown picture has that the one found among the game's hasn't
    ShaderSpec("src/hudless/FindHudless.cpp", "kFindHudlessHlsl", "CompareCS", "cs_5_0", "D3DCOMPILE_OPTIMIZATION_LEVEL3", D3DCOMPILE_OPTIMIZATION_LEVEL3),
    # src/HudPanels.cpp: panels of the interface that slide
    ShaderSpec("src/HudPanels.cpp", "kHudPanelsHlsl", "SlideSeekCS", "cs_5_0", "D3DCOMPILE_OPTIMIZATION_LEVEL3", D3DCOMPILE_OPTIMIZATION_LEVEL3),
    ShaderSpec("src/HudPanels.cpp", "kHudPanelsHlsl", "SlidePickCS", "cs_5_0", "D3DCOMPILE_OPTIMIZATION_LEVEL3", D3DCOMPILE_OPTIMIZATION_LEVEL3),
    ShaderSpec("src/HudPanels.cpp", "kHudPanelsHlsl", "SlideMatchCS", "cs_5_0", "D3DCOMPILE_OPTIMIZATION_LEVEL3", D3DCOMPILE_OPTIMIZATION_LEVEL3),
    ShaderSpec("src/HudPanels.cpp", "kHudPanelsHlsl", "SlideJoinCS", "cs_5_0", "D3DCOMPILE_OPTIMIZATION_LEVEL3", D3DCOMPILE_OPTIMIZATION_LEVEL3),
    ShaderSpec("src/HudPanels.cpp", "kHudPanelsHlsl", "SlideWriteCS", "cs_5_0", "D3DCOMPILE_OPTIMIZATION_LEVEL3", D3DCOMPILE_OPTIMIZATION_LEVEL3),
    ShaderSpec("src/HudPanels.cpp", "kHudPanelsHlsl", "SlideStampCS", "cs_5_0", "D3DCOMPILE_OPTIMIZATION_LEVEL3", D3DCOMPILE_OPTIMIZATION_LEVEL3),
    # src/CleanTrails.cpp: what only one of the two real frames has
    ShaderSpec("src/CleanTrails.cpp", "kCleanTrailsHlsl", "TrailTilesCS", "cs_5_0", "D3DCOMPILE_OPTIMIZATION_LEVEL3", D3DCOMPILE_OPTIMIZATION_LEVEL3),
    ShaderSpec("src/CleanTrails.cpp", "kCleanTrailsHlsl", "TrailSpreadCS", "cs_5_0", "D3DCOMPILE_OPTIMIZATION_LEVEL3", D3DCOMPILE_OPTIMIZATION_LEVEL3),
    ShaderSpec("src/CleanTrails.cpp", "kCleanTrailsHlsl", "TrailFillCS", "cs_5_0", "D3DCOMPILE_OPTIMIZATION_LEVEL3", D3DCOMPILE_OPTIMIZATION_LEVEL3),
    # src/SceneCut.cpp: cuts that only the picture tells of
    ShaderSpec("src/SceneCut.cpp", "kSceneCutHlsl", "SceneCutCellsCS", "cs_5_0", "D3DCOMPILE_OPTIMIZATION_LEVEL3", D3DCOMPILE_OPTIMIZATION_LEVEL3),
    ShaderSpec("src/SceneCut.cpp", "kSceneCutHlsl", "SceneCutJudgeCS", "cs_5_0", "D3DCOMPILE_OPTIMIZATION_LEVEL3", D3DCOMPILE_OPTIMIZATION_LEVEL3),
    ShaderSpec("src/SceneCut.cpp", "kSceneCutHlsl", "SceneCutStampCS", "cs_5_0", "D3DCOMPILE_OPTIMIZATION_LEVEL3", D3DCOMPILE_OPTIMIZATION_LEVEL3),
    # src/rr/RrShaders.h, used by src/rr/RayReconstruction.cpp
    ShaderSpec("src/rr/RrShaders.h", "kRrPrepareHlsl", "PrepareCS", "cs_5_0", "D3DCOMPILE_OPTIMIZATION_LEVEL3", D3DCOMPILE_OPTIMIZATION_LEVEL3),
    ShaderSpec("src/rr/RrShaders.h", "kRrComposeHlsl", "ComposeCS", "cs_5_0", "D3DCOMPILE_OPTIMIZATION_LEVEL3", D3DCOMPILE_OPTIMIZATION_LEVEL3),
    # and by src/rr/EvenLight.h
    ShaderSpec("src/rr/RrShaders.h", "kRrEvenHlsl", "CellsCS", "cs_5_0", "D3DCOMPILE_OPTIMIZATION_LEVEL3", D3DCOMPILE_OPTIMIZATION_LEVEL3),
    ShaderSpec("src/rr/RrShaders.h", "kRrEvenHlsl", "HoldCS", "cs_5_0", "D3DCOMPILE_OPTIMIZATION_LEVEL3", D3DCOMPILE_OPTIMIZATION_LEVEL3),
    ShaderSpec("src/rr/RrShaders.h", "kRrEvenHlsl", "EvenCS", "cs_5_0", "D3DCOMPILE_OPTIMIZATION_LEVEL3", D3DCOMPILE_OPTIMIZATION_LEVEL3),
)


def normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n")


def compute_shader_key_hash(src: str, entry: str, target: str, flags: int) -> int:
    """Matches hud_shaders::ComputeShaderKeyHash in src/HudShaderCache.h bit-for-bit."""
    offset_basis = 14695981039346656037
    prime = 1099511628211
    mask64 = (1 << 64) - 1
    h = offset_basis

    def feed(data: bytes) -> None:
        nonlocal h
        for b in data:
            h ^= b
            h = (h * prime) & mask64

    feed(normalize_newlines(src).encode("utf-8"))
    feed(b"\x00")
    feed(entry.encode("ascii"))
    feed(b"\x00")
    feed(target.encode("ascii"))
    feed(b"\x00")
    feed(int(flags & 0xFFFFFFFF).to_bytes(4, "little"))
    return h


def extract_hlsl_constant(cpp_text: str, const_name: str) -> str:
    # 1. Raw string literal: constexpr [const] char kName[] = R"delim(...)delim";
    raw_pat = re.compile(
        rf'constexpr\s+(?:const\s+)?char\s+{re.escape(const_name)}\s*\[\s*\]\s*=\s*R"([^\s()]*)\((.*?)\)\1"\s*;',
        re.DOTALL,
    )
    m = raw_pat.search(cpp_text)
    if m:
        return normalize_newlines(m.group(2))

    # 2. Concatenated C string literals: constexpr [const] char kName[] = "..." "...";
    cat_pat = re.compile(
        rf'constexpr\s+(?:const\s+)?char\s+{re.escape(const_name)}\s*\[\s*\]\s*=\s*((?:"(?:[^"\\]|\\.)*"\s*)+);',
        re.DOTALL,
    )
    m = cat_pat.search(cpp_text)
    if m:
        parts = re.findall(r'"(?:[^"\\]|\\.)*"', m.group(1))
        decoded = "".join(ast.literal_eval(p) for p in parts)
        return normalize_newlines(decoded)

    raise RuntimeError(f"Could not extract HLSL constant '{const_name}'")


def find_fxc(explicit: str | None) -> str:
    if explicit:
        if Path(explicit).is_file():
            return explicit
        raise RuntimeError(f"Explicit --fxc path does not exist: {explicit}")
    env_fxc = os.environ.get("FXC_EXE")
    if env_fxc and Path(env_fxc).is_file():
        return env_fxc
    which_fxc = shutil.which("fxc.exe") or shutil.which("fxc")
    if which_fxc:
        return which_fxc
    # Search standard Windows 10/11 SDK locations, preferring highest version x64.
    candidates: list[str] = []
    for root in (
        r"C:\Program Files (x86)\Windows Kits\10\bin",
        r"C:\Program Files\Windows Kits\10\bin",
    ):
        candidates.extend(glob.glob(os.path.join(root, "*", "x64", "fxc.exe")))
        candidates.extend(glob.glob(os.path.join(root, "x64", "fxc.exe")))
    if candidates:
        candidates.sort(reverse=True)
        return candidates[0]
    raise RuntimeError("fxc.exe not found (set FXC_EXE or install Windows 10/11 SDK)")


def discover_source_shader_calls(repo_root: Path) -> set[tuple[str, str, str, str, int]]:
    """Parse HudTierPass.cpp and FrameGenerator.cpp to verify SHADER_TABLE has 1-to-1 coverage."""
    found: set[tuple[str, str, str, str, int]] = set()
    hud_cpp = (repo_root / "src/HudTierPass.cpp").read_text(encoding="utf-8")

    # 1. Direct makePso(kConst, sizeof(kConst) - 1, "Entry", ...) -> cs_5_0, LEVEL3
    for m in re.finditer(r'makePso\(\s*(k\w+Hlsl)\s*,\s*sizeof\(\1\)\s*-\s*1\s*,\s*"([^"]+)"', hud_cpp):
        found.add(("src/HudTierPass.cpp", m.group(1), m.group(2), "cs_5_0", D3DCOMPILE_OPTIMIZATION_LEVEL3))

    # 2. Direct ResolveCs(compile, kConst, sizeof(kConst) - 1, "Entry", out[, "cs_5_x"])
    for m in re.finditer(
        r'ResolveCs\(\s*[^,]+,\s*(k\w+Hlsl)\s*,\s*sizeof\(\1\)\s*-\s*1\s*,\s*"([^"]+)"\s*,\s*[^,\)]+(?:\s*,\s*"(cs_5_[01])")?',
        hud_cpp,
    ):
        target = m.group(3) or "cs_5_0"
        found.add(("src/HudTierPass.cpp", m.group(1), m.group(2), target, D3DCOMPILE_OPTIMIZATION_LEVEL3))

    # 3. makeUnjitterPso("Entry", ...) -> kUnjitterMVecsHlsl, cs_5_0, LEVEL3
    for m in re.finditer(r'makeUnjitterPso\(\s*"([^"]+)"', hud_cpp):
        found.add(("src/HudTierPass.cpp", "kUnjitterMVecsHlsl", m.group(1), "cs_5_0", D3DCOMPILE_OPTIMIZATION_LEVEL3))

    # 4. makeMvEdgeFixPso("Entry", ...) -> kMvEdgeFixHlsl, cs_5_0, LEVEL3
    for m in re.finditer(r'makeMvEdgeFixPso\(\s*"([^"]+)"', hud_cpp):
        found.add(("src/HudTierPass.cpp", "kMvEdgeFixHlsl", m.group(1), "cs_5_0", D3DCOMPILE_OPTIMIZATION_LEVEL3))

    # 5. kEntries arrays paired with ResolveCs(..., kConst, ..., kEntries[i], ...)
    for const_name, arr_pat in (
        ("kBilateralToneMatchHlsl", r'kEntries\[4\]\s*=\s*\{([^}]+)\}'),
        ("kToneMatchHlsl", r'kEntries\[5\]\s*=\s*\{([^}]+)\}'),
    ):
        m = re.search(arr_pat, hud_cpp)
        if not m:
            raise RuntimeError(f"Missing kEntries array for {const_name}")
        for entry in re.findall(r'"([^"]+)"', m.group(1)):
            found.add(("src/HudTierPass.cpp", const_name, entry, "cs_5_0", D3DCOMPILE_OPTIMIZATION_LEVEL3))

    # 6. FrameGenerator.cpp depth resample
    fg_cpp = (repo_root / "src/FrameGenerator.cpp").read_text(encoding="utf-8")
    m = re.search(
        r'FindPrecompiledHudShader\(\s*(kDepthResampleHlsl)\s*,\s*sizeof\(\1\)\s*-\s*1\s*,\s*"([^"]+)"\s*,\s*"(cs_5_[01])"\s*,\s*(\d+)\s*\)',
        fg_cpp,
    )
    if not m:
        raise RuntimeError("Missing FindPrecompiledHudShader call for kDepthResampleHlsl in src/FrameGenerator.cpp")
    found.add(("src/FrameGenerator.cpp", m.group(1), m.group(2), m.group(3), int(m.group(4))))

    # 7. The tables of passes of RayReconstruction.cpp and EvenLight.h: { kConst, sizeof(kConst) - 1, "Entry", ... } -> cs_5_0, LEVEL3
    rr_cpp = "".join((repo_root / f"src/rr/{name}").read_text(encoding="utf-8") for name in ("RayReconstruction.cpp", "EvenLight.h"))
    for m in re.finditer(r'\{\s*(kRr\w+Hlsl)\s*,\s*sizeof\(\1\)\s*-\s*1\s*,\s*"([^"]+)"', rr_cpp):
        found.add(("src/rr/RrShaders.h", m.group(1), m.group(2), "cs_5_0", D3DCOMPILE_OPTIMIZATION_LEVEL3))

    # 8. HudlessMatch.cpp's, HudByAlpha.cpp's, HudPanels.cpp's, CleanTrails.cpp's, SceneCut.cpp's and FindHudless.cpp's, the same
    for rel_path in ("src/HudlessMatch.cpp", "src/HudByAlpha.cpp", "src/HudPanels.cpp", "src/CleanTrails.cpp", "src/SceneCut.cpp", "src/hudless/FindHudless.cpp"):
        text = (repo_root / rel_path).read_text(encoding="utf-8")
        for m in re.finditer(r'\{\s*(k(?:Hud|CleanTrails|SceneCut|FindHudless)\w*Hlsl)\s*,\s*sizeof\(\1\)\s*-\s*1\s*,\s*"([^"]+)"', text):
            found.add((rel_path, m.group(1), m.group(2), "cs_5_0", D3DCOMPILE_OPTIMIZATION_LEVEL3))

    return found


def verify_table_and_sources(repo_root: Path) -> dict[tuple[str, str], str]:
    # Check uniqueness in SHADER_TABLE
    seen_keys: set[tuple[str, str, int]] = set()
    table_set: set[tuple[str, str, str, str, int]] = set()
    for spec in SHADER_TABLE:
        key = (spec.entry, spec.target, spec.flags_value)
        if key in seen_keys:
            raise RuntimeError(f"Duplicate shader key in SHADER_TABLE: {key}")
        seen_keys.add(key)
        table_set.add((spec.rel_path, spec.const_name, spec.entry, spec.target, spec.flags_value))

    # Verify 1-to-1 match with source call sites
    src_calls = discover_source_shader_calls(repo_root)
    missing_from_table = src_calls - table_set
    extra_in_table = table_set - src_calls
    if missing_from_table or extra_in_table:
        raise RuntimeError(
            f"SHADER_TABLE mismatch with C++ call sites:\n"
            f"  missing_from_table={sorted(missing_from_table)}\n"
            f"  extra_in_table={sorted(extra_in_table)}"
        )

    # Extract every HLSL constant and verify LF == CRLF hash invariance
    file_cache: dict[str, str] = {}
    extracted: dict[tuple[str, str], str] = {}
    for spec in SHADER_TABLE:
        if spec.rel_path not in file_cache:
            file_cache[spec.rel_path] = (repo_root / spec.rel_path).read_text(encoding="utf-8")
        k = (spec.rel_path, spec.const_name)
        if k not in extracted:
            src = extract_hlsl_constant(file_cache[spec.rel_path], spec.const_name)
            if not src.strip():
                raise RuntimeError(f"Extracted empty HLSL for {spec.const_name}")
            # The runtime hashes the literal's bytes as MSVC stored them. Outside /utf-8 a non-ASCII
            # character is converted to the code page, the hash no longer matches and every shader
            # silently falls back to D3DCompile, so keep the embedded HLSL plain ASCII.
            bad = sorted({c for c in src if ord(c) > 127})
            if bad:
                raise RuntimeError(f"Non-ASCII characters in {spec.const_name}: {bad!r}")
            extracted[k] = src
        src = extracted[k]
        h_lf = compute_shader_key_hash(src, spec.entry, spec.target, spec.flags_value)
        h_crlf = compute_shader_key_hash(src.replace("\n", "\r\n"), spec.entry, spec.target, spec.flags_value)
        if h_lf != h_crlf:
            raise RuntimeError(f"LF/CRLF hash mismatch for {spec.entry}: {h_lf:#x} != {h_crlf:#x}")

    return extracted


def compile_all(repo_root: Path, out_header: Path, fxc_path: str) -> None:
    extracted = verify_table_and_sources(repo_root)
    compiled: list[tuple[ShaderSpec, int, bytes]] = []

    with tempfile.TemporaryDirectory(prefix="xefg_hud_shaders_") as tmpdir:
        tmp = Path(tmpdir)
        for idx, spec in enumerate(SHADER_TABLE):
            src = extracted[(spec.rel_path, spec.const_name)]
            src_hash = compute_shader_key_hash(src, spec.entry, spec.target, spec.flags_value)
            hlsl_path = tmp / f"shader_{idx}_{spec.entry}.hlsl"
            dxbc_path = tmp / f"shader_{idx}_{spec.entry}.dxbc"
            hlsl_path.write_text(src, encoding="utf-8", newline="\n")

            cmd = [fxc_path, "/nologo", "/T", spec.target, "/E", spec.entry]
            if spec.flags_value == D3DCOMPILE_OPTIMIZATION_LEVEL3:
                cmd.append("/O3")
            elif spec.flags_value != 0:
                raise RuntimeError(f"Unsupported D3DCompile flags {spec.flags_value:#x} for {spec.entry}")
            # flags == 0 corresponds to D3DCOMPILE_OPTIMIZATION_LEVEL1 (fxc default /O1).
            cmd.extend(["/Fo", str(dxbc_path), str(hlsl_path)])

            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0 or not dxbc_path.is_file():
                raise RuntimeError(
                    f"fxc failed for {spec.const_name}::{spec.entry} ({spec.target}, flags={spec.flags_name}):\n"
                    f"cmd: {' '.join(cmd)}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
                )
            blob = dxbc_path.read_bytes()
            if len(blob) < 32 or blob[:4] != b"DXBC":
                raise RuntimeError(f"Invalid DXBC output for {spec.entry}: {len(blob)} bytes")
            compiled.append((spec, src_hash, blob))

    out_header.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = [
        "// Auto-generated by tools/BuildHudShaders.py. Do not edit manually.",
        "#pragma once",
        "",
        "namespace hud_shaders",
        "{",
    ]
    for idx, (spec, src_hash, blob) in enumerate(compiled):
        lines.append(
            f"\t// [{idx}] {spec.rel_path} :: {spec.const_name} :: {spec.entry} ({spec.target}, flags={spec.flags_name}, {len(blob)} bytes)"
        )
        lines.append(f"\tstatic constexpr uint8_t kPrecompiledHudShaderBytes_{idx}[{len(blob)}] = {{")
        for off in range(0, len(blob), 16):
            chunk = ", ".join(f"0x{b:02X}" for b in blob[off : off + 16])
            lines.append(f"\t\t{chunk},")
        lines.append("\t};")
        lines.append("")

    lines.append(f"\tstatic constexpr PrecompiledShaderEntry kPrecompiledHudShaders[{len(compiled)}] = {{")
    for idx, (spec, src_hash, blob) in enumerate(compiled):
        lines.append(
            f'\t\t{{ "{spec.entry}", "{spec.target}", {spec.flags_value}u, 0x{src_hash:016X}ull, '
            f"kPrecompiledHudShaderBytes_{idx}, sizeof(kPrecompiledHudShaderBytes_{idx}) }},"
        )
    lines.append("\t};")
    lines.append(f"\tstatic constexpr size_t kPrecompiledHudShaderCount = {len(compiled)}u;")
    lines.append("}")
    lines.append("")

    out_header.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    total_bytes = sum(len(b) for _, _, b in compiled)
    print(f"BuildHudShaders: wrote {out_header} ({len(compiled)} shaders, {total_bytes} bytes total)")


def main() -> int:
    parser = argparse.ArgumentParser(description="Precompile HUD HLSL compute shaders via fxc.exe")
    parser.add_argument("--repo-root", default=str(Path(__file__).resolve().parent.parent))
    parser.add_argument("--output", default=None, help="Output header path (default: <repo>/obj/generated/HudShadersPrecompiled.h)")
    parser.add_argument("--fxc", default=None, help="Explicit path to fxc.exe")
    parser.add_argument("--check", action="store_true", help="Verify SHADER_TABLE and HLSL extraction/hashing without invoking fxc.exe")
    args = parser.parse_args()

    repo_root = Path(args.repo_root).resolve()
    if args.check:
        extracted = verify_table_and_sources(repo_root)
        print(f"BuildHudShaders --check: ok ({len(SHADER_TABLE)} shaders across {len(extracted)} HLSL constants)")
        return 0

    out_header = Path(args.output) if args.output else (repo_root / "obj/generated/HudShadersPrecompiled.h")
    fxc_path = find_fxc(args.fxc)
    compile_all(repo_root, out_header, fxc_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
