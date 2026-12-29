#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Builds src/MfgPort/Dp4aShaders/PortUNetScale.h: what the fusion U-Net at 3/4 or 1/2 of its size needs on DX12, beside upstream's kernels.
And the U-Net's kernels in upstream's PortDotDxil.h once more, by the defines that stand above each, since PortUNetConvDot.hlsl has a change here.
And PortHead16.h, the heads of model 16's flow networks, the only layers of those that need kernels of their own (PortCoarse.hlsl, KIND 4 and 20).
And PortSums.h, what the trial of the faster kernels sums their output up with (PortTensorSums.hlsl).

After Delta-FG's xefg/kernels/build_unet_scale_dxil.py (Valarck82, GPL-3.0). For each entry of upstream's PortUNetDotDxilLayers[lanes][size] (PortDotDxil.h)
PortUNetConvDot.hlsl is compiled with that entry's defines, but
  layer 0: IN_TEX=0 (its input is PortUNetDown.hlsl's tensor, which holds what IN_TEX reads);
  layer 11: OUT_TEX=0 and SKIP_TEX=0 (its output is a tensor, its skip PortUNetDown.hlsl's other one),
and with them PortUNetDown.hlsl and PortUNetUpscale.hlsl. DXIL has its root signature in it.

Usage: BuildUNetScale.py <dxc>    (DXC 1.10.2611, as the rest of the package)
"""
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SHADERS = Path(__file__).resolve().parent.parent / "src/MfgPort/Dp4aShaders"
CONV = "PortUNetConvDot.hlsl"


def compile_dxil(dxc: str, source: str, target: str, defines: str) -> bytes:
    with tempfile.TemporaryDirectory() as tmp:
        blob = Path(tmp) / "cs.dxil"
        subprocess.run([dxc, "-nologo", "-T", target, "-E", "main", "-O3", "-HV", "2021", "-Qstrip_debug", "-Qstrip_reflect", *defines.split(),
                        "-Fo", str(blob), str(SHADERS / "src" / source)], check=True)
        return blob.read_bytes()


def rebuild_conv(dxc: str) -> str:
    header = SHADERS / "PortDotDxil.h"
    text = header.read_text(encoding="utf-8")
    kernels = list(re.finditer(r"// PortUNetConvDot\.hlsl ([^\n]*)\ninline constexpr uint8_t \w+\[\] = \{\n(.*?)\};", text, re.S))
    with ThreadPoolExecutor(8) as pool:
        blobs = list(pool.map(lambda kernel: compile_dxil(dxc, CONV, "cs_6_6", kernel[1]), kernels))
    parts, end = [], 0
    for kernel, data in zip(kernels, blobs):
        parts += [text[end:kernel.start(2)], *("\t" + ", ".join(f"0x{b:02X}" for b in data[i:i + 24]) + ",\n" for i in range(0, len(data), 24))]
        end = kernel.end(2)
    text = "".join(parts) + text[end:]
    header.write_text(text, encoding="utf-8", newline="\n")
    print(f"{header.name}: {len(kernels)} kernels, {sum(map(len, blobs))} bytes")
    return text


def build_small(dxc: str, header: str, source: str, target: str, kernels: tuple[tuple[str, str], ...]) -> None:
    lines = [f"// Made by tools/BuildUNetScale.py from src/{source}, not by hand", "#pragma once", "#include <cstdint>", ""]
    for name, defines in kernels:
        data = compile_dxil(dxc, source, target, defines)
        lines += [f"// {defines}", f"inline constexpr uint8_t {name}[] = {{"]
        lines += ["\t" + ", ".join(f"0x{b:02X}" for b in data[i:i + 32]) + "," for i in range(0, len(data), 32)]
        lines += ["};", ""]
    (SHADERS / header).write_text("\n".join(lines), encoding="utf-8", newline="\n")


def main(dxc: str) -> None:
    build_small(dxc, "PortHead16.h", "PortCoarse.hlsl", "cs_6_6", (("PortHead16", "-DKIND=4"), ("PortRepackHead16", "-DKIND=20")))
    build_small(dxc, "PortSums.h", "PortTensorSums.hlsl", "cs_6_0", (("PortTensorSums", "-DTEX=0"), ("PortTextureSums", "-DTEX=1")))
    text = rebuild_conv(dxc)
    start = text.index("PortUNetDotDxilLayers[2][3][12] = {")
    rows = re.findall(r"\{ (\{ PortUNetDotDxil.*?\}) \},", text[start:text.index("};", start)])
    assert len(rows) == 6, len(rows)

    def defines_of(name: str) -> dict[str, str]:
        # A kernel's own, or for another name of the same one those that are written above it
        found = re.search(r"// PortUNetConvDot\.hlsl ([^\n]*)\ninline constexpr (?:uint8_t " + name + r"\[\]|auto& " + name + r" = )", text)
        assert found, name
        return dict(d[2:].split("=") for d in found.group(1).split())

    jobs: dict[tuple[str, str, str], str] = {}  # (source, target, defines): the array's name, in the order of the tables
    entries = []
    for row in rows:
        layers = re.findall(r"\{ (PortUNetDotDxil\w+), sizeof\(\w+\), ([^}]*)\}", row)
        assert len(layers) == 12, row
        pair = []
        for layer, changes in ((0, {"IN_TEX": "0"}), (11, {"OUT_TEX": "0", "SKIP_TEX": "0"})):
            name, config = layers[layer]
            defines = " ".join(f"-D{k}={v}" for k, v in {**defines_of(name), **changes}.items())
            array = jobs.setdefault((CONV, "cs_6_6", defines), f"PortUNetScaleDxil{len(jobs)}")
            pair.append(f"{{ {array}, sizeof({array}), {config.strip()} }}")
        entries.append("{ " + ", ".join(pair) + " }")
    jobs[("PortUNetDown.hlsl", "cs_6_0", "")] = "PortUNetDown"
    jobs[("PortUNetUpscale.hlsl", "cs_6_0", "")] = "PortUNetUpscale"

    with ThreadPoolExecutor(8) as pool:
        blobs = list(pool.map(lambda job: compile_dxil(dxc, *job), jobs))

    lines = ["// SPDX-License-Identifier: GPL-3.0-or-later",
             "// Made by tools/BuildUNetScale.py from src/PortUNetConvDot.hlsl, PortUNetDown.hlsl and PortUNetUpscale.hlsl, not by hand. The fusion U-Net at a",
             "// smaller size on DX12: its layers 0 and 11 on the port's tensors in place of XeFG's textures, and the passes between those and the textures",
             "#pragma once", '#include "PortDot.h"', "#include <cstddef>", "#include <cstdint>", ""]
    for ((source, target, defines), name), data in zip(jobs.items(), blobs):
        lines += [f"// {source} {target} {defines}".rstrip(), f"alignas(4) inline constexpr uint8_t {name}[] = {{"]
        lines += ["\t" + ", ".join(f"0x{b:02x}" for b in data[i:i + 32]) + "," for i in range(0, len(data), 32)]
        lines += ["};", ""]
    lines += ["// How they split their work is what PortUNetDotDxilLayers' entries say", "struct PortUNetScaleLayers", "{", "\tPortUNetDotVariant first, last;", "};", "",
              "// [subgroups of 32, of 64][1080p, 1440p, 4K], as PortUNetDotDxilLayers", "inline constexpr PortUNetScaleLayers PortUNetScaleDxilLayers[2][3] = {"]
    lines += ["\t{ " + ", ".join(entries[3 * lanes:3 * lanes + 3]) + " }," for lanes in range(2)]
    lines += ["};", ""]
    out = SHADERS / "PortUNetScale.h"
    out.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print(f"{out.name}: {len(jobs)} kernels, {sum(map(len, blobs))} bytes")


if __name__ == "__main__":
    main(sys.argv[1])
