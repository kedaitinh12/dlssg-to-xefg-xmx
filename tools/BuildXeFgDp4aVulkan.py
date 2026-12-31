#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
#
# V1 (v17r115): Build Vulkan DP4A Performance SPIR-V kernels + pre-serialized D3D12
# root signature blobs (.rs) into xefg_mfg_programs\vulkan\dp4a\ with manifest + SHA-256.
#
# Follows upstream dlssg-to-xefg (master_12) src/shaders/build.py:
# - PortConvDot.comp:     glslang -V --quiet --target-env vulkan1.3 -g0 -I<src> ... + spirv-opt -O + spirv-val
# - PortUNetConvDot.comp: glslang -V --quiet --target-env vulkan1.3 -g0 -I<src> ... (NO spirv-opt: >8 GB RAM on PATCH) + spirv-val
# - 16 non-conv HLSL kernels (PortCoarse.hlsl KIND=0,3,4,10..17,20; PortRefine.hlsl KIND=0,3; PortUNetUp.hlsl SKIP_TEX=0,1):
#   dxc -spirv -T cs_6_6 -E main -fspv-target-env=vulkan1.3 -fvk-use-dx-layout -fvk-t-shift 0 0 -fvk-u-shift 64 0 + spirv-val
#   with temp-copy cbuffer->[[vk::push_constant]] transform (matching XeFGFlowUp.hlsl) so upstream HLSL stays verbatim.
# - Root signatures: dxc -nologo -T rootsig_1_1 -E RS -Fo <rs> (shipped alongside .spv so V2 passes pRootSignature directly).
# - Identical (lanes, spirv_bytes) deduplicate to one .spv file; manifest records every variant name and alias target.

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

SPIRV_MAGIC = 0x07230203
DXBC_MAGIC = b"DXBC"

# ---- Upstream master_12 variant tables (matching src/shaders/build.py) ------------------------------

PORT_SIZES = ("Small", "Medium", "Large")

DOT_LAYERS = {
    "In224": (224, 224, 1),
    "Stride2In112": (112, 224, 2),
    "In64": (64, 64, 1),
    "Stride2In32": (32, 64, 2),
}

# [layer] -> (wave32 [Small, Medium, Large], wave64 [Small, Medium, Large]): OC/PX/WAVES/KSPLIT
DOT_CONVS = {
    "In224": (["8/1/9/9", "8/1/9/9", "8/1/6/3"], ["8/1/9/9", "8/1/9/9", "8/1/6/3"]),
    "Stride2In112": (["8/1/9/9", "8/1/9/9", "16/1/9/9"], ["8/1/9/9", "16/1/6/3", "16/1/6/3"]),
    "In64": (["16/1/6/3", "16/1/3/3", "16/1/2/1"], ["16/1/3/3", "16/1/3/3", "16/1/2/1"]),
    "Stride2In32": (["8/1/2/1", "8/1/2/1", "8/1/2/1"], ["8/1/1/1", "16/1/2/1", "16/1/2/1"]),
}

UNET_LAYERS = (
    (16, 16, "pool", 0),
    (16, 32, "pool", 0),
    (32, 64, "pool", 0),
    (64, 128, "pool", 0),
    (128, 64, "conv", 0),
    (64, 64, "up", 0),
    (64, 32, "conv", -128),
    (32, 32, "up", 0),
    (32, 16, "conv", -128),
    (16, 16, "up", 0),
    (16, 16, "conv", -128),
    (16, 16, "up", 0),
)

UNET_DOT_CONFIGS = {
    32: (
        "o16w4P o16w4O2P o16w2P o8w4O2P o8p2w8B8P o8p2w4O2P o8p2w8B2O4P o8p4w4P o8p4w2P Fo16w4t16P o16p4w4P Fo16p2w4t16P",
        "o16w4P o8w2P o16w4O2P o8w4O2P o8w8B8 o8p2w2P o8w2P o8p2w2P o8w4P Fo16w4t16P o16p2w2 o16p4w2P",
        "o16w2P o16w4P o16w2P o8w4P o16p2w8B8P o16p4w4P o8p4w2P o16p4w4P o16p4w4P o16p4w4P o16p2w2P Fo16p4w4t16P",
    ),
    64: (
        "o16w2P o8w4O2P o16w4O2P o8w4P o8p2w8B8P o8p2w8B2O4P o8w4O2P Fo16w4O2t16P o8p2w2P Fo16p2w4t32 o16p2w4 Fo16p2w4t16",
        "o16w2P o8w4O2P o8w4P o8w4O2P o8p2w8B8P o16w4O2P o8w4O2P Fo16w4O2t16P o16w4P Fo16p2w4t16 o16p2w2P Fo16p2w4t32",
        "o16w4P o16w2P o16w4O2P o16w4O2P o8p4w8B2O4P o16p4w4O2P o16p4w4O2P Fo32w4t16P o16p2w2P Fo16p2w4t16 o16p2w4P Fo16p2w4t32",
    ),
}

# Upstream DXIL-only tuning override (build.py:158): (lanes, size_idx, layer_idx) -> DXIL config
UNET_DOT_DXIL_OVERRIDES = {
    (32, 2, 4): "o8p4w8B2O4P",
}

CONV_DOT_RS = "RootConstants(num32BitConstants=12, b0), UAV(u1), SRV(t1), SRV(t2), UAV(u0)"

# 16 non-conv HLSL kernels used by the dot route (excludes K32 LinAlg-only PortRepackConvK32 / PortRepackUNetK32)
NON_CONV_KERNELS = (
    ("PortCoarseIn",         "PortCoarse.hlsl", "PortCoarse.h",    ["-DKIND=0"]),
    ("PortCoarseHead",       "PortCoarse.hlsl", "PortCoarse.h",    ["-DKIND=3"]),
    ("PortRepack6468",       "PortCoarse.hlsl", "PortCoarse.h",    ["-DKIND=10"]),
    ("PortRepackConv",       "PortCoarse.hlsl", "PortCoarse.h",    ["-DKIND=11"]),
    ("PortRepackParams",     "PortCoarse.hlsl", "PortCoarse.h",    ["-DKIND=12"]),
    ("PortRepackHead",       "PortCoarse.hlsl", "PortCoarse.h",    ["-DKIND=13"]),
    ("PortRepackHeadBias",   "PortCoarse.hlsl", "PortCoarse.h",    ["-DKIND=14"]),
    ("PortHead16",           "PortCoarse.hlsl", "PortHead16.h",    ["-DKIND=4"]),
    ("PortRepackHead16",     "PortCoarse.hlsl", "PortHead16.h",    ["-DKIND=20"]),
    ("PortRepack16432",      "PortCoarse.hlsl", "PortCoarse.h",    ["-DKIND=15"]),
    ("PortRepackUNet",       "PortCoarse.hlsl", "PortCoarse.h",    ["-DKIND=16"]),
    ("PortRepackUNetParams", "PortCoarse.hlsl", "PortCoarse.h",    ["-DKIND=17"]),
    ("PortRefineInDot",      "PortRefine.hlsl", "PortRefineDot.h", ["-DKIND=0"]),
    ("PortRefineHead",       "PortRefine.hlsl", "PortRefine.h",    ["-DKIND=3"]),
    ("PortUNetUp",           "PortUNetUp.hlsl", "PortUNetUp.h",    ["-DSKIP_TEX=0"]),
    ("PortUNetUpTex",        "PortUNetUp.hlsl", "PortUNetUp.h",    ["-DSKIP_TEX=1"]),
)


# RDNA 2 on RADV, whose compiler is ACO: the same two shaders in the shapes that Valarck measured as the fastest on Navi 22
# (dlssg-to-xefg tuned by Valarck, v19.1, build_aco.py and build_aco_unet.py, GPL-3.0). By size: Small, Medium, Large.
# name, OC, WAVES, KSPLIT, and whether the output channels are on the dispatch's x
ACO_COARSE = (
    ("AcoCoarseSmall", 16, 3, 3, False),
    ("AcoCoarseMedium", 8, 3, 3, True),
    ("AcoCoarseLarge", 16, 6, 3, False),
)
ACO_REFINE = ("AcoRefine", 16, 2, 1, False)
ACO_UNET = {
    3: ("o8w4P", "o8w4P", "o8w4O2P"),
    4: ("o8p2w4B2P", "o8w4O2P", "o8w4O2P"),
    5: ("o16w4O2P", "o16w4O2P", "o16w1P"),
    6: ("o16w2B2P", "o16w4O2P", "o8p2w4P"),
    8: ("o16w2P", "o16p4w4P", "o16p2w4P"),
}
# The upsample between two buffers, two bytes at a time (Valarck's v20)
ACO_UP = "AcoUNetUp"
UP_RS = "RootConstants(num32BitConstants=12, b0), UAV(u1), UAV(u2), UAV(u0)"
# What a layer wrote, summed up: the faster kernels are compared with the usual ones as they run (PortTensorSums.comp)
ACO_SUMS = (("AcoTensorSums", 0, "RootConstants(num32BitConstants=12, b0), UAV(u1), UAV(u0)"),
            ("AcoTextureSums", 1, "RootConstants(num32BitConstants=12, b0), UAV(u0), DescriptorTable(UAV(u3))"))
# The layers with fewer products (PortUNetProducts.comp), in the shapes that Valarck's build_aco_unet.py (v20.1) has for RADV on RDNA 2:
# name, layer, threads, pixels tall per thread, and what the driver does with a thread's rows. The last layer has a second one, for small
# pictures: its rows in a loop take fewer registers. src/MfgPort/UNetProducts.h puts XeFG's weights in once it runs
PRODUCT_MARK, PRODUCT_ZERO = 0x5E000000, 0x5D000000  # its kMark and kZero
UNROLL, LOOP = 1, 2  # OpLoopMerge's
ACO_PRODUCTS = (
    ("AcoProducts0", 0, 32, 1, UNROLL), ("AcoProducts1", 1, 32, 1, UNROLL), ("AcoProducts2", 2, 32, 1, LOOP),
    ("AcoProducts7", 7, 128, 1, UNROLL), ("AcoProducts9", 9, 64, 2, LOOP), ("AcoProducts10", 10, 64, 2, UNROLL),
    ("AcoProducts11", 11, 128, 2, UNROLL),
)
ACO_PRODUCT_ROWS = ("AcoProductsRows11", 11, 128, 2, LOOP)


# AMD's own Vulkan driver (Windows, AMDVLK), whose compiler is LLPC: the same two shaders with -DLLPC=1, in the shapes that upstream measured on an
# RX 9070 XT, all for subgroups of 32 and nearly the same at every size (dlssg-to-xefg 5ce0216, GPL-3.0). OC/PX/WAVES/KSPLIT,
# u: the loop over the taps written out, f: the activations not kept from moving
LLPC_CONVS = {
    "In224": ("16/1/6/3",) * 3,
    "Stride2In112": ("8/1/3/3",) * 3,
    "In64": ("8/1/2/1", "16/1/2/1uf", "16/1/2/1uf"),
    "Stride2In32": ("8/1/2/1",) * 3,
}
LLPC_UNET = "o16w4P o16w4 o16w4O2 o16w4O2 o16w4B4P o16w4B2P o16w4B2P o16w4O2P o16w4P Fo16p4w4t32 o16p2w4 Fo16p4w4t16"
# Unrolls their loops ahead of LLPC and takes the arrays apart, without what runs out of memory in -O. A game's profile in the driver that turns its
# unrolling off (Red Dead Redemption 2's on RX 9000 does) finds nothing left to turn off. --merge-blocks right after: two of the later passes go from
# block to block by recursion, and through the chain of them that an unrolled loop leaves they ran out of the 1 MB of stack that a program has on Windows
LLPC_PASSES = """--target-env=vulkan1.3 --inline-entry-points-exhaustive --eliminate-dead-branches --merge-return
    --inline-entry-points-exhaustive --ssa-rewrite --ccp --loop-unroll --eliminate-dead-branches --merge-blocks
    --simplify-instructions --scalar-replacement=0 --ssa-rewrite --ccp --simplify-instructions --eliminate-dead-code-aggressive
    --redundancy-elimination --cfg-cleanup --eliminate-dead-code-aggressive""".split()


# The U-Net at 3/4 or 1/2 of its size (Delta-FG's, Valarck82, GPL-3.0): layers 0 and 11 on the port's tensors in place of XeFG's textures, in the usual
# kernels' shapes, and the two passes between those and the textures. As tools/BuildUNetScale.py has them for DX12, whose DXIL names the passes here
SCALE_PASSES = tuple((name, f"{name}.hlsl", "PortUNetScale.h", []) for name in ("PortUNetDown", "PortUNetUpscale"))


def scale_variants() -> tuple[list[dict[str, object]], list[list[dict[str, object]]], list[dict[str, object]]]:
    """What to compile, [subgroups of 32, of 64][size] and the ones for AMD's own driver by size: the first and the last layer of each."""
    jobs: dict[str, dict[str, object]] = {}

    def pair(lanes: int, configs: list[str], prefix: str, extra: list[str]) -> dict[str, object]:
        found = {}
        for which, layer in (("first", 0), ("last", 11)):
            d, meta = unet_dot_pick(layer, configs[layer], lanes)
            d.update(IN_TEX=0, OUT_TEX=0, SKIP_TEX=0)
            name = f"{prefix}{lanes}_{layer}_{configs[layer]}"
            jobs[name] = {"name": name, "source": "PortUNetConvDot.comp", "defines": [f"-D{k}={v}" for k, v in d.items()] + extra, "lanes": lanes,
                          "root_signature": unet_rs(d), "llpc": bool(extra)}
            found[which] = {"variant": name, **meta}
        return found

    table = [[pair(lanes, line.split(), "PortUNetScale", []) for line in UNET_DOT_CONFIGS[lanes]] for lanes in (32, 64)]
    llpc = [pair(32, LLPC_UNET.split(), "LlpcUNetScale", ["-DLLPC=1"]) for _ in PORT_SIZES]
    return list(jobs.values()), table, llpc


def llpc_variants() -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """What to compile for AMD's own driver, and its table's rows by size. The whole network, unlike the fast table's."""
    jobs: dict[str, dict[str, object]] = {}
    sizes = []
    for size_idx, size_name in enumerate(PORT_SIZES):
        conv, unet = [], []
        for layer, configs in LLPC_CONVS.items():
            numbers, flags = re.fullmatch(r"([\d/]+)(\w*)", configs[size_idx]).groups()
            oc, px, waves, ksplit = map(int, numbers.split("/"))
            cin, cout, stride = DOT_LAYERS[layer]
            defines = [f"-D{k}={v}" for k, v in (("CIN", cin), ("COUT", cout), ("STRIDE", stride), ("LANES", 32), ("OC", oc), ("PX", px),
                                                 ("WAVES", waves), ("KSPLIT", ksplit), ("LLPC", 1))]
            defines += ["-DUNROLL_TAPS=1"] * ("u" in flags) + ["-DPIN=0"] * ("f" in flags)
            name = f"Llpc{layer}_{configs[size_idx].replace('/', '_')}"
            jobs[name] = {"name": name, "source": "PortConvDot.comp", "defines": defines, "lanes": 32, "root_signature": CONV_DOT_RS}
            conv.append({"variant": name, "layer_name": layer, "OC": oc, "PX": px, "LANES": 32, "WAVES": waves, "KSPLIT": ksplit})
        for layer_idx, config in enumerate(LLPC_UNET.split()):
            d, meta = unet_dot_pick(layer_idx, config, 32)
            name = f"LlpcUNet{layer_idx}_{config}"
            jobs[name] = {"name": name, "source": "PortUNetConvDot.comp", "defines": [f"-D{k}={v}" for k, v in d.items()] + ["-DLLPC=1"],
                          "lanes": 32, "root_signature": unet_rs(d)}
            unet.append({"variant": name, "layer": layer_idx, **meta})
        sizes.append({"size": size_name, "conv": conv, "unet": unet})
    return list(jobs.values()), sizes


def aco_conv_source(text: str, channels: int, channels_first: bool) -> str:
    """PortConvDot.comp with what leaves ACO more room. The results stay the same."""
    def once(old: str, new: str) -> None:
        nonlocal text
        if text.count(old) != 1:
            raise RuntimeError(f"PortConvDot.comp has {text.count(old)} times '{old}', the ACO variant needs it once")
        text = text.replace(old, new)

    if channels == 224:
        once("W >> 31", "0")  # a bit that no width has. Without it the loads can be moved
    else:
        once("for (uint tap = tap0;", "[[unroll]] for (uint tap = tap0;")
    if channels_first:
        once("const uint oc0 = gl_WorkGroupID.y * OC;", "const uint oc0 = gl_WorkGroupID.x * OC;")
        once("first = gl_WorkGroupID.x * (T * PX);", "first = gl_WorkGroupID.y * (T * PX);")
    return text


def aco_variants() -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """What to compile, and the fast table's rows by size."""
    jobs: dict[str, dict[str, object]] = {}
    sizes = []
    for size_idx, size_name in enumerate(PORT_SIZES):
        conv, unet = [], []
        for (name, oc, waves, ksplit, flip), channels, layer in ((ACO_COARSE[size_idx], 224, "In224"), (ACO_REFINE, 64, "In64")):
            defines = [f"-D{k}={v}" for k, v in (("CIN", channels), ("COUT", channels), ("STRIDE", 1), ("LANES", 32), ("OC", oc),
                                                 ("PX", 1), ("WAVES", waves), ("KSPLIT", ksplit), ("BSPLIT", 1), ("UNROLL", 1))]
            jobs[name] = {"name": name, "source": "PortConvDot.comp", "defines": defines, "lanes": 32, "root_signature": CONV_DOT_RS,
                          "channels": channels, "channels_first": flip}
            conv.append({"variant": name, "layer_name": layer, "OC": oc, "PX": 1, "LANES": 32, "WAVES": waves, "KSPLIT": ksplit,
                         "channels_first": flip})
        for layer_idx, configs in ACO_UNET.items():
            d, meta = unet_dot_pick(layer_idx, configs[size_idx], 32)
            name = f"AcoUNet{layer_idx}_{configs[size_idx]}"
            jobs[name] = {"name": name, "source": "PortUNetConvDot.comp", "defines": [f"-D{k}={v}" for k, v in d.items()], "lanes": 32,
                          "root_signature": unet_rs(d)}
            unet.append({"variant": name, "layer": layer_idx, **meta})
        sizes.append({"size": size_name, "conv": conv, "unet": unet})
    jobs[ACO_UP] = {"name": ACO_UP, "source": "PortUNetUp16.comp", "defines": [], "lanes": 32, "root_signature": UP_RS}
    for name, texture, root_signature in ACO_SUMS:
        jobs[name] = {"name": name, "source": "PortTensorSums.comp", "defines": [f"-DTEX={texture}"], "lanes": 32, "root_signature": root_signature}
    return list(jobs.values()), sizes


def product_shape(layer: int, threads: int, tall: int) -> dict[str, int]:
    """The defines of PortUNetProducts.comp, and what of the output a group makes."""
    cin, cout, kind, lo = UNET_LAYERS[layer]
    up = kind == "up"
    defines = {"CIN": cin, "POOL": int(kind == "pool"), "UP": int(up), "IN_TEX": int(layer == 0), "OUT_TEX": int(layer == 11), "LO": lo,
               "PH": tall, "THREADS": threads}
    return {"defines": defines, "wide": 32 if up else 8 if kind == "pool" else 16, "tall": threads // (16 if up else 8) * tall,
            "slices": cout // 16, "products": cin // 16 * 3 * 4 * 4 * 16}


def product_lines(cin: int) -> str:
    """What goes at //PRODUCTS: input block, row, sum, dword of the block, output, each with a weight of its own."""
    sums = ("LESS(a0[{w}], a2[{w}])", "LESS(a1[{w}], a3[{w}])", "PLUS(a1[{w}], a2[{w}])", "LESS(a2[{w}], a1[{w}])")
    lines, mark = [], PRODUCT_MARK
    for block in range(cin // 16):
        for row in range(3):
            lines.append(f"{{ ROW_AT(row + {row})")
            lines += [f"INPUT({k}, {row}, {block})" for k in range(4)]
            for m, text in enumerate(sums):
                for w in range(4):
                    adds = "".join(f" ADD({m}, {j}, {mark + j})" for j in range(16))
                    lines.append(f"{{ const int x = {text.format(w=w)};{adds} }}")
                    mark += 16
            lines.append("}")
    return "\n".join(lines)


def finish_product_template(data: bytes, loop: int, products: int, name: str) -> bytes:
    """Says what the driver does with the loop that stayed, and checks that Fill will find each product and what it's added to."""
    words = list(struct.unpack(f"<{len(data) // 4}I", data))
    loops, zeros, marks, dots, summed, i = 0, 0, {}, {}, set(), 5
    while i < len(words):
        op, count = words[i] & 0xFFFF, words[i] >> 16
        if op == 246 and words[i + 3] == LOOP:  # OpLoopMerge
            words[i + 3] = loop
            loops += 1
        elif op == 43 and count == 4:  # OpConstant
            if words[i + 3] == PRODUCT_ZERO:
                zeros += 1
            elif PRODUCT_MARK <= words[i + 3] < PRODUCT_MARK + products:
                marks[words[i + 2]] = words[i + 3] - PRODUCT_MARK
        elif op == 4450 and words[i + 4] in marks:  # OpSDot
            dots[words[i + 2]] = marks[words[i + 4]]
        elif op == 128 and words[i + 4] in dots:  # OpIAdd
            summed.add(dots.pop(words[i + 4]))
        i += count
    if loops != 1 or zeros != 1 or len(marks) != products or summed != set(range(products)) or dots:
        raise RuntimeError(f"{name}: {loops} loops, {zeros} zeros, {len(marks)} weights and {len(summed)} sums of {products}, {len(dots)} products left")
    return struct.pack(f"<{len(words)}I", *words)


def unet_rs(d: dict[str, int]) -> str:
    rs = "RootConstants(num32BitConstants=12, b0), UAV(u1), SRV(t1), SRV(t2), SRV(t3), UAV(u0)"
    if d["IN_TEX"] == 1 or d["SKIP_TEX"] == 1:
        rs += ", DescriptorTable(SRV(t4))"
    elif d["UP"] == 1:
        rs += ", UAV(u2)"
    if d["OUT_TEX"] == 1:
        rs += ", DescriptorTable(UAV(u3))"
    return rs


def unet_dot_pick(layer_idx: int, config: str, lanes: int) -> tuple[dict[str, int], dict[str, object]]:
    c = {k: int(v) for k, v in re.findall(r"([opwBOt])(\d+)", config)}
    fused, patch = config.startswith("F"), ("P" in config)
    oc, px, waves, bsplit, osplit = (c.get(k, 1) for k in "opwBO")
    tw = c.get("t", 0)
    cin, cout, kind, lo = UNET_LAYERS[layer_idx]
    defines = {
        "CIN": cin, "COUT": cout, "POOL": int(kind == "pool"),
        "IN_TEX": int(layer_idx == 0), "OUT_TEX": int(layer_idx == 11),
        "UP": int(fused), "SKIP_TEX": int(fused and layer_idx == 11),
        "LO": lo, "LANES": lanes, "OC": oc, "PX": px,
        "WAVES": waves, "BSPLIT": bsplit, "OSPLIT": osplit,
        "PATCH": int(patch), "TW": tw,
    }
    meta = {
        "OC": oc, "PX": px, "LANES": lanes, "WAVES": waves,
        "OSPLIT": osplit, "BSPLIT": bsplit, "TW": tw,
        "patch": patch, "fused": fused,
    }
    return defines, meta


def enumerate_expected_variants() -> dict[str, object]:
    """Pure variant table enumeration (no compiler required; used by both build and manifest tests)."""
    conv_table = []
    conv_compiled: dict[tuple[str, str], str] = {}
    conv_jobs = []
    for wave_idx, lanes in enumerate((32, 64)):
        wave_rows = []
        for layer, (cin, cout, stride) in DOT_LAYERS.items():
            size_rows = []
            for size_idx, (size_name, cfg) in enumerate(zip(PORT_SIZES, DOT_CONVS[layer][wave_idx])):
                oc, px, waves, ksplit = map(int, cfg.split("/"))
                defines = (
                    f"-DCIN={cin} -DCOUT={cout} -DSTRIDE={stride} -DLANES={lanes} "
                    f"-DOC={oc} -DPX={px} -DWAVES={waves} -DKSPLIT={ksplit}"
                )
                key = ("PortConvDot.comp", defines)
                if key not in conv_compiled:
                    vname = f"PortConvDot{lanes}{layer}{size_name}"
                    conv_compiled[key] = vname
                    conv_jobs.append({
                        "name": vname,
                        "source": "PortConvDot.comp",
                        "defines": defines.split(),
                        "lanes": lanes,
                        "optimize": True,
                        "root_signature": CONV_DOT_RS,
                    })
                size_rows.append({
                    "variant": conv_compiled[key],
                    "layer": layer,
                    "size": size_name,
                    "OC": oc, "PX": px, "LANES": lanes, "WAVES": waves, "KSPLIT": ksplit,
                })
            wave_rows.append(size_rows)
        conv_table.append(wave_rows)

    unet_table = []
    unet_compiled: dict[tuple[str, str], str] = {}
    unet_jobs = []
    for wave_idx, lanes in enumerate((32, 64)):
        wave_rows = []
        for size_idx, cfg_line in enumerate(UNET_DOT_CONFIGS[lanes]):
            layer_rows = []
            for layer_idx, cfg in enumerate(cfg_line.split()):
                d, meta = unet_dot_pick(layer_idx, cfg, lanes)
                defines = " ".join(f"-D{k}={v}" for k, v in d.items())
                key = ("PortUNetConvDot.comp", defines)
                if key not in unet_compiled:
                    vname = f"PortUNetDot{lanes}_{len(unet_compiled)}"
                    unet_compiled[key] = vname
                    unet_jobs.append({
                        "name": vname,
                        "source": "PortUNetConvDot.comp",
                        "defines": defines.split(),
                        "lanes": lanes,
                        "optimize": False,  # CRITICAL: spirv-opt OOMs (>8 GB) on PATCH variants
                        "root_signature": unet_rs(d),
                    })
                layer_rows.append({
                    "variant": unet_compiled[key],
                    "size": PORT_SIZES[size_idx],
                    "layer": layer_idx,
                    **meta,
                })
            wave_rows.append(layer_rows)
        unet_table.append(wave_rows)

    return {
        "conv_table": conv_table,
        "conv_jobs": conv_jobs,
        "unet_table": unet_table,
        "unet_jobs": unet_jobs,
        "non_conv": [
            {"name": name, "source": src, "dxil_header": hdr, "defines": defs}
            for name, src, hdr, defs in NON_CONV_KERNELS
        ],
    }


def extract_dxil_sha256(header_path: Path, symbol: str) -> str:
    txt = header_path.read_text(encoding="utf-8", errors="replace")
    m = re.search(rf"inline\s+constexpr\s+uint8_t\s+{re.escape(symbol)}\s*\[\s*\]\s*=\s*\{{([^}}]+)\}}", txt)
    if not m:
        raise RuntimeError(f"DXIL symbol {symbol} not found in {header_path}")
    raw = bytes(int(h, 16) for h in re.findall(r"0x[0-9a-fA-F]{2}", m.group(1)))
    if not raw.startswith(DXBC_MAGIC):
        raise RuntimeError(f"DXIL symbol {symbol} in {header_path} does not start with DXBC magic")
    return hashlib.sha256(raw).hexdigest()


def rewrite_cbuffer_to_push_constant(hlsl_text: str) -> str:
    """Transform `cbuffer Constants : register(b0) { ... };` into [[vk::push_constant]] struct + defines."""
    def repl(match: re.Match[str]) -> str:
        body = match.group(1).strip()
        fields: list[str] = []
        for stmt in body.split(";"):
            stmt = stmt.strip()
            if not stmt:
                continue
            parts = stmt.split(None, 1)
            if len(parts) == 2:
                for var in parts[1].split(","):
                    fields.append(var.strip())
        lines = [
            f"struct _VkPushConstants {{ {body} }};",
            "[[vk::push_constant]] _VkPushConstants _vkc;",
        ]
        for f in fields:
            lines.append(f"#define {f} _vkc.{f}")
        return "\n".join(lines)

    out, count = re.subn(
        r"cbuffer\s+Constants\s*:\s*register\(b0\)\s*\{([^}]+)\};",
        repl,
        hlsl_text,
    )
    if count == 0:
        raise RuntimeError("Expected at least one `cbuffer Constants : register(b0)` declaration")
    return out


def validate_spirv_bytes(data: bytes, label: str) -> None:
    if len(data) < 20 or (len(data) % 4) != 0:
        raise RuntimeError(f"Invalid SPIR-V size for {label}: {len(data)} bytes")
    magic = struct.unpack_from("<I", data, 0)[0]
    if magic != SPIRV_MAGIC:
        raise RuntimeError(f"Invalid SPIR-V magic for {label}: 0x{magic:08X}")


def run_cmd(cmd: list[str], label: str) -> None:
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        msg = (res.stderr or res.stdout or "").strip()
        raise RuntimeError(f"{label} failed (rc={res.returncode}): {' '.join(cmd)}\n{msg}")


def compile_root_signature(dxc: str, rs_str: str, tmp_dir: Path, out_rs: Path) -> bytes:
    rs_hlsl = tmp_dir / f"{out_rs.stem}.hlsl"
    rs_hlsl.write_text(f'#define RS "{rs_str}"\n', encoding="utf-8")
    run_cmd([dxc, "-nologo", "-T", "rootsig_1_1", "-E", "RS", "-Fo", str(out_rs), str(rs_hlsl)], f"dxc RS {out_rs.name}")
    data = out_rs.read_bytes()
    if len(data) < 32 or not data.startswith(DXBC_MAGIC):
        raise RuntimeError(f"Invalid root signature blob {out_rs.name} ({len(data)} bytes)")
    return data


def build_all(args: argparse.Namespace) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    src_dir = repo_root / "src" / "MfgPort" / "Dp4aShaders" / "src"
    hdr_dir = repo_root / "src" / "MfgPort" / "Dp4aShaders"
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Clean stale artifacts in output dir so no orphaned .spv/.rs remain
    for old in list(out_dir.glob("*.spv")) + list(out_dir.glob("*.rs")) + list(out_dir.glob("dp4a_manifest.json")):
        old.unlink()

    spec = enumerate_expected_variants()
    rs_files: dict[str, dict[str, object]] = {}
    seen_spv: dict[tuple[int, bytes], str] = {}
    spv_files: dict[str, dict[str, object]] = {}
    variant_to_spv: dict[str, dict[str, object]] = {}

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)

        def ensure_rs(rs_str: str) -> str:
            if rs_str not in rs_files:
                idx = len(rs_files)
                rs_name = "rs_conv_dot.rs" if rs_str == CONV_DOT_RS else f"rs_unet_{idx}.rs"
                rs_path = out_dir / rs_name
                data = compile_root_signature(args.dxc, rs_str, tmp, rs_path)
                rs_files[rs_str] = {
                    "file": rs_name,
                    "bytes": len(data),
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "definition": rs_str,
                }
            return str(rs_files[rs_str]["file"])

        # 1. Compile PortConvDot.comp (with spirv-opt -O) and PortUNetConvDot.comp (NO spirv-opt)
        for job in spec["conv_jobs"] + spec["unet_jobs"]:
            name = job["name"]
            spv_tmp = tmp / f"{name}.spv"
            cmd = [
                args.glslang, "-V", "--quiet", "--target-env", "vulkan1.3", "-g0",
                f"-I{src_dir}", *job["defines"], "-o", str(spv_tmp), str(src_dir / job["source"]),
            ]
            run_cmd(cmd, f"glslang {name}")
            if job["optimize"]:
                run_cmd([args.spirv_opt, "-O", str(spv_tmp), "-o", str(spv_tmp)], f"spirv-opt {name}")
            run_cmd([args.spirv_val, "--target-env", "vulkan1.3", str(spv_tmp)], f"spirv-val {name}")

            data = spv_tmp.read_bytes()
            validate_spirv_bytes(data, name)
            rs_file = ensure_rs(job["root_signature"])
            dedup_key = (job["lanes"], data)
            if dedup_key in seen_spv:
                canonical_file = seen_spv[dedup_key]
            else:
                canonical_file = f"{name}.spv"
                seen_spv[dedup_key] = canonical_file
                (out_dir / canonical_file).write_bytes(data)
                spv_files[canonical_file] = {
                    "bytes": len(data),
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "lanes": job["lanes"],
                    "source": job["source"],
                    "optimized": job["optimize"],
                    "rs_file": rs_file,
                }
            variant_to_spv[name] = {
                "file": canonical_file,
                "rs_file": rs_file,
                "lanes": job["lanes"],
                "aliased": (canonical_file != f"{name}.spv"),
            }

        # 1b. Copy & validate the 6 prebuilt RDNA 2 1440p SPIR-V network kernels (Delta-FG #288, GPL-3.0)
        fast_dir = repo_root / "third_party" / "delta_fg" / "networks"
        fast_conv_specs = [
            {"variant": "DeltaCoarseStride2", "layer": 1, "layer_name": "Stride2In112", "OC": 32, "PX": 1, "LANES": 32, "WAVES": 6, "KSPLIT": 3},
            {"variant": "DeltaRefineConv",    "layer": 2, "layer_name": "In64",         "OC": 16, "PX": 1, "LANES": 32, "WAVES": 8, "KSPLIT": 4},
            {"variant": "DeltaRefineStride2", "layer": 3, "layer_name": "Stride2In32",  "OC": 32, "PX": 1, "LANES": 32, "WAVES": 1, "KSPLIT": 1},
        ]
        fast_unet_specs = [
            {"variant": "DeltaUNetLayer7",  "layer": 7,  "OC": 16, "PX": 2, "LANES": 32, "WAVES": 4, "OSPLIT": 1, "BSPLIT": 1, "TW": 16, "patch": True, "fused": True},
            {"variant": "DeltaUNetLayer9",  "layer": 9,  "OC": 16, "PX": 2, "LANES": 32, "WAVES": 4, "OSPLIT": 1, "BSPLIT": 1, "TW": 16, "patch": True, "fused": True},
            {"variant": "DeltaUNetLayer11", "layer": 11, "OC": 16, "PX": 2, "LANES": 32, "WAVES": 4, "OSPLIT": 1, "BSPLIT": 1, "TW": 16, "patch": True, "fused": True},
        ]
        for fc in fast_conv_specs:
            name = fc["variant"]
            src_spv = fast_dir / f"{name}.spv"
            data = src_spv.read_bytes()
            validate_spirv_bytes(data, name)
            run_cmd([args.spirv_val, "--target-env", "vulkan1.3", str(src_spv)], f"spirv-val {name}")
            rs_file = ensure_rs(CONV_DOT_RS)
            canonical_file = f"{name}.spv"
            (out_dir / canonical_file).write_bytes(data)
            spv_files[canonical_file] = {
                "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
                "lanes": 32,
                "source": f"third_party/delta_fg/networks/{name}.spv",
                "optimized": True,
                "rs_file": rs_file,
            }
            variant_to_spv[name] = {"file": canonical_file, "rs_file": rs_file, "lanes": 32, "aliased": False}
        for fu in fast_unet_specs:
            name = fu["variant"]
            src_spv = fast_dir / f"{name}.spv"
            data = src_spv.read_bytes()
            validate_spirv_bytes(data, name)
            run_cmd([args.spirv_val, "--target-env", "vulkan1.3", str(src_spv)], f"spirv-val {name}")
            is_l11 = (fu["layer"] == 11)
            rs_file = ensure_rs(unet_rs({"IN_TEX": 0, "SKIP_TEX": int(is_l11), "UP": 1, "OUT_TEX": int(is_l11)}))
            canonical_file = f"{name}.spv"
            (out_dir / canonical_file).write_bytes(data)
            spv_files[canonical_file] = {
                "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
                "lanes": 32,
                "source": f"third_party/delta_fg/networks/{name}.spv",
                "optimized": False,
                "rs_file": rs_file,
            }
            variant_to_spv[name] = {"file": canonical_file, "rs_file": rs_file, "lanes": 32, "aliased": False}
        # 1c. The shapes for RADV on RDNA 2, at every size. Where both have a kernel, these are the ones that were measured later
        aco_jobs, aco_sizes = aco_variants()
        for job in aco_jobs:
            name = str(job["name"])
            spv_out = out_dir / f"{name}.spv"
            shader = src_dir / str(job["source"])
            if job["source"] == "PortConvDot.comp":
                text = aco_conv_source(shader.read_text(encoding="utf-8"), int(job["channels"]), bool(job["channels_first"]))
                shader = tmp / f"{name}.comp"
                shader.write_text(text, encoding="utf-8")
            run_cmd([args.glslang, "-V", "--quiet", "--target-env", "vulkan1.3", "-g0", f"-I{src_dir}", *job["defines"],
                     "-o", str(spv_out), str(shader)], f"glslang {name}")
            run_cmd([args.spirv_val, "--target-env", "vulkan1.3", str(spv_out)], f"spirv-val {name}")
            data = spv_out.read_bytes()
            validate_spirv_bytes(data, name)
            rs_file = ensure_rs(str(job["root_signature"]))
            spv_files[f"{name}.spv"] = {
                "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
                "lanes": 32,
                "source": job["source"],
                "optimized": False,
                "rs_file": rs_file,
            }
            variant_to_spv[name] = {"file": f"{name}.spv", "rs_file": rs_file, "lanes": 32, "aliased": False}
        # 1d. The whole network for AMD's own driver
        llpc_jobs, llpc_sizes = llpc_variants()
        for job in llpc_jobs:
            name = str(job["name"])
            spv_out = out_dir / f"{name}.spv"
            run_cmd([args.glslang, "-V", "--quiet", "--target-env", "vulkan1.3", "-g0", f"-I{src_dir}", *job["defines"],
                     "-o", str(spv_out), str(src_dir / str(job["source"]))], f"glslang {name}")
            run_cmd([args.spirv_opt, *LLPC_PASSES, str(spv_out), "-o", str(spv_out)], f"spirv-opt {name}")
            run_cmd([args.spirv_val, "--target-env", "vulkan1.3", str(spv_out)], f"spirv-val {name}")
            data = spv_out.read_bytes()
            validate_spirv_bytes(data, name)
            rs_file = ensure_rs(str(job["root_signature"]))
            spv_files[f"{name}.spv"] = {
                "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
                "lanes": 32,
                "source": job["source"],
                "optimized": True,
                "rs_file": rs_file,
            }
            variant_to_spv[name] = {"file": f"{name}.spv", "rs_file": rs_file, "lanes": 32, "aliased": False}
        # 1e. The templates of the layers with fewer products
        product_layers = []
        for name, layer, threads, tall, loop in (*ACO_PRODUCTS, ACO_PRODUCT_ROWS):
            shape = product_shape(layer, threads, tall)
            source = tmp / f"{name}.comp"
            text = (src_dir / "PortUNetProducts.comp").read_text(encoding="utf-8")
            if text.count("//PRODUCTS") != 1:
                raise RuntimeError("PortUNetProducts.comp needs one //PRODUCTS")
            source.write_text(text.replace("//PRODUCTS", product_lines(UNET_LAYERS[layer][0])), encoding="utf-8")
            spv_out = out_dir / f"{name}.spv"
            run_cmd([args.glslang, "-V", "--quiet", "--target-env", "vulkan1.3", "-g0",
                     *(f"-D{k}={v}" for k, v in shape["defines"].items()), "-o", str(spv_out), str(source)], f"glslang {name}")
            # Every sum becomes one instruction after another, a third of the size. The rows' loop stays
            run_cmd([args.spirv_opt, "--target-env=vulkan1.3", "--strip-debug", "--inline-entry-points-exhaustive", "--loop-unroll",
                     "--scalar-replacement=0", "--ssa-rewrite", "-O", str(spv_out), "-o", str(spv_out)], f"spirv-opt {name}")
            data = finish_product_template(spv_out.read_bytes(), loop, int(shape["products"]), name)
            spv_out.write_bytes(data)
            run_cmd([args.spirv_val, "--target-env", "vulkan1.3", str(spv_out)], f"spirv-val {name}")
            rs_file = ensure_rs(unet_rs({"IN_TEX": int(layer == 0), "SKIP_TEX": int(layer == 11), "UP": shape["defines"]["UP"],
                                         "OUT_TEX": int(layer == 11)}))
            spv_files[f"{name}.spv"] = {
                "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
                "lanes": 32,
                "source": "PortUNetProducts.comp",
                "optimized": True,
                "rs_file": rs_file,
            }
            variant_to_spv[name] = {"file": f"{name}.spv", "rs_file": rs_file, "lanes": 32, "aliased": False}
            product_layers.append({"variant": name, "layer": layer, "wide": shape["wide"], "tall": shape["tall"]})
        fast_table = {"lanes": 32, "size": "Medium", "conv": fast_conv_specs, "unet": fast_unet_specs, "sizes": aco_sizes, "up": ACO_UP,
                      "products": {"layers": product_layers[:-1], "rows": product_layers[-1]}}

        # 1f. The smaller U-Net's first and last layer. In a section of their own, so that what reads the tables above finds what it always did
        scale_jobs, scale_table, scale_llpc = scale_variants()
        scale_names = {}
        for job in scale_jobs:
            name = str(job["name"])
            spv_out = out_dir / f"{name}.spv"
            run_cmd([args.glslang, "-V", "--quiet", "--target-env", "vulkan1.3", "-g0", f"-I{src_dir}", *job["defines"],
                     "-o", str(spv_out), str(src_dir / str(job["source"]))], f"glslang {name}")
            if job["llpc"]:
                run_cmd([args.spirv_opt, *LLPC_PASSES, str(spv_out), "-o", str(spv_out)], f"spirv-opt {name}")
            run_cmd([args.spirv_val, "--target-env", "vulkan1.3", str(spv_out)], f"spirv-val {name}")
            data = spv_out.read_bytes()
            validate_spirv_bytes(data, name)
            rs_file = ensure_rs(str(job["root_signature"]))
            spv_files[f"{name}.spv"] = {
                "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
                "lanes": job["lanes"],
                "source": job["source"],
                "optimized": job["llpc"],
                "rs_file": rs_file,
            }
            scale_names[name] = {"file": f"{name}.spv", "rs_file": rs_file, "lanes": job["lanes"], "aliased": False}

        # 2. Compile 16 non-conv HLSL kernels via dxc -spirv, and the two passes of the smaller U-Net
        non_conv_manifest = []
        scale_passes = []
        rewritten_cache: dict[str, Path] = {}
        passes = [{"name": name, "source": src, "dxil_header": hdr, "defines": defs} for name, src, hdr, defs in SCALE_PASSES]
        for item in [*spec["non_conv"], *passes]:
            name = item["name"]
            src_name = item["source"]
            if src_name not in rewritten_cache:
                orig = (src_dir / src_name).read_text(encoding="utf-8")
                rewritten = rewrite_cbuffer_to_push_constant(orig)
                rw_path = tmp / src_name
                rw_path.write_text(rewritten, encoding="utf-8")
                rewritten_cache[src_name] = rw_path

            spv_out = out_dir / f"{name}.spv"
            dxc_cmd = [
                args.dxc, "-nologo", "-spirv", "-T", "cs_6_6", "-E", "main",
                "-fspv-target-env=vulkan1.3", "-fvk-use-dx-layout",
                "-fvk-t-shift", "0", "0", "-fvk-u-shift", "64", "0",
                *item["defines"], "-Fo", str(spv_out), str(rewritten_cache[src_name]),
            ]
            run_cmd(dxc_cmd, f"dxc -spirv {name}")
            run_cmd([args.spirv_val, "--target-env", "vulkan1.3", str(spv_out)], f"spirv-val {name}")
            data = spv_out.read_bytes()
            validate_spirv_bytes(data, name)
            dxil_sha = extract_dxil_sha256(hdr_dir / item["dxil_header"], name)
            spv_sha = hashlib.sha256(data).hexdigest()
            (scale_passes if item in passes else non_conv_manifest).append({
                "name": name,
                "file": f"{name}.spv",
                "source": src_name,
                "defines": item["defines"],
                "dxil_sha256": dxil_sha,
                "spv_sha256": spv_sha,
                "bytes": len(data),
            })

    manifest = {
        "schema_version": 1,
        "upstream_archive_sha256": "542e344197cfde79341b2ec11766135297eff698ece52352221cbecbeed92724",
        "root_signatures": list(rs_files.values()),
        "spv_files": spv_files,
        "variants": variant_to_spv,
        "conv_table": spec["conv_table"],
        "unet_table": spec["unet_table"],
        "fast_table": fast_table,
        "llpc_table": {"lanes": 32, "sizes": llpc_sizes},
        "non_conv": non_conv_manifest,
        "scale": {"variants": scale_names, "table": scale_table, "llpc": scale_llpc, "non_conv": scale_passes},
    }
    manifest_path = out_dir / "dp4a_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=False) + "\n", encoding="utf-8")

    print(
        f"Built Vulkan DP4A payload in {out_dir}: "
        f"{len(variant_to_spv)} dot variants -> {len(spv_files)} unique .spv, "
        f"{len(non_conv_manifest)} non-conv .spv, {len(scale_names)} + {len(scale_passes)} for the smaller U-Net, {len(rs_files)} .rs blobs"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Build Vulkan DP4A Performance SPIR-V kernels and manifest.")
    ap.add_argument("--glslang", required=True, help="Path to glslang executable")
    ap.add_argument("--dxc", required=True, help="Path to dxc executable")
    ap.add_argument("--spirv-opt", required=True, help="Path to spirv-opt executable")
    ap.add_argument("--spirv-val", required=True, help="Path to spirv-val executable")
    ap.add_argument("--output", required=True, help="Output directory (e.g. bin/Release/xefg_mfg_programs/vulkan/dp4a)")
    args = ap.parse_args()
    build_all(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
