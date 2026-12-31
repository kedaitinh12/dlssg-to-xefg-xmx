#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
#
# V1 (v17r115) manifest test:
# 1. Always checks variant-list parity between tools/BuildXeFgDp4aVulkan.py and
#    src/MfgPort/Dp4aShaders/PortDotDxil.h (2x4x3 convs + 2x3x12 U-Net layers + 16 non-conv kernels),
#    matching by variant names & dispatch parameters (not raw .spv file count, since identical SPIR-V aliases).
# 2. Verifies all 6 verbatim upstream shader sources exist in src/MfgPort/Dp4aShaders/src/ and
#    all 16 non-conv DXIL symbols exist in PortCoarse.h / PortRefine.h / PortRefineDot.h / PortUNetUp.h
#    (and K32 LinAlg-only repack kernels are excluded).
# 3. When --output <dir> is provided (after CI build), verifies dp4a_manifest.json, every .spv and .rs file,
#    SHA-256 digests, SPIR-V magic (0x07230203), and DXBC magic for .rs blobs.

from __future__ import annotations

import argparse
import hashlib
import json
import re
import struct
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

import BuildXeFgDp4aVulkan as builder  # noqa: E402


def parse_dxil_conv_table(text: str) -> list[list[list[dict[str, object]]]]:
    m = re.search(r"PortDotDxilConvs\[2\]\[4\]\[3\]\s*=\s*\{(.*?)\n\};", text, re.S)
    assert m, "PortDotDxilConvs[2][4][3] not found in PortDotDxil.h"
    entries = re.findall(
        r"\{\s*(\w+),\s*sizeof\(\1\),\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\s*\}",
        m.group(1),
    )
    assert len(entries) == 24, f"Expected 24 PortDotDxilConvs entries, got {len(entries)}"
    out = []
    idx = 0
    for _w in range(2):
        w_rows = []
        for _l in range(4):
            s_rows = []
            for _s in range(3):
                sym, oc, px, lanes, waves, ksplit = entries[idx]
                idx += 1
                s_rows.append({
                    "dxil_sym": sym,
                    "OC": int(oc), "PX": int(px), "LANES": int(lanes),
                    "WAVES": int(waves), "KSPLIT": int(ksplit),
                })
            w_rows.append(s_rows)
        out.append(w_rows)
    return out


def parse_dxil_unet_table(text: str) -> list[list[list[dict[str, object]]]]:
    m = re.search(r"PortUNetDotDxilLayers\[2\]\[3\]\[12\]\s*=\s*\{(.*?)\n\};", text, re.S)
    assert m, "PortUNetDotDxilLayers[2][3][12] not found in PortDotDxil.h"
    entries = re.findall(
        r"\{\s*(\w+),\s*sizeof\(\1\),\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+),\s*(true|false),\s*(true|false)\s*\}",
        m.group(1),
    )
    assert len(entries) == 72, f"Expected 72 PortUNetDotDxilLayers entries, got {len(entries)}"
    out = []
    idx = 0
    for _w in range(2):
        w_rows = []
        for _s in range(3):
            l_rows = []
            for _l in range(12):
                sym, oc, px, lanes, waves, osplit, bsplit, tw, patch, fused = entries[idx]
                idx += 1
                l_rows.append({
                    "dxil_sym": sym,
                    "OC": int(oc), "PX": int(px), "LANES": int(lanes), "WAVES": int(waves),
                    "OSPLIT": int(osplit), "BSPLIT": int(bsplit), "TW": int(tw),
                    "patch": (patch == "true"), "fused": (fused == "true"),
                })
            w_rows.append(l_rows)
        out.append(w_rows)
    return out


def check_static_parity() -> int:
    checks = 0
    src_dir = REPO_ROOT / "src" / "MfgPort" / "Dp4aShaders" / "src"
    hdr_dir = REPO_ROOT / "src" / "MfgPort" / "Dp4aShaders"

    # 1. Verify all 6 verbatim upstream shader sources exist
    for fn in ("PortConvDot.comp", "PortUNetConvDot.comp", "PortUNetUp.comp",
               "PortCoarse.hlsl", "PortRefine.hlsl", "PortUNetUp.hlsl"):
        p = src_dir / fn
        assert p.is_file() and p.stat().st_size > 0, f"Missing upstream shader source: {p}"
        checks += 1

    # 2. Verify cbuffer -> push_constant transform works cleanly on all 3 HLSL sources
    for fn in ("PortCoarse.hlsl", "PortRefine.hlsl", "PortUNetUp.hlsl"):
        rw = builder.rewrite_cbuffer_to_push_constant((src_dir / fn).read_text(encoding="utf-8"))
        assert "[[vk::push_constant]]" in rw and "cbuffer Constants" not in rw
        checks += 1

    spec = builder.enumerate_expected_variants()

    # 3. Verify PortUNetConvDot.comp NEVER enables spirv-opt (OOM guard) and PortConvDot.comp DOES
    assert all(j["optimize"] is True for j in spec["conv_jobs"])
    assert all(j["optimize"] is False for j in spec["unet_jobs"])
    checks += 2

    # 4. Compare variant tables against PortDotDxil.h
    dxil_txt = (hdr_dir / "PortDotDxil.h").read_text(encoding="utf-8")
    dxil_convs = parse_dxil_conv_table(dxil_txt)
    dxil_unets = parse_dxil_unet_table(dxil_txt)

    for w in range(2):
        for l in range(4):
            for s in range(3):
                vk_e = spec["conv_table"][w][l][s]
                dx_e = dxil_convs[w][l][s]
                # Variant name parity: PortConvDot<lanes><layer><size> vs PortConvDotDxil<lanes><layer><size>
                expected_dx_sym = vk_e["variant"].replace("PortConvDot", "PortConvDotDxil", 1)
                assert dx_e["dxil_sym"] == expected_dx_sym, f"Conv name mismatch at [{w}][{l}][{s}]: {vk_e['variant']} vs {dx_e['dxil_sym']}"
                for k in ("OC", "PX", "LANES", "WAVES", "KSPLIT"):
                    assert vk_e[k] == dx_e[k], f"Conv param {k} mismatch at [{w}][{l}][{s}]: {vk_e[k]} vs {dx_e[k]}"
                checks += 1

    for w in range(2):
        lanes = 32 if w == 0 else 64
        for s in range(3):
            for l in range(12):
                vk_e = spec["unet_table"][w][s][l]
                dx_e = dxil_unets[w][s][l]
                expected_dx_sym = vk_e["variant"].replace("PortUNetDot", "PortUNetDotDxil", 1)
                assert dx_e["dxil_sym"] == expected_dx_sym, f"U-Net name mismatch at [{w}][{s}][{l}]: {vk_e['variant']} vs {dx_e['dxil_sym']}"
                if (lanes, s, l) in builder.UNET_DOT_DXIL_OVERRIDES:
                    # Documented upstream DXIL-only tuning override (build.py:158)
                    _, dx_meta = builder.unet_dot_pick(l, builder.UNET_DOT_DXIL_OVERRIDES[(lanes, s, l)], lanes)
                    for k in ("OC", "PX", "LANES", "WAVES", "OSPLIT", "BSPLIT", "TW", "patch", "fused"):
                        assert dx_e[k] == dx_meta[k], f"DXIL override mismatch at [{w}][{s}][{l}] {k}"
                else:
                    for k in ("OC", "PX", "LANES", "WAVES", "OSPLIT", "BSPLIT", "TW", "patch", "fused"):
                        assert vk_e[k] == dx_e[k], f"U-Net param {k} mismatch at [{w}][{s}][{l}]: {vk_e[k]} vs {dx_e[k]}"
                checks += 1

    # 5. Verify 16 non-conv kernels exist in fork's DXIL headers and K32 variants are excluded
    non_conv_names = [k["name"] for k in spec["non_conv"]]
    assert len(non_conv_names) == 16, f"Expected 16 non-conv kernels, got {len(non_conv_names)}"
    assert "PortRepackConvK32" not in non_conv_names and "PortRepackUNetK32" not in non_conv_names
    for item in spec["non_conv"]:
        sha = builder.extract_dxil_sha256(hdr_dir / item["dxil_header"], item["name"])
        assert len(sha) == 64
        checks += 1

    # The shapes for RADV: every edit still finds its place in the shader, and each layer of each size has one
    conv_text = (src_dir / "PortConvDot.comp").read_text(encoding="utf-8")
    aco_jobs, aco_sizes = builder.aco_variants()
    assert len({j["name"] for j in aco_jobs}) == len(aco_jobs) == 19
    for job in aco_jobs:
        if job["source"] == "PortConvDot.comp":
            assert builder.aco_conv_source(conv_text, job["channels"], job["channels_first"]) != conv_text
        checks += 1
    assert [s["size"] for s in aco_sizes] == ["Small", "Medium", "Large"]
    for size in aco_sizes:
        assert [c["layer_name"] for c in size["conv"]] == ["In224", "In64"]
        assert [u["layer"] for u in size["unet"]] == [3, 4, 5, 6, 8]
        # A group goes through whole subgroups, and the dispatch through all the output channels
        for c in size["conv"]:
            assert c["WAVES"] % c["KSPLIT"] == 0 and (224 if c["layer_name"] == "In224" else 64) % c["OC"] == 0, c
        checks += 1

    # The kernels for AMD's own driver: the whole network at each size, for subgroups of 32, in groups that go through whole subgroups
    llpc_jobs, llpc_sizes = builder.llpc_variants()
    assert len({j["name"] for j in llpc_jobs}) == len(llpc_jobs) == 17 and all("-DLLPC=1" in j["defines"] for j in llpc_jobs)
    assert [s["size"] for s in llpc_sizes] == ["Small", "Medium", "Large"]
    for size in llpc_sizes:
        assert {c["layer_name"] for c in size["conv"]} == set(builder.DOT_LAYERS) and [u["layer"] for u in size["unet"]] == list(range(12))
        for c in size["conv"]:
            assert c["LANES"] == 32 and c["WAVES"] % c["KSPLIT"] == 0 and builder.DOT_LAYERS[c["layer_name"]][1] % c["OC"] == 0, c
        for u in size["unet"]:
            assert u["LANES"] == 32 and builder.UNET_LAYERS[u["layer"]][1] % u["OC"] == 0, u
        checks += 1
    # Where the size's kernel is the one that the test at the start runs, it makes 16 output channels in a group (In64SmallTest::kDispatchY)
    assert next(c for c in llpc_sizes[1]["conv"] if c["layer_name"] == "In64")["OC"] == 16
    checks += 1

    # The upsample in 16-bit lanes takes the place of PortUNetUp.comp: the same constants, buffers and groups
    ups = [(src_dir / fn).read_text(encoding="utf-8") for fn in ("PortUNetUp.comp", "PortUNetUp16.comp")]
    for line in ("layout(local_size_x = 64) in;", "layout(push_constant) uniform Constants { uint W, H, WP, HB, lowWP, lowHB, skipWP, skipHB; };",
                 "layout(set = 0, binding = 1) readonly buffer LowBuffer { uvec4 Low[]; };",
                 "layout(set = 0, binding = 2) readonly buffer SkipBuffer { uvec4 Skip[]; };",
                 "layout(set = 0, binding = 3) writeonly buffer DstBuffer { uvec4 Dst[]; };"):
        assert all(line in up for up in ups), f"PortUNetUp16.comp isn't laid out as PortUNetUp.comp: {line}"
        checks += 1
    assert f'#define RS "{builder.UP_RS}"' in (src_dir / "PortUNetUp.hlsl").read_text(encoding="utf-8")
    assert [j["name"] for j in aco_jobs if j["source"] == "PortUNetUp16.comp"] == [builder.ACO_UP]
    port = (src_dir.parents[1] / "Dp4aNetworkPort.cpp").read_text(encoding="utf-8")
    assert re.findall(r'kT\w+Sums = "(\w+)"', port) == [name for name, _, _ in builder.ACO_SUMS]
    checks += 2

    # The layers with fewer products: each has its place in the U-Net, and a group's part of the output is what the shader's groups make
    products = (*builder.ACO_PRODUCTS, builder.ACO_PRODUCT_ROWS)
    assert [p[1] for p in products] == [0, 1, 2, 7, 9, 10, 11, 11] and len({p[0] for p in products}) == len(products)
    assert set(p[1] for p in products).isdisjoint(builder.ACO_UNET) and all(p[0].startswith("AcoProducts") for p in products)
    text = (src_dir / "PortUNetProducts.comp").read_text(encoding="utf-8")
    assert text.count("//PRODUCTS") == 1
    for name, layer, threads, tall, loop in products:
        shape, cin = builder.product_shape(layer, threads, tall), builder.UNET_LAYERS[layer][0]
        assert shape["tall"] % tall == 0 and loop in (builder.UNROLL, builder.LOOP), name
        marks = [int(m) for m in re.findall(r"ADD\(\d+, \d+, (\d+)\)", builder.product_lines(cin))]
        assert marks == list(range(builder.PRODUCT_MARK, builder.PRODUCT_MARK + shape["products"])), f"{name}: {len(marks)} weights of {shape['products']}"
        checks += 1

    # The smaller U-Net's first and last layer: the usual kernels' shapes, on buffers. DX12 has the same two passes around it
    scale_jobs, scale_table, scale_llpc = builder.scale_variants()
    names = {j["name"] for j in scale_jobs}
    assert len(names) == len(scale_jobs) and not any(n.startswith(("Aco", "Delta")) for n in names)
    assert not names & {j["name"] for j in spec["conv_jobs"] + spec["unet_jobs"] + aco_jobs + llpc_jobs}
    assert all({"-DIN_TEX=0", "-DOUT_TEX=0", "-DSKIP_TEX=0"} <= set(j["defines"]) for j in scale_jobs)
    assert [len(rows) for rows in scale_table] == [3, 3] and len(scale_llpc) == 3
    usual = [(scale_table[w][s], spec["unet_table"][w][s]) for w in range(2) for s in range(3)] + [(scale_llpc[s], llpc_sizes[s]["unet"]) for s in range(3)]
    for pair, layers in usual:
        for which, layer in (("first", 0), ("last", 11)):
            assert pair[which]["variant"] in names
            assert all(pair[which][k] == layers[layer][k] for k in ("OC", "PX", "LANES", "WAVES", "OSPLIT", "BSPLIT", "TW", "patch", "fused")), pair[which]
            checks += 1
    for name, source, header, _ in builder.SCALE_PASSES:
        text = (src_dir / source).read_text(encoding="utf-8")
        assert "[[vk::push_constant]]" in builder.rewrite_cbuffer_to_push_constant(text)
        assert len(builder.extract_dxil_sha256(hdr_dir / header, name)) == 64
        checks += 1

    # 6. Verify NOTICE.md records upstream archive SHA-256
    notice = (REPO_ROOT / "NOTICE.md").read_text(encoding="utf-8")
    assert "542e344197cfde79341b2ec11766135297eff698ece52352221cbecbeed92724" in notice
    checks += 1

    return checks


def check_built_output(out_dir: Path) -> int:
    checks = 0
    manifest_path = out_dir / "dp4a_manifest.json"
    assert manifest_path.is_file(), f"Missing manifest: {manifest_path}"
    m = json.loads(manifest_path.read_text(encoding="utf-8"))
    spec = builder.enumerate_expected_variants()

    # Check every root signature blob
    rs_by_file = {r["file"]: r for r in m["root_signatures"]}
    assert len(rs_by_file) >= 2
    for fn, info in rs_by_file.items():
        p = out_dir / fn
        assert p.is_file(), f"Missing .rs blob: {p}"
        data = p.read_bytes()
        assert data.startswith(builder.DXBC_MAGIC), f"Invalid DXBC magic in {fn}"
        assert len(data) == info["bytes"]
        assert hashlib.sha256(data).hexdigest() == info["sha256"]
        checks += 1

    # Check every unique dot .spv file
    for fn, info in m["spv_files"].items():
        p = out_dir / fn
        assert p.is_file(), f"Missing .spv file: {p}"
        data = p.read_bytes()
        builder.validate_spirv_bytes(data, fn)
        assert len(data) == info["bytes"]
        assert hashlib.sha256(data).hexdigest() == info["sha256"]
        assert info["rs_file"] in rs_by_file
        checks += 1

    # Check every variant name in conv + U-Net tables resolves in manifest (aliasing allowed)
    expected_fast_conv = {
        "DeltaCoarseStride2": (1, 32, 1, 32, 6, 3),
        "DeltaRefineConv":    (2, 16, 1, 32, 8, 4),
        "DeltaRefineStride2": (3, 32, 1, 32, 1, 1),
    }
    expected_fast_unet = {
        "DeltaUNetLayer7":  (7,  16, 2, 32, 4, 1, 1, 16, True, True),
        "DeltaUNetLayer9":  (9,  16, 2, 32, 4, 1, 1, 16, True, True),
        "DeltaUNetLayer11": (11, 16, 2, 32, 4, 1, 1, 16, True, True),
    }
    assert "fast_table" in m, "dp4a_manifest.json missing fast_table"
    ft = m["fast_table"]
    assert ft["lanes"] == 32 and ft["size"] == "Medium"
    assert len(ft["conv"]) == 3 and len(ft["unet"]) == 3
    for fc in ft["conv"]:
        tup = (fc["layer"], fc["OC"], fc["PX"], fc["LANES"], fc["WAVES"], fc["KSPLIT"])
        assert tup == expected_fast_conv[fc["variant"]], f"fast_table conv mismatch: {fc}"
    for fu in ft["unet"]:
        tup = (fu["layer"], fu["OC"], fu["PX"], fu["LANES"], fu["WAVES"], fu["OSPLIT"], fu["BSPLIT"], fu["TW"], fu["patch"], fu["fused"])
        assert tup == expected_fast_unet[fu["variant"]], f"fast_table unet mismatch: {fu}"
    aco_jobs, aco_sizes = builder.aco_variants()
    assert ft["sizes"] == aco_sizes, "fast_table sizes mismatch"
    assert ft["up"] == builder.ACO_UP, "fast_table's upsample"
    llpc_jobs, llpc_sizes = builder.llpc_variants()
    assert m["llpc_table"] == {"lanes": 32, "sizes": llpc_sizes}, "llpc_table mismatch"
    for job in llpc_jobs:
        # Every dot product adds to its sum by itself (OpSDotAccSat), and there are as many as the loops would have made: they're unrolled
        data = (out_dir / f"{job['name']}.spv").read_bytes()
        words, i, dots, sums = struct.unpack(f"<{len(data) // 4}I", data), 5, 0, 0
        while i < len(words):
            dots += words[i] & 0xFFFF == 4450
            sums += words[i] & 0xFFFF == 4453
            i += words[i] >> 16
        assert dots == 0 and sums >= 64, f"{job['name']}: {dots} dot products without their sum, {sums} with it"
        checks += 1
    products = (*builder.ACO_PRODUCTS, builder.ACO_PRODUCT_ROWS)
    rows = [*ft["products"]["layers"], ft["products"]["rows"]]
    assert len(rows) == len(products), "fast_table's layers with fewer products"
    for row, (name, layer, threads, tall, _) in zip(rows, products):
        shape = builder.product_shape(layer, threads, tall)
        assert row == {"variant": name, "layer": layer, "wide": shape["wide"], "tall": shape["tall"]}, f"fast_table's layers with fewer products: {row}"
        # What UNetProducts.h looks for in it: each weight once, and one zero
        words = struct.unpack(f"<{(out_dir / f'{name}.spv').stat().st_size // 4}I", (out_dir / f"{name}.spv").read_bytes())
        marks = [w for w in words if builder.PRODUCT_MARK <= w < builder.PRODUCT_MARK + shape["products"]]
        assert len(marks) == len(set(marks)) == shape["products"] and words.count(builder.PRODUCT_ZERO) == 1, name
        checks += 1
    expected_variants = {j["name"] for j in spec["conv_jobs"] + spec["unet_jobs"] + aco_jobs + llpc_jobs} | set(expected_fast_conv) | set(expected_fast_unet) | {p[0] for p in products}
    assert set(m["variants"].keys()) == expected_variants, (
        f"Variant set mismatch: missing={expected_variants - set(m['variants'])}, "
        f"extra={set(m['variants']) - expected_variants}"
    )
    for vname, vinfo in m["variants"].items():
        assert vinfo["file"] in m["spv_files"], f"Variant {vname} points to missing spv {vinfo['file']}"
        assert vinfo["rs_file"] in rs_by_file, f"Variant {vname} points to missing rs {vinfo['rs_file']}"
        checks += 1

    # The smaller U-Net's section
    scale_jobs, scale_table, scale_llpc = builder.scale_variants()
    scale = m["scale"]
    assert scale["table"] == scale_table and scale["llpc"] == scale_llpc and set(scale["variants"]) == {j["name"] for j in scale_jobs}
    for info in scale["variants"].values():
        assert info["file"] in m["spv_files"] and info["rs_file"] in rs_by_file and m["spv_files"][info["file"]]["lanes"] == info["lanes"]
        checks += 1
    assert [p["name"] for p in scale["non_conv"]] == [p[0] for p in builder.SCALE_PASSES]
    for item in scale["non_conv"]:
        data = (out_dir / item["file"]).read_bytes()
        builder.validate_spirv_bytes(data, item["file"])
        assert len(data) == item["bytes"] and hashlib.sha256(data).hexdigest() == item["spv_sha256"]
        assert len(item["dxil_sha256"]) == 64
        checks += 1

    # Check all 16 non-conv .spv files
    assert len(m["non_conv"]) == 16
    for item in m["non_conv"]:
        p = out_dir / item["file"]
        assert p.is_file(), f"Missing non-conv .spv: {p}"
        data = p.read_bytes()
        builder.validate_spirv_bytes(data, item["file"])
        assert len(data) == item["bytes"]
        assert hashlib.sha256(data).hexdigest() == item["spv_sha256"]
        assert len(item["dxil_sha256"]) == 64
        checks += 1

    return checks


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify Vulkan DP4A Performance V1 manifest and PortDotDxil.h parity.")
    ap.add_argument("--output", help="Optional built output directory (bin/Release/xefg_mfg_programs/vulkan/dp4a)")
    args = ap.parse_args()

    checks = check_static_parity()
    if args.output:
        checks += check_built_output(Path(args.output))
    print(f"check_dp4a_vulkan_manifest: {checks} checks, 0 failed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
