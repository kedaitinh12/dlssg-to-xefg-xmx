#!/usr/bin/env python3
"""
Builds the 16 unique SPV_KHR_cooperative_matrix compute shaders (and 17 program aliases + two SHA-256 manifests)
for XeFG's 17 ported INT8 layers from src/vulkan/shaders/xefg_coopmat_layers.comp into <output>/<kernel>.spv.

Usage:
    python tools/GenerateXeFgCoopMat.py --output third_party/xefg_mfg_programs/vulkan/coopmat
"""
import argparse
import hashlib
import pathlib
import re
import shutil
import subprocess
import struct
import sys
import tempfile

# The 16 unique kernels in xefg_cuda::kKernels (src/MfgPort/Cuda/cuda_layers.h & xefg_cuda_layers.cu)
KERNELS = [
    # (name, family, in_blocks, out_blocks, bias, pool, relu, tile_h, zsplit, acc_bits, nt, programs)
    ("L_aa016078",     0,  1,  1, 1, 1, 1, 16, 1, 16, 4, ["aa016078"]),
    ("L_198d6bf8",     0,  1,  2, 0, 1, 1,  8, 1, 16, 4, ["198d6bf8"]),
    ("L_dcd8becf",     0,  2,  4, 0, 1, 1, 16, 2, 16, 4, ["dcd8becf"]),
    ("L_efbe3788",     0,  4,  8, 0, 1, 1,  8, 4, 16, 4, ["efbe3788"]),
    ("L_50f0c205",     0,  8,  4, 0, 0, 1,  4, 4, 16, 4, ["50f0c205"]),
    ("L_a3c3caa1",     0,  4,  2, 0, 0, 0,  8, 1, 16, 4, ["a3c3caa1"]),
    ("L_9481d452",     0,  1,  1, 0, 0, 0, 16, 1, 16, 4, ["9481d452"]),
    ("L_06e97933",     0,  2,  1, 0, 0, 0, 16, 1, 16, 4, ["06e97933"]),
    ("L_3ed03daf",     1,  1,  1, 0, 0, 1, 16, 1, 16, 4, ["3ed03daf"]),
    ("L_748b0baf",     1,  4,  4, 0, 0, 1,  8, 1, 16, 4, ["748b0baf"]),
    ("L_cb391582",     1,  2,  2, 0, 0, 1, 16, 1, 16, 4, ["cb391582"]),
    ("L_fc1b8a04",     2, 14,  8, 0, 0, 0,  8, 7, 16, 4, ["fc1b8a04"]),
    ("L_3459485",      2, 14,  8, 0, 0, 0,  8, 7, 18, 4, ["3459485"]),
    ("L_3452733",      2, 14,  8, 0, 0, 0,  8, 7, 19, 4, ["3452733"]),
    ("L_flow16_acc17", 2,  4, 16, 0, 0, 0,  8, 2, 17, 4, ["55e5d6b9", "34517926"]),
    ("L_3453044",      2,  4, 16, 0, 0, 0,  8, 2, 18, 4, ["3453044"]),
]
# The ones that LAYER_LEAN of the shader gets under 16 KB of a group's memory
LEAN = ("L_dcd8becf", "L_efbe3788")


# In Red Dead Redemption 2 AMD's own Vulkan driver unrolls no loop on an RX 9000, not even one that a shader marks for it, as it compiles all of a game's
# device by the game's profile. In "unrolled" beside the usual ones are the kernels that such a card takes, with the small loops written out:
# what AMD's compiler makes of them there is what it makes of the usual ones elsewhere.
UNROLLED = "unrolled"
SMALL_LOOP = re.compile(r"\n(\t+)for \(int (\w+) = 0; \2 < ([48]); \+\+\2\)\n\1\{\n(.*?)\n\1\}(?=\n)", re.S)


def unroll(text: str) -> tuple[str, int]:
    """The source with each loop over 4 or 8 of something written out, and how many copies of a body that made."""
    copies = 0

    def written_out(loop: re.Match) -> str:
        nonlocal copies
        tabs, name, count, body = loop.groups()
        if re.search(r"\b(break|continue|return)\b|^#", body, re.M):
            raise ValueError(f"a loop over {name} that can't be written out")
        copies += int(count)
        return "".join(f"\n{tabs}{{\n{tabs}\tconst int {name} = {i};\n{body}\n{tabs}}}" for i in range(int(count)))

    while True:  # the loops inside of others are found in the next round
        text, found = SMALL_LOOP.subn(written_out, text)
        if not found:
            return text, copies


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parents[1] / "src" / "vulkan" / "shaders" / "xefg_coopmat_layers.comp",
        help="Path to xefg_coopmat_layers.comp",
    )
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        required=True,
        help="Output directory for <kernel>.spv files",
    )
    parser.add_argument(
        "--glslang",
        type=str,
        default=shutil.which("glslangValidator") or "glslangValidator",
        help="Path to glslangValidator executable",
    )
    parser.add_argument(
        "--spirv-opt",
        type=str,
        default="",
        help="Optional path to spirv-opt executable (auto-detected if omitted)",
    )
    parser.add_argument(
        "--no-opt",
        action="store_true",
        help="Skip spirv-opt -O post-optimization even if spirv-opt is available",
    )
    args = parser.parse_args()

    spirv_opt = None
    if not args.no_opt:
        if args.spirv_opt:
            spirv_opt = args.spirv_opt
        else:
            glslang_dir = pathlib.Path(args.glslang).resolve().parent if pathlib.Path(args.glslang).exists() else None
            for candidate in (
                (glslang_dir / "spirv-opt.exe") if glslang_dir else None,
                (glslang_dir / "spirv-opt") if glslang_dir else None,
                shutil.which("spirv-opt"),
            ):
                if candidate and pathlib.Path(candidate).is_file():
                    spirv_opt = str(candidate)
                    break

    if not args.source.is_file():
        print(f"error: shader source not found: {args.source}", file=sys.stderr)
        return 1

    def build_set(src_path: pathlib.Path, out_dir: pathlib.Path, label: str, extra_defines: list[str] | None = None, kernels=KERNELS) -> int:
        out_dir.mkdir(parents=True, exist_ok=True)
        manifest = out_dir / "coopmat_layers.tsv"
        alias_manifest = out_dir / "coopmat_programs.tsv"
        manifest.unlink(missing_ok=True)
        alias_manifest.unlink(missing_ok=True)
        rows = []
        tsv_lines = ["program\tkernel\tfamily\tin\tout\ttile_h\tgrid_z\tbytes\tsha256"]
        for (name, family, in_b, out_b, bias, pool, relu, tile_h, zsplit, acc_bits, nt, programs) in kernels:
            out_spv = out_dir / f"{name}.spv"
            out_spv.unlink(missing_ok=True)
            for prog in programs:
                (out_dir / f"{prog}.spv").unlink(missing_ok=True)
            cmd = [
                args.glslang,
                "-V",
                "--target-env", "vulkan1.3",
                "-S", "comp",
                f"-DLAYER_FAMILY={family}",
                f"-DLAYER_IN={in_b}",
                f"-DLAYER_OUT={out_b}",
                f"-DLAYER_BIAS={bias}",
                f"-DLAYER_POOL={pool}",
                f"-DLAYER_RELU={relu}",
                f"-DLAYER_TILE_H={tile_h}",
                f"-DLAYER_ZSPLIT={zsplit}",
                f"-DLAYER_ACC_BITS={acc_bits}",
                f"-DLAYER_NT={nt}",
                *(extra_defines or []),
                "-o", str(out_spv),
                str(src_path),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                print(f"FAIL [{label}] {name}: {res.stderr or res.stdout}", file=sys.stderr)
                return res.returncode
            if spirv_opt:
                opt_spv = out_spv.with_suffix(".opt.spv")
                opt_spv.unlink(missing_ok=True)
                opt_res = subprocess.run(
                    [spirv_opt, "-O", "--target-env=vulkan1.3", str(out_spv), "-o", str(opt_spv)],
                    capture_output=True,
                    text=True,
                )
                if opt_res.returncode == 0 and opt_spv.is_file():
                    opt_spv.replace(out_spv)
                else:
                    opt_spv.unlink(missing_ok=True)
                    print(f"warn: spirv-opt failed on [{label}] {name}, keeping unoptimized SPIR-V: {opt_res.stderr or opt_res.stdout}", file=sys.stderr)
            data = out_spv.read_bytes()
            if len(data) < 20 or len(data) % 4 or struct.unpack_from("<I", data)[0] != 0x07230203:
                print(f"error: invalid SPIR-V output: {out_spv}", file=sys.stderr)
                return 1
            sha256 = hashlib.sha256(data).hexdigest()
            rows.append(f"{name}\t{sha256}\t{len(data)}\n")
            for prog in programs:
                prog_spv = out_dir / f"{prog}.spv"
                shutil.copyfile(out_spv, prog_spv)
                tsv_lines.append(f"{prog}\t{name}\t{family}\t{in_b}\t{out_b}\t{tile_h}\t{zsplit}\t{len(data)}\t{sha256}")
            print(f"ok   [{label}] {out_spv.name} ({len(data)} bytes, sha256={sha256[:12]}...)")
        alias_manifest.write_text("\n".join(tsv_lines) + "\n", encoding="utf-8")
        manifest.write_text("".join(rows), encoding="utf-8")
        return 0

    rc = build_set(args.source, args.output, "16x16x16")
    if rc != 0:
        return rc
    rc = build_set(args.source, args.output / "radv_reg", "16x16x16-radv-reg", ["-DRADV_REG_ONLY=1"])
    if rc != 0:
        return rc
    rc = build_set(args.source, args.output / "gfx12_reg", "16x16x16-gfx12-reg", ["-DRADV_REG_ONLY=2"])
    if rc != 0:
        return rc
    lean_kernels = [row for row in KERNELS if row[0] in LEAN]
    lean_defines = ["-DRADV_REG_ONLY=2", "-DLAYER_LEAN=1"]
    rc = build_set(args.source, args.output / "gfx12_reg" / "lean", "16x16x16-gfx12-reg-lean", lean_defines, kernels=lean_kernels)
    if rc != 0:
        return rc
    flow_kernels = [row for row in KERNELS if row[1] == 2]
    flow_ab_variants = (
        ("flow_sw", ["-DFLOW_WIN_DOUBLE_BUF=0", "-DFLOW_WSM_DOUBLE_BUF=1"]),
        ("flow_swgt", ["-DFLOW_WIN_DOUBLE_BUF=1", "-DFLOW_WSM_DOUBLE_BUF=0"]),
        ("flow_ss", ["-DFLOW_WIN_DOUBLE_BUF=0", "-DFLOW_WSM_DOUBLE_BUF=0"]),
    )
    for base_dir, base_label, base_defs in (
        (args.output, "16x16x16", []),
        (args.output / "radv_reg", "16x16x16-radv-reg", ["-DRADV_REG_ONLY=1"]),
        (args.output / "gfx12_reg", "16x16x16-gfx12-reg", ["-DRADV_REG_ONLY=2"]),
    ):
        for sub_name, flow_defs in flow_ab_variants:
            rc = build_set(
                args.source,
                base_dir / sub_name,
                f"{base_label}-{sub_name}",
                base_defs + flow_defs,
                kernels=flow_kernels,
            )
            if rc != 0:
                return rc
        for th_val in (4, 16):
            th_kernels = [
                (name, fam, in_b, out_b, bias, pool, relu, th_val, zsplit, acc_bits, nt, progs)
                for (name, fam, in_b, out_b, bias, pool, relu, _th, zsplit, acc_bits, nt, progs) in flow_kernels
            ]
            rc = build_set(
                args.source,
                base_dir / f"flow_th{th_val}",
                f"{base_label}-flow-th{th_val}",
                base_defs,
                kernels=th_kernels,
            )
            if rc != 0:
                return rc
    upskip_cache_kernels = [row for row in KERNELS if row[1] == 1 and row[2] <= 2]
    for base_dir, base_label, base_defs in (
        (args.output, "16x16x16", []),
        (args.output / "radv_reg", "16x16x16-radv-reg", ["-DRADV_REG_ONLY=1"]),
        (args.output / "gfx12_reg", "16x16x16-gfx12-reg", ["-DRADV_REG_ONLY=2"]),
    ):
        rc = build_set(
            args.source,
            base_dir / "upskip_cache",
            f"{base_label}-upskip-cache",
            base_defs + ["-DUPSKIP_INPUT_CACHE=1"],
            kernels=upskip_cache_kernels,
        )
        if rc != 0:
            return rc
    rc = build_set(args.source, args.output / "k32_16x16x32", "16x16x32", ["-DCOOP_K_COMPILED=32"])
    if rc != 0:
        return rc
    written_out, copies = unroll(args.source.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as folder:
        source = pathlib.Path(folder) / args.source.name
        source.write_text(written_out, encoding="utf-8", newline="\n")
        for sub_dir, defs in (("", []), ("gfx12_reg", ["-DRADV_REG_ONLY=2"]), ("k32_16x16x32", ["-DCOOP_K_COMPILED=32"])):
            rc = build_set(source, args.output / UNROLLED / sub_dir, f"{UNROLLED} {sub_dir}", defs) # the ones that run by default
            if rc != 0:
                return rc
        rc = build_set(source, args.output / UNROLLED / "gfx12_reg" / "lean", f"{UNROLLED} gfx12_reg/lean", lean_defines, kernels=lean_kernels)
        if rc != 0:
            return rc
    print(f"ok   [{UNROLLED}] {copies} copies of small loops' bodies")
    probe_source = args.source.parent / "xefg_coopmat_probe.comp"
    if probe_source.is_file():
        probe_spv = args.output / "matc_probe_16x16x16.spv"
        probe_spv.unlink(missing_ok=True)
        probe_cmd = [
            str(args.glslang),
            "-V",
            "--target-env",
            "vulkan1.3",
            "-S",
            "comp",
            "-o",
            str(probe_spv),
            str(probe_source),
        ]
        probe_res = subprocess.run(probe_cmd, capture_output=True, text=True)
        if probe_res.returncode != 0:
            print(f"FAIL [probe] matc_probe_16x16x16.spv: {probe_res.stderr or probe_res.stdout}", file=sys.stderr)
            return probe_res.returncode
        probe_data = probe_spv.read_bytes()
        if len(probe_data) < 20 or len(probe_data) % 4 or struct.unpack_from("<I", probe_data)[0] != 0x07230203:
            print(f"error: invalid SPIR-V output: {probe_spv}", file=sys.stderr)
            return 1
        print(f"ok   [probe] {probe_spv.name} ({len(probe_data)} bytes)")
    xmx_source = args.source.parent / "xefg_coopmat_layers_xmx8x8x32.comp"
    if xmx_source.is_file():
        rc = build_set(xmx_source, args.output / "xmx_8x8x32", "8x8x32")
        if rc != 0:
            return rc
    hud_source = args.source.parent / "xefg_hud_tier.comp"
    if hud_source.is_file():
        hud_dir = args.output / "hud"
        hud_dir.mkdir(parents=True, exist_ok=True)
        hud_variants = [
            ("hud_diff_guard_rgba8.spv", 0, "rgba8"),
            ("hud_diff_guard_rgb10a2.spv", 0, "rgb10_a2"),
            ("hud_diff_composite_rgba8.spv", 1, "rgba8"),
            ("hud_diff_composite_rgb10a2.spv", 1, "rgb10_a2"),
            ("hud_static_update_rgba8.spv", 2, "rgba8"),
            ("hud_static_update_rgb10a2.spv", 2, "rgb10_a2"),
            ("hud_static_composite_rgba8.spv", 3, "rgba8"),
            ("hud_static_composite_rgb10a2.spv", 3, "rgb10_a2"),
            ("hud_hybrid_composite_rgba8.spv", 4, "rgba8"),
            ("hud_hybrid_composite_rgb10a2.spv", 4, "rgb10_a2"),
            ("hud_alpha_composite_rgba8.spv", 6, "rgba8"),
            ("hud_alpha_composite_rgb10a2.spv", 6, "rgb10_a2"),
            ("hud_grain_look_rgba8.spv", 7, "rgba8"),
            ("hud_grain_look_rgb10a2.spv", 7, "rgb10_a2"),
            ("hud_grained_rgba8.spv", 8, "rgba8"),
            ("hud_grained_rgb10a2.spv", 8, "rgb10_a2"),
        ]
        for fname, mode, fmt in hud_variants:
            out_spv = hud_dir / fname
            cmd = [
                str(args.glslang),
                "-V",
                "--target-env",
                "vulkan1.3",
                f"-DHUD_MODE={mode}",
                f"-DCOLOR_FMT={fmt}",
                "-o",
                str(out_spv),
                str(hud_source),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                print(f"error: glslangValidator failed for {fname}", file=sys.stderr)
                if proc.stdout:
                    print(proc.stdout, file=sys.stderr)
                if proc.stderr:
                    print(proc.stderr, file=sys.stderr)
                return 1
            data = out_spv.read_bytes()
            if len(data) < 20 or len(data) % 4 or struct.unpack_from("<I", data)[0] != 0x07230203:
                print(f"error: invalid SPIR-V output: {out_spv}", file=sys.stderr)
                return 1
            print(f"ok   [hud] {out_spv.name} ({len(data)} bytes)")
    trail_source = args.source.parent / "xefg_clean_trails.comp"
    if trail_source.is_file():
        hud_dir = args.output / "hud"
        hud_dir.mkdir(parents=True, exist_ok=True)
        trail_variants = [
            ("clean_trails_tiles.spv", 0, "rgba8"),
            ("clean_trails_spread.spv", 1, "rgba8"),
            ("clean_trails_fill_rgba8.spv", 2, "rgba8"),
            ("clean_trails_fill_rgb10a2.spv", 2, "rgb10_a2"),
        ]
        for fname, trails_pass, fmt in trail_variants:
            out_spv = hud_dir / fname
            cmd = [str(args.glslang), "-V", "--target-env", "vulkan1.3", f"-DTRAILS_PASS={trails_pass}", f"-DCOLOR_FMT={fmt}", "-o", str(out_spv), str(trail_source)]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                print(f"error: glslangValidator failed for {fname}\n{proc.stdout}\n{proc.stderr}", file=sys.stderr)
                return 1
            data = out_spv.read_bytes()
            if len(data) < 20 or len(data) % 4 or struct.unpack_from("<I", data)[0] != 0x07230203:
                print(f"error: invalid SPIR-V output: {out_spv}", file=sys.stderr)
                return 1
            print(f"ok   [trails] {out_spv.name} ({len(data)} bytes)")
    edge_source = args.source.parent / "xefg_mv_edge_fix.comp"
    if edge_source.is_file():
        hud_dir = args.output / "hud"
        hud_dir.mkdir(parents=True, exist_ok=True)
        for fmt in ("rg16f", "rg32f"):
            out_spv = hud_dir / f"mv_edge_fix_{fmt}.spv"
            cmd = [str(args.glslang), "-V", "--target-env", "vulkan1.3", f"-DMOTION_FMT={fmt}", "-o", str(out_spv), str(edge_source)]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            data = out_spv.read_bytes() if proc.returncode == 0 else b""
            if len(data) < 20 or len(data) % 4 or struct.unpack_from("<I", data)[0] != 0x07230203:
                print(f"error: glslangValidator failed for {out_spv.name}\n{proc.stdout}\n{proc.stderr}", file=sys.stderr)
                return 1
            print(f"ok   [edge fix] {out_spv.name} ({len(data)} bytes)")
    cut_source = args.source.parent / "xefg_scene_cut.comp"
    if cut_source.is_file():
        hud_dir = args.output / "hud"
        hud_dir.mkdir(parents=True, exist_ok=True)
        for fname, cut_pass, fmt in (("cells", 0, "rgba8"), ("judge", 1, "rgba8"), ("stamp_rgba8", 2, "rgba8"), ("stamp_rgb10a2", 2, "rgb10_a2")):
            out_spv = hud_dir / f"scene_cut_{fname}.spv"
            cmd = [str(args.glslang), "-V", "--target-env", "vulkan1.3", f"-DCUT_PASS={cut_pass}", f"-DCOLOR_FMT={fmt}", "-o", str(out_spv), str(cut_source)]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            data = out_spv.read_bytes() if proc.returncode == 0 else b""
            if len(data) < 20 or len(data) % 4 or struct.unpack_from("<I", data)[0] != 0x07230203:
                print(f"error: glslangValidator failed for {out_spv.name}\n{proc.stdout}\n{proc.stderr}", file=sys.stderr)
                return 1
            print(f"ok   [scene cut] {out_spv.name} ({len(data)} bytes)")
    lens_source = args.source.parent / "xefg_lens_inputs.comp"
    if lens_source.is_file():
        hud_dir = args.output / "hud"
        hud_dir.mkdir(parents=True, exist_ok=True)
        for fname, lens_pass, fmt in (("depth_r32f", 0, "r32f"), ("vectors_rg16f", 1, "rg16f"), ("vectors_rg32f", 1, "rg32f")):
            out_spv = hud_dir / f"lens_{fname}.spv"
            cmd = [str(args.glslang), "-V", "--target-env", "vulkan1.3", f"-DLENS_PASS={lens_pass}", f"-DTARGET_FMT={fmt}", "-o", str(out_spv), str(lens_source)]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            data = out_spv.read_bytes() if proc.returncode == 0 else b""
            if len(data) < 20 or len(data) % 4 or struct.unpack_from("<I", data)[0] != 0x07230203:
                print(f"error: glslangValidator failed for {out_spv.name}\n{proc.stdout}\n{proc.stderr}", file=sys.stderr)
                return 1
            print(f"ok   [lens] {out_spv.name} ({len(data)} bytes)")
    # The panels' passes are Direct3D 12's own text (src/HudPanels.cpp): the registers that are read and the ones that are written share Vulkan's bindings, so the
    # second ones come behind the first, and the formats of what is written have to be said
    panels_source = args.source.parents[2] / "HudPanels.cpp"
    if panels_source.is_file():
        found = re.search(r'kHudPanelsHlsl\[\] = R"\((.*?)\)";', panels_source.read_text(encoding="utf-8"), re.S)
        if not found:
            print(f"error: no shader in {panels_source}", file=sys.stderr)
            return 1
        hud_dir = args.output / "hud"
        hud_dir.mkdir(parents=True, exist_ok=True)
        for fname, entry, motion, color in (
            ("seek", "SlideSeekCS", "rg16f", "rgba8"), ("pick", "SlidePickCS", "rg16f", "rgba8"), ("match", "SlideMatchCS", "rg16f", "rgba8"),
            ("join", "SlideJoinCS", "rg16f", "rgba8"), ("write_rg16f", "SlideWriteCS", "rg16f", "rgba8"), ("write_rg32f", "SlideWriteCS", "rg32f", "rgba8"),
            ("stamp_rgba8", "SlideStampCS", "rg16f", "rgba8"), ("stamp_rgb10a2", "SlideStampCS", "rg16f", "rgb10a2"),
        ):
            text = found.group(1)
            for old, new in (
                ("cbuffer Constants : register(b0)", "[[vk::push_constant]] cbuffer Constants"),
                ("RWByteAddressBuffer words : register(u0)", "RWByteAddressBuffer words : register(u4)"),
                ("RWTexture2D<float2> vectorsOut : register(u1)", f"[[spv::format_{motion}]] RWTexture2D<float2> vectorsOut : register(u5)"),
                ("RWTexture2D<float> depthsOut : register(u2)", "[[spv::format_r32f]] RWTexture2D<float> depthsOut : register(u6)"),
                ("RWTexture2D<float4> made : register(u3)", f"[[spv::format_{color}]] RWTexture2D<float4> made : register(u7)"),
            ):
                if text.count(old) != 1:
                    print(f"error: HudPanels.cpp's shader has no \"{old}\"", file=sys.stderr)
                    return 1
                text = text.replace(old, new)
            text = text.replace(", 1, was)", ", 1u, was)")  # glslang takes the type of what is added from the number
            hlsl = hud_dir / f"panels_{fname}.hlsl"
            out_spv = hud_dir / f"panels_{fname}.spv"
            hlsl.write_text(text, encoding="utf-8")
            cmd = [str(args.glslang), "-D", "-V", "--target-env", "vulkan1.3", "-S", "comp", "-e", "main", "--source-entrypoint", entry, "-o", str(out_spv), str(hlsl)]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            hlsl.unlink()
            data = out_spv.read_bytes() if proc.returncode == 0 else b""
            if len(data) < 20 or len(data) % 4 or struct.unpack_from("<I", data)[0] != 0x07230203:
                print(f"error: glslangValidator failed for {out_spv.name}\n{proc.stdout}\n{proc.stderr}", file=sys.stderr)
                return 1
            print(f"ok   [panels] {out_spv.name} ({len(data)} bytes)")
    # And so are the ones that make a picture without interface of the frame's alpha (src/HudByAlpha.cpp)
    alpha_source = args.source.parents[2] / "HudByAlpha.cpp"
    if alpha_source.is_file():
        found = re.search(r'kHudByAlphaHlsl\[\] = R"\((.*?)\)";', alpha_source.read_text(encoding="utf-8"), re.S)
        if not found:
            print(f"error: no shader in {alpha_source}", file=sys.stderr)
            return 1
        hud_dir = args.output / "hud"
        hud_dir.mkdir(parents=True, exist_ok=True)
        text = found.group(1)
        for old, new in (
            ("cbuffer Constants : register(b0)", "[[vk::push_constant]] cbuffer Constants"),
            ("RWTexture2D<unorm float4> bare : register(u0)", "[[spv::format_rgb10a2]] RWTexture2D<float4> bare : register(u4)"),
            ("RWByteAddressBuffer words : register(u1)", "RWByteAddressBuffer words : register(u5)"),
            ("SamplerState linearClamp : register(s0)", "SamplerState linearClamp : register(s6)"),
            ("<< 2, 1, before)", "<< 2, 1u, before)"),
        ):
            if text.count(old) != 1:
                print(f"error: HudByAlpha.cpp's shader has no \"{old}\"", file=sys.stderr)
                return 1
            text = text.replace(old, new)
        for fname, entry in (("count", "AlphaCountCS"), ("picture", "AlphaPictureCS")):
            hlsl = hud_dir / f"alpha_{fname}.hlsl"
            out_spv = hud_dir / f"alpha_{fname}.spv"
            hlsl.write_text(text, encoding="utf-8")
            cmd = [str(args.glslang), "-D", "-V", "--target-env", "vulkan1.3", "-S", "comp", "-e", "main", "--source-entrypoint", entry, "-o", str(out_spv), str(hlsl)]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            hlsl.unlink()
            data = out_spv.read_bytes() if proc.returncode == 0 else b""
            if len(data) < 20 or len(data) % 4 or struct.unpack_from("<I", data)[0] != 0x07230203:
                print(f"error: glslangValidator failed for {out_spv.name}\n{proc.stdout}\n{proc.stderr}", file=sys.stderr)
                return 1
            print(f"ok   [alpha] {out_spv.name} ({len(data)} bytes)")
    # The one that packs a texture for a recording is Direct3D 12's own file
    pack_source = args.source.parents[2] / "recording" / "FrameRecordPack.hlsl"
    if pack_source.is_file():
        hud_dir = args.output / "hud"
        hud_dir.mkdir(parents=True, exist_ok=True)
        text = pack_source.read_text(encoding="utf-8")
        for old, new in (("cbuffer Of : register(b0)", "[[vk::push_constant]] cbuffer Of"), ("RWByteAddressBuffer Kept : register(u0)", "RWByteAddressBuffer Kept : register(u2)"),
                         ("[RootSignature(ROOT)]\n", "")):
            if text.count(old) != 1:
                print(f"error: FrameRecordPack.hlsl has no \"{old}\"", file=sys.stderr)
                return 1
            text = text.replace(old, new)
        hlsl, out_spv = hud_dir / "record_pack.hlsl", hud_dir / "record_pack.spv"
        hlsl.write_text(text, encoding="utf-8")
        proc = subprocess.run([str(args.glslang), "-D", "-V", "--target-env", "vulkan1.3", "-S", "comp", "-e", "main", "-o", str(out_spv), str(hlsl)], capture_output=True, text=True)
        hlsl.unlink()
        data = out_spv.read_bytes() if proc.returncode == 0 else b""
        if len(data) < 20 or len(data) % 4 or struct.unpack_from("<I", data)[0] != 0x07230203:
            print(f"error: glslangValidator failed for {out_spv.name}\n{proc.stdout}\n{proc.stderr}", file=sys.stderr)
            return 1
        print(f"ok   [record] {out_spv.name} ({len(data)} bytes)")
    # Light and reflections (src/ssgi), for the mod's own Direct3D 12 on a game's Vulkan device: a texture's binding is its register, what is written comes from 64
    # on and the samplers from 192 on (xvk_internal.h). The formats of what is written are Ssgi.cpp's. The picture's own can be any, which a device has to allow
    light_source = args.source.parents[2] / "ssgi" / "shaders"
    if light_source.is_dir():
        hud_dir = args.output / "hud"
        hud_dir.mkdir(parents=True, exist_ok=True)
        shared = (light_source / "Ssgi.hlsli").read_text(encoding="utf-8").replace("cbuffer Constants : register(b0)", "[[vk::push_constant]] cbuffer Constants")
        for name, formats in (("Prepare", ("r32f", "rgb10a2", "rgba16f")), ("Shrink", ("r32f", "rgba16f")), ("Gather", ("rgba16f", "rgba16f")), ("Keep", ("rgba16f", "r32f", "r16f", "rgba16f")),
                              ("Smooth", ("rgba16f", "rgba16f")), ("Mirror", ("rgba16f",)), ("Turn", ("rgba32f",)), ("Relief", ("rgba16f",)), ("Compose", ("rgba32f",))):
            text = (light_source / f"Ssgi{name}.hlsl").read_text(encoding="utf-8").replace('#include "Ssgi.hlsli"', shared)
            text, samplers = re.subn(r"register\(s(\d+)\)", lambda m: f"register(s{192 + int(m.group(1))})", text)
            text, written = re.subn(r"RWTexture2D<(\w+)> (\w+) : register\(u(\d+)\)", lambda m: f"[[spv::format_{formats[int(m.group(3))]}]] RWTexture2D<{m.group(1)}> {m.group(2)} : register(u{64 + int(m.group(3))})", text)
            if samplers != 2 or written != len(formats) or "register(b0)" in text:
                print(f"error: Ssgi{name}.hlsl has other registers than it had", file=sys.stderr)
                return 1
            hlsl, out_spv = hud_dir / f"light_{name.lower()}.hlsl", hud_dir / f"light_{name.lower()}.spv"
            hlsl.write_text(text, encoding="utf-8")
            proc = subprocess.run([str(args.glslang), "-D", "-V", "--target-env", "vulkan1.3", "-S", "comp", "-e", "main", "-o", str(out_spv), str(hlsl)], capture_output=True, text=True)
            hlsl.unlink()
            data = out_spv.read_bytes() if proc.returncode == 0 else b""
            if len(data) < 20 or len(data) % 4 or struct.unpack_from("<I", data)[0] != 0x07230203:
                print(f"error: glslangValidator failed for {out_spv.name}\n{proc.stdout}\n{proc.stderr}", file=sys.stderr)
                return 1
            if name == "Compose":  # a word for the format can't be said in HLSL for any: that is OpTypeImage's 8th, and OpCapability StorageImageWriteWithoutFormat
                words, at, changed = list(struct.unpack(f"<{len(data) // 4}I", data)), 5, 0
                while at < len(words):
                    if words[at] & 0xFFFF == 25 and words[at + 7] == 2:
                        words[at + 8] = 0
                        changed += 1
                    at += words[at] >> 16
                if changed != 1:
                    print("error: SsgiCompose.hlsl writes more than one image", file=sys.stderr)
                    return 1
                words[5:5] = [2 << 16 | 17, 56]
                data = struct.pack(f"<{len(words)}I", *words)
                out_spv.write_bytes(data)
            print(f"ok   [light] {out_spv.name} ({len(data)} bytes)")
    for shown_source, out_name in ((args.source.parent / "xefg_light_copy.comp", "light_copy.spv"), (args.source.parent / "xefg_interface_shown.comp", "interface_shown.spv")):
        if not shown_source.is_file():
            continue
        hud_dir = args.output / "hud"
        hud_dir.mkdir(parents=True, exist_ok=True)
        out_spv = hud_dir / out_name
        proc = subprocess.run([str(args.glslang), "-V", "--target-env", "vulkan1.3", "-o", str(out_spv), str(shown_source)], capture_output=True, text=True)
        data = out_spv.read_bytes() if proc.returncode == 0 else b""
        if len(data) < 20 or len(data) % 4 or struct.unpack_from("<I", data)[0] != 0x07230203:
            print(f"error: glslangValidator failed for {out_spv.name}\n{proc.stdout}\n{proc.stderr}", file=sys.stderr)
            return 1
        print(f"ok   [interface shown] {out_spv.name} ({len(data)} bytes)")
    tm_source = args.source.parent / "xefg_hud_tonemap.comp"
    if tm_source.is_file():
        hud_dir = args.output / "hud"
        hud_dir.mkdir(parents=True, exist_ok=True)
        tm_variants = [
            ("tonemap_clear.spv", 0, "rgba8"),
            ("tonemap_accumulate.spv", 1, "rgba8"),
            ("tonemap_median.spv", 2, "rgba8"),
            ("tonemap_fill.spv", 3, "rgba8"),
            ("tonemap_apply_rgba8.spv", 4, "rgba8"),
            ("tonemap_apply_rgb10a2.spv", 4, "rgb10_a2"),
            ("tonemap_bg_clear.spv", 5, "rgba8"),
            ("tonemap_bg_accum.spv", 6, "rgba8"),
            ("tonemap_bg_solve.spv", 7, "rgba8"),
            ("tonemap_bg_apply_rgba8.spv", 8, "rgba8"),
            ("tonemap_bg_apply_rgb10a2.spv", 8, "rgb10_a2"),
        ]
        for fname, tm_pass, fmt in tm_variants:
            out_spv = hud_dir / fname
            cmd = [
                str(args.glslang),
                "-V",
                "--target-env",
                "vulkan1.3",
                f"-DTM_PASS={tm_pass}",
                f"-DCOLOR_FMT={fmt}",
                "-o",
                str(out_spv),
                str(tm_source),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                print(f"error: glslangValidator failed for {fname}", file=sys.stderr)
                if proc.stdout:
                    print(proc.stdout, file=sys.stderr)
                if proc.stderr:
                    print(proc.stderr, file=sys.stderr)
                return 1
            data = out_spv.read_bytes()
            if len(data) < 20 or len(data) % 4 or struct.unpack_from("<I", data)[0] != 0x07230203:
                print(f"error: invalid SPIR-V output: {out_spv}", file=sys.stderr)
                return 1
            print(f"ok   [hud-tonemap] {out_spv.name} ({len(data)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
