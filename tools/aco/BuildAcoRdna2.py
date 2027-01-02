"""The networks' kernels for RX 6000 and the integrated chips of RDNA 2 as machine code, in the file that the mod reads (src/MfgPort/Aco/aco_rdna2.bin).

usage: BuildAcoRdna2.py <the folder that BuildMesa.sh was given> [--spirv] [--check] [--work <folder>]
Writes aco_rdna2.bin, aco_rdna2.tsv, which has the SHA-256 of each kernel, and AcoRdna2Kernels.h with their shapes. With --check it compares with what is there and changes
nothing. Their SPIR-V is in the repository (src/MfgPort/Aco/rdna2), as Ubuntu 24.04's glslang is too old for it: --spirv makes it anew first, with glslang 16.6
and spirv-opt. No graphics card is needed, and nothing is dispatched.

There are no matrix cores in these chips. The kernels are the ones that the mod has for them on Vulkan (tools/BuildXeFgDp4aVulkan.py, aco_variants()), where
Linux' driver compiles them by the same compiler, and Valarck's layers 7 and 9. That ACO's code for them can be given to AMD's Direct3D 12 driver is from
Valarck's experiments/aco-win-rdna2 (GPL-3.0). How they get what they work on is as for RDNA 3 (BuildAcoUNet.py): there the addresses come by the root
constants, where Valarck's builds have one in the code and make a pipeline for each. See NOTICE.md."""
import argparse, hashlib, importlib.util, json, os, re, struct, subprocess as sp, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import msgpack

here = Path(__file__).resolve().parent
repo = here.parents[1]
folder = repo / 'src/MfgPort/Aco'
glsl = repo / 'src/MfgPort/Dp4aShaders/src'
kept = folder / 'rdna2' # their SPIR-V


def module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    found = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(found)
    return found


rdna3, vulkan = module(here / 'BuildAcoUNet.py'), module(repo / 'tools/BuildXeFgDp4aVulkan.py')
need = rdna3.need

# Mesa's name, clang's, the machine in the ELF's header (LLVM's EF_AMDGPU_MACH_AMDGCN_*): Navi 21 to 24, Steam Deck, Rembrandt, Raphael and Mendocino
chips = [('navi21', 'gfx1030', 0x36), ('navi22', 'gfx1031', 0x37), ('navi23', 'gfx1032', 0x38), ('vangogh', 'gfx1033', 0x39), ('navi24', 'gfx1034', 0x3e),
         ('rembrandt', 'gfx1035', 0x3d), ('raphael_mendocino', 'gfx1036', 0x45)]
# Delta-FG's and Valarck's, which have no source here, and their shapes (check_dp4a_vulkan_manifest.py)
shaped = {'DeltaCoarseStride2': {'layer_name': 'Stride2In112', 'OC': 32, 'PX': 1, 'WAVES': 6, 'KSPLIT': 3},
          'DeltaRefineStride2': {'layer_name': 'Stride2In32', 'OC': 32, 'PX': 1, 'WAVES': 1, 'KSPLIT': 1},
          **{f'DeltaUNetLayer{layer}': {'layer': layer, 'OC': 16, 'PX': 2, 'WAVES': 4, 'OSPLIT': 1, 'BSPLIT': 1, 'TW': 16, 'patch': True} for layer in (7, 9)}}
ready = {name: repo / f'third_party/delta_fg/networks/{name}.spv' for name in shaped}
others = (1, 2, 10) # the U-Net's layers that have the usual kernels' shapes on Vulkan, by size


def other_layers():
    """Those, by the name that they have here"""
    found = {}
    for line in vulkan.UNET_DOT_CONFIGS[32]:
        for layer in others:
            config = line.split()[layer]
            defines, meta = vulkan.unet_dot_pick(layer, config, 32)
            found[f'AcoUNet{layer}_{config}'] = {'name': f'AcoUNet{layer}_{config}', 'source': 'PortUNetConvDot.comp', 'defines': [f'-D{k}={v}' for k, v in defines.items()], 'meta': {**meta, 'layer': layer}}
    return found


def jobs():
    """Every kernel that reads and writes buffers alone. The first and the last layer have XeFG's textures: those stay the driver's. The sums by which
    kernels are compared (PortTensorSums.comp) aren't the network's"""
    compiled = {j['name']: j for j in vulkan.aco_variants()[0] if j['source'] != 'PortTensorSums.comp'}
    return {**compiled, **other_layers(), **{name: None for name in ready}}


def made_from():
    """Of what the SPIR-V is made: another sum says that it has to be made anew"""
    sources = sorted({j['source'] for j in jobs().values() if j})
    text = ''.join((glsl / name).read_text(encoding='utf-8') for name in sources) + json.dumps([[name, j and j['defines'], j and j.get('channels')] for name, j in jobs().items()])
    return hashlib.sha256(text.encode()).hexdigest()


def make_spirv():
    kept.mkdir(exist_ok=True)
    for name, job in jobs().items():
        if job is None:
            continue
        text = (glsl / job['source']).read_text(encoding='utf-8')
        if 'channels' in job:
            text = vulkan.aco_conv_source(text, job['channels'], job['channels_first'])
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / f'{name}.comp'
            source.write_text(text, encoding='utf-8')
            sp.run(['glslang', '-V', '--quiet', '--target-env', 'vulkan1.3', '-g0', f'-I{glsl}', *job['defines'], source, '-o', kept / f'{name}.spv'], check=True, stdout=sp.DEVNULL)
        if job['source'] == 'PortConvDot.comp':
            sp.run(['spirv-opt', '-O', kept / f'{name}.spv', '-o', kept / f'{name}.spv'], check=True)
    (kept / 'made_from.txt').write_text(made_from() + '\n')


def header(kernels, shapes):
    """What the mod has to know of each: what it computes, and how many groups that takes (NetworkPortPolicy.h, ConvDotGroups and UNetDotGroups)"""
    known = {**shaped, **{name: job['meta'] for name, job in other_layers().items()}}
    for size in vulkan.aco_variants()[1]:
        for row in size['conv'] + size['unet']:
            known[row['variant']] = row
    lines = []
    for name in kernels:
        v = known.get(name)
        what = 'Up' if v is None else 'Motion' if 'layer_name' in v else 'UNet'
        need(what == 'Up' or shapes[name][0] == 32 * v['WAVES'], f'{name}: {shapes[name][0]} threads')
        n = lambda key, otherwise: (v or {}).get(key, otherwise)
        lines.append('\t{{ "{}", AcoRdna2Kernel::{}, {}u, {}u, 32u, {}u, {}u, {}u, {}u, {}u, {}u, {}u, {}, {} }},'.format(
            name, what, n('layer', 0), shapes[name][0], n('WAVES', 2), n('OC', 16), n('PX', 1), n('KSPLIT', 1), n('OSPLIT', 1), n('BSPLIT', 1), n('TW', 0),
            str(n('patch', False)).lower(), str(n('channels_first', False)).lower()))
    # Which one runs where
    place = {name: i for i, name in enumerate(kernels)}
    sizes = []
    for index, size in enumerate(vulkan.aco_variants()[1]):
        layers = {row['layer']: place[row['variant']] for row in size['unet']}
        layers.update({layer: place[f'AcoUNet{layer}_{vulkan.UNET_DOT_CONFIGS[32][index].split()[layer]}'] for layer in others})
        layers.update({v['layer']: place[name] for name, v in shaped.items() if 'layer' in v})
        sizes.append('\t{ %d, { %s } },' % (place[size['conv'][0]['variant']], ', '.join(str(layers.get(i, -1)) for i in range(12))))
    return """#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Made by tools/aco/BuildAcoRdna2.py: the kernels of aco_rdna2.bin in their order. The names are those that the same kernels have on Vulkan.

#include <cstdint>

namespace xefg_aco
{

struct AcoRdna2Kernel
{
	const char* name;
	enum What : uint8_t { Motion, UNet, Up } what; // a layer of the motion networks, one of the U-Net, the pass that enlarges what its layer 5 reads
	uint32_t layer, threads;                       // of the U-Net, and of a group
	uint32_t LANES, WAVES, OC, PX, KSPLIT, OSPLIT, BSPLIT, TW;
	bool patch, channelsFirst;
};

inline constexpr AcoRdna2Kernel kAcoRdna2Kernels[]{
""" + '\n'.join(lines) + """
};

// Which of them runs where, for a small picture, a medium one and a large one. -1: the layer has XeFG's textures, and none
struct AcoRdna2Size
{
	int8_t coarse, unet[12];
};
inline constexpr AcoRdna2Size kAcoRdna2Sizes[]{
""" + '\n'.join(sizes) + f"""
}};
inline constexpr int8_t kAcoRdna2CoarseDown = {place['DeltaCoarseStride2']}, kAcoRdna2Refine = {place['AcoRefine']}, kAcoRdna2RefineDown = {place['DeltaRefineStride2']}, kAcoRdna2Up = {place['AcoUNetUp']};
""" + """
} // namespace xefg_aco
"""


class Builder:
    def __init__(self, mesa, work):
        self.work = work
        driver = mesa / 'mesa/build/src/amd/vulkan/libvulkan_radeon.so'
        need(driver.is_file(), f'{driver} is missing: run BuildMesa.sh first')
        self.icd = work / 'icd.json'
        self.icd.write_text(json.dumps({'file_format_version': '1.0.1', 'ICD': {'api_version': '1.4.318', 'library_path': str(driver)}}))
        self.compiler = work / 'compile_null'
        sp.run(['g++', '-O1', '-std=c++20', here / 'compile_null.cpp', '-o', self.compiler, '-lvulkan'], check=True)

    def spirv(self, item):
        name, job = item
        spv = kept / f'{name}.spv' if job else ready[name]
        need(spv.is_file(), f'{spv} is missing: --spirv makes it')
        sp.run(['spirv-val', '--target-env', 'vulkan1.3', spv], check=True)
        text = sp.check_output(['spirv-dis', '--no-color', spv], text=True)
        need('OpTypeImage' not in text, f'{name} has a texture')
        size = re.search(r'LocalSize (\d+) 1 1\b', text)
        need(size, f'{name}: its groups')
        group = re.search(r'OpDecorate (%\w+) BuiltIn WorkgroupId', text)[1]
        used = {int(i) for i in re.findall(rf'OpCompositeExtract %\w+ %\w+ (\d)', '\n'.join(l for l in text.splitlines() if any(v in l for v in
                re.findall(rf'(%\w+) = OpLoad %\w+ {re.escape(group)}\b', text))))}
        for index in re.findall(rf'OpAccessChain %\w+ {re.escape(group)} (%\w+)', text):
            used.add(int(re.search(rf'{re.escape(index)} = OpConstant %\w+ (\d+)', text)[1]))
        need(used and max(used) < 3, f'{name}: the axes of its dispatch')
        return int(size[1]), max(used) + 1

    def compile(self, job):
        name, (chip, gfx, _) = job
        path = self.work / gfx / name
        path.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, RADV_FORCE_FAMILY=chip, VK_DRIVER_FILES=str(self.icd), MESA_SHADER_CACHE_DISABLE='true', VK_LOADER_LAYERS_DISABLE='~implicit~')
        card = sp.run([self.compiler, ready.get(name, kept / f'{name}.spv'), ''], cwd=path, env=env, check=True, stdout=sp.PIPE, stderr=sp.DEVNULL).stdout
        need(chip.upper().encode() in card.upper(), f'{gfx}: compiled for {card}')
        return json.loads((path / 'config.json').read_text()), (path / 'body.bin').read_bytes()

    def wrap(self, name, shape, c, body):
        """The code in an ELF that AMD's driver takes, for the first of the chips"""
        (threads, axes), gfx, machine = shape, chips[0][1], chips[0][2]
        path = self.work / gfx / name
        # Mesa's order: four registers of its own, a pointer to set 0, one to the push constants
        user = 6
        need(c['wave'] == 32 and c['user_sgprs'] == user and not c['scratch'] and not c['spills'], f'{name}: {c}')
        need(len(body) == c['code_bytes'] and c['sgprs'] <= 128 and c['vgprs'] <= 256, f'{name}: {c}')
        # As for RDNA 3 (BuildAcoUNet.py): s6 is where the driver has put the 48 constants, behind 16 bytes of its own. The last 32 are set 0's descriptors
        extra = c['input_sgprs'] - user
        need(extra in (axes, axes + 1), f'{name}: {axes} axes, {c}')
        lines = ['s_mov_b32 s12, s6', 's_getpc_b64 s[0:1]', 's_sext_i32_i16 s3, s1', 's_add_u32 s4, s12, 80', 's_add_u32 s5, s12, 16']
        lines += [f's_mov_b32 s{user + i}, s{16 + i}' for i in range(axes)] + ([f's_mov_b32 s{user + axes}, s19'] if extra > axes else []) + ['s_nop 2']
        entry = '.text\n.p2align 8\n.globl _amdgpu_cs_main\n.type _amdgpu_cs_main,@function\n_amdgpu_cs_main:\n' + '\n'.join(lines) + \
            '\n.incbin "body.bin"\n.size _amdgpu_cs_main, .-_amdgpu_cs_main\n.fill 64,4,0xbf9f0000\n.section .note,"",@note\n.p2align 2\n.incbin "pal.note"\n'
        ident = hashlib.sha256(b'xemfg-aco-rdna2-' + name.encode() + entry.encode() + body).digest()[:16]
        meta = rdna3.metadata(c, ident, 'Rdna3')
        # All the scalar registers that a wave has, as in the object that RX 6000 drivers are known to take
        meta['amdpal.pipelines'][0]['.hardware_stages']['.cs'].update({'.threadgroup_dimensions': [threads, 1, 1], '.orig_threadgroup_dimensions': [threads, 1, 1],
                                                                     '.sgpr_count': 108})
        packed = msgpack.packb(meta, use_bin_type=True)
        (path / 'pal.note').write_bytes(struct.pack('<III', 7, len(packed), 32) + b'AMDGPU\0\0' + packed + bytes(-len(packed) % 4))
        (path / 'entry.s').write_text(entry)
        sp.run(['clang', '-target', 'amdgcn-amd-amdpal', '-mcpu=' + gfx, '-c', 'entry.s', '-o', 'kernel.elf'], cwd=path, check=True)
        elf = (path / 'kernel.elf').read_bytes()
        need(elf[48] == machine and elf.count(body) == 1 and elf[18] == 224, f'{name}: the ELF is for {elf[48]:#x}')
        need(b'no relocations' in sp.check_output(['llvm-readelf', '-r', 'kernel.elf'], cwd=path), f'{name}: relocations')
        return elf


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mesa', type=Path)
    parser.add_argument('--spirv', action='store_true')
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--work', type=Path)
    args = parser.parse_args()
    if args.spirv:
        make_spirv()
    need((kept / 'made_from.txt').read_text().strip() == made_from(), 'the GLSL is another one than the SPIR-V was made of: --spirv')
    with tempfile.TemporaryDirectory() as temporary:
        work = (args.work or Path(temporary)).resolve()
        work.mkdir(parents=True, exist_ok=True)
        builder = Builder(args.mesa.resolve(), work)
        kernels = jobs()
        with ThreadPoolExecutor(os.cpu_count()) as pool:
            shapes = dict(zip(kernels, pool.map(builder.spirv, kernels.items())))
            todo = [(name, chip) for name in kernels for chip in chips]
            code = dict(zip(todo, pool.map(builder.compile, todo)))
            for name, chip in todo:
                need(code[name, chip] == code[name, chips[0]], f'{name}: {chip[1]} gets other code')
            elves = list(pool.map(lambda name: builder.wrap(name, shapes[name], *code[name, chips[0]]), kernels))

    # Between the chips only the machine differs, which the mod puts in (AcoUNetD3d12.h)
    rows = ['kernel\tthreads\taxes\tbytes\tvgprs\tlds_bytes\tsha256']
    at = [48 + 12 * len(kernels) * len(chips)]
    at[0] += -at[0] % 8
    for elf in elves:
        at.append(at[-1] + len(elf) + -len(elf) % 8)
    rest = b''
    for index, (name, elf) in enumerate(zip(kernels, elves)):
        threads, axes = shapes[name]
        c = code[name, chips[0]][0]
        rest += b''.join(struct.pack('<BBHII', index, machine, threads, at[index], len(elf)) for _, _, machine in chips)
        rows.append('\t'.join(map(str, [name, threads, axes, len(elf), c['vgprs'], c['lds'] * 512, hashlib.sha256(elf).hexdigest()])))
    rest += bytes(at[0] - 48 - len(rest)) + b''.join(elf + bytes(-len(elf) % 8) for elf in elves)
    pack = b'XEMFGACO' + struct.pack('<II', 1, len(kernels) * len(chips)) + hashlib.sha256(rest).digest() + rest
    table = '\n'.join(rows + [f'aco_rdna2.bin\t\t\t{len(pack)}\t\t\t{hashlib.sha256(pack).hexdigest()}']) + '\n'
    print(table, end='')
    files = {folder / 'aco_rdna2.bin': pack, folder / 'aco_rdna2.tsv': table.encode(), folder / 'AcoRdna2Kernels.h': header(kernels, shapes).encode()}
    if args.check:
        different = [p.name for p, data in files.items() if not p.is_file() or p.read_bytes() != data]
        need(not different, 'made anew, these are others than the ones in the repository: ' + ', '.join(different))
        print('The same as in the repository.')
    else:
        for p, data in files.items():
            p.write_bytes(data)


if __name__ == '__main__':
    main()
