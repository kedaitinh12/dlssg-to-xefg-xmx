"""The kernels of src/MfgPort/Aco/kernels as machine code for RDNA 3, 3.5 and 4, in the file that the mod reads (src/MfgPort/Aco/aco_unet.bin).

usage: BuildAcoUNet.py <the folder that BuildMesa.sh was given> [--check] [--work <folder>]
Writes aco_unet.bin and aco_unet.tsv, which has the SHA-256 of every kernel in it. With --check it compares with what is there and changes nothing.
No graphics card is needed, and nothing is dispatched.

The kernels are Overclockers' (XeFG-Native-ACO v14-preview, commit 27b8489, GPL-3.0). So are, from its experiments/native-aco: adapt(), what each kernel is
built with (build.py, rdna3/build.py), and how a kernel's code gets into an ELF that AMD's driver takes and finds there what it is given (pal.py). This comes by
way of Valarck's overclockers_objects.py (GPL-3.0), whose code this made byte for byte with Mesa 25.2.8. None of their compiled files is used. See NOTICE.md."""
import argparse, hashlib, json, os, re, struct, subprocess as sp, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import msgpack

here = Path(__file__).resolve().parent
folder = here.parents[1] / 'src/MfgPort/Aco'
sources = folder / 'kernels'

# Chips of a family: Mesa's name, LLVM's, the machine in the ELF's header (EF_AMDGPU_MACH_AMDGCN_*). A wave of RDNA 3.5 holds a matrix as one of RDNA 3 does
families = {
    'Rdna3': [('navi31', 'gfx1100', 0x41), ('navi32', 'gfx1101', 0x46), ('navi33', 'gfx1102', 0x47), ('phoenix', 'gfx1103', 0x44),
              ('strix1', 'gfx1150', 0x43), ('strix_halo', 'gfx1151', 0x4a), ('krackan1', 'gfx1152', 0x55), ('gfx1153', 'gfx1153', 0x58)],
    'Rdna4': [('gfx1200', 'gfx1200', 0x48), ('gfx1201', 'gfx1201', 0x4e)],
}
# Ubuntu 24.04's clang 18 doesn't know these two yet. It only assembles the few lines before Mesa's code, which are the same on all of RDNA 3.5
assembled = {'gfx1152': ('gfx1150', 0x43), 'gfx1153': ('gfx1150', 0x43)}
THREADS = 128

# In AcoUNetPolicy.h's order. Source, defines, tables that it reads beside its own buffers (0), families
both, new = ('Rdna3', 'Rdna4'), ('Rdna4',)
direct = ' -DCOLUMN_LOAD=1 -DDIRECT_BUFFER=1'
tail = '-DCACHE_COLUMNS=32 -DCOLUMN_LOAD=1 -DBLEND_SHIFT=1 -DPADDED_READS=1 '
up = '-DCHANNELS={} -DCOLUMN_LOAD=1 -DBLEND_SHIFT=1 -DPADDED_READS=1'
kernels = {
    'Pool0Parity': ('pool_stripe', '-DCIN=16 -DCOUT=16 -DIMAGE=1 -DCOLUMN_LOAD=1 -DPARITY_LDS=1', (0, 1), new),
    'Pool1Direct': ('pool_stripe', '-DCIN=16 -DCOUT=32' + direct, (0,), new),
    'Pool2Direct': ('pool_pairs', '-DCIN=32 -DCOUT=64' + direct, (0,), new),
    'Pool3Direct': ('pool_pairs', '-DCIN=64 -DCOUT=128' + direct, (0,), new),
    'Pool0': ('pool_stripe', '-DCIN=16 -DCOUT=16 -DIMAGE=1 -DCOLUMN_LOAD=1', (0, 1), both),
    'Pool1': ('pool_stripe', '-DCIN=16 -DCOUT=32 -DCOLUMN_LOAD=1', (0,), both),
    'Pool2': ('pool_pairs', '-DCIN=32 -DCOUT=64 -DCOLUMN_LOAD=1', (0,), both),
    'Pool3': ('pool_pairs', '-DCIN=64 -DCOUT=128 -DCOLUMN_LOAD=1', (0,), both),
    'Conv4': ('stripe_conv', '-DCIN=128 -DCOUT=64 -DLOWER=0 -DROWS=4 -DCOLUMN_LOAD=1', (0,), both),
    'Up5': ('decoder_cells', up.format(64), (0,), both),
    'Conv6': ('stripe_conv', '-DCIN=64 -DCOUT=32 -DLOWER=-128 -DROWS=4 -DCOLUMN_LOAD=1', (0,), both),
    'Up7': ('decoder_cells', up.format(32), (0,), both),
    'Conv8': ('stripe_conv', '-DCIN=32 -DCOUT=16 -DLOWER=-128 -DROWS=4 -DCOLUMN_LOAD=1', (0,), both),
    'Up9': ('decoder_cells', up.format(16), (0,), both),
    'Conv10': ('stripe_conv', '-DCIN=16 -DCOUT=16 -DLOWER=-128 -DROWS=4 -DCOLUMN_LOAD=1', (0,), both),
    'TailRows': ('tail_low_tile', tail + '-DREUSE_INPUT_ROWS=1', (0, 1, 4), new),
    'TailInterior': ('tail_low_tile', tail + '-DINTERIOR_TILES=1', (0, 1, 4), both),
    # Step 11 and the composition in one. Its buffers come by address in the constants, and it has a root signature of its own with these tables
    'TailCompose': ('tail_compose', '-DCACHE_COLUMNS=16 -DTILE_HEIGHT=8', (1, 2, 3, 4, 5, 6), both),
    # Row by row. ROWS: SweepRows in AcoUNetPolicy.h
    'Pool1Sweep': ('sweep_pool', '-DCIN=16 -DCOUT=32 -DROWS=8', (0,), both),
    'Conv10Sweep': ('sweep_conv', '-DCIN=16 -DCOUT=16 -DLOWER=-128 -DROWS=16', (0,), both),
}
compose_tables, compose_constants = 'tisttt', 48 * 4  # compile_null.cpp


def need(ok, what):
    if not ok:
        raise SystemExit(f'BuildAcoUNet.py: {what}')


def change(text, a, b):
    need(text.count(a) == 1, f'found {text.count(a)} times: {a}')
    return text.replace(a, b)


def adapt(name, src):
    """The halves of a wave hold a matrix's elements another way on RDNA 3 (layout.glsl)"""
    patterns = {
        'stripe_conv': r'(sums\[r\])\[(j)\]', 'decoder_cells': r'(sums\[r\])\[(j)\]', 'pool_stripe': r'(sums\[[0-3]\])\[(j)\]',
        'pool_pairs': r'(sums\[o\]\[[0-3]\])\[(j)\]', 'tail_low_tile': r'(sums\[r(?:\+j)?\])\[(i)\]', 'tail_compose': r'(sums\[r\])\[(i)\]',
        'sweep_conv': r'(done)\[(j)\]', 'sweep_pool': r'(peak)\[(j)\]',
    }
    start = src.index('    uvec2 packed=uvec2(0);') if name == 'stripe_conv' else 0
    rest, n = re.subn(patterns[name], r'P0_READ(\1,\2)', src[start:])
    need(n, f'{name} reads no sums')
    return change(src[:start] + rest, '#version 460\n', '#version 460\n' + (sources / 'layout.glsl').read_text() + '\n')


def metadata(c, ident, family, tables=4):
    """What AMD's driver is told of a kernel (LLVM's AMDGPUUsage, AMDPAL metadata). A wave of the root signature with 48 constants and four tables starts with
    the tables in s2 to s5 and the address of the constants, which don't fit into registers, in s6: spill_threshold 4 of the 56 that there are. Any more tables come
    after the constants there"""
    none = 0xFFFFFFFF
    where = [none, none, 52, 53, 54, 55, 0x10000002] + [none] * 25
    group = [THREADS, 1, 1]
    stage = {
        '.entry_point_symbol': '_amdgpu_cs_main', '.sgpr_count': max(24 if tables > 4 else 20, c['sgprs']), '.vgpr_count': c['vgprs'], '.lds_size': c['lds'] * 512,
        '.scratch_memory_size': 0, '.frontend_stack_size': 0, '.backend_stack_size': 0, '.uses_uavs': True, '.writes_uavs': True, '.uses_append_consume': False,
        '.orig_threadgroup_dimensions': group, '.unused_imm_const': [0, 0xFFFF0000, none, none], '.wavefront_size': 32, '.user_data_reg_map': where,
        '.threadgroup_dimensions': group, '.float_mode': c['float_mode'], '.fp16_overflow': False, '.ieee_mode': False, '.dynamic_vgpr_saved_count': 0,
        '.wgp_mode': bool(c['wgp']), '.mem_ordered': bool(c['ordered']), '.forward_progress': False, '.wg_round_robin': False,
        '.user_sgprs': 16 if family == 'Rdna3' else 9, '.excp_en': 0, '.scratch_en': False, '.trap_present': False, '.shared_vgpr_cnt': 0,
        '.vgpr_count_max': c['vgprs'], '.waves_per_se': 0,
    }
    return {'amdpal.version': [3, 8], 'amdpal.pipelines': [{
        '.type': 'Cs', '.resource_hash': 12320851042866244097, '.spill_threshold': 4, '.user_data_limit': 52 + tables,
        '.shaders': {'.compute': {'.api_shader_hash': list(struct.unpack('<QQ', ident)), '.hardware_mapping': ['.cs'], '.shader_subtype': 'Unknown'}},
        '.hardware_stages': {'.cs': stage},
        '.registers': {11842: 52, 11843: 53, 11844: 54, 11845: 55, 11846: 0x10000002},
        '.internal_pipeline_hash': list(struct.unpack('>QQ', ident)),
        '.compute_registers': {'.tidig_comp_cnt': 0, '.tgid_x_en': True, '.tgid_y_en': True, '.tgid_z_en': True, '.tg_size_en': family == 'Rdna3',
                               '.dynamic_vgpr_en': False, '.x_interleave': 0, '.y_interleave': 0},
        '.api': 'DX12'}]}


def null_card(mesa, work, chip):
    """What compile_null runs with: Mesa's driver alone, and its stand-in for the kernel's (drm-shim) with that chip. Of the driver's own options two are about
    the composition's sampler: without the first a kernel gets one more register, which nobody fills here, and the second is for how Linux sets up RDNA 3"""
    shim = mesa / 'mesa/build/src/amd/drm-shim/libamdgpu_noop_drm_shim.so'
    need(shim.is_file(), f'{shim} is missing: run BuildMesa.sh first')
    return dict(os.environ, LD_PRELOAD=str(shim), AMDGPU_GPU_ID=chip, VK_DRIVER_FILES=str(work / 'icd.json'), MESA_SHADER_CACHE_DISABLE='true',
                VK_LOADER_LAYERS_DISABLE='~implicit~', radv_enable_custom_border_on_compute_queue='true', radv_disable_trunc_coord='true')


class Builder:
    def __init__(self, mesa, work):
        self.work, self.mesa = work, mesa
        driver = mesa / 'mesa/build/src/amd/vulkan/libvulkan_radeon.so'
        need(driver.is_file(), f'{driver} is missing: run BuildMesa.sh first')
        (work / 'icd.json').write_text(json.dumps({'file_format_version': '1.0.1', 'ICD': {'api_version': '1.4.318', 'library_path': str(driver)}}))
        self.compiler = work / 'compile_null'
        sp.run(['g++', '-O1', '-std=c++20', here / 'compile_null.cpp', '-o', self.compiler, '-lvulkan'], check=True)

    def spirv(self, job):
        family, name = job
        source, defines, _, _ = kernels[name]
        path = self.work / f'{family}{name}.comp'
        text = (sources / (source + '.comp')).read_text()
        path.write_text(adapt(source, text) if family == 'Rdna3' else text)
        spv = path.with_suffix('.spv')
        sp.run(['glslangValidator', '-V', '--quiet', '--target-env', 'vulkan1.3', '-Os', *defines.split(), path, '-o', spv], check=True, stdout=sp.DEVNULL)
        sp.run(['spirv-val', '--target-env', 'vulkan1.3', spv], check=True)

    def build(self, job):
        family, name, (chip, gfx, machine) = job
        _, defines, sets, _ = kernels[name]
        compose = name == 'TailCompose'
        path = self.work / gfx / name
        path.mkdir(parents=True, exist_ok=True)
        env = null_card(self.mesa, self.work, chip)
        card = sp.run([self.compiler, self.work / f'{family}{name}.spv', *([compose_tables, str(compose_constants)] if compose else ['tbbi'])], cwd=path, env=env, check=True, stdout=sp.PIPE, stderr=sp.DEVNULL).stdout
        need(chip.upper().encode() in card.upper(), f'{gfx}: compiled for {card}')
        c = json.loads((path / 'config.json').read_text())
        body = (path / 'body.bin').read_bytes()
        # Mesa's order: four registers of its own, a pointer for each set that is read, the push constants'
        user = 4 + len(sets) + 1
        need(c['wave'] == 32 and c['user_sgprs'] == user and not c['scratch'] and not c['spills'], f'{gfx} {name}: {c}')
        need(len(body) == c['code_bytes'] and c['sgprs'] <= 128 and c['vgprs'] <= 256, f'{gfx} {name}: {c}')

        # From the registers that the driver fills to those that Mesa's code reads. s6: what the driver has put into memory of the root signature, 16 bytes of
        # its own and the 48 constants, of which the last 32 are set 0's descriptors
        nop = {'Rdna3': 's_nop 2', 'Rdna4': 's_wait_alu 0'}[family]
        lines = ['s_mov_b64 s[8:9], s[2:3]', 's_mov_b64 s[10:11], s[4:5]', 's_mov_b32 s12, s6', 's_getpc_b64 s[0:1]', nop, 's_sext_i32_i16 s3, s1']
        if compose:
            # s4 to s7 are the first four tables', which are in s8 to s11 now. The fifth and the sixth are 16 + 48 * 4 + 4 * 4 bytes into the driver's memory
            lines += ['s_mov_b64 s[20:21], s[8:9]', 's_mov_b64 s[22:23], s[10:11]', 's_mov_b32 s13, s3', nop, 's_load_dwordx2 s[8:9], s[12:13], 224',
                      {'Rdna3': 's_waitcnt lgkmcnt(0)', 'Rdna4': 's_wait_kmcnt 0'}[family], 's_mov_b64 s[4:5], s[20:21]', 's_mov_b64 s[6:7], s[22:23]']
        else:
            lines += [f's_mov_b32 s{4 + i}, s{7 + table}' if table else f's_add_u32 s{4 + i}, s12, 80' for i, table in enumerate(sets)]
        lines += [f's_add_u32 s{4 + len(sets)}, s12, 16', nop]
        text = sp.run(['glslangValidator', '-E', *defines.split(), self.work / f'{family}{name}.comp'], check=True, stdout=sp.PIPE, text=True).stdout
        axes = 3 if re.search(r'gl_WorkGroupID\s*\.\s*z', text) else 2 if 'gl_WorkGroupID' in text else 1
        if family == 'Rdna3':
            # The group's numbers and its size come after the 16 registers that the driver is told of. Mesa has one for each that is read
            extra = c['input_sgprs'] - user
            need(extra in (axes, axes + 1), f'{gfx} {name}: {axes} axes, {c}')
            lines += [f's_mov_b32 s{user + i}, s{16 + i}' for i in range(axes)] + ([f's_mov_b32 s{user + axes}, s19'] if extra > axes else [])
        else:
            need(c['input_sgprs'] in (user, user + 1), f'{gfx} {name}: {c}')
        entry = '.text\n.p2align 8\n.globl _amdgpu_cs_main\n.type _amdgpu_cs_main,@function\n_amdgpu_cs_main:\n' + '\n'.join(lines) + \
            '\n.incbin "body.bin"\n.size _amdgpu_cs_main, .-_amdgpu_cs_main\n.fill 64,4,0xbf9f0000\n.section .note,"",@note\n.p2align 2\n.incbin "pal.note"\n'
        ident = hashlib.sha256(b'xemfg-aco-' + gfx.encode() + name.encode() + entry.encode() + body).digest()[:16]
        packed = msgpack.packb(metadata(c, ident, family, max(4, len(sets)) if compose else 4), use_bin_type=True)
        (path / 'pal.note').write_bytes(struct.pack('<III', 7, len(packed), 32) + b'AMDGPU\0\0' + packed + bytes(-len(packed) % 4))
        (path / 'entry.s').write_text(entry)
        cpu, made = assembled.get(gfx, (gfx, machine))
        sp.run(['clang', '-target', 'amdgcn-amd-amdpal', '-mcpu=' + cpu, '-c', 'entry.s', '-o', 'kernel.elf'], cwd=path, check=True)
        elf = bytearray((path / 'kernel.elf').read_bytes())
        need(elf[48] == made and elf.count(body) == 1 and elf[18] == 224, f'{gfx} {name}: the ELF is for {elf[48]:#x}')
        need(b'no relocations' in sp.check_output(['llvm-readelf', '-r', 'kernel.elf'], cwd=path), f'{gfx} {name}: relocations')
        elf[48] = machine
        return dict(elf=bytes(elf), body=body, config=c)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mesa', type=Path)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--work', type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temporary:
        work = (args.work or Path(temporary)).resolve()
        work.mkdir(parents=True, exist_ok=True)
        builder = Builder(args.mesa.resolve(), work)
        with ThreadPoolExecutor(os.cpu_count()) as pool:
            list(pool.map(builder.spirv, [(family, name) for name, k in kernels.items() for family in k[3]]))
            jobs = [(family, name, chip) for name, k in kernels.items() for family in k[3] for chip in families[family]]
            built = dict(zip([(name, chip[1]) for _, name, chip in jobs], pool.map(builder.build, jobs)))

    entries, objects, rows = [], [], ['kernel\tchips\tbytes\tvgprs\tlds_bytes\tsha256']
    for index, (name, (_, _, _, wanted)) in enumerate(kernels.items()):
        for family in wanted:
            # Chips whose code is the same share an ELF. Theirs differ only in the machine, the hashes and the registers that the metadata names
            groups = []
            for _, gfx, machine in families[family]:
                o = built[name, gfx]
                same = next((g for g in groups if g[0][2]['body'] == o['body'] and g[0][2]['config'] == o['config']), None)
                same.append((gfx, machine, o)) if same else groups.append([(gfx, machine, o)])
            for group in groups:
                o = group[0][2]
                entries += [(index, machine, len(objects)) for _, machine, _ in group]
                objects.append(o['elf'])
                rows.append('\t'.join([name, ','.join(g[0] for g in group), str(len(o['elf'])), str(o['config']['vgprs']), str(o['config']['lds'] * 512),
                                       hashlib.sha256(o['elf']).hexdigest()]))
    at = [48 + 12 * len(entries)]
    at[0] += -at[0] % 8
    for elf in objects:
        at.append(at[-1] + len(elf) + -len(elf) % 8)
    rest = b''.join(struct.pack('<BBHII', kernel, machine, THREADS, at[o], len(objects[o])) for kernel, machine, o in entries)
    rest += bytes(at[0] - 48 - len(rest)) + b''.join(elf + bytes(-len(elf) % 8) for elf in objects)
    pack = b'XEMFGACO' + struct.pack('<II', 1, len(entries)) + hashlib.sha256(rest).digest() + rest
    table = '\n'.join(rows + [f'aco_unet.bin\tall\t{len(pack)}\t\t\t{hashlib.sha256(pack).hexdigest()}']) + '\n'
    print(table, end='')

    files = {folder / 'aco_unet.bin': pack, folder / 'aco_unet.tsv': table.encode()}
    if args.check:
        different = [p.name for p, data in files.items() if not p.is_file() or p.read_bytes() != data]
        need(not different, 'made anew, these are others than the ones in the repository: ' + ', '.join(different))
        print('The same as in the repository.')
    else:
        for p, data in files.items():
            p.write_bytes(data)


if __name__ == '__main__':
    main()
