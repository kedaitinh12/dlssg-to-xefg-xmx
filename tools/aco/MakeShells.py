"""The three little shaders of src/MfgPort/Aco/AcoShell.h, as SPIR-V words. AMD's Vulkan driver compiles them, and a kernel of aco_unet.bin takes the code's
place in what comes out (AcoPalBinary.h). What they compute isn't shown to anybody: what counts is what they are given.

usage: MakeShells.py [--check] [--spv <folder>]   writes AcoShell.h, or compares it with what is there. --spv: as files, too, for spirv-val

In GLSL:
    layout(local_size_x = 128) in;
    layout(constant_id = 0) const uint SHARED = 1; layout(constant_id = 1) const uint ID = 0;
    layout(push_constant) uniform Constants { uint w[48]; };
    layout(set = 0, binding = 0) uniform utexture2D Read;
    layout(set = 1, binding = 0, rgba32ui) uniform writeonly uimage2D Written;
    shared uint memory[SHARED];
    void main() {
        uint v = ID;
        if (WHOLE) { memory[(w[0] + gl_LocalInvocationIndex) % SHARED] = w[1] + ID; barrier(); v = memory[(w[1] + gl_LocalInvocationIndex) % SHARED]; }
        if (COPIES || WHOLE) v += texelFetch(Read, ivec2(gl_GlobalInvocationID.xy), 0).x;
        imageStore(Written, ivec2(gl_GlobalInvocationID.xy), uvec4(v));
    }"""
import argparse, struct, sys
from pathlib import Path

target = Path(__file__).resolve().parents[2] / 'src/MfgPort/Aco/AcoShell.h'


def shader(reads, whole):
    ids, parts = {}, {k: [] for k in ('head', 'names', 'types', 'code')}

    def i(name):
        return ids.setdefault(name, len(ids) + 1)

    def op(part, code, *args):
        words = []
        for a in args:
            if isinstance(a, bytes):
                a += bytes(4 - len(a) % 4)
                words += struct.unpack(f'<{len(a) // 4}I', a)
            else:
                words.append(i(a) if isinstance(a, str) else a)
        parts[part].append([(len(words) + 1) << 16 | code, *words])

    h, n, t, c = 'head', 'names', 'types', 'code'
    op(h, 17, 1)                                                             # OpCapability Shader
    op(h, 14, 0, 1)                                                          # OpMemoryModel Logical GLSL450
    op(h, 15, 5, 'main', b'main', 'gid', *(['index'] if whole else []))      # OpEntryPoint GLCompute
    op(h, 16, 'main', 17, 128, 1, 1)                                         # OpExecutionMode LocalSize
    op(n, 71, 'gid', 11, 28)                                                 # OpDecorate BuiltIn GlobalInvocationId
    op(n, 71, 'id', 1, 1)                                                    # SpecId
    op(n, 71, 'written', 34, 1), op(n, 71, 'written', 33, 0), op(n, 71, 'written', 25) # DescriptorSet, Binding, NonReadable
    op(t, 19, 'void'), op(t, 33, 'fn', 'void'), op(t, 21, 'uint', 32, 0), op(t, 21, 'int', 32, 1)
    op(t, 23, 'uint3', 'uint', 3), op(t, 23, 'uint2', 'uint', 2), op(t, 23, 'uint4', 'uint', 4), op(t, 23, 'int2', 'int', 2)
    op(t, 32, 'in3', 1, 'uint3'), op(t, 59, 'in3', 'gid', 1)
    op(t, 50, 'uint', 'id', 0)                                               # OpSpecConstant
    op(t, 25, 'storage', 'uint', 1, 0, 0, 0, 2, 30), op(t, 32, 'p_storage', 0, 'storage'), op(t, 59, 'p_storage', 'written', 0)   # Rgba32ui
    if reads:
        op(n, 71, 'read', 34, 0), op(n, 71, 'read', 33, 0)
        op(t, 25, 'sampled', 'uint', 1, 0, 0, 0, 1, 0), op(t, 32, 'p_sampled', 0, 'sampled'), op(t, 59, 'p_sampled', 'read', 0)
        op(t, 43, 'int', 'i0', 0)
    if whole:
        op(n, 71, 'index', 11, 29), op(n, 71, 'shared', 1, 0)                # LocalInvocationIndex, SpecId
        op(n, 71, 'words', 6, 4), op(n, 72, 'block', 0, 35, 0), op(n, 71, 'block', 2)   # ArrayStride, Offset, Block
        op(t, 32, 'in1', 1, 'uint'), op(t, 59, 'in1', 'index', 1)
        op(t, 43, 'uint', 'u48', 48), op(t, 28, 'words', 'uint', 'u48'), op(t, 30, 'block', 'words'), op(t, 32, 'p_block', 9, 'block'), op(t, 59, 'p_block', 'push', 9)
        op(t, 32, 'p_word', 9, 'uint')
        if 'i0' not in ids:
            op(t, 43, 'int', 'i0', 0)
        op(t, 43, 'int', 'i1', 1), op(t, 43, 'uint', 'u2', 2), op(t, 43, 'uint', 'u264', 264)
        op(t, 50, 'uint', 'shared', 1), op(t, 28, 'memory_t', 'uint', 'shared'), op(t, 32, 'p_memory', 4, 'memory_t'), op(t, 59, 'p_memory', 'memory', 4)
        op(t, 32, 'p_shared', 4, 'uint')
    op(c, 54, 'void', 'main', 0, 'fn'), op(c, 248, 'start')
    op(c, 61, 'uint3', 'g', 'gid'), op(c, 79, 'uint2', 'xy', 'g', 'g', 0, 1), op(c, 124, 'int2', 'at', 'xy')     # OpLoad, OpVectorShuffle, OpBitcast
    v = 'id'
    if whole:
        op(c, 61, 'uint', 'n', 'index')
        op(c, 65, 'p_word', 'a0', 'push', 'i0', 'i0'), op(c, 61, 'uint', 'w0', 'a0')                            # OpAccessChain
        op(c, 65, 'p_word', 'a1', 'push', 'i0', 'i1'), op(c, 61, 'uint', 'w1', 'a1')
        op(c, 128, 'uint', 's0', 'w0', 'n'), op(c, 137, 'uint', 'm0', 's0', 'shared'), op(c, 65, 'p_shared', 'to', 'memory', 'm0')   # OpIAdd, OpUMod
        op(c, 128, 'uint', 'x', 'w1', 'id'), op(c, 62, 'to', 'x')                                               # OpStore
        op(c, 224, 'u2', 'u2', 'u264')                                       # OpControlBarrier Workgroup Workgroup AcquireRelease | WorkgroupMemory
        op(c, 128, 'uint', 's1', 'w1', 'n'), op(c, 137, 'uint', 'm1', 's1', 'shared'), op(c, 65, 'p_shared', 'from', 'memory', 'm1'), op(c, 61, 'uint', 'got', 'from')
        v = 'got'
    if reads:
        op(c, 61, 'sampled', 'picture', 'read'), op(c, 95, 'uint4', 'texel', 'picture', 'at', 2, 'i0')           # OpImageFetch Lod
        op(c, 81, 'uint', 'red', 'texel', 0), op(c, 128, 'uint', 'sum', v, 'red')                                # OpCompositeExtract
        v = 'sum'
    op(c, 80, 'uint4', 'color', v, v, v, v), op(c, 61, 'storage', 'to_picture', 'written'), op(c, 99, 'to_picture', 'at', 'color')
    op(c, 253), op(c, 56)                                                    # OpReturn, OpFunctionEnd
    return [0x07230203, 0x00010300, 0, len(ids) + 1, 0] + [w for part in (h, n, t, c) for o in parts[part] for w in o]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--spv', type=Path)
    args = parser.parse_args()
    shaders = {'kWrites': (shader(False, False), 'set 1 alone'), 'kCopies': (shader(True, False), 'sets 0 and 1'), 'kWhole': (shader(True, True), 'both, and the first two push constants')}
    text = '''#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Made by tools/aco/MakeShells.py, which has them in GLSL. SPIR-V of the shaders that AMD's Vulkan driver compiles for AcoPalBinary.h. Specialization constant 0 is the dwords
// of a group's shared memory, 1 any number, so that no two of them are the same to the driver.

#include <cstdint>

namespace xefg_aco::shell
{
'''
    for name, (words, what) in shaders.items():
        text += f'\n// Uses {what}\ninline constexpr uint32_t {name}[]{{\n'
        text += ''.join('\t' + ' '.join(f'0x{w:08x},' for w in words[k:k + 12]) + '\n' for k in range(0, len(words), 12)) + '};\n'
        if args.spv:
            args.spv.mkdir(parents=True, exist_ok=True)
            (args.spv / f'{name}.spv').write_bytes(struct.pack(f'<{len(words)}I', *words))
    text += '\n} // namespace xefg_aco::shell\n'
    if args.check:
        if not target.is_file() or target.read_text() != text:
            sys.exit('AcoShell.h is another one than MakeShells.py makes')
        print('The same as in the repository.')
    else:
        target.write_text(text)


if __name__ == '__main__':
    main()
