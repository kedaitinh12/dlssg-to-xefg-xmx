import re, sys, base64, lzma
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, 'tools')
import BuildUNetScale as B
p = B.SHADERS / 'PortDotDxil.h'
t = p.read_text(encoding='utf-8')
pat = re.compile(r"// PortUNetConvDot\.hlsl ([^\n]*)\n(inline constexpr uint8_t (\w+)\[\] = \{)(.*?)(\};)", re.S)
found = [m for m in pat.finditer(t) if '-DLANES=32' in m.group(1)]
print(len(found), 'kernels')
with ThreadPoolExecutor(8) as pool:
    blobs = list(pool.map(lambda m: B.compile_dxil(sys.argv[1], B.CONV, 'cs_6_6', m.group(1)), found))
out, at = [], 0
for m, b in zip(found, blobs):
    old = bytes(int(x, 0) for x in m.group(4).replace('\n', ' ').split(',') if x.strip())
    print(m.group(3), len(old), len(b), old == b)
    out += [t[at:m.start(4)], '\n' + ''.join('\t' + ', '.join(f'0x{x:02x}' for x in b[i:i + 32]) + ',\n' for i in range(0, len(b), 32))]
    at = m.start(5)
out.append(t[at:])
p.write_text(''.join(out), encoding='utf-8', newline='\n')
