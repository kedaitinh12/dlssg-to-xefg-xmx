import struct, sys
a, b = (open(p, 'rb').read() for p in sys.argv[1:3]); w, h = map(int, sys.argv[3:5])
n = len(a) // 4; a, b = struct.unpack(f'<{n}I', a), struct.unpack(f'<{n}I', b)
print(n, 'pixels,', n / (w * h), 'pictures')
for k in range(n // (w * h)):
    o = k * w * h
    d = [max(abs((a[o + i] >> s & 1023) - (b[o + i] >> s & 1023)) for s in (0, 10, 20)) for i in range(w * h)]
    print('picture', k, 'rows', {y: c for y in range(h) if (c := sum(v > 0 for v in d[y * w:y * w + w]))})
    print('columns', {x: c for x in range(w) if (c := sum(v > 0 for v in d[x::w]))})
