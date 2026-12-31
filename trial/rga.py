import sys, subprocess, re, csv, collections, os
from pathlib import Path
new, dxc = Path(sys.argv[1]), sys.argv[2]
old = sys.argv[3] if len(sys.argv) > 3 else ''
sys.path.insert(0, 'tools')
import BuildDeltaWarp as b
d = Path('third_party/delta_fg'); out = Path('out'); out.mkdir(exist_ok=True)
jobs = []
for s in b.D3D12_NETWORK_SHADERS:
    jobs.append((s['name'], s, []))
    if 'UP=1' in s['defines']: jobs += [(s['name'] + '_halves', s, ['HALVES=1']), (s['name'] + '_quarters', s, ['HALVES=2'])]
    if 'PortConvDot' in s['source']:
        for u in (1, 2): jobs.append((f"{s['name']}_loops{u}", s, [f'LOOPS={u}', 'UNROLL=1']))
for name, s, extra in jobs:
    defs = [x for x in s['defines'] if x.split('=')[0] not in {e.split('=')[0] for e in extra}] + extra
    blob = out / (name + '.dxil')
    r = subprocess.run([dxc, '-T', 'cs_6_6', '-E', 'main', '-O3', *s['dxc_flags'], '-I', str(d), *[f'-D{x}' for x in defs], '-Fo', str(blob), str(d / s['source'])], capture_output=True, text=True)
    if r.returncode: print('DXC', name, r.stderr[-300:]); continue
    for gpu in ('gfx1030', 'gfx1100'):
        rga = old if gpu == 'gfx1030' else new
        if not rga: continue
        p = out / f'{name}.{gpu}'; p.mkdir(exist_ok=True)
        r = subprocess.run([str(rga), '-s', 'dx12', '--offline', '-c', gpu, '--cs-blob', str(blob), '--isa', str(p / 'shader.isa'), '-a', str(p / 'stats.csv')], capture_output=True, text=True)
        isa = list(p.glob('*.isa')); st = list(p.glob('*.csv'))
        if not isa: print('RGA', name, gpu, (r.stdout + r.stderr)[-300:].replace('\n', ' ')); continue
        t = isa[0].read_text(errors='replace').lower()
        ops = re.findall(r'(?m)^\s+([a-z]\w+_\w+)', t)
        c = collections.Counter(o for o in ops if o.startswith('ds_'))
        row = next(csv.DictReader(st[0].read_text(encoding='utf-8-sig').splitlines())) if st else {}
        print(f"{name:28} {gpu} dxil={blob.stat().st_size} isa={row.get('ISA_SIZE_BYTES') or row.get('ISA_SIZE')} vgpr={row.get('USED_VGPRs')} sgpr={row.get('USED_SGPRs')} lds={row.get('USED_LDS_BYTES')} scratch={row.get('SCRATCH_MEM')} ins={len(ops)} dot={sum('dot' in o for o in ops)} br={sum(o.startswith('s_cbranch') for o in ops)} {dict(c)}", flush=True)
        if name.startswith('D12NetUNet9'):
            ls = [l for l in isa[0].read_text(errors='replace').splitlines() if 'ds_' in l.lower()]
            print('\n'.join('     ' + l.strip()[:120] for l in ls[:32]))
