import subprocess, pathlib, re, sys, os, concurrent.futures as cf
exe = next((p for p in pathlib.Path('rga').rglob('amdllpc*') if p.is_file()), None)
print('amdllpc:', exe)
os.chmod(exe, 0o755)
env = dict(os.environ, LD_LIBRARY_PATH=f"{exe.parent}:{exe.parent.parent}")
h = subprocess.run([str(exe), '--help'], capture_output=True, text=True, env=env)
print('\n'.join(l for l in (h.stdout + h.stderr).splitlines() if re.search(r'gfxip|filetype|auto-layout|unroll|pal|wave|spvgen|-o=|subgroup', l, re.I))[:4000])
kern = pathlib.Path('trial/kern'); tmp = pathlib.Path('out'); tmp.mkdir(exist_ok=True)
def pipe(spv, noUnroll, wave):
    p = tmp / f"{spv.stem}.{int(noUnroll)}.pipe"
    p.write_text(f"[Version]\nversion = 72\n\n[CsSpvFile]\nfileName = ../{spv}\n\n[CsInfo]\nentryPoint = main\noptions.waveSize = {wave}\noptions.subgroupSize = {wave}\noptions.disableLoopUnroll = {int(noUnroll)}\n\n[ComputePipelineState]\ndeviceIndex = 0\n")
    return p
def one(spv, gfx, noUnroll):
    s = tmp / f"{spv.stem}.{gfx}.{int(noUnroll)}.s"
    r = subprocess.run([str(exe), f'--gfxip={gfx}', '--auto-layout-desc', '--filetype=asm', '-o', str(s), str(pipe(spv, noUnroll, 32))], capture_output=True, text=True, env=env, timeout=600)
    if r.returncode or not s.exists(): return None, (r.stderr + r.stdout)[-700:]
    t = s.read_text(errors='replace')
    code = [l.split()[0] for l in t.splitlines() if re.match(r'\s+[a-z]\w*_\w+', l)]
    def meta(k):
        m = re.search(rf'{k}:\s+(\S+)', t); return m[1] if m else '?'
    n = lambda pre: sum(c.startswith(pre) for c in code)
    size = re.search(r'codeLenInByte = (\d+)', t)
    return dict(ins=len(code), size=size[1] if size else '?', scratch=meta(r'\.scratch_memory_size'), v=meta(r'\.vgpr_count'), s=meta(r'\.sgpr_count'),
                scr=n('scratch_'), dot=n('v_dot'), mma=n('v_wmma'), br=n('s_cbranch'), rel=n('v_movrel')), ''
files = sorted(kern.glob('*.spv'))
# Which way of asking works
import shutil
(tmp / 'tiny.comp').write_text('#version 460\nlayout(local_size_x=8) in; layout(set=0,binding=0,std430) buffer B { uint b[]; }; void main() { for (int i = 0; i < 8; ++i) b[gl_GlobalInvocationID.x * 8 + i] += 7u * i; }')
rga = next(p for p in pathlib.Path('rga').rglob('rga') if p.is_file())
def show(*a):
    r = subprocess.run([str(x) for x in a], capture_output=True, text=True, env=env, timeout=600)
    print('>', *a, '->', r.returncode, (r.stdout + r.stderr)[-900:])
tiny = [f for f in files if f.name.startswith('coop0orig')][0]; dot = [f for f in files if f.name.startswith('usual')][0]
for f in (dot, tiny):
    show(exe, '--gfxip=12.0.1', '--auto-layout-desc', '--filetype=asm', '-o', tmp / 'a.s', f)
    show(exe, '--gfxip=12.0.1', '--filetype=asm', '-o', tmp / 'b.s', f)
    show(exe, '--gfxip=12.0.1', '--filetype=asm', '-o', tmp / 'c.s', pipe(f, False, 32))
    show(rga, '-s', 'vk-offline', '-c', 'gfx1201', '--isa', tmp / 'isa.txt', '-a', tmp / 'an.txt', '--comp', f)
for f in sorted(tmp.glob('*')): print(f, f.stat().st_size)
sys.exit()
sel = sys.argv[1] if len(sys.argv) > 1 else ''
jobs = [(f, g, u) for f in files if re.search(sel, f.name) for g in (('10.3.2', '12.0.1') if not f.name.startswith('coop') else ('12.0.1',)) for u in (False, True)]
with cf.ThreadPoolExecutor(os.cpu_count()) as ex: res = list(ex.map(lambda j: one(*j), jobs))
first = True
for (f, g, u), (d, err) in zip(jobs, res):
    if d is None:
        print('FAILED', f.name, g, u, err if first else err[-160:].replace('\n', ' ')); first = False
    else:
        print(f"{f.stem:44} {g:7} {'profile' if u else 'usual  '} " + ' '.join(f'{k}={v}' for k, v in d.items()))
