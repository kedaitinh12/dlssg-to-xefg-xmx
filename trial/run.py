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
    p.write_text(f"[Version]\nversion = 70\n\n[CsSpirvFile]\nfileName = {spv.resolve()}\n\n[CsInfo]\nentryPoint = main\noptions.waveSize = {wave}\noptions.subgroupSize = {wave}\noptions.disableLoopUnroll = {int(noUnroll)}\n\n[ComputePipelineState]\ndeviceIndex = 0\n")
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
sel = sys.argv[1] if len(sys.argv) > 1 else ''
jobs = [(f, g, u) for f in files if re.search(sel, f.name) for g in (('10.3.2', '12.0.1') if not f.name.startswith('coop') else ('12.0.1',)) for u in (False, True)]
with cf.ThreadPoolExecutor(os.cpu_count()) as ex: res = list(ex.map(lambda j: one(*j), jobs))
first = True
for (f, g, u), (d, err) in zip(jobs, res):
    if d is None:
        print('FAILED', f.name, g, u, err if first else err[-160:].replace('\n', ' ')); first = False
    else:
        print(f"{f.stem:44} {g:7} {'profile' if u else 'usual  '} " + ' '.join(f'{k}={v}' for k, v in d.items()))
