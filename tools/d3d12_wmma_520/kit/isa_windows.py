"""Run on Windows with RGA CLI. Reject AGS paths that do not lower to WMMA."""
import csv,sys,re,hashlib,subprocess
from pathlib import Path
rga,out=map(lambda p:Path(p).resolve(),sys.argv[1:3])
data=Path(__file__).resolve().parent/'data'
rows=list(csv.DictReader((data/'dxil.csv').open()))
if len(sys.argv)>3:rows=[r for r in rows if re.search(sys.argv[3],r['stem'])]
if not rows:raise SystemExit('No shaders selected')
out.mkdir(parents=True,exist_ok=False)
with (out/'isa.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow('stem target vgpr sgpr lds_bytes scratch sgpr_spills vgpr_spills valu_static wmma_static'.split())
    for row in rows:
        stem=row['stem']
        gpu='gfx1100' if row['arch']=='rdna3' else 'gfx1200'
        p=out/stem
        p.mkdir()
        dxil=data/(stem+'.dxil')
        if hashlib.sha256(dxil.read_bytes()).hexdigest()!=row['sha256']:raise ValueError(stem)
        args=[str(rga),'-s','dx12','--offline','-c',gpu,'--cs-blob',str(dxil),'--isa',str(p/'shader.isa'),'-a',str(p/'stats.csv')]
        with (p/'rga.log').open('w') as log,(p/'rga.err').open('w') as err:
            subprocess.run(args,stdout=log,stderr=err,check=True)
        isa,=p.glob('*.isa')
        stats,=p.glob('*.csv')
        assembly=isa.read_text(errors='replace')
        ops=re.findall(r'(?im)^\s*(v_\w+)',assembly.lower())
        mma=sum('wmma' in x and ('iu8' in x or 'i8' in x) for x in ops)
        r,=csv.DictReader(stats.read_text(encoding='utf-8-sig').splitlines())
        # RGA DX12 offline can emit zero for an unknown wave size.
        # Only accept that case with explicit W32 evidence in the ISA header.
        wave=r['WAVEFRONT_SIZE'].strip()
        w32=bool(re.search(r'(?im)^\s*s_version\s+[^/\r\n]*\bUC_VERSION_W32_BIT\b',assembly))
        if not mma or r['DEVICE'].lower()!=gpu or not (wave=='32' or (wave=='0' and w32)):
            print(f'{stem}: target={r["DEVICE"]}, wave={wave}, ISA_W32={w32}, INT8_WMMA={mma}')
            raise SystemExit('Unverified WMMA or target/wave size. Inspect '+str(p))
        w.writerow([stem,gpu,*[int(r[k]) for k in 'USED_VGPRs USED_SGPRs USED_LDS_BYTES SCRATCH_MEM SGPR_SPILLS VGPR_SPILLS'.split()],len(ops)-mma,mma])
        f.flush()
