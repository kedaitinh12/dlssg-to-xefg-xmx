# Trial, not to be merged: the flow's source as a file, and what AMD's compiler makes of Match
import re,subprocess,sys,pathlib
h=pathlib.Path("third_party/optical_f5low"); src=(h/"OpticalFlow_Hlsl.h").read_text(encoding="utf-8")
luma=(h/"Luma_Hlsl.h").read_text(encoding="utf-8")
defs={}
for f in ("Luma_Hlsl.h","CameraModel_Hlsl.h","CameraFusion_Hlsl.h"):
    t=(h/f).read_text(encoding="utf-8")
    for m in re.finditer(r'#define (\w+)\s+((?:R"HLSL\(.*?\)HLSL"\s*(?://[^\n]*)?\\?\s*)+)',t,re.S): defs[m[1]]="".join(re.findall(r'R"HLSL\((.*?)\)HLSL"',m[2],re.S))
i=src.index("kSource = "); body=src[i:src.index('} // namespace OpticalFlowHlsl',i)]
out=""
body=re.sub(r'(\)HLSL") //[^\n]*',r"\1",body)
for m in re.finditer(r'R"HLSL\((.*?)\)HLSL"|\b(F5LOW_\w+)\b',body,re.S): out+=m[1] if m[1] is not None else defs[m[2]]
pathlib.Path("f5.hlsl").write_text(out,encoding="utf-8"); print("source",len(out),list(defs))
if len(sys.argv)>1:
    rga=sys.argv[1]; o=pathlib.Path("rgaout"); o.mkdir(exist_ok=True)
    for tag,d,model,extra in (("base","","cs_6_0",""),("tile","#define F5_TILE\n","cs_6_0",""),("half","#define F5_TILE\n#define F5_HALF\n","cs_6_2","-enable-16bit-types")):
        (o/f"{tag}.hlsl").write_text(d+out,encoding="utf-8")
        for chip in ("gfx1030","gfx1100","gfx1201"):
            a=[rga,"-s","dx12","--offline","-c",chip,"--cs",str(o/f"{tag}.hlsl"),"--cs-entry","Match","--cs-model",model,"--isa",str(o/f"{chip}_{tag}.txt"),"-a",str(o/f"{chip}_{tag}.csv")]
            if extra: a+=["--dxc-opt",extra]
            r=subprocess.run(a,capture_output=True,text=True)
            isa=[p for p in o.glob(f"*{chip}_{tag}*.txt")]; csv=[p for p in o.glob(f"*{chip}_{tag}*.csv")]
            if not isa: print(chip,tag,r.returncode,(r.stdout+r.stderr)[-900:]); continue
            t=isa[0].read_text(errors="replace"); n=lambda p:len(re.findall(p,t,re.M))
            print(f"{chip} {tag}: v_ {n(r'^\s*v_')}, 16-bit {n(r'^\s*v_\w*(?:_f16|_pk_)')}, packed {n(r'^\s*v_pk_')}, image_load {n(r'^\s*image_load')}, gather {n(r'^\s*image_gather')}, sample {n(r'^\s*image_sample')}, ds {n(r'^\s*ds_')}, scratch {n(r'^\s*scratch_')}")
            if csv: print("   ",csv[0].read_text(errors="replace").replace("\n"," | ")[:420])
