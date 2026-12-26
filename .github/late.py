import glob,csv,statistics as st
for f in sorted(glob.glob('r*-*.csv')):
    r=[x for x in csv.DictReader(open(f))]; d=[float(x['shown_ms'])-float(x['due_ms']) for x in r]; ok=[x for x,y in zip(d,r) if float(y['due_ms'])>float(y['ready_ms'])+0.5]
    ap=[float(b['shown_ms'])-float(a['shown_ms'])-(float(b['due_ms'])-float(a['due_ms'])) for a,b in zip(r,r[1:]) if 0<float(b['shown_ms'])-float(a['shown_ms'])<250]
    print('LATE',f,'frames',len(d),'waited for',len(ok),'after the moment ms: median %.3f mean %.3f sd %.3f p95 %.3f'%(st.median(ok),st.mean(ok),st.pstdev(ok),sorted(ok)[int(len(ok)*.95)]),'| step off by, mean abs %.3f'%(sum(map(abs,ap))/len(ap)))
