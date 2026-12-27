"""Entfernt Bibliotheken in *.libs und Qt/lib, die niemand mehr braucht (rekursiv ueber DT_NEEDED)."""
import os,sys,subprocess,glob
O=sys.argv[1];SP=O+'/python/lib/python3.12/site-packages'
pool={os.path.basename(p):p for d in glob.glob(SP+'/*.libs')+[SP+'/PySide6/Qt/lib'] for p in glob.glob(d+'/*') if '.so' in p}
roots=[p for p in glob.glob(SP+'/**/*.so*',recursive=True) if p not in pool.values()]
def need(p): return [l.split('[')[1].split(']')[0] for l in subprocess.run(['readelf','-d',p],capture_output=True,text=True).stdout.split('\n') if 'NEEDED' in l]
seen=set();todo=list(roots)
while todo:
    p=todo.pop()
    for n in need(p):
        if n in pool and n not in seen: seen.add(n);todo.append(pool[n])
rm=[n for n in pool if n not in seen and not n.startswith('libshiboken') and not n.startswith('libpyside6.')]
s=sum(os.path.getsize(pool[n]) for n in rm)
for n in rm: os.unlink(pool[n])
print(f'{len(rm)} Bibliotheken entfernt, {s/1e6:.0f} MB; behalten {len(seen)}')
