"""Vergleicht jedes KI-Netz auf der GPU (Vulkan) mit der CPU."""
import os,time,sys
os.environ['UPSCALINATOR_ALLOW_SOFTWARE_GPU']='1'
import numpy as np,cv2
from upscalinator import engine
e=engine.Engine('auto',0,print);print('GPU:',e.name,'Kachel',e.tile_size('foto'));assert e.gpu is not None
r=np.random.default_rng(1);img=lambda h,w:np.clip(cv2.resize(r.random((h//16+1,w//16+1,3),np.float32),(w,h),interpolation=cv2.INTER_CUBIC),0,1);bad=0
f=os.environ.get('FACE')
fi=cv2.resize(cv2.imread(f),(512,512))[...,::-1].astype(np.float32)/255 if f else img(512,512)
C={'schnell':[img(48,48)],'kunst':[img(48,48)],'foto':[img(48,48)],'detail':[img(48,48)],'rauschen':[img(128,128),np.full((64,64,1),.3,np.float32)],'schaerfe':[img(128,128),np.full((64,64,2),.3,np.float32)],'loeschen':[np.dstack([np.full((512,512,1),.5,np.float32),fi*2-1])],'gesicht':[fi*2-1],'pruefer':[fi[:256,:256]*255-110]}
for n,x in C.items():
    if len(sys.argv)>1 and n not in sys.argv[1:]:continue
    a=e._run(n,x,gpu=False);t=time.time();b=e._run(n,x,gpu=True);d=np.abs(a-b);ok=np.isfinite(b).all() and d.mean()<.01;bad+=not ok;print('ok  ' if ok else 'FEHL',n,b.shape,'mittl. Abw. %.5f max %.3f'%(d.mean(),d.max()),'%.1fs'%(time.time()-t),flush=True)
sys.stdout.flush();os._exit(bool(bad))
