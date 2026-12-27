import sys;what=sys.argv[1];sys.argv=['x','noise','0','1'];src=open('train.py').read().split("fn={")[0];exec(src)
sys.path.insert(0,'../app');from upscalinator import engine;import cv2
E=engine.Engine('cpu');V=np.load('../data/val.npy');r=rngs(5);P=lambda a,b:-10*np.log10(((a.astype(float)-b)**2).mean()/65025+1e-9)
from collections import defaultdict
R=defaultdict(list);rows=[]
for i in range(48):
    x=np.array(V[r.integers(len(V))])[:192,:192]
    if what=='noise':
        for s in(8,20,40):
            y=u8(noise(x.astype(np.float32),s,r));m=np.sqrt(((y.astype(float)-x)**2).mean())
            o=u8(E._run('rauschen',[y.astype(np.float32)/255,np.full((96,96,1),m/50,np.float32)])*255)
            nl=cv2.fastNlMeansDenoisingColored(y[...,::-1].copy(),None,m*.9,m*.9,5,15)[...,::-1]
            R[s].append((P(y,x),P(nl,x),P(o,x)))
            if i in(3,9) and s==20:rows.append(np.hstack([y,nl,o,x]))
    else:
        for k,v in(('lens',2.),('lens',4.),('motion',8.),('motion',14.)):
            f=blur(x,lens_k(v) if k=='lens' else motion_k(v,r));y=u8(noise(f,1.,r))
            c=[v/5,0] if k=='lens' else [0,v/18]
            o=u8(E._run('schaerfe',[y.astype(np.float32)/255,np.broadcast_to(np.array(c,np.float32),(96,96,2)).copy()])*255)
            g=y.astype(np.float32);us=u8(g+1.2*(g-cv2.GaussianBlur(g,(0,0),v*.6 if k=='lens' else v*.3)))
            R[(k,v)].append((P(y,x),P(us,x),P(o,x)))
            if i in(3,9) and v in(4.,14.):rows.append(np.hstack([y,us,o,x]))
for k,v in R.items():print(k,'Eingang %.2f | herkoemmlich %.2f | eigene KI %.2f dB'%tuple(np.mean(v,0)))
cv2.imwrite(f'/tmp/ev_{what}.jpg',cv2.resize(np.vstack(rows),None,fx=1.6,fy=1.6,interpolation=cv2.INTER_CUBIC)[...,::-1])
