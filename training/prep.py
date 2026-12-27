import cv2,glob,numpy as np,random,os,sys
from concurrent.futures import ProcessPoolExecutor
cv2.setNumThreads(1)
def load(p):
    try:
        im=cv2.imread(p,cv2.IMREAD_COLOR)
        if im is None: return None
        h,w=im.shape[:2]
        if min(h,w)<900: return None
        s=min(0.5,1400/max(h,w)) if max(h,w)>=2800 else 0.5
        im=cv2.resize(im,None,fx=s,fy=s,interpolation=cv2.INTER_AREA)
        if min(im.shape[:2])<384: return None
        t=cv2.resize(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),(16,16),interpolation=cv2.INTER_AREA)
        S=192;c=[]
        for y in range(0,im.shape[0]-S+1,S):
            for x in range(0,im.shape[1]-S+1,S):
                q=im[y:y+S,x:x+S]; g=cv2.cvtColor(q,cv2.COLOR_BGR2GRAY)
                v=cv2.Laplacian(g,cv2.CV_32F).std()
                c.append((v,q.copy()))
        c.sort(key=lambda a:-a[0])
        keep=[q for v,q in c if v>6][:16]
        flat=[q for v,q in c if v<=6][:3]
        if len(keep)<3: return None
        return t.astype(np.float32),keep+flat
    except Exception as e: return None
if __name__=='__main__':
    ps=[p for e in('jpg','jpeg','png','webp','JPG') for p in glob.glob('../photos_raw/**/*.'+e,recursive=True) if not os.path.islink(p) and os.path.getsize(p)>150000]
    ps.sort()
    with ProcessPoolExecutor(2) as ex: r=[a for a in ex.map(load,ps,chunksize=8) if a]
    seen=[];tr=[];va=[]
    for t,k in r:
        tn=(t-t.mean())/(t.std()+1e-3)
        if seen and np.abs(np.stack(seen)-tn).mean((1,2)).min()<0.12: continue
        seen.append(tn)
        (va if len(seen)%20==0 else tr).extend([k] if False else k)
    rng=np.random.default_rng(0)
    tr=np.stack(tr)[...,::-1]; va=np.stack(va)[...,::-1]
    tr=tr[rng.permutation(len(tr))]; va=va[rng.permutation(len(va))]
    np.save('../data/train.npy',tr);np.save('../data/val.npy',va)
    print(len(ps),len(r),'unique',len(seen),tr.shape,va.shape)
    v=va[:48].reshape(6,8,192,192,3).transpose(0,2,1,3,4).reshape(1152,1536,3)
    cv2.imwrite('../data/sheet.jpg',v[...,::-1])
