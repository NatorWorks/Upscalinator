import torch,numpy as np,sys,struct,ncnn
from archs import *; from pack import pack
W='../weights/';ld=lambda f:(lambda d:d.get('params_ema',d.get('params',d)))(torch.load(W+f,map_location='cpu',weights_only=True))
def build(sd,nb,name):
    L=[];B=[];cnt=[0]
    def add(t,ins,outs,p=''): L.append((t,f'{t.lower()}{len(L)}',ins,outs,p))
    def split(x,n): o=[f'{x}_s{i}' for i in range(n)]; add('Split',[x],list(o)); return o
    def conv(x,k,act=False):
        w=sd[k+'.weight'];b=sd[k+'.bias'];co,ci=w.shape[:2]; cnt[0]+=1;y=f'c{cnt[0]}'
        add('Convolution',[x],[y],f'0={co} 1=3 4=1 5=1 6={w.numel()}'+(' 9=2 -23310=1,2.000000e-01' if act else ''))
        B.append(struct.pack('<I',0)+w.numpy().astype(np.float32).tobytes()+b.numpy().astype(np.float32).tobytes()); return y
    def axpy(r,x,s=.2): cnt[0]+=1;y=f'e{cnt[0]}'; add('Eltwise',[r,x],[y],f'0=1 -23301=2,{s:e},1.000000e+00'); return y
    add('Input',[],['in0']); f=conv('in0','conv_first'); sk,x=split(f,2)
    for i in range(nb):
        rs,x=split(x,2)
        for r in(1,2,3):
            k=f'body.{i}.rdb{r}.conv'
            s=split(x,6); hs=[]
            for j in range(4):
                if j==0: h=s[0]
                else: cnt[0]+=1;h=f'k{cnt[0]}'; add('Concat',[s[j]]+[a.pop(0) for a in hs],[h],'0=0')
                y=conv(h,k+str(j+1),True); hs.append(split(y,4-j) if j<3 else [y])
            cnt[0]+=1;h=f'k{cnt[0]}'; add('Concat',[s[4]]+[a.pop(0) for a in hs],[h],'0=0')
            x=axpy(conv(h,k+'5'),s[5])
        x=axpy(x,rs)
    x=axpy(conv(x,'conv_body'),sk,1.)
    for u in('conv_up1','conv_up2'):
        cnt[0]+=1;y=f'u{cnt[0]}'; add('Interp',[x],[y],'0=1 1=2.0 2=2.0'); x=conv(y,u,True)
    x=conv(conv(x,'conv_hr',True),'conv_last'); L[-1]=(L[-1][0],L[-1][1],L[-1][2],['out0'],L[-1][4])
    bl=sum(len(l[3]) for l in L)
    P=f'out/{name}.param';Q=f'out/{name}.bin'
    open(P,'w').write(f'7767517\n{len(L)} {bl}\n'+''.join(f'{t} {n} {len(i)} {len(o)} {" ".join(i+o)} {p}\n' for t,n,i,o,p in L)); open(Q,'wb').write(b''.join(B))
    s=pack(P,Q,f'../models/{name}.bin',sys.argv[1]); import shutil; shutil.copy(P,f'../models/{name}.param')
    net=RRDBNet(nb);net.load_state_dict(sd);x=torch.rand(1,3,40,56)
    # glatteres, realistischeres Testbild
    x=torch.nn.functional.interpolate(torch.rand(1,3,10,14),size=(40,56),mode='bicubic').clamp(0,1)
    with torch.no_grad(): t=net(x)[0].numpy()
    n=ncnn.Net();n.load_param(f'../models/{name}.param');n.load_model(f'../models/{name}.bin');e=n.create_extractor();e.input('in0',ncnn.Mat(x[0].numpy()).clone())
    y=np.array(e.extract('out0')[1]); print(name,t.shape,'PSNR %.1f dB max %.4f'%(-10*np.log10(((y-t)**2).mean()),np.abs(y-t).max()),'%.1f -> %.1f MB'%(s[0]/1e6,s[1]/1e6),flush=True)
a,b=ld('RealESRGAN_x4plus.pth'),ld('RealESRNet_x4plus.pth')
build(a,23,'detail'); build({k:.4*a[k]+.6*b[k] for k in a},23,'foto'); build(ld('RealESRGAN_x4plus_anime_6B.pth'),6,'kunst')
