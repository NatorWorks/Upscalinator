import sys,time,threading,queue,numpy as np,cv2,torch,torch.nn.functional as F
from nets import *
cv2.setNumThreads(1);torch.set_num_threads(2)
rngs=np.random.default_rng
def lens_k(r):
    n=int(np.ceil(r))*2+3;y,x=np.mgrid[:n,:n]-(n//2);d=np.hypot(x,y)
    k=np.clip(r+.5-d,0,1);k/=k.sum()
    return k.astype(np.float32)
def motion_k(L,rng):
    n=int(np.ceil(L))+5;n+=1-n%2;a=rng.uniform(0,np.pi);cv=rng.normal(0,.35)
    t=np.linspace(-.5,.5,64);ang=a+cv*t;dx=np.cos(ang)*L/64;dy=np.sin(ang)*L/64
    x=np.cumsum(dx);y=np.cumsum(dy);x=x-x.mean()+n//2;y=y-y.mean()+n//2
    k=np.zeros((n,n),np.float32)
    for a_,b_ in zip(x,y):
        i,j=int(b_),int(a_);fy,fx=b_-i,a_-j
        for di,dj,w in((0,0,(1-fy)*(1-fx)),(1,0,fy*(1-fx)),(0,1,(1-fy)*fx),(1,1,fy*fx)):
            if 0<=i+di<n and 0<=j+dj<n:k[i+di,j+dj]+=w
    return k/k.sum()
def blur(im,k): # im uint8 rgb -> float 0..255, Faltung im linearen Licht
    f=(im/255.).astype(np.float32)**2.2
    return cv2.filter2D(f,-1,k,borderType=cv2.BORDER_REFLECT).clip(0,1)**(1/2.2)*255
def noise(f,s,rng):
    h,w=f.shape[:2];n=rng.standard_normal((h,w,3)).astype(np.float32)
    if rng.random()<.35:n=n*rng.uniform(.2,.8)+rng.standard_normal((h,w,1)).astype(np.float32)
    if rng.random()<.5:n=cv2.GaussianBlur(n,(0,0),rng.uniform(.4,1.1))
    if rng.random()<.5:n*=np.sqrt(.25+f.mean(2,keepdims=True)/255*1.5)
    return f+n*(s/(n.std()+1e-6))
def jpg(u,q):return cv2.imdecode(cv2.imencode('.jpg',u,[1,int(q)])[1],1)
def u8(f):return np.clip(f+.5,0,255).astype(np.uint8)
def crop(D,rng,S=128):
    q=D[rng.integers(len(D))];y,x=rng.integers(0,192-S+1,2);q=np.array(q[y:y+S,x:x+S])
    if rng.random()<.5:q=q[:,::-1]
    if rng.random()<.5:q=q[::-1]
    if rng.random()<.5:q=q.transpose(1,0,2)
    if rng.random()<.15:q=np.repeat(q.mean(2,keepdims=True).astype(np.uint8),3,2)
    return np.ascontiguousarray(q)
def s_noise(D,rng):
    x=crop(D,rng);s=0 if rng.random()<.06 else rng.uniform(1,12) if rng.random()<.5 else rng.uniform(8,55)
    y=u8(noise(x.astype(np.float32),s,rng))
    if rng.random()<.35:y=jpg(y,rng.uniform(35,95))
    c=np.sqrt(((y.astype(np.float32)-x)**2).mean())
    return y,x,[c/50]
def s_blur(D,rng):
    x=crop(D,rng);L=M=0.;u=rng.random();f=x.astype(np.float32)
    if u<.55:L=rng.uniform(.4,5);k=lens_k(L);f=blur(x,k)
    elif u<.95:M=rng.uniform(2,18);f=blur(x,motion_k(M,rng))
    if rng.random()<.6:f=noise(f,rng.uniform(.3,3),rng)
    y=u8(f)
    if rng.random()<.3:y=jpg(y,rng.uniform(75,97))
    return y,x,[L/5,M/18]
def s_pilot(D,rng):
    x=crop(D,rng);L=M=0.;u=rng.random();f=x.astype(np.float32);s=0.;j=0.
    if u<.35:L=rng.uniform(.5,5);f=blur(x,lens_k(L))
    elif u<.6:M=rng.uniform(3,18);f=blur(x,motion_k(M,rng))
    if rng.random()<.6:s=float(np.exp(rng.uniform(np.log(1),np.log(50))));f=noise(f,s,rng)
    y=u8(f)
    if rng.random()<.4:q=rng.uniform(15,95);y=jpg(y,q);j=(100-q)/85
    return y,x,[np.log1p(s)/4,L/5,M/18,j]
task,iters,bs=sys.argv[1],int(sys.argv[2]),int(sys.argv[3])
fn={'noise':s_noise,'blur':s_blur,'pilot':s_pilot}[task]
D=np.load('../data/train.npy',mmap_mode='r');V=np.load('../data/val.npy')
def batch(D,rng,n):
    b=[fn(D,rng) for _ in range(n)]
    t=lambda i:torch.from_numpy(np.stack([a[i] for a in b])).permute(0,3,1,2).float().div(255).contiguous(memory_format=torch.channels_last)
    return t(0),t(1),torch.tensor([a[2] for a in b],dtype=torch.float32)
Q=queue.Queue(8)
def work(seed):
    r=rngs(seed)
    while 1:Q.put(batch(D,r,bs))
for i in range(2):threading.Thread(target=work,args=(100+i,),daemon=True).start()
torch.manual_seed(1)
net={'noise':lambda:Clean(1,64,8),'blur':lambda:Clean(2,64,12),'pilot':Pilot}[task]().to(memory_format=torch.channels_last)
ema=type(net).__new__(type(net));import copy;ema=copy.deepcopy(net)
o=torch.optim.AdamW(net.parameters(),1,weight_decay=1e-5,betas=(.9,.99));LR={'noise':5e-4,'blur':4e-4,'pilot':1e-3}[task]
sch=torch.optim.lr_scheduler.LambdaLR(o,lambda i:LR*min(1,(i+1)/300)*(.5*(1+np.cos(np.pi*min(1,i/iters)))+.005))
rv=rngs(7);VB=[batch(V,rv,16) for _ in range(12)]
def ev(n):
    n.eval()
    with torch.no_grad(),torch.autocast('cpu',torch.bfloat16):
        if task=='pilot':
            return ' MAE '+str(torch.stack([(n(a).float()-c).abs().mean(0) for a,b,c in VB]).mean(0).numpy().round(3))
        P=lambda a,b:(-10*torch.log10(((a-b)**2).mean((1,2,3))+1e-6)).mean().item()
        r=[(P(a,b),P(n(a,c[:,:,None,None].expand(-1,-1,64,64)).float().clamp(0,1),b)) for a,b,c in VB]
        return ' PSNR in %.2f out %.2f'%tuple(np.mean(r,0))
t0=time.time();al=0
for i in range(1,iters+1):
    a,b,c=Q.get()
    with torch.autocast('cpu',torch.bfloat16):
        y=net(a) if task=='pilot' else net(a,c[:,:,None,None].expand(-1,-1,64,64))
    y=y.float()
    if task=='pilot':l=((y-c)**2).mean()*4
    else:
        l=torch.sqrt((y-b)**2+1e-6).mean()
        if task=='blur':l=l+.02*(torch.fft.rfft2(y,norm='ortho')-torch.fft.rfft2(b,norm='ortho')).abs().mean()
    o.zero_grad(set_to_none=True);l.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);o.step();sch.step();al+=l.item()
    d=min(.999,i/(i+50))
    with torch.no_grad():
        for p,q in zip(ema.parameters(),net.parameters()):p.lerp_(q,1-d)
        for p,q in zip(ema.buffers(),net.buffers()):p.copy_(q)
    if i%1000==0 or i==iters:
        print(task,i,'loss %.4f'%(al/1000),ev(ema),'%.0fs'%(time.time()-t0),flush=True);al=0
        torch.save(ema.state_dict(),f'{task}.pt')
