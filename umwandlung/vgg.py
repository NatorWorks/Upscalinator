import torch,numpy as np,struct,ncnn,shutil
from archs import *;from pack import pack
W='../weights/';ld=lambda f:torch.load(W+f,map_location='cpu',weights_only=True)['params']
a,b=ld('realesr-general-x4v3.pth'),ld('realesr-general-wdn-x4v3.pth')
for name,t in(('schnell',.5),):
    sd={k:t*a[k]+(1-t)*b[k] for k in a};L=['Input in 0 1 in0','Split sp 1 2 in0 x0 xr'];B=[];x='x0'
    for i in range(67):
        w=sd[f'body.{i}.weight']
        if i%2==0:
            L.append(f'Convolution c{i} 1 1 {x} b{i} 0={w.shape[0]} 1=3 4=1 5=1 6={w.numel()}');B.append(struct.pack('<I',0)+w.numpy().tobytes()+sd[f'body.{i}.bias'].numpy().tobytes())
        else: L.append(f'PReLU p{i} 1 1 {x} b{i} 0={w.numel()}');B.append(w.numpy().tobytes())
        x=f'b{i}'
    L+=[f'PixelShuffle ps 1 1 {x} s0 0=4','Interp up 1 1 xr s1 0=1 1=4.0 2=4.0','BinaryOp ad 2 1 s0 s1 out0 0=0']
    open('out/v.param','w').write(f'7767517\n{len(L)} {len(L)+1}\n'+'\n'.join(L)+'\n');open('out/v.bin','wb').write(b''.join(B))
    pack('out/v.param','out/v.bin',f'../models/{name}.bin','fp16');shutil.copy('out/v.param',f'../models/{name}.param')
    n=VGG();n.load_state_dict(sd);x=torch.rand(1,3,40,56)
    with torch.no_grad():t=n(x)[0].numpy()
    q=ncnn.Net();q.load_param(f'../models/{name}.param');q.load_model(f'../models/{name}.bin');e=q.create_extractor();e.input('in0',ncnn.Mat(x[0].numpy()).clone());y=np.array(e.extract('out0')[1])
    print(name,-10*np.log10(((y-t)**2).mean()))
