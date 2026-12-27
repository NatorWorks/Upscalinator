import torch,numpy as np,ncnn,sys,shutil,cv2
from pack import pack
P='out/gesicht/gesicht.ncnn'
T=open(P+'.param').read(); print(sorted({l.split()[0] for l in T.split('\n')[2:] if l.split()}))
shutil.copy(P+'.param','../models/gesicht.param')
import os
ts=torch.jit.load('out/gesicht/gesicht.pt').eval()
# realistisch: natuerliches Bild statt Zufall
im=cv2.imread('GFPGAN/inputs/cropped_faces/Adele_crop.png');print(im.shape);im=cv2.resize(im,(512,512))
x=torch.from_numpy(im[...,::-1].copy()).permute(2,0,1)[None].float()/127.5-1
with torch.no_grad(): t=ts(x)[0].numpy()
O=[im]
for m in('fp16','q8'):
    s=pack(P+'.param',P+'.bin','../models/gesicht.bin',m)
    n=ncnn.Net();n.load_param('../models/gesicht.param');n.load_model('../models/gesicht.bin');e=n.create_extractor();e.input('in0',ncnn.Mat(x[0].contiguous().numpy()).clone())
    y=np.array(e.extract('out0')[1]);print(m,s,'PSNR(0..1) %.1f'%(-10*np.log10((((y-t)/2)**2).mean())));O.append(((y.transpose(1,2,0)[...,::-1]+1)*127.5).clip(0,255).astype(np.uint8))
cv2.imwrite('/tmp/face.jpg',np.hstack(O))
