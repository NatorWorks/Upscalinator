"""RetinaFace-ResNet50 (nur Klassenausgabe) -> ncnn 'pruefer': bestaetigt gefundene Gesichter und sortiert Tiere aus."""
import sys,os,subprocess,shutil,numpy as np,torch,torch.nn as nn,torch.nn.functional as F,ncnn,cv2
sys.path.insert(0,'facexlib');from facexlib.detection.retinaface_net import *;from pack import pack
import torchvision;from torchvision.models._utils import IntermediateLayerGetter
class N(nn.Module):
    def __init__(s):
        super().__init__();b=torchvision.models.resnet50(weights=None);s.body=IntermediateLayerGetter(b,{'layer2':1,'layer3':2,'layer4':3});s.fpn=FPN([512,1024,2048],256);s.ssh1=SSH(256,256);s.ssh2=SSH(256,256);s.ssh3=SSH(256,256);s.ClassHead=make_class_head(3,256)
    def forward(s,x):
        a,b,c=s.body(x).values();f1=s.fpn.output1(a);f2=s.fpn.output2(b);f3=s.fpn.output3(c)
        f2=s.fpn.merge2(f2+F.interpolate(f3,scale_factor=2,mode='nearest'));f1=s.fpn.merge1(f1+F.interpolate(f2,scale_factor=2,mode='nearest'))
        return tuple(h.conv1x1(q(k)) for h,q,k in zip(s.ClassHead,(s.ssh1,s.ssh2,s.ssh3),(f1,f2,f3)))
n=N();sd=torch.load('../weights/detection_Resnet50_Final.pth',map_location='cpu',weights_only=True);k=n.load_state_dict({k.replace('module.',''):v for k,v in sd.items()},strict=False);print('fehlend',k.missing_keys);n.eval()
os.makedirs('out/pruefer',exist_ok=True);x=torch.rand(1,3,256,256)*255-110
with torch.no_grad():ts=torch.jit.trace(n,x,check_trace=False);ts.save('out/pruefer/pruefer.pt')
r=subprocess.run(['venv/bin/pnnx','out/pruefer/pruefer.pt','inputshape=[1,3,256,256]','inputshape2=[1,3,160,160]','fp16=0'],capture_output=True,text=True);P='out/pruefer/pruefer.ncnn'
print(pack(P+'.param',P+'.bin','../models/pruefer.bin','q8all'));shutil.copy(P+'.param','../models/pruefer.param')
q=ncnn.Net();q.load_param('../models/pruefer.param');q.load_model('../models/pruefer.bin')
for S in(256,160):
    x=torch.nn.functional.interpolate(torch.rand(1,3,9,9),size=(S,S),mode='bicubic')*255-110
    with torch.no_grad():t=n(x)
    e=q.create_extractor();e.input('in0',ncnn.Mat(x[0].contiguous().numpy()).clone())
    for i in range(3):y=np.array(e.extract(f'out{i}')[1]);print(S,i,y.shape,'max. Abw. %.4f'%np.abs(y-t[i][0].numpy()).max())
