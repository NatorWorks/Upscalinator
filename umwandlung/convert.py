import torch,sys,os,subprocess,numpy as np,ncnn,shutil,glob
sys.path[:0]=['.','../train']; from archs import *; from pack import pack
torch.set_num_threads(2); OUT='../models/'
def export(net,name,shapes,shapes2=None,mode='q8'):
    net.eval(); [p.requires_grad_(False) for p in net.parameters()]
    x=tuple(torch.rand(*s) for s in shapes)
    with torch.no_grad(): ts=net if isinstance(net,torch.jit.ScriptModule) else torch.jit.trace(net,x,check_trace=False)
    os.makedirs('out/'+name,exist_ok=True); f=f'out/{name}/{name}.pt'; ts.save(f)
    s=lambda S:','.join('['+','.join(map(str,q))+']' for q in S)
    a=['venv/bin/pnnx',f,'inputshape='+s(shapes),'fp16=0','device=cpu']+(['inputshape2='+s(shapes2)] if shapes2 else [])
    import gc;del net;gc.collect();r=subprocess.run(a,capture_output=True,text=True)
    P=f'out/{name}/{name}.ncnn'
    if not os.path.exists(P+'.param'): print(r.stdout[-1500:],r.stderr[-1500:]);raise SystemExit
    T=open(P+'.param').read(); bad=[l for l in T.split('\n') if l.split() and '.' in l.split()[0]]
    if bad: print('UNSUPPORTED',bad[:5])
    sz=pack(P+'.param',P+'.bin',OUT+name+'.bin',mode); shutil.copy(P+'.param',OUT+name+'.param')
    with torch.no_grad(): t=ts(*x)
    t=t if isinstance(t,(tuple,list)) else (t,)
    n=ncnn.Net(); n.opt.use_vulkan_compute=False; n.load_param(OUT+name+'.param'); n.load_model(OUT+name+'.bin'); e=n.create_extractor()
    for i,v in enumerate(x): e.input(f'in{i}',ncnn.Mat(v[0].contiguous().numpy()).clone())
    for i,v in enumerate(t):
        y=np.array(e.extract(f'out{i}')[1]); v=v[0].numpy() if y.ndim<v.ndim else v.numpy()
        err=np.abs(y.reshape(v.shape)-v); print(name,'out',i,v.shape,'range %.2f..%.2f'%(v.min(),v.max()),'mean|err| %.5f max %.4f PSNR %.1f'%(err.mean(),err.max(),-10*np.log10((err**2).mean()+1e-12)),flush=True)
    print(name,'%.1f MB -> %.1f MB'%(sz[0]/1e6,sz[1]/1e6),flush=True)
W='../weights/'; ld=lambda f:(lambda d:d.get('params_ema',d.get('params',d)))(torch.load(W+f,map_location='cpu',weights_only=True))
def rr(nb,sd): n=RRDBNet(nb);n.load_state_dict(sd);return n
S=[(1,3,64,64)];S2=[(1,3,96,80)]
which=sys.argv[1:]
if 'up' in which:
    a,b=ld('realesr-general-x4v3.pth'),ld('realesr-general-wdn-x4v3.pth')
    n=VGG();n.load_state_dict({k:.5*a[k]+.5*b[k] for k in a});export(n,'schnell',S,'fp16')
if 'face' in which:
    import types,importlib.util
    m=types.ModuleType('basicsr');sys.modules['basicsr']=m
    for q in('archs','archs.arch_util','utils','utils.registry'):sys.modules['basicsr.'+q]=types.ModuleType('basicsr.'+q)
    sys.modules['basicsr.archs.arch_util'].default_init_weights=lambda *a,**k:None
    class R:
        def register(s):return lambda c:c
    sys.modules['basicsr.utils.registry'].ARCH_REGISTRY=R()
    pk=types.ModuleType('ga');pk.__path__=['GFPGAN/gfpgan/archs'];sys.modules['ga']=pk
    src=open('GFPGAN/gfpgan/archs/gfpganv1_clean_arch.py').read()
    from importlib import import_module
    g=import_module('ga.gfpganv1_clean_arch').GFPGANv1Clean(512,512,2,None,False,8,True,True,1,True)
    g.load_state_dict(ld('GFPGANv1.4.pth'));g.eval();import copy;x=torch.rand(1,3,512,512)*2-1;f=Face(copy.copy(g)) if 0 else None
    fl=g.final_linear;f=Face(g);g.final_linear=fl
    # Referenzvergleich mit identischem Rauschen
    nz=[f.c1.noise]+[c.noise for c in f.sc]; print('noise weights',[round(m.weight.item(),3) for m in [g.stylegan_decoder.style_conv1]+list(g.stylegan_decoder.style_convs)])
    for m in [g.stylegan_decoder.style_conv1]+list(g.stylegan_decoder.style_convs): m.weight.data.zero_()
    sv=[n.data.clone() for n in nz]; [n.data.zero_() for n in nz]
    x=torch.rand(1,3,512,512)*2-1
    with torch.no_grad(): print('Umbau vs. Original max|err|',(f(x)-g(x)[0]).abs().max().item())
    [n.data.copy_(v) for n,v in zip(nz,sv)]
    g.final_linear=None;torch.jit.trace(f.eval(),torch.rand(1,3,512,512),check_trace=False).save('out/gesicht/gesicht.pt')
if 'det' in which:
    sys.path.insert(0,'facexlib'); from facexlib.detection.retinaface_net import *
    class D(nn.Module):
        def __init__(s):
            super().__init__();s.body=MobileNetV1();del s.body.fc;s.fpn=FPN([64,128,256],64);s.ssh1=SSH(64,64);s.ssh2=SSH(64,64);s.ssh3=SSH(64,64)
            s.ClassHead=make_class_head(3,64);s.BboxHead=make_bbox_head(3,64);s.LandmarkHead=make_landmark_head(3,64)
        def forward(s,x):
            a=s.body.stage1(x);b=s.body.stage2(a);c=s.body.stage3(b);o=[]
            f1=s.fpn.output1(a);f2=s.fpn.output2(b);f3=s.fpn.output3(c)
            f2=s.fpn.merge2(f2+F.interpolate(f3,scale_factor=2,mode='nearest'));f1=s.fpn.merge1(f1+F.interpolate(f2,scale_factor=2,mode='nearest'))
            for i,(h,f) in enumerate(((s.ssh1,f1),(s.ssh2,f2),(s.ssh3,f3))):
                f=h(f);o+=[s.ClassHead[i].conv1x1(f),s.BboxHead[i].conv1x1(f),s.LandmarkHead[i].conv1x1(f)]
            return tuple(o)
    d=D();sd=torch.load(W+'detection_mobilenet0.25_Final.pth',map_location='cpu',weights_only=True);sd={k.replace('module.',''):v for k,v in sd.items()}
    print(d.load_state_dict({k:v for k,v in sd.items() if not k.startswith('body.fc')}));export(d,'finder',[(1,3,320,320)],[(1,3,640,480)],'fp16')
if 'erase' in which:
    m=torch.jit.load(W+'migan_traced.pt',map_location='cpu').eval();export(m,'loeschen',[(1,4,512,512)],None,sys.argv[2])
if 'own' in which:
    from nets import Clean,Pilot
    for t,nc,c,nb,nm in(('noise',1,64,8,'rauschen'),('blur',2,64,12,'schaerfe')):
        if os.path.exists(f'../train/{t}.pt'):
            n=Clean(nc,c,nb);n.load_state_dict(torch.load(f'../train/{t}.pt'));export(n,nm,[(1,3,128,128),(1,nc,64,64)],[(1,3,192,160),(1,nc,96,80)],'fp16')
