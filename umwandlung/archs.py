import torch,torch.nn as nn,torch.nn.functional as F,math
class RDB(nn.Module):
    def __init__(s,n=64,g=32):
        super().__init__()
        for i in range(5): setattr(s,f'conv{i+1}',nn.Conv2d(n+i*g,g if i<4 else n,3,1,1))
    def forward(s,x):
        L=[x]
        for i in range(4): L.append(F.leaky_relu(getattr(s,f'conv{i+1}')(torch.cat(L,1)),.2))
        return s.conv5(torch.cat(L,1))*.2+x
class RRDB(nn.Module):
    def __init__(s): super().__init__(); s.rdb1=RDB();s.rdb2=RDB();s.rdb3=RDB()
    def forward(s,x): return s.rdb3(s.rdb2(s.rdb1(x)))*.2+x
class RRDBNet(nn.Module):
    def __init__(s,nb):
        super().__init__(); c=lambda a,b:nn.Conv2d(a,b,3,1,1)
        s.conv_first=c(3,64);s.body=nn.Sequential(*[RRDB() for _ in range(nb)]);s.conv_body=c(64,64);s.conv_up1=c(64,64);s.conv_up2=c(64,64);s.conv_hr=c(64,64);s.conv_last=c(64,3)
    def forward(s,x):
        f=s.conv_first(x);f=f+s.conv_body(s.body(f))
        for u in(s.conv_up1,s.conv_up2): f=F.leaky_relu(u(F.interpolate(f,scale_factor=2,mode='nearest')),.2)
        return s.conv_last(F.leaky_relu(s.conv_hr(f),.2))
class VGG(nn.Module):
    def __init__(s,n=32):
        super().__init__(); L=[nn.Conv2d(3,64,3,1,1),nn.PReLU(64)]
        for _ in range(n):L+=[nn.Conv2d(64,64,3,1,1),nn.PReLU(64)]
        s.body=nn.ModuleList(L+[nn.Conv2d(64,48,3,1,1)])
    def forward(s,x):
        y=x
        for l in s.body:y=l(y)
        return F.pixel_shuffle(y,4)+F.interpolate(x,scale_factor=4,mode='nearest')
# --- GFPGAN mit mathematisch identischer, statischer Modulation (Eingang statt Gewichte moduliert) ---
def l2c(l,k=1):
    c=nn.Conv2d(l.in_features//(k*k),l.out_features,k); c.weight.data=l.weight.detach().reshape(l.out_features,-1,k,k).clone(); c.bias.data=l.bias.detach().clone(); return c
class SMod(nn.Module):
    def __init__(s,m):
        super().__init__(); s.mod=l2c(m.modulation); w=m.weight[0].detach(); co,ci,k,_=w.shape
        s.conv=nn.Conv2d(ci,co,k,1,k//2,bias=False); s.conv.weight.data=w.clone()
        s.demodulate=m.demodulate; s.up=m.sample_mode=='upsample'
        if s.demodulate:
            s.d=nn.Conv2d(ci,co,1); s.d.weight.data=w.pow(2).sum((2,3)).clone()[:,:,None,None]; s.d.bias.data.fill_(m.eps)
    def forward(s,x,st):
        a=s.mod(st)
        if s.up:x=F.interpolate(x,scale_factor=2,mode='bilinear',align_corners=False)
        y=s.conv(x*a)
        return y*torch.rsqrt(s.d(a*a)) if s.demodulate else y
class SStyle(nn.Module):
    def __init__(s,m,res):
        super().__init__(); s.m=SMod(m.modulated_conv); s.bias=nn.Parameter(m.bias.detach().clone())
        g=torch.Generator().manual_seed(res); n=torch.randn(1,1,res,res,generator=g)
        s.noise=nn.Parameter(n*m.weight.item()*0) if abs(m.weight.item())<1e-6 else nn.Parameter(n*m.weight.item())
    def forward(s,x,st): return F.leaky_relu(s.m(x,st)*2**.5+s.noise+s.bias,.2)
class Face(nn.Module):
    def __init__(s,g):
        super().__init__(); d=g.stylegan_decoder; s.g=g; s.fl=l2c(g.final_linear,4); g.final_linear=None
        s.const=nn.Parameter(d.constant_input.weight.detach().clone())
        s.c1=SStyle(d.style_conv1,4); s.rgb1=SMod(d.to_rgb1.modulated_conv); s.b1=d.to_rgb1.bias
        s.sc=nn.ModuleList([SStyle(m,2**(3+i//2)) for i,m in enumerate(d.style_convs)])
        s.rg=nn.ModuleList([SMod(m.modulated_conv) for m in d.to_rgbs]); s.rb=nn.ParameterList([m.bias for m in d.to_rgbs])
        s.half=[int(m.modulated_conv.in_channels//2) for m in d.style_convs[1::2]]
    def forward(s,x):
        g=s.g; f=F.leaky_relu(g.conv_body_first(x),.2); sk=[]
        for b in g.conv_body_down: f=b(f); sk.insert(0,f)
        f=F.leaky_relu(g.final_conv(f),.2); w=torch.split(s.fl(f),512,1)
        o=s.c1(s.const,w[0]); rgb=s.rgb1(o,w[1])+s.b1
        for i in range(7):
            f=g.conv_body_up[i](f+sk[i]); sc=g.condition_scale[i](f); sh=g.condition_shift[i](f)
            o=s.sc[2*i](o,w[2*i+1]); h=s.half[i]
            a,b=torch.split(o,h,1); o=torch.cat([a,b*sc+sh],1)
            o=s.sc[2*i+1](o,w[2*i+2])
            rgb=F.interpolate(rgb,scale_factor=2,mode='bilinear',align_corners=False)+s.rg[i](o,w[2*i+3])+s.rb[i]
        return rgb
