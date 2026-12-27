import torch,torch.nn as nn,torch.nn.functional as F
class RB(nn.Module):
    def __init__(s,c):
        super().__init__(); s.a=nn.Conv2d(c,c,3,1,1); s.b=nn.Conv2d(c,c,3,1,1)
    def forward(s,x): return x+s.b(F.relu(s.a(x)))
class Clean(nn.Module):
    """x1-Restaurierung mit steuerbarer Staerke (cond = konstante Karten)."""
    def __init__(s,nc=1,c=64,n=8):
        super().__init__(); s.head=nn.Conv2d(12+nc,c,3,1,1); s.body=nn.Sequential(*[RB(c) for _ in range(n)]); s.tail=nn.Conv2d(c,12,3,1,1)
        nn.init.zeros_(s.tail.weight); nn.init.zeros_(s.tail.bias)
        for b in s.body: b.b.weight.data*=0.1
    def forward(s,x,m):
        with torch.autocast('cpu',enabled=False):  # volle Genauigkeit am Eingang
            h=s.head(torch.cat([F.pixel_unshuffle(x,2),m],1).float())
        return x+F.pixel_shuffle(s.tail(s.body(h)+h),2)
class Pilot(nn.Module):
    """Autopilot: schaetzt Rauschen, Unschaerfe, Verwacklung und JPEG-Artefakte (Kachel 128x128)."""
    def __init__(s):
        super().__init__(); s.e=nn.Conv2d(3,40,7,1,3,bias=False); L=[];i=40
        w=s.e.weight.data; w-=w.mean((2,3),keepdim=True); w*=3
        for c,st in((64,2),(64,1),(96,2),(96,1),(128,2)):
            L+=[nn.Conv2d(i,c,3,st,1,bias=False),nn.BatchNorm2d(c),nn.ReLU()];i=c
        s.f=nn.Sequential(*L); s.a=nn.Conv2d(128,96,1); s.o=nn.Conv2d(96,4,1)
    def forward(s,x):
        with torch.autocast('cpu',enabled=False):  # logarithmierte Bandenergie
            h=s.e(x); h=torch.log(F.avg_pool2d(h*h,2)+1e-6)*.2+1
        h=s.f(h)
        return s.o(F.relu(s.a(F.adaptive_avg_pool2d(h,1)))).flatten(1)
