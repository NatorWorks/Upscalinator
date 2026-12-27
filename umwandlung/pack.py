"""ncnn .bin (float32) -> 256er-Codebuch je Schicht (natives ncnn-Format)."""
import numpy as np,sys,struct
def lloyd(w):
    u=np.sort(w)[::max(1,w.size//60000)].astype(np.float64)
    # Startcodebuch: Mischung aus Quantilen und gleichmaessig
    q=np.quantile(u,np.linspace(0,1,128)); l=np.linspace(w.min(),w.max(),130)[:128]
    c=np.unique(np.concatenate([q,l,[w.min(),w.max()]]))
    if c.size<256: c=np.concatenate([c,np.linspace(w.min(),w.max(),256-c.size)])
    c=np.sort(c)[:256]; cs=np.concatenate([[0],np.cumsum(u)])
    for _ in range(40):
        e=np.searchsorted(u,(c[1:]+c[:-1])/2); e=np.concatenate([[0],e,[u.size]]); n=np.diff(e)
        s=np.diff(cs[e]); c=np.sort(np.where(n>0,s/np.maximum(n,1),c))
    c=c.astype(np.float32); return c,np.searchsorted((c[1:]+c[:-1])/2,w).astype(np.uint8)
def pack(param,bin_,out,mode='q8'):
    d=open(bin_,'rb').read();p=0;o=[];L=open(param).read().split('\n')[2:]
    def raw(n):
        nonlocal p; o.append(d[p:p+4*n]);p+=4*n
    def tagged(n,q=True):
        nonlocal p
        t=struct.unpack('<I',d[p:p+4])[0];p+=4
        if t==0x01306B47: w=np.frombuffer(d,np.float16,n,p).astype(np.float32);p+=(2*n+3)//4*4
        else: assert t==0,hex(t); w=np.frombuffer(d,np.float32,n,p);p+=4*n
        if n<4096 or mode=='fp16' or not q:
            b=w.astype(np.float16).tobytes(); o.append(struct.pack('<I',0x01306B47)+b+b'\0'*(-len(b)%4)); return
        c,i=lloyd(w); o.append(struct.pack('<I',1)+c.tobytes()+i.tobytes()+b'\0'*(-n%4))
    for l in L:
        t=l.split()
        if not t: continue
        k={}
        for a in t[4+int(t[2])+int(t[3]):]:
            i,v=a.split('=',1);k[int(i)]=v
        g=lambda i,z=0:int(float(k.get(i,z)))
        T=t[0]
        if T in('Convolution','ConvolutionDepthWise','Deconvolution','DeconvolutionDepthWise'): tagged(g(6),g(1)==3 or mode=='q8all'); g(5) and raw(g(0))
        elif T=='InnerProduct': tagged(g(2)); g(1) and raw(g(0))
        elif T=='PReLU': raw(g(0))
        elif T=='BatchNorm': raw(4*g(0))
        elif T=='MemoryData': raw(max(1,g(0))*max(1,g(1))*max(1,g(11,0))*max(1,g(2)))
        elif T=='Scale': raw(g(0)); g(1) and raw(g(0))
    assert p==len(d),(p,len(d)); open(out,'wb').write(b''.join(o)); return len(d),sum(map(len,o))
