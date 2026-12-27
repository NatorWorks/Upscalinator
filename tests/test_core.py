"""Automatische Tests: Python -m tests.test_core"""
import io,os,sys,tempfile,traceback,struct
import numpy as np,cv2
from PIL import Image,ImageCms
from upscalinator import imgio,color,settings,engine,pipeline,vision
T=tempfile.mkdtemp();P=lambda n:os.path.join(T,n);OK=[];BAD=[]
def t(f):
    try:f();OK.append(f.__name__);print('ok  ',f.__name__,flush=True)
    except Exception:BAD.append(f.__name__);print('FEHL',f.__name__);traceback.print_exc()
y,x=np.mgrid[:97,:141];G=np.dstack([x/140,y/96,(x+y)/236]).astype(np.float32);G=np.clip(G*.8+.1+.05*np.sin(x/3)[...,None],0,1);G16=engine.to16(G)
E=engine.Engine(os.environ.get('DEV','cpu'),int(os.environ.get('TILE','0')),print);print('Geraet',E.name)
psnr=lambda a,b:-10*np.log10(np.mean((a.astype(np.float64)/65535-b.astype(np.float64)/65535)**2)+1e-12)
def rt(fmt,sp='srgb',bits=8,**k):
    ex=settings.clean_export(dict(format=fmt,space=sp,bits=bits,quality=98,**k));p=P(f'a_{fmt}_{sp}_{bits}.{fmt}')
    imgio.save(p,pipeline.color_rows(G16,settings.clean(),ex,False),141,97,ex);return imgio.load(p)['rgb'],p
@t
def formate_rundreise():
    for f,b,m in(('jpg',8,38),('png',8,50),('png',16,75),('tif',8,50),('tif',16,75),('webp',8,36),('avif',8,36)):
        a,p=rt(f,'srgb',b);q=psnr(a,G16);assert a.shape==G16.shape and q>m,(f,b,q);assert not [z for z in os.listdir(T) if z.endswith('.part')]
@t
def farbraeume():
    for sp in('p3','adobe','prophoto'):
        a,p=rt('png',sp,16);q=psnr(a,G16);assert q>45,(sp,q)
        im=Image.open(p);pr=ImageCms.ImageCmsProfile(io.BytesIO(im.info['icc_profile']));assert ImageCms.getProfileDescription(pr).strip()
        b=ImageCms.profileToProfile(im.convert('RGB'),pr,ImageCms.createProfile('sRGB'));d=np.abs(np.asarray(b).astype(int)-(G16>>8));assert d.mean()<1 and np.quantile(d,.99)<=4,(sp,d.mean())
@t
def dpi_exif():
    a,p=rt('jpg',dpi=240);im=Image.open(p);assert round(im.info['dpi'][0])==240;assert im.getexif()[305]=='Upscalinator'
    for f in('png','tif'):a,p=rt(f,dpi=240);assert imgio.load(p)['dpi']==240,f
@t
def ausrichtung():
    base=(np.arange(12*20*3)%251).astype(np.uint8).reshape(12,20,3);
    for o in range(1,9):
        ex=Image.Exif();ex[274]=o;Image.fromarray(base).save(P('o.png'),exif=ex);from PIL import ImageOps
        want=np.asarray(ImageOps.exif_transpose(Image.open(P('o.png'))));assert np.array_equal(imgio.load(P('o.png'))['rgb']>>8,want),o
@t
def sonderformate():
    b=(G*255).astype(np.uint8);im=Image.fromarray(b)
    im.convert('L').save(P('l.png'));im.convert('P').save(P('p.png'));im.convert('CMYK').save(P('c.jpg'));im.convert('1').save(P('1.png'));im.save(P('b.bmp'));im.convert('P').save(P('g.gif'))
    Image.fromarray(np.dstack([b,np.full(b.shape[:2],99,np.uint8)])).save(P('a.png'));im.convert('LA').save(P('la.png'))
    Image.fromarray((G16[...,0])).save(P('i16.png'));cv2.imwrite(P('f.tif'),G[...,::-1]);im.save(P('cm.tif'),compression='tiff_lzw');im.convert('CMYK').save(P('ck.tif'))
    for f in('l.png','p.png','c.jpg','1.png','b.bmp','g.gif','a.png','la.png','i16.png','f.tif','cm.tif','ck.tif'):
        d=imgio.load(P(f));assert d['rgb'].shape==(97,141,3) and d['rgb'].dtype==np.uint16,f;assert imgio.thumb(P(f)).shape[2]==3
    assert imgio.load(P('a.png'))['alpha'] is not None;assert abs(int(imgio.load(P('f.tif'))['rgb'][50,70,0])-int(G16[50,70,0]))<9
    import pillow_heif,imagecodecs;h=pillow_heif.from_pillow(im);h.save(P('h.heic'),quality=95);assert psnr(imgio.load(P('h.heic'))['rgb'],G16)>32
    open(P('j.jxl'),'wb').write(imagecodecs.jpegxl_encode(b,lossless=True));assert np.array_equal(imgio.load(P('j.jxl'))['rgb']>>8,b)
@t
def kaputte_dateien():
    open(P('x.jpg'),'wb').write(b'quatsch'*50);open(P('0.png'),'wb').close();open(P('r.cr2'),'wb').write(b'II*\0'+b'x'*200)
    d=open(P('a.png'),'rb').read();open(P('t.png'),'wb').write(d[:len(d)//3]);j=open(P('a_jpg_srgb_8.jpg'),'rb').read();open(P('t.jpg'),'wb').write(j[:len(j)//2])
    for f in('x.jpg','0.png','r.cr2','t.png','t.jpg','gibtsnicht.jpg'):
        try:imgio.load(P(f));raise AssertionError(f)
        except imgio.ImageError as e:assert str(e)
@t
def einstellungen_robust():
    s=settings.clean(dict(nr_strength=99,up_mode='x99',crop=[-1,0,5,.5],exposure='nan',grain=None,fremd=1,face_skip=['1']));assert s['nr_strength']==1 and s['up_mode']=='x2' and s['crop'][2]<=1 and s['exposure']==0 and s['face_skip']==[1]
    for w,h,m,want in((100,50,'x4',(400,200)),(3000,2000,'2k',(3000,2000)),(1000,500,'4k',(4096,2048)),(20000,100,'x4',(32000,160)),(40000,10,'x1',(32000,8)),(1,1,'x8',(8,8))):
        a=settings.target_size(w,h,settings.clean(dict(up_mode=m)));assert a[:2]==want,(w,h,m,a)
@t
def farbe_neutral_und_stabil():
    s=settings.clean();b=color.base_map(G16);full=color.base_at(b,(141,97),(0,0,141,97),(141,97));assert np.abs(color.apply(G,s,full)-G).max()<1e-6
    for k in color.KEYS:
        for v in(-1,1):
            q=dict(s);q[k]=v*(3 if k=='exposure' else 1);r=color.apply(G.copy(),q,full);assert np.isfinite(r).all() and r.min()>=0 and r.max()<=1,k
    q=dict(s,exposure=1);assert color.apply(G,q,full).mean()>G.mean();q=dict(s,temp=.5);r=color.apply(G,q,full);assert (r[...,0]-r[...,2]).mean()>(G[...,0]-G[...,2]).mean()
    q=dict(s,saturation=-1);r=color.apply(G,q,full);assert np.ptp(r,axis=2).max()<1e-3
@t
def export_streifen_nahtlos():
    big=np.tile(G16,(8,3,1));s=settings.clean(dict(shadows=.6,clarity=.5,exposure=.4,grain=.3));ex=settings.clean_export()
    R=pipeline.color_rows(big,s,ex,False);a=np.concatenate([R(i,min(big.shape[0],i+100)) for i in range(0,big.shape[0],100)]);b=pipeline.color_rows(big,s,ex,False)(0,big.shape[0]);assert np.abs(a-b).max()<1e-6
@t
def hdr():
    import imagecodecs
    s=settings.clean(dict(hdr_on=True));h=color.sdr_to_hdr(np.ones((1,1,3),np.float32),1000,1.);assert abs(float(h.mean())-float(color.pq_encode(np.array([1000.]))[0]))<.01
    for f in('avif','png'):
        ex=settings.clean_export(dict(format=f));p=P('hdr.'+f);imgio.save(p,pipeline.color_rows(G16,s,ex,True),141,97,ex,hdr=True)
        if f=='avif':
            d=open(p,'rb').read();a=imagecodecs.avif_decode(d);assert a.dtype==np.uint16;i=d.index(b'colrnclx');assert struct.unpack('>HHH',d[i+8:i+14])==(9,16,9)
        else:
            d=open(p,'rb').read();i=d.index(b'cICP');assert d[i+4:i+8]==bytes((9,16,0,1));assert cv2.imread(p,-1).dtype==np.uint16
    try:imgio.save(P('q.jpg'),None,9,9,settings.clean_export(),hdr=True);raise AssertionError
    except imgio.ImageError:pass
@t
def tiff_gross():
    b=cv2.resize(G16,(700,900));ex=settings.clean_export(dict(format='tif',bits=16));al=np.full((900,700),30000,np.uint16)
    for a in(None,al):
        imgio.save(P('g.tif'),pipeline.color_rows(b,settings.clean(),ex,False),700,900,ex,alpha=a);d=imgio.load(P('g.tif'));assert psnr(d['rgb'],b)>70 and (d['alpha'] is None)==(a is None)
def run(im,**k):
    sc=pipeline.Scratch();r=np.array(pipeline.enhance(E,im,settings.clean(k),sc));sc.close();return r
@t
def skalierung_alle():
    for m,f in(('x1',1),('x2',2),('x4',4),('x8',8),('custom',1.5)):
        r=run(G16,up_model='schnell',up_mode=m,up_factor=1.5);assert r.shape==(round(97*f),round(141*f),3),(m,r.shape)
        q=psnr(cv2.resize(r,(141,97),interpolation=cv2.INTER_AREA),G16);assert q>27,(m,q)
@t
def doppelter_durchgang():
    a=run(G16,up_model='schnell');b=run(G16,up_model='schnell',up_two_pass=True);assert a.shape==b.shape and np.abs(a.astype(int)-b).mean()/257>.2
    assert np.array_equal(run(G16,up_model='none',up_two_pass=True),run(G16,up_model='none'))
@t
def farben_bleiben():
    im=np.full((96,96,3),(.62,.45,.30),np.float32)+np.random.default_rng(0).normal(0,.04,(96,96,3));i16=engine.to16(im)
    for m in('schnell','kunst','foto','detail'):
        r=run(i16,up_model=m,up_two_pass=m!='detail');d=np.abs(r.mean((0,1))-i16.mean((0,1))).max()/257;assert d<1,(m,d)
@t
def winzige_bilder():
    for h,w in((1,1),(2,3),(7,300),(300,5),(33,34)):
        im=cv2.resize(G16,(w,h));r=run(im,up_model='schnell',up_mode='x2');assert r.shape==(2*h,2*w,3)
        if os.path.exists(engine.MODELS+'/rauschen.bin'):assert run(im,up_model='none',up_mode='x1',nr_on=True,sh_on=True).shape==(h,w,3)
@t
def kacheln_ohne_naht():
    im=cv2.resize(G16,(300,220),interpolation=cv2.INTER_CUBIC);o=E.tile
    for mod,k in(('schnell',{}),)+((('none',dict(nr_on=True,sh_on=True)),) if os.path.exists(engine.MODELS+'/schaerfe.bin') else ()):
        E.tile=64;a=run(im,up_model=mod,up_mode='x1',**k);E.tile=512;b=run(im,up_model=mod,up_mode='x1',**k);d=np.abs(a.astype(int)-b)/257;assert d.max()<6 and d.mean()<.6,(mod,d.max(),d.mean())
    E.tile=o
@t
def staerke_null_ist_original():
    r=run(G16,up_model='schnell',up_mode='x1',up_strength=0.0);assert np.array_equal(r,G16)
@t
def tier_ist_kein_mensch():
    # Zweite Pruefung verwirft, was kein menschliches Gesicht ist
    r=np.random.default_rng(0);im=(cv2.resize(r.random((12,12,3),np.float32),(300,300))*255).clip(0,255).astype(np.uint8);assert not vision._is_human(E,im,(80,80,120,120))
    for f,n in((os.environ.get('MENSCH'),True),(os.environ.get('TIER'),False)):
        if f:assert bool(vision.find_faces(E,imgio.load(f)['rgb']))==n,f
@t
def abbruch():
    sc=pipeline.Scratch()
    try:pipeline.enhance(E,G16,settings.clean(dict(up_model='schnell')),sc,cancel=lambda:True);raise AssertionError
    except engine.Cancelled:pass
@t
def alpha_zuschnitt_drehung():
    b=(G*255).astype(np.uint8);al=np.zeros(b.shape[:2],np.uint8);al[:,70:]=255;Image.fromarray(np.dstack([b,al])).save(P('al.png'))
    p,w,h=pipeline.export(E,P('al.png'),settings.clean(dict(up_model='schnell',up_mode='x2',crop=[.5,0,.5,1])),settings.clean_export(dict(format='png')),rot=1)
    a=np.asarray(Image.open(p));assert a.shape==(282,96,4) or a.shape==(282,98,4),a.shape;assert a[-10:,:,3].min()>200 and a[:100,:,3].max()<50
    q,_,_=pipeline.export(E,P('al.png'),settings.clean(dict(up_model='none',up_mode='x1')),settings.clean_export(dict(format='png')));assert q!=p and os.path.exists(p)
@t
def original_nie_ueberschreiben():
    before=open(P('al.png'),'rb').read();p,_,_=pipeline.export(E,P('al.png'),settings.clean(dict(up_model='none',up_mode='x1')),settings.clean_export(dict(format='png',suffix='',overwrite=True)));assert p!=P('al.png') and open(P('al.png'),'rb').read()==before
@t
def objekt_entfernen():
    im=np.full((300,400,3),.5,np.float32);im+=np.random.default_rng(0).normal(0,.01,im.shape);cv2.circle(im,(200,150),18,(1,0,0),-1);m=np.zeros((300,400),np.uint8);cv2.circle(m,(200,150),22,255,-1)
    i16=engine.to16(im);o=i16.copy();pt=vision.erase(E,i16,m);assert np.array_equal(i16,o);r=pipeline.apply_patches(i16,pt)/65535;c=r[140:160,190:210].mean((0,1));assert np.abs(c-.5).max()<.12,c
    assert vision.erase(E,i16,m*0)==[]
@t
def staub():
    im=np.full((800,1000,3),.45,np.float32)+np.linspace(0,.2,1000)[None,:,None];im+=np.random.default_rng(0).normal(0,.008,im.shape);R=np.random.default_rng(1);C=[]
    for _ in range(12):c=tuple(int(v) for v in R.integers(40,760,2));C.append(c);cv2.circle(im,c,2,(1,1,1),-1)
    cv2.line(im,(850,60),(870,700),(.95,.95,.95),2);m=vision.dust_mask(engine.to16(im));assert all(m[c[1],c[0]] for c in C),[c for c in C if not m[c[1],c[0]]];assert m[300:500,855:866].any() and (m>0).mean()<.02,(m>0).mean()
@t
def riesenbild_png():
    w,h=20000,300;ex=settings.clean_export(dict(format='png'));imgio.save(P('big.png'),lambda a,b:np.full((b-a,w,3),.5,np.float32),w,h,ex);assert Image.open(P('big.png')).size==(w,h);Image.open(P('big.png')).load()
    try:imgio.save(P('b.webp'),None,20000,10,settings.clean_export(dict(format='webp')));raise AssertionError
    except imgio.ImageError:pass
@t
def autopilot_laesst_vorgaben():
    p,w,h=pipeline.export(E,P('a.png'),settings.clean(dict(up_model='schnell',up_mode='x2')),settings.clean_export(dict(format='jpg')),auto=True,fixed={'up_model','up_mode'});assert (w,h)==(282,194)
print(f'\n{len(OK)} bestanden, {len(BAD)} fehlgeschlagen',BAD);sys.stdout.flush();os._exit(bool(BAD))
