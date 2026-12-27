import sys;seed=int(sys.argv[1]);N=int(sys.argv[2]);sys.argv=['x','pilot','0','1']
sys.path.insert(0,'../app/upscalinator')
src=open('train.py').read().split("fn={")[0];exec(src);from features import features
for nm,n in(('train',N),('val',N//12)):
    D=np.load(f'../data/{nm}.npy',mmap_mode='r');r=rngs(seed+(9 if nm=='val' else 0));X=[];Y=[]
    for _ in range(n):
        y,_x,c=s_pilot(D,r);X.append(features(y));Y.append(c)
    np.savez(f'../data/pf_{nm}_{seed}.npz',X=np.stack(X),Y=np.array(Y,np.float32))
