import numpy as np,torch,torch.nn as nn
L=lambda n:[np.concatenate([np.load(f'../data/pf_{n}_{s}.npz')[k] for s in(1,2)]) for k in 'XY']
X,Y=L('train');Xv,Yv=L('val');mu,sd=X.mean(0),X.std(0)+1e-3;f=lambda a:torch.tensor((a-mu)/sd).clamp(-6,6);X,Xv=f(X),f(Xv);Y,Yv=torch.tensor(Y),torch.tensor(Yv)
torch.manual_seed(0);net=nn.Sequential(nn.Linear(X.shape[1],256),nn.ReLU(),nn.Dropout(.1),nn.Linear(256,256),nn.ReLU(),nn.Dropout(.1),nn.Linear(256,4))
E=60;o=torch.optim.AdamW(net.parameters(),2e-3,weight_decay=1e-3);S=len(X)//256;sc=torch.optim.lr_scheduler.OneCycleLR(o,3e-3,E*S)
for e in range(E):
    net.train();P=torch.randperm(len(X))
    for i in range(S):
        j=P[i*256:i*256+256];l=((net(X[j]+.02*torch.randn(256,X.shape[1]))-Y[j])**2).mean();o.zero_grad();l.backward();o.step();sc.step()
    if e%15==14 or e==0:
        net.eval()
        with torch.no_grad():p=net(Xv)
        print(e,'MAE',(p-Yv).abs().mean(0).numpy().round(3),'r',[round(np.corrcoef(p[:,i],Yv[:,i])[0,1],3) for i in range(4)])
p,y=p.numpy(),Yv.numpy()
for i,(n,t,s) in enumerate((('Rauschen',np.log1p(4)/4,'>4'),('Linse',.3,'>1.5px'),('Bewegung',.3,'>5px'),('JPEG',.35,'Q<70'))):
    clean=np.ones(len(y),bool) if i in(0,3) else y[:,0]<np.log1p(6)/4
    a,b=(p[clean,i]>t),(y[clean,i]>t);print(n,s,'Treffer %.1f%%, Fehlalarm %.1f%%, Genauigkeit %.1f%%'%(100*a[b].mean(),100*a[~b].mean(),100*(a==b).mean()))
W=[m for m in net if isinstance(m,nn.Linear)]
np.savez('../models/autopilot.npz',mu=mu,sd=sd,**{f'w{i}':m.weight.detach().numpy().astype(np.float32) for i,m in enumerate(W)},**{f'b{i}':m.bias.detach().numpy() for i,m in enumerate(W)})
