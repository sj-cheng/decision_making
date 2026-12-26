import sys,torch,numpy as np,time,json
from pathlib import Path
D=Path(__file__).resolve().parent
torch.set_num_threads(6);torch.manual_seed(314)
label=sys.argv[1]
def data(a,b):
 return torch.from_numpy(np.concatenate([np.ascontiguousarray(np.load(D/'samples'/('%03d.npy'%k))) for k in range(a,b)]))
def parts(z):
 x=z[:,:72].contiguous();y=z[:,-4:].contiguous()
 if label=='blind':x[:,48:]=0
 return x,y
def score(x,y):
 e=x-y
 return [float(e.square().mean().sqrt()),*[float(e[:,i:i+2].mean(1).square().mean().sqrt()) for i in [0,2]]]
v=data(192,204);t=data(204,216)
vx,vy=parts(v);tx,ty=parts(t)
x,y=parts(data(0,192))
print(len(x),len(v),len(t),time.ctime())
net=torch.nn.Sequential(torch.nn.Linear(72,64),torch.nn.ReLU(),torch.nn.Linear(64,48),torch.nn.ReLU(),torch.nn.Linear(48,4))
opt=torch.optim.AdamW(net.parameters(),lr=.003)
schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,14,eta_min=.0002)
best=float('inf')
def weights():
 return {f'psi.layers.{i}.{n}':v.detach().clone() for i,l in enumerate(net[::2]) for n,v in l.named_parameters()}
for epoch in range(14):
 for idx in torch.randperm(len(x)).split(8192):
  diff=net(x[idx])-y[idx]
  loss=diff.square().mean()+diff.reshape(-1,2,2).mean(-1).square().mean()
  opt.zero_grad(set_to_none=True);loss.backward();opt.step()
 schedule.step()
 with torch.no_grad():
  sc=score(net(vx),vy)
  if sc[1]+sc[2]<best:
   best=sc[1]+sc[2];selected=epoch+1;w=weights()
 print(epoch+1,sc,time.ctime())
def infer(w,x):
 for i in range(3):
  x=torch.nn.functional.linear(x,w[f'psi.layers.{i}.weight'],w[f'psi.layers.{i}.bias'])
  if i<2:x=x.relu()
 return x
old=torch.load(D.parent/'l58/model_value_l58.pt',map_location='cpu',weights_only=True)
result=dict(name=label,epoch=selected,sizes=[len(x),len(v),len(t)],old=score(infer(old,t[:,72:101]),ty),new=score(infer(w,tx),ty))
print(result)
torch.save(w,D/(label+'.pt'));(D/(label+'.json')).write_text(json.dumps(result))
