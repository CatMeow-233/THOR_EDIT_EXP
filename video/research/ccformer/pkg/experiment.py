import core
from core import *
from multiprocessing import Pool
starts=[50,150,250,400]
def begin(seed):
 p=init(seed,'dir')
 a,b=[{k:np.zeros_like(v) for k,v in p.items()} for _ in range(2)]
 freq=np.bincount(train[:,5:].ravel(),minlength=V)+.1
 p['bias'][:]=np.log(freq/freq.sum())
 return p,a,b,np.random.default_rng(seed+9999)
def block(state,t,onset,length=850,stream=None,mode="C"):
 p,a,b,r=state; losses=[]
 for i in range(t-49,t+1):
  ids=r.integers(0,len(train)*5,size=B);stream.update(ids.tobytes());j=ids%5;seq=train[ids//5]
  y=seq[np.arange(B),j+5];x=features(seq,j)
  core.alpha=float(strength(strategy,i))
  loss,grad=fwd(p,x,j,'dir',y);losses.append(loss)
  rate=(.001+.0035*(1+np.cos(np.pi*min(length,max(i-onset,0))/length)))*min(1,i/40)
  if i>1200:
   u=(i-1200)/300
   if mode=="cool":rate=.0001+.00045*(1+np.cos(np.pi*u))
   if mode=="pulse":rate=.001+.0009*np.sin(2*np.pi*u)
   if mode=="high":rate=.00145
  lr=rate*np.sqrt(1-.999**i)/(1-.9**i)
  for k in p:
   g=grad[k];a[k]*=.9;a[k]+=.1*g;b[k]*=.999;b[k]+=.001*g*g
   p[k]-=lr*a[k]/(np.sqrt(b[k])+1e-8)
 return np.mean(losses),np.std(losses)
strategy='full'
def strength(k,i):
 if k=='off':return 0.
 if i>=900 or k=='full':return 1.
 if k=='ramp':return (1-np.cos(np.pi*i/900))/2
 if k=='cycle':return .5+.5*np.cos(4*np.pi*i/900)
 raise ValueError(k)
