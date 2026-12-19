import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import numpy as np,time,json,csv,sys
from pathlib import Path
S=np.load('data.npz')
train,val=S['s0'],S['s1']
V=len(Path('chars.txt').read_text());H=48;D=16;B=128;steps=2000
from gate import gate,backward
arms=['metric','fixed','gauss','dir']
mon=val[np.random.default_rng(198).choice(len(val),640,False)]
def batch(t):
    j=np.tile(np.arange(5),len(t));seq=np.repeat(t,5,0)
    return seq,j,seq[np.arange(len(j)),j+5]
def features(seq,j):
    return np.column_stack((seq[:,:5],seq[np.arange(len(j))[:,None],j[:,None]+np.arange(5)]))
def init(seed,arm):
    r=np.random.default_rng(seed)
    def mat(d,k,s):return (r.normal(size=(d,k))*s).astype('f')
    p=dict(E=mat(V+1,D,.2),W=mat(10*D,H,.15),P=mat(5,H,.05),O=mat(H,V,.10),bias=np.zeros(V,'f'),G=np.zeros((5,3,H//2),'f'))
    if arm in arms[1:]:
        w=np.exp(r.uniform(np.log(.15),np.log(2.7),D))
        p['Q']=np.array([np.zeros(D),np.log(w),-w*r.uniform(1,9,D)],dtype='f')
    return p
def transform(h,g,j,arm):
    if arm=='dot':return h,None
    a,b=np.split(h,2,axis=1)
    w,v,c=g[j].transpose(1,0,2)
    t=.7*np.tanh(c if arm=='pos' else a*w+b*v+c)
    u=a+t if arm=='add' else a+t*b
    z=b if arm=='add' else b+t*u
    return np.concatenate([u,z],1),(a,b,w,v,t,u)
def pull(d,cache,j,arm,g):
    dg=np.zeros_like(g)
    if arm=='dot':return d,dg
    a,b,w,v,t,u=cache
    du,dz=np.split(d,2,axis=1)
    if arm=='add':da=du;db=dz;dt=du
    else:
        da=du+t*dz;db=dz+t*da;dt=u*dz+b*da
    dt=dt*(.7-t*t/.7)
    np.add.at(dg[:,2],j,dt)
    if arm!='pos':
        np.add.at(dg[:,0],j,dt*a);np.add.at(dg[:,1],j,dt*b)
        da=da+w*dt;db=db+v*dt
    return np.concatenate([da,db],1),dg
alpha=1.0
periodic=geometry=True
def fwd(p,x,j,arm,y=None):
    raw=p['E'][x];e=raw
    if periodic and arm in arms[1:]:
        scale,saved=gate(p['Q'],arm);e=raw*scale[j]
    e=e.reshape(len(x),-1)
    h=np.tanh(e@p['W']+p['P'][j])
    h2,cache=transform(h,p['G'],j,arm if geometry else 'dot')
    if alpha!=1:h2=h+alpha*(h2-h)
    l=h2@p['O']+p['bias']
    if y is None:return l
    idx=np.arange(len(y));l-=l.max(1,keepdims=True);true=l[idx,y].copy()
    np.exp(l,out=l);norm=l.sum(1);loss=np.mean(np.log(norm)-true)
    l/=norm[:,None];l[idx,y]-=1;l/=len(y)
    gg=dict(O=h2.T@l,bias=l.sum(0))
    incoming=l@p['O'].T
    dh,gg['G']=pull(alpha*incoming,cache,j,arm if geometry else 'dot',p['G'])
    if alpha!=1:dh+=(1-alpha)*incoming
    dh*=1-h*h
    gg['P']=np.zeros_like(p['P']);np.add.at(gg['P'],j,dh)
    gg['W']=e.T@dh;gg['E']=np.zeros_like(p['E'])
    de=(dh@p['W'].T).reshape(raw.shape)
    if periodic and arm in arms[1:]:
        ds=np.zeros_like(scale);np.add.at(ds,j,de*raw)
        gg['Q']=backward(ds,saved,arm);de*=scale[j]
    else:gg['Q']=np.zeros_like(p['Q'])
    np.add.at(gg['E'],x.ravel(),de.reshape(-1,D))
    return loss,gg
def calc(l,y):
    ok=y>=0;pred=l.argmax(1);l-=l.max(1,keepdims=True);true=l[np.arange(len(y)),y].copy()
    np.exp(l,out=l);return (np.log(l.sum(1))-true)[ok].sum(dtype='d'),(pred==y).sum(),ok.sum()
def evaluate(p,ds,arm):
    sums=np.zeros(3)
    for r in range(0,len(ds),80):
        seq,j,y=batch(ds[r:r+80]);x=features(seq,j)
        l=fwd(p,x,j,arm)
        sums+=calc(l,y)
    return sums[0]/sums[2],sums[1]/(len(ds)*5)
