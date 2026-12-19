import pandas as pd,numpy as np
d=pd.read_csv('scores.csv')
assert d.shape[0]==32 and d.groupby('seed').digest.nunique().eq(1).all()
print(d.groupby('mode')[['nll','acc','swap_nll','swap_acc']].mean())
v=d.pivot(index='seed',columns='mode',values='nll')
assert v.shape==(8,4)
ix=np.random.default_rng(50).integers(0,8,(20000,8))
for k in ['off','ramp','cycle']:
 x=(v[k]-v.full).values
 print(k,'minus full',x.mean(),np.quantile(x[ix].mean(1),[.025,.975]),'wins',sum(x<0))
