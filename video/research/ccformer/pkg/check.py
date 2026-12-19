from run import *
p={k:v.astype('d') for k,v in begin(19801)[0].items()}
r=np.random.default_rng(51);p['G'][:]=r.normal(0,.2,p['G'].shape)
seq,j,y=batch(train[:4]);x=features(seq,j)
for a in [0,.37,1]:
 core.alpha=a
 loss,grad=fwd(p,x,j,'dir',y)
 for k in ['G','W','O','E','Q']:
  v=r.normal(size=p[k].shape);prev=p[k].copy()
  def at(t):
   p[k]=prev+t*v
   return fwd(p,x,j,'dir',y)[0]
  diff=(at(1e-5)-at(-1e-5))/2e-5;p[k]=prev
  assert abs(diff-(grad[k]*v).sum())<1e-6,(k,diff,(grad[k]*v).sum())
print('directional derivatives OK')
