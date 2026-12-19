from demo import *
def score(p,d):
 out=[]
 for i in range(0,len(d),64):
  seq,j,y=batch(d[i:i+64])
  l=fwd(p,features(seq,j),j,'dir')
  l-=l.max(1,keepdims=True)
  out.extend((l[np.arange(len(y)),y]-np.log(np.exp(l).sum(1))).reshape(-1,5).sum(1))
 return np.array(out)
def match(p,d):
 a,b=d[::2].copy(),d[1::2].copy()
 good=score(p,a)+score(p,b)
 a[:,:5],b[:,:5]=b[:,:5].copy(),a[:,:5].copy()
 delta=good-score(p,a)-score(p,b)
 return (np.sum(delta>1e-5),np.sum(abs(delta)<=1e-5),len(delta))
if __name__=='__main__':
 d=hold[(hold>=0).all(1)]
 d=d[np.random.default_rng(425).permutation(len(d))[:len(d)//2*2]]
 for k in modes:
  core.alpha=strength(k,1500)
  p=dict(np.load(k+'.npz'))
  print(k,'random',match(p,d))
  pairs=[]
  for c in np.unique(d[:,-1]):
   g=d[d[:,-1]==c];pairs.extend(g[:len(g)//2*2])
  print(k,'same final',match(p,np.array(pairs)))
  lines=[''.join(chars[x] for x in row[:5]) for row in d]
  out=generate(p,lines)
  truth=[''.join(chars[x] for x in row[5:]) for row in d]
  print(k,'exact',sum(a==b for a,b in zip(out,truth)),len(out),'distinct',len(set(out)))
