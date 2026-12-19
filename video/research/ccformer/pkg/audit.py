from match import *
d=hold[(hold>=0).all(1)]
d=d[np.random.default_rng(425).permutation(len(d))[:len(d)//2*2]]
for j in [5,10]:
 known=set(map(tuple,train[:,:j]))
 print('train overlap',j,sum(tuple(x[:j]) in known for x in d))
for line in ['明月照青山','春風入小樓']:
 print(line, np.sum(np.all(train[:,:5]==[chars.index(c) for c in line],axis=1)))
def no_overlap(a,b):
 return not set(a[:5].tolist()+b[:5].tolist()).intersection(a[5:].tolist()+b[5:].tolist())
new=np.array([z for a,b in zip(d[::2],d[1::2]) if no_overlap(a,b) for z in [a,b]])
print('no shared characters',match(dict(np.load('full.npz')),new))
