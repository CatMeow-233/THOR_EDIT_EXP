import experiment as e
from experiment import *
import hashlib
hold=np.delete(val,np.random.default_rng(198).choice(len(val),640,False),axis=0)
swap=hold.copy();swap[:,:5]=np.roll(hold[:,:5],1,axis=0)
modes=['full','off','ramp','cycle']
def trial(task):
 seed,k=task
 e.strategy=k
 s=begin(seed);h=hashlib.sha256();rows=[]
 for t in range(50,1501,50):
  loss,_=block(s,t,150,1050,h,'high')
  if t%150==0:rows.append([seed,k,t,core.alpha,loss,*evaluate(s[0],mon,'dir')])
 if seed==19801:np.savez(k+'.npz',**s[0])
 result=[seed,k,*evaluate(s[0],hold,'dir'),*evaluate(s[0],swap,'dir'),h.hexdigest()]
 print(seed,k,flush=True)
 return result,rows
if __name__=='__main__':
 with Pool(8) as pool,open('scores.csv','w') as f,open('curves.csv','w') as g:
  w=csv.writer(f);z=csv.writer(g);w.writerow('seed mode nll acc swap_nll swap_acc digest'.split());z.writerow('seed mode step alpha train mon acc'.split())
  for a,b in pool.imap(trial,[(i,k) for i in range(19801,19809) for k in modes]):
   w.writerow(a);z.writerows(b);f.flush();g.flush()
