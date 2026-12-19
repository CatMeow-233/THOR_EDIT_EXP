from run import *
chars=Path('chars.txt').read_text()
def generate(p,lines):
 a=np.zeros((len(lines),10),dtype=int)
 for i,line in enumerate(lines):
  if len(line)!=5 or any(c not in chars for c in line):raise ValueError('请输入词表内的五个汉字，优先用繁体。')
  a[i,:5]=[chars.index(c) for c in line]
 for i in range(5):
  j=np.full(len(lines),i)
  a[:,i+5]=fwd(p,features(a,j),j,'dir').argmax(1)
 return [''.join(chars[x] for x in line[5:]) for line in a]
if __name__=='__main__':
 k=sys.argv[1] if len(sys.argv)>1 else 'full'
 core.alpha=strength(k,1500)
 p=dict(np.load(k+'.npz'))
 lines=sys.argv[2:] or [''.join(chars[c] for c in line[:5]) for line in hold[:5]]
 for line,out in zip(lines,generate(p,lines)):print(line+'，'+out+'。')
