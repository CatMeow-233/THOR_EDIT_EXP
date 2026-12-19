from match import *
if __name__=='__main__':
 lines=sys.argv[1:] or ['列土人間盛','雖同郤縠舉','郤縠不封侯','彭門屬九州']
 if len(lines)!=4 or any(len(s)!=5 or any(c not in chars for c in s) for s in lines):raise ValueError('依次输入两句上句、两句候选下句，每句五个词表内汉字。')
 p=dict(np.load('full.npz'))
 a,b,x,y=lines
 q=score(p,np.array([[chars.index(c) for c in line] for line in [a+x,b+y,a+y,b+x]]))
 print('原顺序分数',q[0]+q[1],'交换分数',q[2]+q[3])
 if q[0]+q[1]<q[2]+q[3]:x,y=y,x
 print(a+'，'+x+'。');print(b+'，'+y+'。')
