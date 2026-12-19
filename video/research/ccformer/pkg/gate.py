import numpy as np
offset=np.column_stack((5+np.arange(5)[:,None]-np.arange(5),np.tile(np.arange(5,0,-1),(5,1)))).astype('f')[:,:,None]
def gate(q,arm):
    amp,logw,phase=q
    x=offset*np.exp(logw)
    z=x+phase
    if arm=='gauss':
        k=np.exp(-.5*z*z);dk=-z*k
    else:
        k=(1+2*(np.cos(z)+np.cos(2*z)+np.cos(3*z)))/7
        dk=(-2/7)*(np.sin(z)+2*np.sin(2*z)+3*np.sin(3*z))
    return 1+amp*k,(k,amp*dk,x)
def backward(delta,cache,arm):
    k,d,x=cache
    grad=np.stack([(delta*v).sum((0,1)) for v in (k,d*x,d)])
    if arm=='fixed':grad[1]=0
    return grad
