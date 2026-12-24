import numpy as np
f=np.float32
rng=np.random.default_rng(7)
u=np.concatenate([rng.integers(0,2**32,6_000_000,dtype=np.uint64), np.arange(0,2**32,2**32//2_000_000,dtype=np.uint64),
  np.array([0,2**29,2**29-1,2**30-1,2**30,3*2**29,0xE0000000,0xDFFFFFFF,2**32-1],dtype=np.uint64)])
q=((u+2**29)>>30)&3
rem=((u-(q<<30))&0xFFFFFFFF).astype(np.uint32).view(np.int32)
K=np.frombuffer(np.uint32(0x30C90FDB).tobytes(),dtype=np.float32)[0]
x=(rem.astype(np.float32)*K).astype(f)
y=(x*x).astype(f)
def fm(a,b,c): return (f(a)*b).astype(f)+f(c)  # two roundings
c=fm(y,f(-1.0/3628800.0),f(1.0/40320.0)); 
for k in (-1/720.,1/24.,-0.5,1.0): c=(c*y).astype(f)+f(k)
s=fm(y,f(-1.0/39916800.0),f(1.0/362880.0))
for k in (-1/5040.,1/120.,-1/6.,1.0): s=(s*y).astype(f)+f(k)
s=(s*x).astype(f)
C=np.select([q==0,q==1,q==2,q==3],[c,-s,-c,s]); Sn=np.select([q==0,q==1,q==2,q==3],[s,c,-s,-c])
th=u.astype(np.float64)*(2*np.pi/2**32)
e=np.hypot(C.astype(np.float64)-np.cos(th), Sn.astype(np.float64)-np.sin(th))
print('max err', e.max(), 'in u', e.max()/2**-23, 'bound used 40u')
