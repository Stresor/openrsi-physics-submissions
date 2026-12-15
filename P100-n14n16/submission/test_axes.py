import numpy as np
from qdist import polys
from search import all_origins, basis_perp, graph_code
rng=np.random.default_rng(1)
for trial in range(5):
    n=5
    G=rng.integers(0,3,(n,n)); G=np.triu(G,1); G=(G+G.T)%3
    gam=rng.integers(0,3,n); gam[0]=1
    C=graph_code(G,gam)
    d,F=all_origins(C,n)
    Cb,Pb=basis_perp(C,n)
    for k in range(10):
        a=rng.integers(0,3,2*n)
        s=(Pb[:,n:]@a[:n]-Pb[:,:n]@a[n:])%3   # s_j=[a,row_j]
        # index: last row on axis 0 -> digits reversed
        idx=0
        for j in reversed(range(n+1)): idx=idx*3+int(s[j])
        dd,FF=polys(C,a,n)
        assert (d[idx]==dd).all() and (F[idx]==FF).all(), (trial,k)
print("ok")
