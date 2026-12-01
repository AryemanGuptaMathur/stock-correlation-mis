"""
test_lift.py
------------
Exact rational check of Proposition 2 (sec_structure.tex): for random
3-dimensional rational vectors of mixed sign and a positive rational threshold,
the lifted and reflected vectors z_i are positive with norm below 1, tau lies
in (0,1), and z_i.z_j >= tau holds for exactly the same pairs as x_i.x_j >= t.

Output: results/test_lift.json
"""
import os, json
import numpy as np
from fractions import Fraction as Fr
from common import RES

def lift(X,t):
    u=[Fr(1,2)]*4; v=[Fr(int(k==3))-u[k] for k in range(4)]; vv=sum(a*a for a in v)
    H=[[Fr(int(i==j))-2*v[i]*v[j]/vv for j in range(4)] for i in range(4)]
    M=max(sum(abs(a) for a in x) for x in X); c=2*M+2
    Y=[[sum(H[r][k]*(list(x)+[c])[k] for k in range(4)) for r in range(4)] for x in X]
    s=1+max(sum(abs(a) for a in y) for y in Y)
    return [[a/s for a in y] for y in Y],(t+c*c)/(s*s)

def main():
    rng=np.random.default_rng(1); bad=0; tested=0; dot=lambda a,b: sum(p*q for p,q in zip(a,b))
    for _ in range(500):
        n=int(rng.integers(3,12)); X=[[Fr(int(rng.integers(-9,10)),int(rng.integers(1,6))) for _ in range(3)] for _ in range(n)]
        t=Fr(int(rng.integers(1,30)),int(rng.integers(1,5)))
        G={(i,j) for i in range(n) for j in range(i+1,n) if dot(X[i],X[j])>=t}
        if not G: continue
        Z,tau=lift(X,t); G2={(i,j) for i in range(n) for j in range(i+1,n) if dot(Z[i],Z[j])>=tau}
        ok=G==G2 and all(a>0 for z in Z for a in z) and all(dot(z,z)<1 for z in Z) and 0<tau<1
        bad+=not ok; tested+=1
    out=dict(instances=tested,failures=bad); json.dump(out,open(os.path.join(RES,"test_lift.json"),"w"),indent=2); print(out)

if __name__=="__main__": main()
