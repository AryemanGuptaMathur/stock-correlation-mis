"""
vcsp_repro.py
-------------
Small examples of wrong values from VCS+ with reduced sets of rules. Draws 400
random graphs (8-39 vertices, edge probability U(0.05, 0.5), seed 1), computes
alpha exactly with networkx, runs VCS+ with the lower bounds only, only the
degree-one rule, only dominance, only folding, and all rules, and saves the
first wrong example per setting as an edge list.
Outputs: results/vcsp_wrong_values/repro_<config>.txt (summary.json is built from these)
"""
import os,numpy as np,networkx as nx
from common import RES
import ablation as Ab
OUTD=os.path.join(RES,"vcsp_wrong_values"); os.makedirs(OUTD,exist_ok=True)
Ab.LIM=30
cf={"only_deg1":["--deg1"]+Ab.LB,"none":Ab.LB,"only_dom":["--dom"]+Ab.LB,"only_fold2":["--fold2"]+Ab.LB,"full":Ab.CONF["full"]}
rng=np.random.default_rng(1); found={}
for t in range(400):
    n=int(rng.integers(8,40)); p=float(rng.uniform(0.05,0.5))
    A=(rng.random((n,n))<p).astype(np.int8); A=np.triu(A,1); A=A+A.T
    G=nx.from_numpy_array(A); a=max(len(c) for c in nx.find_cliques(nx.complement(G)))
    for c,args in cf.items():
        if c in found and len(found[c])>=1 and c!="full": continue
        o=Ab.run_vcsp(A,args)
        if o.get("status")=="Normal" and int(n-o["value"])!=a:
            found.setdefault(c,[]).append((t,n,int(A.sum()//2),a,int(n-o["value"])))
            np.savetxt(os.path.join(OUTD,f"repro_{c}.txt"),np.argwhere(np.triu(A,1)),fmt="%d",header=f"n={n} alpha={a} vcsp_alpha={int(n-o['value'])} config={c}")
print(found)
