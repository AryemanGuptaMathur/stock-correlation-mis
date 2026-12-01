"""round3_summary.py: numbers quoted in the text from the round-3 runs (round3_runs.py).
Output: results/round3_summary.json"""
import os, json, numpy as np, pandas as pd
from common import RES
r=lambda f: pd.read_csv(os.path.join(RES,f)); J={}
a=r("vcs_all.csv")
J["vcs_all"]=dict(windows=len(a),solved=int(a.solved.sum()),value_equals_exact=int((a.value==a.exact_alpha).sum()),valid=int((a.valid==True).sum()),
                  median_s=round(float(a.seconds.median()),2),max_s=round(float(a.seconds.max()),1),max_s_exact=float(a.seconds.max()),max_s_under=int(np.ceil(a.seconds.max())),total_min=round(float(a.seconds.sum()/60),1))
g=r("vcs_grid.csv"); s=r("sensitivity.csv"); s=s[s.kind!="bootstrap"].copy(); s["param"]=s.param.astype(float); g["param"]=g.param.astype(float)
m=g.merge(s,on=["kind","param","date"],suffixes=("_v","_c")); opt=m[m.status=="OPTIMAL"]; no=m[m.status!="OPTIMAL"]
J["vcs_grid"]=dict(graphs=len(g),solved=int(g.solved.sum()),invalid=int((g.valid==False).sum()),cpsat_30s_optimal=len(opt),agree_with_cpsat=int((opt.value==opt.alpha).sum()),
    cpsat_30s_not_optimal=len(no),vcs_inside_cpsat_bracket=int(((no.value>=no.lower)&(no.value<=no.upper)).sum()),
    by_setting={f"{k}={p:g}":dict(windows=int(len(h)),below_30=int((h.value<30).sum()),median_s=round(float(h.seconds.median()),2),max_s=round(float(h.seconds.max()),1)) for (k,p),h in g.groupby(["kind","param"])},
    cpsat_30s_not_optimal_by_setting={f"{k}={p:g}":int((h.status!="OPTIMAL").sum()) for (k,p),h in m.groupby(["kind","param"])},
    max_s_exact=float(g.seconds.max()),max_s_under=int(np.ceil(g.seconds.max())),
    max_s_excluding_tau040=round(float(g[~((g.kind=="tau")&(g.param==0.40))].seconds.max()),1))
t=r("rewire_timing.csv"); t["kind"]=np.where(t.graph=="real","real","rewired")
real=t[t.graph=="real"].set_index(["date","solver"]); rw=t[t.graph!="real"].copy()
rw["real_s"]=[real.loc[(d,x),"seconds"] for d,x in zip(rw.date,rw.solver)]; rw["real_k"]=[real.loc[(d,x),"kernel_n"] for d,x in zip(rw.date,rw.solver)]
v=rw[rw.solver=="vcs"]; c=rw[rw.solver=="cpsat"]
J["rewire_timing"]=dict(windows=int(t.date.nunique()),rewired_graphs=int(len(v)),all_solved=bool(t.solved.all()),invalid=int((t.valid==False).sum()),
    values_disagree=int((t[t.solved].groupby(["date","graph"]).value.nunique()>1).sum()),
    vcs_rewired_max_s=round(float(v.seconds.max()),2),vcs_real_max_s=round(float(real.xs("vcs",level=1).seconds.max()),2),
    cpsat_rewired_median_s=round(float(c.seconds.median()),2),cpsat_rewired_max_s=round(float(c.seconds.max()),1),cpsat_real_max_s=round(float(real.xs("cpsat",level=1).seconds.max()),1),cpsat_real_max_s_under=int(np.ceil(real.xs("cpsat",level=1).seconds.max())),
    cpsat_rewired_over_10x_real=int((c.seconds>10*c.real_s).sum()),cpsat_rewired_over_10x_real_windows=int(c[c.seconds>10*c.real_s].date.nunique()),
    rewired_kernel_empty=int((v.kernel_n==0).sum()),rewired_kernel_larger_than_real=int((v.kernel_n>v.real_k).sum()),
    rewired_kernel_larger_vcs_max_s=round(float(v[v.kernel_n>v.real_k].seconds.max()),2))
bm=r("benchmark.csv"); u=bm[(bm.kind=="real")&(bm.solver=="pmc")&(~bm.solved)]
J["pmc_unsolved_densities"]=sorted(round(float(x),3) for x in u.density)
json.dump(J,open(os.path.join(RES,"round3_summary.json"),"w"),indent=2); print(json.dumps(J,indent=1))
