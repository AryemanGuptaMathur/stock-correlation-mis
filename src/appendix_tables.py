"""
appendix_tables.py
------------------
Derived tables for the online appendix, from results already on disk.

  vcsp_runs_table.json      - VCS+ runs by graph kind and configuration:
                              attempted, finished, checked, wrong (ablation.csv;
                              the dropped "none" runs listed separately).
  factor_sim_by_strength.json - simulated factor models split by loading
                              strength and number of factors, with paired
                              population/sample outcomes (factor_sim.csv,
                              factor_matched.csv).
  splittance_normalized.json - splittance over all vertex pairs and over the
                              observed edges (splittance.csv).
"""
import os, json
import pandas as pd
from common import RES

def vcsp():
    x=pd.read_csv(os.path.join(RES,"ablation.csv")); T={}
    for (k,c),g in x.groupby(["kind","config"]):
        if c=="root": continue
        T.setdefault(k,{})[c]=dict(attempted=int(len(g)),finished=int(g.finished.sum()),checked=int(g.correct.notna().sum()),wrong=int((g.correct==False).sum()))
    t=x[x.kind.isin(["real","rw10"])&((x.config=="full")|x.config.str.startswith("minus_"))]
    S=dict(by_kind_config=T,real_rw10_full_and_leave_one_out=dict(runs=int(len(t)),finished=int(t.finished.sum()),correct=int((t.correct==True).sum()),wrong=int((t.correct==False).sum())))
    json.dump(S,open(os.path.join(RES,"vcsp_runs_table.json"),"w"),indent=2)

def fsim():
    x=pd.read_csv(os.path.join(RES,"factor_sim.csv")); f=pd.read_csv(os.path.join(RES,"factor_matched.csv"))
    key=["r","sign","c","rep"]; p=x[x.graph=="population"]; s=x[x.graph=="sample"]
    m=p.merge(s,on=key,suffixes=("_p","_s")).merge(f[key+["density","branches"]].rename(columns={"density":"density_m","branches":"branches_m"}),on=key)
    rows=[]
    for (c,r,sg),g in m.groupby(["c","r","sign"]):
        rows.append(dict(strength=int(c),r=int(r),sign=sg,graphs=int(len(g)),pop_empty=int((g.edges_p==0).sum()),pop_density_median=round(float(g.density_p.median()),3),
            sample_density_median=round(float(g.density_s.median()),3),pop_zero_branch=int((g.branches_p==0).sum()),matched_zero_branch=int((g.branches_m==0).sum()),
            sample_zero_branch=int((g.branches_s==0).sum()),sample_branches_max=int(g.branches_s.max())))
    by_c={int(c):dict(graphs=int(len(g)),pop_empty=int((g.edges_p==0).sum()),pop_density_median=round(float(g.density_p.median()),3),
            sample_density_median=round(float(g.density_s.median()),3),both_zero=int(((g.branches_p==0)&(g.branches_s==0)).sum()),
            pop_zero_sample_positive=int(((g.branches_p==0)&(g.branches_s>0)).sum()),pop_positive=int((g.branches_p>0).sum()),
            matched_positive=int((g.branches_m>0).sum()),sample_branches_median=float(g.branches_s.median()),sample_branches_max=int(g.branches_s.max()))
          for c,g in m.groupby("c")}
    S=dict(levels={1:[0.1,0.5],2:[0.2,0.7],3:[0.4,0.9]},rows=rows,by_strength=by_c,pairs=int(len(m)),
           pop_empty_total=int((m.edges_p==0).sum()),sample_denser=int((m.edges_s>m.edges_p).sum()),
           both_zero=int(((m.branches_p==0)&(m.branches_s==0)).sum()),pop_zero_sample_positive=int(((m.branches_p==0)&(m.branches_s>0)).sum()),
           values_agree_vcsp_vcs=int((x.agree==True).sum()+(f.agree==True).sum()),values_total=int(len(x)+len(f)))
    json.dump(S,open(os.path.join(RES,"factor_sim_by_strength.json"),"w"),indent=2)

def split():
    s=pd.read_csv(os.path.join(RES,"splittance.csv")); a=s.splittance/s.pairs; b=s.splittance/s.edges
    S=dict(windows=int(len(s)),over_pairs=dict(min=round(float(a.min()),4),median=round(float(a.median()),4),max=round(float(a.max()),4)),
           over_edges=dict(min=round(float(b.min()),4),median=round(float(b.median()),3),max=round(float(b.max()),3)))
    json.dump(S,open(os.path.join(RES,"splittance_normalized.json"),"w"),indent=2)

if __name__=="__main__":
    vcsp(); fsim(); split()
    for f in ("vcsp_runs_table.json","factor_sim_by_strength.json","splittance_normalized.json"): print(f,open(os.path.join(RES,f)).read()[:2500])
