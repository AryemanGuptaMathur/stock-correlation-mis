"""derived_round2.py: values quoted in the text after the round-2 independent check, computed from
existing result files (no new solves). Output: results/derived_round2.json"""
import os, json, numpy as np, pandas as pd
from common import RES
r=lambda f: pd.read_csv(os.path.join(RES,f))
J={}
k=r("kernel_size.csv"); kr=k[k.kind=="real"]; sh=kr.kernel_n/kr.n
J["kernel_real"]=dict(windows=len(kr),removed_share_median=round(float(1-sh.median()),3),removed_share_min=round(float(1-sh.max()),3),
                      kept_more_than_half=int((sh>0.5).sum()),kept_share_max=round(float(sh.max()),3))
w=r("rewire2.csv").groupby(["date","draw"]).first()
J["rewire2_swap_limit_hit"]=dict(graphs=int((w.swaps_done==-1).sum()),windows=sorted(set(w[w.swaps_done==-1].reset_index().date)))
a=r("ablation2.csv"); f=a[(a["mode"]=="full")&(a.level==1)]
J["ablation_level1"]=dict(runs=len(f),finished=int((f.status=="OPTIMAL").sum()),median_branches_finished=float(f[f.status=="OPTIMAL"].branches.median()),
                          median_seconds_finished=float(f[f.status=="OPTIMAL"].seconds.median()))
b=json.load(open(os.path.join(RES,"benchmark_tables.json")))["sgm"]
J["sgm_ratios"]={f"{x}/vcs":round(b[x]/b["vcs"],2) for x in b if x!="vcs"}
J["sgm_ratios"]["highs/cpsat"]=round(b["highs"]/b["cpsat"],2); J["sgm_ratios"]["kamis/highs"]=round(b["kamis"]/b["highs"],2)
t=r("theta.csv"); J["theta_seconds"]=dict(min=float(t.seconds.min()),median=float(t.seconds.median()),max=float(t.seconds.max()))
x=pd.concat([r("benchmark_null_extra_kamis.csv")]); J["kamis_null_max_seconds"]=float(x.seconds.max())
json.dump(J,open(os.path.join(RES,"derived_round2.json"),"w"),indent=2,default=str); print(json.dumps(J,indent=1,default=str))
