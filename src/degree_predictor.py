"""
degree_predictor.py
-------------------
Does a simple degree statistic, computed before solving, predict search effort
within a density band, or does it only separate the ensembles?

Statistic: the coefficient of variation of the degrees (deg_cv, as in
rewire10.py). Effort: the residual graph left by isolated-vertex, degree-one,
degree-two folding and domination reductions (kernel_size.kernelize), and the
branches VCS+ needs with every rule (rewire10.csv).

Graphs: the 206 real sample windows (residual size computed here; branches
from rewire10.csv) and the 2,060 switch-chain graphs of rewire10.csv
(branches only). Within each density quintile of the real windows, the
Spearman correlation of deg_cv with each effort measure is reported, with the
number of graphs. The 30 uniformly random graphs (kernel_size.csv) are used
only to show where they sit on deg_cv.

Outputs: results/degree_predictor.csv, results/degree_predictor_summary.json
"""
import os, json
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from multiprocessing import Pool
from common import load_panel, window_graph, RES
from kernel_size import kernelize
import benchmark as B

_P=None
def _init():
    global _P; _P=load_panel()

def kern(d):
    R,Rv,dates=_P; A,_=window_graph(R,Rv,dates,d); off,K=kernelize(A); return d,K.number_of_nodes()

def degcv(A):
    d=A.sum(1).astype(float); return float(d.std()/d.mean()) if d.mean()>0 else np.nan

def gnp_cv(d):
    R,Rv,dates=_P; A,_=window_graph(R,Rv,dates,d); e=dates.get_loc(pd.Timestamp(d))
    G=B.gnp(A.shape[0],int(A.sum()//2),np.random.default_rng([B.SEED,e])); return d,degcv(G),degcv(A)

def main():
    rw=pd.read_csv(os.path.join(RES,"rewire10.csv")); real=rw[rw.graph=="real"].copy(); ch=rw[rw.graph!="real"].copy()
    fr=pd.read_csv(os.path.join(RES,"frontier.csv")).date.tolist()
    with Pool(int(os.environ.get("PROCS","2")),initializer=_init) as pool:
        kn=dict(pool.map(kern,real.date.tolist(),chunksize=4)); g=pool.map(gnp_cv,fr)
    real["kernel_n"]=real.date.map(kn)
    real["band"]=pd.qcut(real.density.rank(method="first"),5,labels=False)+1
    ch["band"]=ch.date.map(real.set_index("date").band)
    real[["date","density","band","deg_cv","kernel_n","branches"]].to_csv(os.path.join(RES,"degree_predictor.csv"),index=False)
    def sp(a,b):
        r=spearmanr(a,b,nan_policy="omit"); return None if np.isnan(r.statistic) else round(float(r.statistic),3)
    S=dict(real_windows=int(len(real)),chain_graphs=int(len(ch)),bands={})
    for k in range(1,6):
        a=real[real.band==k]; c=ch[ch.band==k]
        S["bands"][k]=dict(density_range=[round(float(a.density.min()),4),round(float(a.density.max()),4)],
            real_n=int(len(a)),real_degcv_median=round(float(a.deg_cv.median()),3),
            real_spearman_degcv_kernel=sp(a.deg_cv,a.kernel_n),real_spearman_degcv_branches=sp(a.deg_cv,a.branches),
            real_spearman_density_kernel=sp(a.density,a.kernel_n),
            chain_n=int(len(c)),chain_spearman_degcv_branches=sp(c.deg_cv,c.branches))
    gg=pd.DataFrame(g,columns=["date","gnp_cv","real_cv"])
    S["gnp_30"]=dict(deg_cv_median=round(float(gg.gnp_cv.median()),3),deg_cv_max=round(float(gg.gnp_cv.max()),3),
                     real_same_dates_deg_cv_median=round(float(gg.real_cv.median()),3),real_same_dates_deg_cv_min=round(float(gg.real_cv.min()),3))
    S["real_all_spearman_degcv_kernel"]=sp(real.deg_cv,real.kernel_n); S["real_all_spearman_density_kernel"]=sp(real.density,real.kernel_n)
    json.dump(S,open(os.path.join(RES,"degree_predictor_summary.json"),"w"),indent=2); print(json.dumps(S,indent=1))

if __name__=="__main__": main()
