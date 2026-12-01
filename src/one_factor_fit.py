"""
one_factor_fit.py
-----------------
The fitted one-factor graph and alpha_fit for every CRSP window (handoff next
action 7, plan Appendix C.4).

Fit. Standardize the 60 x n block of log returns, take the first principal
component score, and set h_i = corr(r_i, score), with the global sign chosen
so that most h_i are positive. The fitted graph joins i != j when
h_i h_j >= tau.

Signed loadings. If h_i > 0 > h_j the product is negative, so positive and
negative vertices are never adjacent; two negative vertices are adjacent when
|h_i||h_j| >= tau; a zero loading is isolated. The fitted graph is therefore the
disjoint union of a threshold graph on P = {h > 0} (weights log h) and a
threshold graph on N = {h < 0} (weights log |h|), plus isolated vertices.
It is not itself a threshold graph when both parts have an edge (that gives an
induced 2K2), but its independence number is exact:
    alpha_fit = prop1(h_P) + prop1(|h_N|) + |Z|,
with prop1 the formula of Proposition 1 (iii). As an internal check the
minimum-degree greedy is run on the fitted graph; it is optimal on each
threshold component by Lemma 1, hence on their disjoint union, so it must
return alpha_fit in every window.

Per window: count and share of non-positive loadings (flag above 1% of n),
alpha_fit, the greedy check, edge counts and the edge Jaccard index between the
estimated graph and the fitted graph, and the certified bracket (and the exact
value where known) for comparison.

Outputs: results/one_factor_fit.csv, results/one_factor_fit_summary.json
"""
import os, json, time
import numpy as np, pandas as pd
from multiprocessing import Pool
from common import load_panel, W, TAU, PAPER_RES, RES
from threshold_deletion import min_degree_greedy

PROCS=int(os.environ.get("PROCS","4"))

def prop1(h,tau=TAU):
    """alpha of the threshold graph on loadings h > 0 with edge iff h_i h_j >= tau (Proposition 1)."""
    h=np.asarray(h,float)
    if len(h)==0: return 0
    light=h<np.sqrt(tau); L=int(light.sum()); hstar=h[light].max() if L else 0.0
    heavy=h[~light]
    return L+1 if (len(heavy) and (heavy*hstar<tau).any()) else L

def fit_loadings(blk):
    Z=(blk-blk.mean(0))/blk.std(0,ddof=1)
    U,S,Vt=np.linalg.svd(Z,full_matrices=False); score=Z@Vt[0]
    sc=(score-score.mean())/score.std(ddof=1)
    h=(Z*sc[:,None]).sum(0)/(len(sc)-1)
    if (h>0).sum()<(h<0).sum(): h=-h
    return np.clip(h,-1.0,1.0)

def fitted_adj(h,tau=TAU):
    F=(np.outer(h,h)>=tau).astype(np.int8); np.fill_diagonal(F,0); return F

def alpha_fit(h,tau=TAU):
    return prop1(h[h>0],tau)+prop1(-h[h<0],tau)+int((h==0).sum())

_P=None
def _init():
    global _P; _P=load_panel()

def run(r):
    R,Rv,dates=_P
    e=dates.get_loc(pd.Timestamp(r["date"]))+1; blk=Rv[e-W:e]; ok=~np.isnan(blk).any(axis=0); blk=blk[:,ok]
    C=np.nan_to_num(np.corrcoef(blk,rowvar=False),nan=0.0)
    A=(C>=TAU).astype(np.int8); np.fill_diagonal(A,0); n=A.shape[0]
    h=fit_loadings(blk); F=fitted_adj(h); af=alpha_fit(h); g=len(min_degree_greedy(F))
    iu=np.triu_indices(n,1); a=A[iu].astype(bool); f=F[iu].astype(bool)
    union=int((a|f).sum())
    return dict(date=r["date"],n=n,nonpos=int((h<=0).sum()),nonpos_share=round(float((h<=0).mean()),4),
                flag_nonpos_1pct=bool((h<=0).mean()>0.01),neg_part_edges=int(F[np.ix_(h<0,h<0)].sum()//2),
                alpha_fit=af,greedy_on_fit=g,greedy_check=bool(g==af),
                edges=int(a.sum()),edges_fit=int(f.sum()),jaccard=round(float((a&f).sum()/union),4) if union else 1.0,
                alpha_low=int(r["alpha_low"]),alpha_up=int(r["alpha_up"]),alpha_exact=r["alpha_exact"],
                fit_in_bracket=bool(r["alpha_low"]<=af<=r["alpha_up"]))

def main():
    t0=time.time()
    w=pd.read_csv(os.path.join(PAPER_RES,"crsp_part_a_windows.csv"))[["date","alpha_low","alpha_up"]]
    ex=pd.read_csv(os.path.join(RES,"exact_combined.csv"))[["date","alpha_exact"]]
    w=w.merge(ex,on="date",how="left")
    with Pool(PROCS,initializer=_init) as pool: rows=pool.map(run,w.to_dict(orient="records"),chunksize=8)
    df=pd.DataFrame(rows).sort_values("date"); df.to_csv(os.path.join(RES,"one_factor_fit.csv"),index=False)
    e=df[df.alpha_exact.notna()].copy(); e["diff"]=e.alpha_fit-e.alpha_exact
    mid=(df.alpha_low+df.alpha_up)/2; rel=(df.alpha_fit-mid)/mid
    out=dict(n_windows=len(df),greedy_check_failures=int((~df.greedy_check).sum()),
        nonpos=dict(median=float(df.nonpos.median()),max=int(df.nonpos.max()),windows_over_1pct=int(df.flag_nonpos_1pct.sum()),
                    windows_with_negative_part_edges=int((df.neg_part_edges>0).sum())),
        jaccard=dict(min=float(df.jaccard.min()),median=float(df.jaccard.median()),max=float(df.jaccard.max())),
        fit_in_bracket=int(df.fit_in_bracket.sum()),fit_above_ceiling=int((df.alpha_fit>df.alpha_up).sum()),
        fit_below_constructed=int((df.alpha_fit<df.alpha_low).sum()),
        rel_dev_from_bracket_midpoint=dict(median=round(float(rel.median()),3),q10=round(float(rel.quantile(.1)),3),q90=round(float(rel.quantile(.9)),3)),
        exact_windows=dict(n=int(len(e)),diff_min=int(e["diff"].min()),diff_median=float(e["diff"].median()),diff_max=int(e["diff"].max()),
                           abs_diff_median=float(e["diff"].abs().median())),
        runtime_s=round(time.time()-t0,1))
    json.dump(out,open(os.path.join(RES,"one_factor_fit_summary.json"),"w"),indent=2); print(json.dumps(out,indent=1))

if __name__=="__main__": main()
