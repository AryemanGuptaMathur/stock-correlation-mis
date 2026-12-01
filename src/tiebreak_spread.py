"""
tiebreak_spread.py
------------------
How much of the constructed lower bound alpha_low is the random tie-break
(handoff next action 9). The greedy is the paper's own function, copied
verbatim from paper/src/09_matching_alpha.py (greedy_mis_full): minimum
residual degree, ties broken uniformly at random. The paper keeps the best of
3 runs (N_MIS_RESTARTS in paper/src/13_crsp_part_a.py).

Window set, fixed in advance: every 10th CRSP window in date order (206
windows) together with every window that has an exact value
(results/exact_combined.csv). For each window, 20 single runs with seeds
SEED+0 .. SEED+19 give the min, max, mean and sd of the greedy set size; the
best of 3 is also recorded for each of the first 18 seeds taken in groups of
three, to show the spread of the reported certificate itself.

Outputs: results/tiebreak_spread.csv, results/tiebreak_spread_summary.json
"""
import os, json, time
import numpy as np, pandas as pd
from multiprocessing import Pool
from common import load_panel, window_graph, PAPER_RES, RES

SEED=20260706; N_SEEDS=20; PROCS=int(os.environ.get("PROCS","4"))

def greedy_mis_full(A, rng):
    """Full greedy independent set by minimum residual degree, random
    tie-breaks. Returns the SIZE (a certified lower bound on alpha)."""
    n = A.shape[0]
    alive = np.ones(n, dtype=bool)
    size = 0
    while alive.any():
        idx = np.where(alive)[0]
        sub = A[np.ix_(idx, idx)]
        d = sub.sum(axis=1)
        cand = idx[d == d.min()]
        v = int(rng.choice(cand))
        size += 1
        alive[v] = False
        alive[A[v] > 0] = False
    return size

_P=None
def _init():
    global _P; _P=load_panel()

def run(r):
    R,Rv,dates=_P; A,_=window_graph(R,Rv,dates,r["date"])
    s=np.array([greedy_mis_full(A,np.random.default_rng(SEED+k)) for k in range(N_SEEDS)])
    b3=s[:18].reshape(6,3).max(1)
    return dict(date=r["date"],n=A.shape[0],density=r["density_t50"],alpha_low_paper=int(r["alpha_low"]),
                alpha_up_paper=int(r["alpha_up"]),alpha_exact=r["alpha_exact"],
                single_min=int(s.min()),single_max=int(s.max()),single_mean=round(float(s.mean()),3),
                single_sd=round(float(s.std(ddof=1)),3),single_range=int(s.max()-s.min()),
                best3_min=int(b3.min()),best3_max=int(b3.max()),best3_range=int(b3.max()-b3.min()))

def main():
    t0=time.time()
    w=pd.read_csv(os.path.join(PAPER_RES,"crsp_part_a_windows.csv"))
    ex=pd.read_csv(os.path.join(RES,"exact_combined.csv"))[["date","alpha_exact"]]
    pick=set(w.date.iloc[::10])|set(ex.date)
    w=w[w.date.isin(pick)].merge(ex,on="date",how="left")
    with Pool(PROCS,initializer=_init) as pool: rows=pool.map(run,w.to_dict(orient="records"),chunksize=4)
    df=pd.DataFrame(rows).sort_values("date"); df.to_csv(os.path.join(RES,"tiebreak_spread.csv"),index=False)
    e=df[df.alpha_exact.notna()]
    out=dict(n_windows=len(df),n_seeds=N_SEEDS,seed0=SEED,
        single_range=dict(median=float(df.single_range.median()),max=int(df.single_range.max()),
                          share_zero=round(float((df.single_range==0).mean()),3)),
        best3_range=dict(median=float(df.best3_range.median()),max=int(df.best3_range.max()),
                         share_zero=round(float((df.best3_range==0).mean()),3)),
        paper_alpha_low_within_single_range=int(((df.alpha_low_paper>=df.single_min)&(df.alpha_low_paper<=df.single_max)).sum()),
        exact_windows=dict(n=int(len(e)),best_single_equals_exact=int((e.single_max==e.alpha_exact).sum()),
                           max_shortfall_best_single=int((e.alpha_exact-e.single_max).max()) if len(e) else None),
        runtime_s=round(time.time()-t0,1))
    json.dump(out,open(os.path.join(RES,"tiebreak_spread_summary.json"),"w"),indent=2); print(json.dumps(out,indent=1))

if __name__=="__main__": main()
