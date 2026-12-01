"""
solve_undetermined.py
---------------------
Exact independence numbers for the 14 undetermined CRSP windows, those with
alpha_low < 30 <= alpha_up (handoff section 4.4, next action 2).

For each window: rebuild the graph from the panel and check n and the edge
count against paper/results/crsp_part_a_windows.csv; solve exactly by maximum
clique on the complement (common.exact_alpha_clique, unit-tested against brute
force); check that the returned set is independent in G and that its size lies
inside the certified bracket. A returned set of 30 or more proves feasibility
on its own. A value below 30 relies on the solver's optimality proof.

Outputs: results/undetermined_exact.csv, results/undetermined_witnesses.json
(maximum independent sets as vertex numbers, see common.py), results/undetermined_summary.json
"""
import os, json, time, signal
import numpy as np, pandas as pd
from common import load_panel, window_graph, exact_alpha_clique, is_independent, PAPER_RES, RES, K

ALARM=int(os.environ.get("ALARM","600"))
class TO(Exception): pass
def _h(s,f): raise TO()
signal.signal(signal.SIGALRM,_h)

def main():
    t0=time.time(); R,Rv,dates=load_panel()
    win=pd.read_csv(os.path.join(PAPER_RES,"crsp_part_a_windows.csv"))
    und=win[(win.alpha_low<K)&(win.alpha_up>=K)]
    rows=[]; wit={}
    for _,r in und.iterrows():
        A,perm=window_graph(R,Rv,dates,r.date); n=A.shape[0]; m=int(A.sum()//2)
        ce=n*(n-1)//2-m
        rec=dict(date=r.date,n=n,edges=m,complement_edges=ce,density=round(2*m/(n*(n-1)),6),
                 rebuild_matches=bool(n==r.n and m==r.n_edges_t50),
                 alpha_low=int(r.alpha_low),alpha_up=int(r.alpha_up))
        st=time.time(); signal.alarm(ALARM)
        try:
            S=exact_alpha_clique(A); signal.alarm(0); sec=round(time.time()-st,2)
            ind=is_independent(A,S); a=len(S)
            rec.update(status="exact",alpha_exact=a,seconds=sec,set_independent=ind,
                       in_bracket=bool(r.alpha_low<=a<=r.alpha_up),
                       feasible_30="yes" if a>=K else "no",
                       witness_certified=bool(a==r.alpha_up))
            wit[r.date]=[int(i) for i in S]
        except TO:
            signal.alarm(0)
            rec.update(status="timeout",alpha_exact=np.nan,seconds=float(ALARM),set_independent=None,
                       in_bracket=None,feasible_30="unknown",witness_certified=False)
        rows.append(rec); print(rec,flush=True)
    df=pd.DataFrame(rows)
    df.to_csv(os.path.join(RES,"undetermined_exact.csv"),index=False)
    json.dump(wit,open(os.path.join(RES,"undetermined_witnesses.json"),"w"))
    ex=df[df.status=="exact"]
    out=dict(n_windows=len(df),n_exact=int(len(ex)),n_timeout=int((df.status=="timeout").sum()),alarm_s=ALARM,
             all_rebuilds_match=bool(df.rebuild_matches.all()),all_sets_independent=bool(ex.set_independent.all()),
             bracket_violations=int((~ex.in_bracket.astype(bool)).sum()),
             n_alpha_ge_30=int((ex.alpha_exact>=K).sum()),n_alpha_below_30=int((ex.alpha_exact<K).sum()),
             max_seconds=float(ex.seconds.max()) if len(ex) else None,runtime_s=round(time.time()-t0,1))
    json.dump(out,open(os.path.join(RES,"undetermined_summary.json"),"w"),indent=2)
    print(json.dumps(out,indent=1))

if __name__=="__main__": main()
