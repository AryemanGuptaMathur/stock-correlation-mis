"""
verify_lp_witness.py
--------------------
Stand-alone check of the LP certificates in results/lp_witnesses.jsonl.gz.
It uses none of our other code and no optimization solver.

For each certified window it
  1. rebuilds the graph from the return panel with pandas alone: the 60
     trading rows ending on the window's date, the stocks with a return on all
     60 days in ascending PERMNO order (numbered from 0), Pearson correlation
     of daily log returns by DataFrame.corr, an edge when it is at least 0.5;
  2. checks n and the edge count against the witness record;
  3. checks that every weighted set is a clique of the rebuilt graph, that
     every weight is a positive integer, and that every vertex is covered by
     total weight at least D (Python integers, no floating point);
  4. reads the saved maximum independent set from results/sweep_sets.jsonl,
     checks that it is independent in the rebuilt graph, and checks
     |S| = floor(sum of weights / D).
Step 3 proves alpha <= floor(sum Y / D): an independent set meets each clique
at most once, so |S| * D <= sum_v in S sum_{Q containing v} Y_Q <= sum_Q Y_Q.
With step 4 the saved set is maximum.

The denominator must be the documented D = 10^6 (checked before any
arithmetic). The saved set must consist of distinct integer vertex numbers in
range; the record's certified value must equal floor(sum Y / D). The archive
must contain each date that results/lp_certificate.csv reports as LP-certified
exactly once, and no other date. The exit status is 1 if
any window fails. src/test_verify_lp_witness.py holds regression tests.

Usage: python verify_lp_witness.py [path/to/crsp_logret.parquet]
Output: results/lp_witnesses_verify.json
"""
import os, sys, json, gzip
import numpy as np, pandas as pd

HERE=os.path.dirname(os.path.abspath(__file__)); RES=os.path.join(HERE,"..","results")
DENOMINATOR=10**6   # the documented denominator; a witness with any other value is rejected before any arithmetic

def find_panel():
    if len(sys.argv)>1: return sys.argv[1]
    for p in (os.environ.get("ORL_CRSP_DATA",""),os.path.join(HERE,"..","data"),os.path.join(HERE,"..","..","paper","data")):
        f=os.path.join(p,"crsp_logret.parquet")
        if p and os.path.exists(f): return f
    sys.exit("give the path to crsp_logret.parquet (built by build_panel.py)")

def graph(R,date):
    pos=R.index.get_loc(pd.Timestamp(date)); win=R.iloc[pos-59:pos+1]; win=win.loc[:,win.notna().all()]
    win=win[sorted(win.columns)]
    A=(win.corr().to_numpy()>=0.5); np.fill_diagonal(A,False)
    return [set(np.flatnonzero(A[i]).tolist()) for i in range(A.shape[0])]

def check(adj,rec,S):
    n=len(adj); m=sum(len(a) for a in adj)//2; D=rec.get("denominator"); err=[]
    if not (isinstance(D,int) and not isinstance(D,bool) and D==DENOMINATOR): return [f"denominator {D!r} is not {DENOMINATOR}"]
    if n!=rec["n"] or m!=rec["edges"]: err.append(f"graph differs: n {n} vs {rec['n']}, edges {m} vs {rec['edges']}")
    cover=[0]*n; total=0
    for c in rec["cliques"]:
        w,Q=c["weight"],c["vertices"]
        if not (isinstance(w,int) and w>0): err.append("non-positive weight"); continue
        if not all(isinstance(v,int) and not isinstance(v,bool) for v in Q) or any(not (0<=v<n) for v in Q) or len(set(Q))!=len(Q): err.append("bad vertex list"); continue
        if any(Q[b] not in adj[Q[a]] for a in range(len(Q)) for b in range(a+1,len(Q))): err.append(f"not a clique: {Q[:5]}..."); continue
        for v in Q: cover[v]+=w
        total+=w
    short=sum(1 for v in range(n) if cover[v]<D)
    if short: err.append(f"{short} vertices covered by less than D")
    if total!=rec["sum_weights"]: err.append("sum of weights differs from record")
    if not all(isinstance(v,int) and not isinstance(v,bool) for v in S): err.append("saved set has a non-integer vertex"); return err
    if any(not (0<=v<n) for v in S): err.append("saved set has a vertex out of range")
    if len(set(S))!=len(S): err.append("saved set repeats a vertex")
    if any(b in adj[a] for i,a in enumerate(S) for b in S[i+1:] if 0<=a<n): err.append("saved set not independent")
    if rec.get("certified_value")!=total//D: err.append(f"record says {rec.get('certified_value')} but floor(sum/D)={total//D}")
    if len(set(S))!=total//D: err.append(f"|S|={len(set(S))} distinct vertices but floor(sum/D)={total//D}")
    return err

def check_dates(seen,expected):
    """The archive must hold each expected date exactly once and nothing else."""
    err=[]; dup=sorted({d for d in seen if seen.count(d)>1})
    if dup: err.append(f"{len(dup)} dates appear more than once, e.g. {dup[:3]}")
    miss=sorted(set(expected)-set(seen)); extra=sorted(set(seen)-set(expected))
    if miss: err.append(f"{len(miss)} expected dates missing, e.g. {miss[:3]}")
    if extra: err.append(f"{len(extra)} unexpected dates, e.g. {extra[:3]}")
    return err

def expected_dates():
    """Dates reported as LP-certified in results/lp_certificate.csv (column lp_tight)."""
    t=pd.read_csv(os.path.join(RES,"lp_certificate.csv")); return t.loc[t.lp_tight.astype(str)=="True","date"].tolist()

def main():
    R=pd.read_parquet(find_panel())
    sets={}
    with open(os.path.join(RES,"sweep_sets.jsonl")) as fh:
        for line in fh:
            r=json.loads(line); sets[r["date"]]=list(r["vertices"])
    bad={}; k=0; seen=[]
    with gzip.open(os.path.join(RES,"lp_witnesses.jsonl.gz"),"rt") as fh:
        for line in fh:
            rec=json.loads(line); k+=1; seen.append(rec["date"])
            if rec["date"] not in sets: bad[rec["date"]]=["no saved set for this window"]; continue
            e=check(graph(R,rec["date"]),rec,sets[rec["date"]])
            if e: bad[rec["date"]]=e
    exp=expected_dates(); de=check_dates(seen,exp)
    out=dict(windows_checked=k,windows_passed=k-len(bad),windows_expected=len(exp),date_errors=de,failures=bad)
    json.dump(out,open(os.path.join(RES,"lp_witnesses_verify.json"),"w"),indent=2); print(json.dumps(out,indent=1)[:2000])
    if bad or de or k==0: sys.exit(1)

if __name__=="__main__": main()
