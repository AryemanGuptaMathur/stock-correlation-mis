"""
verify.py
---------
Independent verification of every reported value (handoff section 6.5), and
the single per-window results table of the note.

Inputs (all read, none trusted):
  results/sweep.csv, results/sweep_sets.jsonl   CP-SAT sweep, sets as vertex numbers
  results/rerun.csv, results/rerun_sets.jsonl   optional later passes; a row
                                                there replaces the sweep row
  results/exact_combined.csv                    max-clique values (57 windows)
  results/cross_check.csv                       CP-SAT values on those 57
  paper/results/crsp_part_a_windows.csv         certificates and regime labels
  paper/results/exact_completion.csv            the long paper's separate run

For each window the graph is rebuilt from the panel and the reported set is
read as vertex numbers (ascending PERMNO order within the window, from 0).
Checks: the set lies in the window's vertex set,
has no internal edge, and has the reported size; the proven bound is at least
the size (it may exceed the clique-partition ceiling, since the two upper
bounds are independent); for OPTIMAL rows value = bound and
alpha_low <= value <= alpha_up; where another exact value exists it must equal
the OPTIMAL value. Any failure is logged and the script exits non-zero.

Outputs: results/verify_log.csv, results/results_table.csv,
         results/verify_summary.json
"""
import os, sys, json
import numpy as np, pandas as pd
from common import load_panel, window_graph, is_independent, PAPER_RES, RES, K

def load_sets(path):
    out={}
    if os.path.exists(path):
        for line in open(path):
            r=json.loads(line); out[r["date"]]=r
    return out

def main():
    w=pd.read_csv(os.path.join(PAPER_RES,"crsp_part_a_windows.csv"))
    sw=pd.read_csv(os.path.join(RES,"sweep.csv")).set_index("date"); sets=load_sets(os.path.join(RES,"sweep_sets.jsonl"))
    rp=os.path.join(RES,"rerun.csv")
    if os.path.exists(rp):
        rr=pd.read_csv(rp).set_index("date"); sw.loc[rr.index,rr.columns.intersection(sw.columns)]=rr[rr.columns.intersection(sw.columns)]
        sw.loc[rr.index,"pass"]="rerun"; sets.update(load_sets(os.path.join(RES,"rerun_sets.jsonl")))
    ex=pd.read_csv(os.path.join(RES,"exact_combined.csv")).set_index("date")
    xc=pd.read_csv(os.path.join(RES,"cross_check.csv")).set_index("date")
    pc=os.path.join(PAPER_RES,"exact_completion.csv")
    other=pd.read_csv(pc).set_index("date") if os.path.exists(pc) else None
    R,Rv,dates=load_panel(); log=[]; table=[]
    for _,r in w.iterrows():
        d=r.date; fails=[]
        if d not in sw.index:
            table.append(dict(end_date=d,status_cpsat="NOT_RUN")); continue
        s=sw.loc[d]; A,perm=window_graph(R,Rv,dates,d)
        st=sets.get(d); members=st["vertices"] if st else None
        if members is None: fails.append("no_set")
        else:
            if any(not 0<=p<len(perm) for p in members): fails.append("set_outside_window")
            else:
                S=members
                if not is_independent(A,S): fails.append("set_not_independent")
                if len(S)!=int(s.value): fails.append("size_mismatch")
        if pd.isna(s.value):
            log.append(dict(date=d,status=s.status,fails="no_solution")); table.append(dict(end_date=d,status_cpsat=s.status)); continue
        v=int(s.value); b=int(s.bound)
        if v<r.alpha_low and s.status=="OPTIMAL": fails.append("optimal_below_constructed")
        if b<v: fails.append("bound_below_value")
        if s.status=="OPTIMAL":
            if v!=b: fails.append("optimal_value_ne_bound")
            if not (r.alpha_low<=v<=r.alpha_up): fails.append("outside_bracket")
        vc=int(ex.loc[d,"alpha_exact"]) if d in ex.index else None
        xv=int(xc.loc[d,"value_cpsat"]) if d in xc.index and xc.loc[d,"status_cpsat"]=="OPTIMAL" else None
        ov=int(other.loc[d,"alpha_exact"]) if other is not None and d in other.index and pd.notna(other.loc[d,"alpha_exact"]) else None
        exact=v if s.status=="OPTIMAL" else (vc if vc is not None else None)
        for name,val in (("clique",vc),("crosscheck",xv),("long_paper_run",ov)):
            if val is not None and exact is not None and val!=exact: fails.append(f"disagree_{name}")
        if vc is not None and s.status!="OPTIMAL" and v>vc: fails.append("feasible_above_exact")
        best_low=max(int(r.alpha_low),v); best_up=min(int(r.alpha_up),b)
        if exact is not None: best_low=best_up=exact
        n_methods=int(s.status=="OPTIMAL")+int(vc is not None)
        log.append(dict(date=d,status=s.status,fails=";".join(fails)))
        table.append(dict(window_id=int(_),end_date=d,sample="crsp",n=len(perm),edges=int(A.sum()//2),
            density=round(float(A.sum()/(len(perm)*(len(perm)-1))),6),regime=r.regime_rvol,
            greedy_lb=int(r.alpha_low),cliquecover_ub=int(r.alpha_up),
            exact_alpha=exact,best_lower=best_low,best_upper=best_up,
            status_cpsat=s.status,value_cpsat=v,bound_cpsat=b,time_cpsat=float(s.seconds),
            status_clique="OPTIMAL" if vc is not None else "not_run",value_clique=vc,
            n_exact_methods=n_methods,witness_certified=bool(exact is not None and exact==int(r.alpha_up)),
            feasible_30="yes" if best_low>=K else ("no" if best_up<K else "unknown"),
            verified=not fails,source_pass=s["pass"] if "pass" in s.index and isinstance(s["pass"],str) else "sweep"))
    lg=pd.DataFrame(log); lg.to_csv(os.path.join(RES,"verify_log.csv"),index=False)
    tb=pd.DataFrame(table); tb.to_csv(os.path.join(RES,"results_table.csv"),index=False)
    ran=tb[tb.status_cpsat!="NOT_RUN"]
    out=dict(n_windows=len(tb),n_run=int(len(ran)),n_failures=int((lg.fails!="").sum()),
        failure_types=lg.loc[lg.fails!="","fails"].value_counts().to_dict(),
        n_exact=int(ran.exact_alpha.notna().sum()),n_exact_two_methods=int((ran.n_exact_methods==2).sum()),
        n_open=int(ran.exact_alpha.isna().sum()),
        feasible_30=ran.feasible_30.value_counts().to_dict(),witness_certified=int(ran.witness_certified.sum()))
    json.dump(out,open(os.path.join(RES,"verify_summary.json"),"w"),indent=2,default=int); print(json.dumps(out,indent=1,default=int))
    if out["n_failures"]: sys.exit(1)

if __name__=="__main__": main()
