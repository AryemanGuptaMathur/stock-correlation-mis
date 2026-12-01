"""
solver_comparison.py
--------------------
Table 3 of the note: the exact methods side by side by density decile, from
results/sweep.csv (CP-SAT), results/kamis_exact.csv (KaMIS branch-and-reduce)
and results/highs_exact.csv (HiGHS), joined on window. Times are each solver's
own wall-clock seconds on one thread (CP-SAT, KaMIS) or HiGHS's default
threads; runs overlapped with other jobs, so times are indicative, and the
solved counts at the stated limit are the primary comparison.

Outputs: results/solver_comparison.csv, results/solver_comparison_summary.json,
         paper/table3.tex
"""
import os, json
import numpy as np, pandas as pd
from common import RES, HERE

def main():
    sw=pd.read_csv(os.path.join(RES,"sweep.csv"))[["date","density","value","seconds"]].rename(columns={"value":"alpha","seconds":"t_cpsat"})
    sample=set(pd.read_csv(os.path.join(RES,"sweep.csv")).sort_values("date").date.iloc[::10])   # KaMIS sample (kamis_exact.py)
    km=pd.read_csv(os.path.join(RES,"kamis_exact.csv")); km=km[km.date.isin(sample)]
    km=km[["date","solved","value","seconds","agree"]].rename(columns={"solved":"k_solved","value":"k_value","seconds":"t_kamis","agree":"k_agree"})
    hp=os.path.join(RES,"highs_exact.csv")
    hs=pd.read_csv(hp)[["date","status_highs","time_highs","agree"]].rename(columns={"time_highs":"t_highs","agree":"h_agree"}) if os.path.exists(hp) else pd.DataFrame(columns=["date"])
    d=sw.merge(km,on="date",how="left").merge(hs,on="date",how="left")
    d["decile"]=pd.qcut(d.density,10,labels=False)+1
    d.to_csv(os.path.join(RES,"solver_comparison.csv"),index=False)
    d=d[d.date.isin(sample)]                              # compare like with like: both solvers on the same 206 windows
    g=d.groupby("decile").agg(density_lo=("density","min"),density_hi=("density","max"),windows=("date","size"),
        cpsat_median=("t_cpsat","median"),cpsat_max=("t_cpsat","max"),
        kamis_run=("k_solved","count"),kamis_solved=("k_solved","sum"),kamis_median=("t_kamis","median"),kamis_max=("t_kamis","max"),
        highs_run=("t_highs","count"),highs_median=("t_highs","median"),highs_max=("t_highs","max")).reset_index()
    both=d[d.k_solved==True]
    out=dict(windows=len(d),kamis_run=int(d.k_solved.notna().sum()),kamis_solved=int((d.k_solved==True).sum()),
             kamis_disagree=int((both.k_agree==False).sum()),
             kamis_faster=int((both.t_kamis<both.t_cpsat).sum()),cpsat_faster=int((both.t_cpsat<both.t_kamis).sum()),
             highs_run=int(d.t_highs.notna().sum()),highs_disagree=int((d.h_agree==False).sum()),
             total_seconds=dict(cpsat=round(float(d.t_cpsat.sum()),1),kamis=round(float(d.t_kamis.sum()),1)))
    g["kamis_over_cpsat_median"]=g.kamis_median/g.cpsat_median
    out["by_decile"]=g.round(4).to_dict(orient="records")
    json.dump(out,open(os.path.join(RES,"solver_comparison_summary.json"),"w"),indent=2,default=str); print(json.dumps(out,indent=1))
    rows=[f"{int(x.decile)} & {x.density_lo:.4f}--{x.density_hi:.4f} & {x.cpsat_median:.2f} & {x.cpsat_max:.2f} & {int(x.kamis_solved)}/{int(x.kamis_run)} & {x.kamis_median:.2f} & {x.kamis_max:.2f} \\\\" for _,x in g.iterrows()]
    open(os.path.join(HERE,"..","paper","table3.tex"),"w").write(r"""\begin{table}[t]\centering\footnotesize\setlength{\tabcolsep}{4pt}
\caption{Exact solvers by density decile: CP-SAT on model~\eqref{eq:model} and the exact branch-and-reduce solver of KaMIS~\cite{lamm2019} on the same fixed sample of every tenth window (decile edges from the full sample), each on one thread with a 600-second limit. Times are wall-clock seconds; ``Solved'' counts windows KaMIS reported as finished.}\label{tab:solvers}
\begin{tabular}{rcrrrrr}\toprule
 & & \multicolumn{2}{c}{CP-SAT (s)} & \multicolumn{3}{c}{KaMIS}\\\cmidrule(lr){3-4}\cmidrule(lr){5-7}
Decile & Density & Median & Max & Solved & Median s & Max s\\\midrule
"""+"\n".join(rows)+"\n"+r"""\bottomrule\end{tabular}
\end{table}
""")
    print(g.round(2).to_string())

if __name__=="__main__": main()
