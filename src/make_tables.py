"""
make_tables.py
--------------
LaTeX for Tables 1 and 2 of the note, generated from
results/table1_bounds_by_regime.csv and results/table2_runtime_by_decile.csv
(both written by note_numbers.py), so no number is typed by hand.

Outputs: paper/table1.tex, paper/table2.tex
"""
import os
import pandas as pd
from common import RES, HERE

P=os.path.join(HERE,"..","paper")
t1=pd.read_csv(os.path.join(RES,"table1_bounds_by_regime.csv")).set_index("regime").loc[["calm","mid","stress"]]
rows=[f"{r.capitalize()} & {int(x.windows):,} & {x.alpha_median:g} & {int(x.greedy_exact)} & {x.greedy_gap_mean:.2f} & {int(x.greedy_gap_max)} & {int(x.cover_exact)} & {x.cover_gap_mean:.2f} & {int(x.cover_gap_max)} \\\\"
      for r,x in t1.iterrows()]
open(os.path.join(P,"table1.tex"),"w").write(r"""\begin{table}[t]\centering\footnotesize\setlength{\tabcolsep}{4pt}
\caption{The two simple bounds against the exact independence number, all 2,054 windows, by tercile of trailing 60-day realized volatility. ``Exact'' counts windows where the bound equals $\alpha(G)$; gaps are $\alpha(G)$ minus the greedy set and the clique partition minus $\alpha(G)$.}\label{tab:bounds}
\begin{tabular}{lrrrrrrrr}\toprule
 & & & \multicolumn{3}{c}{Greedy set} & \multicolumn{3}{c}{Clique partition}\\\cmidrule(lr){4-6}\cmidrule(lr){7-9}
Regime & Windows & Median $\alpha$ & Exact & Mean gap & Max & Exact & Mean gap & Max\\\midrule
"""+"\n".join(rows)+"\n"+r"""\bottomrule\end{tabular}
\end{table}
""")
t2=pd.read_csv(os.path.join(RES,"table2_runtime_by_decile.csv"))
rows=[f"{int(x.decile)} & {x.density_lo:.4f}--{x.density_hi:.4f} & {x.alpha_median:g} & {x.time_median:.2f} & {x.time_max:.2f} & {int(x.lp_tight)} & {int(x.witness)} \\\\" for _,x in t2.iterrows()]
open(os.path.join(P,"table2.tex"),"w").write(r"""\begin{table}[t]\centering\small
\caption{Exact solves by density decile (about 205 windows each). Times are CP-SAT wall-clock seconds for model~\eqref{eq:model}. ``LP'' counts windows certified by a fractional clique cover and ``Witness'' those where the set found matches the clique partition.}\label{tab:runtime}
\begin{tabular}{rcrrrrr}\toprule
Decile & Density & Median $\alpha$ & Median s & Max s & LP & Witness\\\midrule
"""+"\n".join(rows)+"\n"+r"""\bottomrule\end{tabular}
\end{table}
""")
print("tables written")
