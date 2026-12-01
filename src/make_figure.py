"""
make_figure.py
--------------
Figure 1 of the note: (a) exact alpha over 1985-2025 on a log scale with the
sub-30 runs shaded and a line at 30; (b) the gaps of the two simple bounds,
clique partition minus alpha above zero and greedy set minus alpha below. Reads results/results_table.csv and
results/sub30_accounting.json.

Output: paper/fig1_exact_record.pdf
"""
import os, json
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import RES, HERE

t=pd.read_csv(os.path.join(RES,"results_table.csv"),parse_dates=["end_date"]).sort_values("end_date")
runs=json.load(open(os.path.join(RES,"sub30_accounting.json")))["runs"]
plt.rcParams.update({"font.size":8,"font.family":"serif","axes.spines.top":False,"axes.spines.right":False})
fig,(ax,bx)=plt.subplots(2,1,figsize=(6.3,3.6),sharex=True,gridspec_kw=dict(height_ratios=[2.2,1]))
for r in runs:
    for x in (ax,bx): x.axvspan(pd.Timestamp(r["start"])-pd.Timedelta(days=40),pd.Timestamp(r["end"]),color="0.88",lw=0)
ax.plot(t.end_date,t.exact_alpha,color="black",lw=0.5,label=r"exact $\alpha(G)$")
ax.axhline(30,color="tab:red",lw=0.7,ls="--",label="30")
ax.set_yscale("log"); ax.set_ylabel(r"$\alpha(G)$"); ax.set_yticks([10,20,30,50,100,200,400]); ax.set_yticklabels(["10","20","30","50","100","200","400"])
ax.legend(frameon=False,loc="lower left",ncol=2); ax.text(0.005,0.97,"(a)",transform=ax.transAxes,va="top")
up=t.cliquecover_ub-t.exact_alpha; lo=t.exact_alpha-t.greedy_lb
bx.fill_between(t.end_date,0,up,color="tab:blue",lw=0,alpha=0.7,label="clique partition minus $\\alpha$")
bx.fill_between(t.end_date,0,-lo,color="tab:orange",lw=0,alpha=0.8,label="greedy set minus $\\alpha$")
bx.axhline(0,color="black",lw=0.4); bx.set_ylabel("gap"); bx.legend(frameon=False,loc="upper right",ncol=2,fontsize=7)
bx.text(0.005,0.97,"(b)",transform=bx.transAxes,va="top"); bx.set_xlim(t.end_date.min(),t.end_date.max())
fig.tight_layout(h_pad=0.4); out=os.path.join(HERE,"..","paper","fig1_exact_record.pdf"); fig.savefig(out); print(out)
