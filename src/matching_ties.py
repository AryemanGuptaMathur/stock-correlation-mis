"""
matching_ties.py
----------------
The long paper reports alpha_up = min(n - nu, clique partition), with the
partition from networkx greedy_color on the complement under largest_first and
smallest_last (paper/src/09_matching_alpha.py, clique_cover_upper). In the five
windows where alpha_up equals n - nu, this recomputes that partition to see
whether n - nu is strictly smaller or ties.

Output: results/matching_ties.json
"""
import os, json
import networkx as nx, pandas as pd
from common import load_panel, window_graph, PAPER_RES, RES

w=pd.read_csv(os.path.join(PAPER_RES,"crsp_part_a_windows.csv")); w=w[w.alpha_up==w.n-w.nu]
R,Rv,dates=load_panel(); out=[]
for _,r in w.iterrows():
    A,_=window_graph(R,Rv,dates,r.date); Gc=nx.complement(nx.from_numpy_array(A))
    cover=min(len(set(nx.greedy_color(Gc,strategy=s).values())) for s in ("largest_first","smallest_last"))
    out.append(dict(date=r.date,n_minus_nu=int(r.n-r.nu),partition=cover,tie=bool(cover==r.n-r.nu)))
json.dump(dict(windows=out,all_ties=all(o["tie"] for o in out)),open(os.path.join(RES,"matching_ties.json"),"w"),indent=2); print(out)
