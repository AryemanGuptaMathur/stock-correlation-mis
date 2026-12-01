"""
common.py
---------
Shared graph construction for the note. Rebuilds one window's graph from the
CRSP return panel (built by build_panel.py), identical to the construction used
in the companion paper, and provides the exact solver and the independence check
used everywhere.

Vertex order is ascending PERMNO (the order of R.columns[ok]), numbered from 0
within each window. Sets are written as these vertex numbers, so no CRSP
identifier is published and anyone with the panel can map them back.
"""
import os
import numpy as np, pandas as pd, networkx as nx

HERE=os.path.dirname(os.path.abspath(__file__))
PAPER=os.path.join(HERE,"..","..","paper")
# The licensed return panel (crsp_logret.parquet, built by build_panel.py) and the
# companion paper's per-window bounds. Set ORL_CRSP_DATA / ORL_COMPANION to override;
# in the public release the companion tables ship in data/companion/.
_rel=os.path.join(HERE,"..","data")
DATA=os.environ.get("ORL_CRSP_DATA", _rel if os.path.exists(os.path.join(_rel,"crsp_logret.parquet")) else os.path.join(PAPER,"data"))
PAPER_RES=os.environ.get("ORL_COMPANION", os.path.join(_rel,"companion") if os.path.isdir(os.path.join(_rel,"companion")) else os.path.join(PAPER,"results"))
RES=os.path.join(HERE,"..","results")
W,TAU,K=60,0.5,30

def load_panel():
    R=pd.read_parquet(os.path.join(DATA,"crsp_logret.parquet"))
    return R,R.values,R.index

def window_graph(R,Rv,dates,end_date):
    """Adjacency (int8, zero diagonal) and PERMNOs for the window ending on end_date."""
    e=dates.get_loc(pd.Timestamp(end_date))+1; blk=Rv[e-W:e]
    ok=~np.isnan(blk).any(axis=0)
    C=np.nan_to_num(np.corrcoef(blk[:,ok],rowvar=False),nan=0.0)
    A=(C>=TAU).astype(np.int8); np.fill_diagonal(A,0)
    return A,np.asarray(R.columns[ok])

def exact_alpha_clique(A):
    """alpha(G) = omega(complement of G), by networkx exact branch-and-bound max clique.
    Returns the maximum independent set as a sorted list of vertex indices."""
    n=A.shape[0]; Ac=1-A; np.fill_diagonal(Ac,0)
    Gc=nx.from_numpy_array(Ac)
    cl,_=nx.max_weight_clique(Gc,weight=None)
    return sorted(cl)

def is_independent(A,S):
    S=np.asarray(S,dtype=int)
    return len(set(S.tolist()))==len(S) and int(A[np.ix_(S,S)].sum())==0
