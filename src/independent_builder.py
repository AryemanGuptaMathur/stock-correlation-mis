"""
independent_builder.py
----------------------
A second graph builder written without common.window_graph (Referee 2, item 3).
It re-derives each window from the panel with pandas: the window is the 60
trading rows ending on the end date, the vertex set is the columns with no
missing value in those rows, and correlations come from DataFrame.corr
(pandas' own pairwise Pearson routine), thresholded at 0.5. Edge sets are
compared with common.window_graph by SHA-256 hash of the sorted PERMNO pairs.
Pairs whose two correlation estimates straddle 0.5, or lie within 1e-9 of it,
are counted, since they are the only place two correct builders can differ.

Outputs: results/independent_builder.csv, results/independent_builder_summary.json
"""
import os, json, hashlib
import numpy as np, pandas as pd
from common import load_panel, window_graph, RES

def edge_hash(perm,A):
    I,J=np.nonzero(np.triu(A,1)); pairs=sorted(zip(perm[I].tolist(),perm[J].tolist()))
    return hashlib.sha256(repr(pairs).encode()).hexdigest()

def main():
    R,Rv,dates=load_panel(); t=pd.read_csv(os.path.join(RES,"results_table.csv")); rows=[]
    for d in t.end_date:
        A,perm=window_graph(R,Rv,dates,d)
        pos=R.index.get_loc(pd.Timestamp(d)); win=R.iloc[pos-59:pos+1]; win=win.loc[:,win.notna().all()]
        C2=win.corr().to_numpy(); B=(C2>=0.5).astype(np.int8); np.fill_diagonal(B,0); perm2=win.columns.to_numpy()
        C1=np.corrcoef(Rv[pos-59:pos+1][:,~np.isnan(Rv[pos-59:pos+1]).any(axis=0)],rowvar=False)
        iu=np.triu_indices(len(perm2),1)
        near=int((np.abs(C2[iu]-0.5)<1e-9).sum()) if len(perm2)==len(perm) else -1
        straddle=int(((C1[iu]>=0.5)!=(C2[iu]>=0.5)).sum()) if len(perm2)==len(perm) else -1
        h1,h2=edge_hash(perm,A),edge_hash(perm2,B)
        rows.append(dict(date=d,n1=len(perm),n2=len(perm2),same_vertices=bool(len(perm)==len(perm2) and (perm==perm2).all()),
                         same_edges=bool(h1==h2),hash=h1[:16],near_threshold_pairs=near,straddling_pairs=straddle))
    df=pd.DataFrame(rows); df.to_csv(os.path.join(RES,"independent_builder.csv"),index=False)
    S=dict(windows=len(df),same_vertices=int(df.same_vertices.sum()),same_edges=int(df.same_edges.sum()),
           windows_with_near_threshold_pairs=int((df.near_threshold_pairs>0).sum()),straddling_pairs_total=int(df.straddling_pairs.sum()),
           differing=df.loc[~df.same_edges,"date"].tolist()[:20])
    json.dump(S,open(os.path.join(RES,"independent_builder_summary.json"),"w"),indent=2); print(json.dumps(S,indent=1))

if __name__=="__main__": main()
