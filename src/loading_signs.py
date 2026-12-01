"""loading_signs.py: for the 411 windows of rfactor_fit.py, whether the fitted
loadings of components 2..5 take both signs (so the fitted graphs for r >= 2 are
not positive-factor graphs). Output: results/loading_signs.json"""
import os, json, numpy as np, pandas as pd
from common import load_panel, W, RES
from rfactor_fit import loadings
R,Rv,dates=load_panel(); t=pd.read_csv(os.path.join(RES,"results_table.csv")).sort_values("end_date").iloc[::5]
mixed={k:0 for k in range(1,6)}; n=0
for d in t.end_date:
    e=dates.get_loc(pd.Timestamp(d))+1; blk=Rv[e-W:e]; blk=blk[:,~np.isnan(blk).any(axis=0)]; H=loadings(blk,5); n+=1
    for k in range(5): mixed[k+1]+=int((H[:,k]>0).any() and (H[:,k]<0).any())
J=dict(windows=n,windows_with_both_signs_by_component=mixed); json.dump(J,open(os.path.join(RES,"loading_signs.json"),"w"),indent=2); print(J)
