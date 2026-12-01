"""
witness_disclosure.py
---------------------
How much of each graph a reader can recover from results/lp_witnesses.jsonl.gz
alone: the distinct edges implied by expanding every listed clique, as a share
of the window's edges. For the CRSP licence question before public release.
Output: results/lp_witnesses_disclosure.json
"""
import os, json, gzip
import numpy as np
RES=os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","results")
rows=[]
with gzip.open(os.path.join(RES,"lp_witnesses.jsonl.gz"),"rt") as fh:
    for line in fh:
        r=json.loads(line); E=set()
        for c in r["cliques"]:
            Q=c["vertices"]; E.update((Q[a],Q[b]) for a in range(len(Q)) for b in range(a+1,len(Q)))
        rows.append((r["date"],len(E),r["edges"]))
sh=np.array([e/m if m else 0.0 for _,e,m in rows]); i=int(sh.argmax())
S=dict(windows=len(rows),edge_share_median=round(float(np.median(sh)),3),edge_share_max=round(float(sh.max()),3),
       max_window=dict(date=rows[i][0],edges_recovered=rows[i][1],edges=rows[i][2]),
       edges_recovered_total=int(sum(e for _,e,_ in rows)),edges_total=int(sum(m for _,_,m in rows)))
json.dump(S,open(os.path.join(RES,"lp_witnesses_disclosure.json"),"w"),indent=2); print(json.dumps(S,indent=1))
