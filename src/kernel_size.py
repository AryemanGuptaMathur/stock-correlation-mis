"""
kernel_size.py
--------------
Size of the graph left after exhaustive application of standard maximum
independent set reductions (round-2 EIC 3, Devil's Advocate alternative
explanations): isolated vertex, pendant vertex (degree 1), domination
(N[u] subset of N[v] => delete v), and degree-2 folding. Each rule preserves
alpha up to a recorded offset, so alpha(G) = offset + alpha(kernel); this is
checked against the exact value where known. Applied to the 30 control
windows (frontier.csv): real graph, degree-preserving rewiring, and G(n,m),
regenerated with benchmark.py's seeds. Also records, for each rewired graph,
the share of the real graph's edges that rewiring moved (benchmark.py swallows
the swap-limit error on near-complete graphs).

Outputs: results/kernel_size.csv, results/kernel_size_summary.json
"""
import os, json
import numpy as np, pandas as pd
import networkx as nx
from common import load_panel, window_graph, RES
import benchmark as B

def kernelize(A):
    G=nx.from_numpy_array(A); off=0; changed=True; nxt=max(G.nodes)+1 if len(G) else 0
    while changed:
        changed=False
        for v in sorted(G.nodes, key=G.degree):
            if v not in G: continue
            d=G.degree(v)
            if d==0: G.remove_node(v); off+=1; changed=True
            elif d==1: u=next(iter(G[v])); G.remove_nodes_from([v,u]); off+=1; changed=True
            elif d==2:
                a,b=list(G[v])
                if G.has_edge(a,b): G.remove_nodes_from([v,a,b]); off+=1; changed=True   # v simplicial in a triangle
                else:   # fold v,a,b into one new vertex adjacent to N(a)|N(b) minus {v,a,b}
                    nb=(set(G[a])|set(G[b]))-{v,a,b}; G.remove_nodes_from([v,a,b]); G.add_node(nxt); G.add_edges_from((nxt,w) for w in nb); nxt+=1; off+=1; changed=True
        if not changed:   # domination: if N[u] subset of N[v] for adjacent u,v, delete v
            for u in sorted(G.nodes, key=G.degree):
                if u not in G: continue
                Nu=set(G[u])|{u}
                for v in list(G[u]):
                    if G.degree(v)>=G.degree(u) and Nu<=set(G[v])|{v}: G.remove_node(v); changed=True; break
                if changed: break
    return off,G

def main():
    fr=pd.read_csv(os.path.join(RES,"frontier.csv")); R,Rv,dates=load_panel(); rows=[]
    bm=pd.read_csv(os.path.join(RES,"benchmark.csv")); kv=bm[bm.solved].groupby(["kind","date"]).value.first()
    for d in fr.date:
        A,_=window_graph(R,Rv,dates,d); e=dates.get_loc(pd.Timestamp(d)); n=A.shape[0]
        Gs={"real":A,"rewire":B.rewire(A,B.SEED+e),"gnp":B.gnp(n,int(A.sum()//2),np.random.default_rng([B.SEED,e]))}
        moved=float(((A==1)&(Gs["rewire"]==0)).sum()/max(A.sum(),1))
        for k,M in Gs.items():
            off,K=kernelize(M); kn,km=K.number_of_nodes(),K.number_of_edges()
            rows.append(dict(date=d,kind=k,n=n,edges=int(M.sum()//2),density=round(float(M.sum()/(n*(n-1))),6),offset=off,kernel_n=kn,kernel_m=km,
                             alpha_known=kv.get((k,d),np.nan),edges_moved_share=round(moved,4) if k=="rewire" else np.nan))
        print(d,[(r["kind"],r["kernel_n"]) for r in rows[-3:]],flush=True)
    x=pd.DataFrame(rows); x.to_csv(os.path.join(RES,"kernel_size.csv"),index=False)
    S={k:dict(kernel_empty=int((g.kernel_n==0).sum()),kernel_n_median=float(g.kernel_n.median()),kernel_n_max=int(g.kernel_n.max()),
              kernel_share_median=round(float((g.kernel_n/g.n).median()),3)) for k,g in x.groupby("kind")}
    rw=x[x.kind=="rewire"]; S["rewire"]["edges_moved_share_min"]=float(rw.edges_moved_share.min()); S["rewire"]["edges_moved_share_median"]=float(rw.edges_moved_share.median())
    S["rewire"]["low_move_windows"]=rw[rw.edges_moved_share<0.5][["date","density","edges_moved_share"]].values.tolist()
    x["avg_deg"]=2*x.edges/x.n
    for k,g in x.groupby("kind"):
        e=g[g.kernel_n==0]; ne=g[g.kernel_n>0]
        S[k]["max_avg_degree_empty_kernel"]=round(float(e.avg_deg.max()),2) if len(e) else None
        S[k]["min_avg_degree_nonempty_kernel"]=round(float(ne.avg_deg.min()),2) if len(ne) else None
    json.dump(S,open(os.path.join(RES,"kernel_size_summary.json"),"w"),indent=2,default=float); print(json.dumps(S,indent=1,default=float))

if __name__=="__main__": main()
