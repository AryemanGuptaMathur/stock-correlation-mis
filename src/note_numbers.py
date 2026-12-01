"""
note_numbers.py
---------------
Every headline number of the note, computed from result files and written to
one place. The draft cites results/note_numbers.json by key.

Sources: results/results_table.csv (verify.py), results/sweep.csv,
results/lp_certificate.csv, results/exact_combined.csv, results/cross_check.csv,
results/sub30_accounting.json, results/tiebreak_spread_summary.json,
results/deletion_lower_bound_summary.json, results/one_factor_fit_summary.json,
paper/results/crsp_part_a_windows.csv.

Output: results/note_numbers.json, results/table2_runtime_by_decile.csv,
        results/table1_bounds_by_regime.csv
"""
import os, json
import numpy as np, pandas as pd
from common import RES, PAPER_RES, K

def q(s,ps=(.5,.9,.99)): return {f"q{int(p*100)}":float(s.quantile(p)) for p in ps}

def main():
    t=pd.read_csv(os.path.join(RES,"results_table.csv")); sw=pd.read_csv(os.path.join(RES,"sweep.csv"))
    lp=pd.read_csv(os.path.join(RES,"lp_certificate.csv")); w=pd.read_csv(os.path.join(PAPER_RES,"crsp_part_a_windows.csv"))
    t=t.merge(lp[["end_date" if "end_date" in lp else "date","lp_tight"]].rename(columns={"date":"end_date"}),on="end_date",how="left")
    t["greedy_gap"]=t.exact_alpha-t.greedy_lb; t["cover_gap"]=t.cliquecover_ub-t.exact_alpha; t["cert_gap"]=t.cliquecover_ub-t.greedy_lb
    N={}
    N["windows"]=int(len(t)); N["exact"]=int(t.exact_alpha.notna().sum()); N["verify_failures"]=json.load(open(os.path.join(RES,"verify_summary.json")))["n_failures"]
    N["n_range"]=[int(t.n.min()),int(t.n.median()),int(t.n.max())]
    N["density_range"]=[round(float(t.density.min()),4),round(float(t.density.max()),4)]
    N["alpha_range"]=[int(t.exact_alpha.min()),int(t.exact_alpha.max())]
    N["alpha_min_date"]=t.loc[t.exact_alpha.idxmin(),"end_date"]; N["alpha_max_date"]=t.loc[t.exact_alpha.idxmax(),"end_date"]
    N["sub30"]=dict(below=int((t.exact_alpha<K).sum()),atleast=int((t.exact_alpha>=K).sum()),
                    below_alpha_range=[int(t.loc[t.exact_alpha<K,"exact_alpha"].min()),int(t.loc[t.exact_alpha<K,"exact_alpha"].max())],
                    runs=json.load(open(os.path.join(RES,"sub30_accounting.json")))["runs"])
    N["solve_time"]=dict(median=float(sw.seconds.median()),max=float(sw.seconds.max()),max_date=sw.loc[sw.seconds.idxmax(),"date"],
                         total=round(float(sw.seconds.sum()),1),under_1s=int((sw.seconds<1).sum()),under_10s=int((sw.seconds<10).sum()))
    N["certification"]=dict(witness=int(t.witness_certified.sum()),lp_tight=int(t.lp_tight.sum()),
                            two_exact_methods=int((t.n_exact_methods>=2).sum()),
                            witness_or_lp=int((t.witness_certified|t.lp_tight).sum()))
    N["greedy_gap"]=dict(zero=int((t.greedy_gap==0).sum()),share_zero=round(float((t.greedy_gap==0).mean()),3),
                         mean=round(float(t.greedy_gap.mean()),2),max=int(t.greedy_gap.max()),**q(t.greedy_gap),
                         max_date=t.loc[t.greedy_gap.idxmax(),"end_date"])
    N["cover_gap"]=dict(zero=int((t.cover_gap==0).sum()),share_zero=round(float((t.cover_gap==0).mean()),3),
                        mean=round(float(t.cover_gap.mean()),2),max=int(t.cover_gap.max()),**q(t.cover_gap),
                        max_date=t.loc[t.cover_gap.idxmax(),"end_date"])
    N["cert_gap"]=dict(median=float(t.cert_gap.median()),max=int(t.cert_gap.max()))
    N["share_of_gap_on_upper_side"]=round(float(t.cover_gap.sum()/t.cert_gap.sum()),3)
    m=w.merge(t[["end_date","exact_alpha"]],left_on="date",right_on="end_date"); ex=(m.n-m.nu)-m.exact_alpha
    N["matching"]=dict(n_minus_nu_equals_ceiling=int((m.alpha_up==m.n-m.nu).sum()),excess_over_alpha_min=int(ex.min()),
        excess_over_alpha_median=float(ex.median()),equals_alpha=int((ex==0).sum()))
    for k,f in (("tiebreak","tiebreak_spread_summary.json"),("deletion","deletion_lower_bound_summary.json"),("one_factor","one_factor_fit_summary.json")):
        N[k]=json.load(open(os.path.join(RES,f)))
    N["max_degree"]=dict(median=float(w.max_deg.median()),share_at_least_100=round(float((w.max_deg>=100).mean()),3))
    of=pd.read_csv(os.path.join(RES,"one_factor_fit.csv")).merge(t[["end_date","exact_alpha"]],left_on="date",right_on="end_date")
    of["d"]=of.alpha_fit-of.exact_alpha
    N["one_factor_full"]=dict(windows=int(len(of)),diff_min=int(of.d.min()),diff_median=float(of.d.median()),diff_max=int(of.d.max()),
        ratio_median=round(float((of.alpha_fit/of.exact_alpha).median()),2),fit_more_edges=int((of.edges_fit>of.edges).sum()))
    for k,f in (("dense_clique","dense_clique_check_summary.json"),("lp_cert","lp_certificate_summary.json")):
        pth=os.path.join(RES,f)
        if os.path.exists(pth): N[k]=json.load(open(pth))
    if "lp_cert" in N: N["lp_cert"].pop("not_tight_dates",None)
    ss=json.load(open(os.path.join(RES,"sensitivity_summary.json")))
    N["bootstrap_mc_se_pp"]={d:round(100*float(np.sqrt(v["share_below_30"]*(1-v["share_below_30"])/v["draws"])),1) for d,v in ss["bootstrap"].items()}
    hs=os.path.join(RES,"highs_exact_summary.json")
    if os.path.exists(hs): N["highs"]=json.load(open(hs))
    # Table 2: runtime and certification by density decile
    t["decile"]=pd.qcut(t.density,10,labels=False)+1; s2=sw.rename(columns={"date":"end_date"})[["end_date","seconds"]]
    t=t.merge(s2,on="end_date")
    tb2=t.groupby("decile").agg(density_lo=("density","min"),density_hi=("density","max"),windows=("end_date","size"),
        alpha_median=("exact_alpha","median"),time_median=("seconds","median"),time_max=("seconds","max"),
        lp_tight=("lp_tight","sum"),witness=("witness_certified","sum"),greedy_gap_mean=("greedy_gap","mean"),cover_gap_mean=("cover_gap","mean")).reset_index()
    tb2.round(4).to_csv(os.path.join(RES,"table2_runtime_by_decile.csv"),index=False)
    # Table 1: bounds against exact by volatility regime
    tb1=t.groupby("regime").agg(windows=("end_date","size"),alpha_median=("exact_alpha","median"),
        greedy_exact=("greedy_gap",lambda s:int((s==0).sum())),greedy_gap_mean=("greedy_gap","mean"),greedy_gap_max=("greedy_gap","max"),
        cover_exact=("cover_gap",lambda s:int((s==0).sum())),cover_gap_mean=("cover_gap","mean"),cover_gap_max=("cover_gap","max")).reset_index()
    tb1.round(3).to_csv(os.path.join(RES,"table1_bounds_by_regime.csv"),index=False)
    json.dump(N,open(os.path.join(RES,"note_numbers.json"),"w"),indent=2,default=str); print(json.dumps({k:v for k,v in N.items() if k not in("tiebreak","deletion","one_factor","highs")},indent=1,default=str))
    print(tb1.round(2).to_string()); print(tb2.round(3).to_string())

if __name__=="__main__": main()
