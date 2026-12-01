"""
check_numbers.py
----------------
Every number in the note's LaTeX must come from a results file. This script
collects all numeric values in the results the note cites (JSON summaries and
table CSVs), in the forms they may appear in text (integer, rounded to 0-3
decimals, as a percentage, with thousands separators), then lists every number
in the LaTeX body that matches none of them. Each unmatched number must be
resolved by hand: traced to a file, moved into note_numbers.py, or removed.

Numbers inside citations, labels, references, comments, the preamble and
equations are ignored, as are years 1900-2099 and section/figure numbering.

Output: results/check_numbers.txt (and exit code 1 if anything is unmatched)
"""
import os, re, json, glob, sys
import pandas as pd
from common import RES, HERE, PAPER_RES

PAPER=os.path.join(HERE,"..","paper")
SOURCES=["lp_witnesses_disclosure.json","literature_numbers.json","lp_witnesses_summary.json","lp_witnesses_verify.json","mixing_check_summary.json","degree_predictor_summary.json","vcsp_runs_table.json","factor_sim_by_strength.json","splittance_normalized.json","code_bound.json","factor_matched_summary.json","vcsp_wrong_values/summary.json","rewire10_summary.json","ablation_summary.json","factor_sim_summary.json","controls206_summary.json","odd_holes_summary.json","odd_holes_theta_summary.json","design.json","margin_summary.json","test_cap.json","benchmark_tables.json","benchmark_summary.json","ablation2_summary.json","lp_relax_summary.json","theta_summary.json","theta_vs_lp_summary.json","rfactor_matched_summary.json","kernel_size_summary.json","rewire2_summary.json","null_summary.json","derived_round2.json","round3_summary.json","loading_signs.json","note_numbers.json","sensitivity_summary.json","highs_exact_summary.json","lp_certificate_summary.json",
         "verify_summary.json","test_exact_bruteforce.json","tiebreak_spread_summary.json","deletion_lower_bound_summary.json",
         "one_factor_fit_summary.json","sub30_accounting.json","exact_combined_summary.json","cross_check_summary.json",
         "table1_bounds_by_regime.csv","table2_runtime_by_decile.csv","edge_stability_exact_summary.json","edge_stability_exact.csv",
         "solver_comparison_summary.json","kamis_exact_summary.json","dense_clique_check_summary.json","ablation_linearization_summary.json",
         "PAPER:robust_edge_stability.csv","timing_check_summary.json","timing_nohint_summary.json","matching_ties.json","edge_stability_reps_summary.json","rfactor_fit_summary.json","splittance_summary.json","independent_builder_summary.json","theta_summary.json","ablation2_summary.json","lp_relax_summary.json","theta_summary.json","theta_vs_lp_summary.json","rfactor_matched_summary.json","kernel_size_summary.json","rewire2_summary.json","null_summary.json","derived_round2.json","round3_summary.json","loading_signs.json","benchmark_summary.json","kamis_exact_summary.json","sweep_v1.csv:counts","one_factor_fit.csv:2020-03-18"]

def walk(x,out):
    if isinstance(x,dict): [walk(v,out) for v in x.values()]; [walk(k,out) for k in x.keys()]
    elif isinstance(x,list): [walk(v,out) for v in x]
    elif isinstance(x,(int,float)) and not isinstance(x,bool): out.append(float(x))
    elif isinstance(x,str):
        for m in re.findall(r"-?\d+(?:\.\d+)?",x): out.append(float(m))

def forms(v):
    s=set()
    for d in (0,1,2,3,4):
        r=round(v,d); s.add(f"{r:.{d}f}"); s.add(f"{r:,.{d}f}")
        p=round(v*100,d); s.add(f"{p:.{d}f}")
    if float(v).is_integer(): s.add(str(int(v))); s.add(f"{int(v):,}")
    return s

def allowed():
    vals=[]
    for f in SOURCES:
        if f.startswith("PAPER:"): name,sub,p=f[6:],"",os.path.join(PAPER_RES,f[6:])
        else: name,_,sub=f.partition(":"); p=os.path.join(RES,name)
        if not os.path.exists(p): continue
        if name.endswith(".json"): walk(json.load(open(p)),vals)
        elif sub=="counts":
            d=pd.read_csv(p); vals+= [len(d)]+[float(c) for c in d.status.value_counts()]
        elif sub:
            d=pd.read_csv(p); walk(d[d.date==sub].iloc[0].to_dict(),vals)
        else:
            walk(pd.read_csv(p).to_dict(orient="list"),vals)
    A=set()
    for v in vals: A|=forms(v)
    return A

def body_numbers(tex):
    if "\\begin{abstract}" in tex:                      # main.tex: check only the abstract
        tex=tex[tex.index("\\begin{abstract}"):tex.index("\\end{abstract}")]
    tex=re.sub(r"(?<!\\)%.*","",tex)                                   # comments
    tex=re.sub(r"\\(cite|ref|label|eqref|input|includegraphics|section|paragraph|cmidrule|setlength)\*?(\[[^\]]*\])?\{[^}]*\}","",tex)
    tex=re.sub(r"\$[^$]*\$","",tex); tex=re.sub(r"\\begin\{equation\}.*?\\end\{equation\}","",tex,flags=re.S)
    tex=re.sub(r"\\begin\{tabular\}\{[^}]*\}","",tex)
    out=[]
    for i,line in enumerate(tex.splitlines(),1):
        for m in re.finditer(r"(?<![\w.])\d{1,3}(?:,\d{3})+(?:\.\d+)?|(?<![\w.])\d+(?:\.\d+)?",line):
            n=m.group(0); v=float(n.replace(",",""))
            if 1900<=v<=2099 and "." not in n: continue
            if line[max(0,m.start()-6):m.start()].rstrip("-").isdigit() and line[m.start()-2:m.start()]=="--": continue   # year range 1987--88
            if re.match(r"\s*(January|February|March|April|May|June|July|August|September|October|November|December)",line[m.end():]): continue
            out.append((i,n,line.strip()[:110]))
    return out

def main():
    A=allowed(); rep=[]
    files=[os.path.join(PAPER,"main.tex")]+sorted(glob.glob(os.path.join(PAPER,"sec_*.tex")))+[os.path.join(PAPER,t) for t in ("table2.tex","table3.tex","online_appendix_body.tex") if os.path.exists(os.path.join(PAPER,t))]
    for f in files:
        for i,n,ctx in body_numbers(open(f).read()):
            if n not in A and n.replace(",","") not in A:
                rep.append(f"{os.path.basename(f)}:{i}  {n}   | {ctx}")
    txt="\n".join(rep) if rep else "all numbers matched"
    open(os.path.join(RES,"check_numbers.txt"),"w").write(txt+"\n"); print(txt); print(f"\n{len(rep)} unmatched")
    sys.exit(1 if rep else 0)

if __name__=="__main__": main()
