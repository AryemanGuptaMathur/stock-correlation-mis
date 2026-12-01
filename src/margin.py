"""
margin.py
---------
How close the sample correlations sit to the cutoff, and how low a rank
reproduces each graph exactly.

For every window: the margin min |rho_ij - 0.5| over all pairs, and the number
of pairs within 0.001, 0.005, 0.01 and 0.02 of the cutoff. If every pair is at
least m from the cutoff, any matrix whose off-diagonal entries are within m of
the sample correlations gives the same graph. For every tenth window (206) we
also find the smallest k for which the rank-k eigen-truncation of the sample
correlation matrix, thresholded at 0.5 off the diagonal, gives exactly the
sample graph, and the smallest k whose off-diagonal error is below the margin.

Only counts and ranks are saved; no returns or correlations.
Output: results/margin.csv, results/margin_summary.json
"""
import os, json
import numpy as np, pandas as pd
from common import RES, W, TAU, load_panel

DELTAS = [0.001, 0.005, 0.01, 0.02]


def main():
    R, Rv, dates = load_panel()
    ends = pd.read_csv(os.path.join(RES, "results_table.csv"))["end_date"].tolist()
    rows = []
    for t, end in enumerate(ends):
        e = dates.get_loc(pd.Timestamp(end)) + 1; blk = Rv[e - W:e]
        ok = ~np.isnan(blk).any(axis=0)
        C = np.nan_to_num(np.corrcoef(blk[:, ok], rowvar=False), nan=0.0)
        n = C.shape[0]; iu = np.triu_indices(n, 1); c = C[iu]; gap = np.abs(c - TAU)
        A = c >= TAU
        row = dict(end_date=end, n=n, edges=int(A.sum()), margin=float(gap.min()))
        for d in DELTAS: row[f"pairs_within_{d}"] = int((gap < d).sum())
        if t % 10 == 0:
            lam, Q = np.linalg.eigh(C); order = np.argsort(lam)[::-1]; lam, Q = lam[order], Q[:, order]
            row["rank"] = int((lam > 1e-9 * lam[0]).sum())
            k_graph = k_margin = None
            for k in range(1, row["rank"] + 1):
                Ck = (Q[:, :k] * lam[:k]) @ Q[:, :k].T; ck = Ck[iu]
                if k_graph is None and np.array_equal(ck >= TAU, A): k_graph = k
                if k_margin is None and np.abs(ck - c).max() < row["margin"]: k_margin = k
                if k_graph is not None and k_margin is not None: break
            row["k_exact_graph"] = k_graph; row["k_within_margin"] = k_margin
        rows.append(row)
        if t % 200 == 0: print(t, row, flush=True)
    df = pd.DataFrame(rows); df.to_csv(os.path.join(RES, "margin.csv"), index=False)
    s = df.dropna(subset=["rank"])
    summ = dict(windows=len(df),
                margin_median=float(df.margin.median()), margin_max=float(df.margin.max()),
                margin_max_rounded_up=float(np.ceil(df.margin.max() * 1e4) / 1e4),  # printed as "within 0.0005"
                **{f"median_pairs_within_{d}": float(df[f"pairs_within_{d}"].median()) for d in DELTAS},
                **{f"min_pairs_within_{d}": int(df[f"pairs_within_{d}"].min()) for d in DELTAS},
                sampled=len(s), rank_min=int(s["rank"].min()), rank_max=int(s["rank"].max()),
                k_exact_graph_min=int(s.k_exact_graph.min()), k_exact_graph_median=float(s.k_exact_graph.median()),
                k_exact_graph_max=int(s.k_exact_graph.max()),
                k_exact_graph_eq_rank=int((s.k_exact_graph == s["rank"]).sum()),
                k_within_margin_median=float(s.k_within_margin.median()), k_within_margin_min=int(s.k_within_margin.min()))
    json.dump(summ, open(os.path.join(RES, "margin_summary.json"), "w"), indent=2); print(summ)


if __name__ == "__main__": main()
