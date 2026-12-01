# Maximum independent sets in stock correlation graphs

Code and results for the note *Maximum independent sets in stock correlation graphs: NP-hard for factor models, exact on 41 years of data* (A. Gupta Mathur, 2026).

For each 60-trading-day window of S&P 500 daily returns from 1985 to 2025 (2,054 windows, stepped five days), two stocks are joined when their sample correlation is at least 0.5. The note computes the independence number of every one of these graphs exactly, verifies it several ways, compares five exact solvers, and studies how factor structure affects the problem.

## Paper

**Maximum independent sets in stock correlation graphs: NP-hard for factor models, exact on 41 years of data**\
Aryeman Gupta Mathur, University of Wisconsin–Madison\
Under review at *Operations Research Letters* (2026).

- **Preprint:** arXiv link coming soon (December 2026).
- **Source:** LaTeX source of the note and its online appendix in [`paper/`](paper/).

### Citation

```bibtex
@misc{guptamathur2026mis,
  author = {Gupta Mathur, Aryeman},
  title  = {Maximum independent sets in stock correlation graphs: {NP}-hard for factor models, exact on 41 years of data},
  year   = {2026},
  note   = {Under review at Operations Research Letters}
}
```

## What is here

| Folder | Contents |
|---|---|
| `results/` | Every result the paper reports, as CSV and JSON. Each reported number in the paper's source ends with a `%src:` comment naming the file and key it comes from; settings such as time limits are in `software_versions.json` and `design.json`. |
| `results/sweep_sets.jsonl` | The maximum independent set of every window (all 2,054 proved optimal), as vertex numbers (see below). No CRSP identifiers are included. |
| `results/results_table.csv` | One row per window, keyed by `end_date` (the last day of the 60-day window): size, edges, density, both bounds, the exact value and how it was proved. |
| `src/` | All analysis code. |
| `paper/` | LaTeX source of the note and its online appendix, the figure and the highlights. |
| `data/companion/` | Per-window graph statistics and bounds from the companion manuscript (Gupta Mathur and Mathur, in preparation), which some scripts read. Only graph quantities are included. |

## Data

The returns come from the CRSP US Stock Database (Center for Research in Security Prices, University of Chicago Booth School of Business), accessed through Wharton Research Data Services. CRSP data are licensed and are **not** included here. Nothing in this repository contains returns or prices.

To rebuild the input with your own CRSP access, download from WRDS (Get Data, then CRSP; WRDS support has a how-to, "Downloading the S&P 500 Constituents") the CRSP Version 2 (CIZ) S&P 500 constituent file joined to daily stock data: one row per member stock and trading day while the stock was in the index, 2 January 1985 to 31 December 2025, with at least the columns `PERMNO`, `DlyCalDt` and `DlyRet` (daily total return, delisting returns included). Our extract was downloaded in early September 2026; CRSP revises data occasionally, so a later download may differ slightly. Then run

```
python src/build_panel.py /path/to/extract.csv
```

which writes `data/crsp_logret.parquet` (daily log returns, one column per PERMNO, missing outside index membership). With the same CRSP vintage, this reproduces the panel behind every result exactly (checked against our extract). The `.gitignore` keeps it out of version control.

## Checking results without our code

Every window's independent set is listed in `results/sweep_sets.jsonl` as vertex numbers: number the stocks that have a return on all 60 days of the window from 0 in ascending PERMNO order. The numbers depend on the CRSP vintage, so first check that your window has the same number of stocks as `n` in `results/results_table.csv` and the same edge hash as `results/independent_builder.csv` (`src/independent_builder.py` computes it). With the returns of those stocks over the 60 trading days ending on the window's date, you can confirm that every pairwise Pearson correlation of daily log returns is below 0.5, and compare the set's size with `exact_alpha` in `results/results_table.csv`. For 542 windows an LP certificate proves optimality in exact integer arithmetic. The clique covers are not shipped, because the listed cliques reveal which pairs of stocks cross the cutoff (a median of 38% of a window's edges; `results/lp_witnesses_disclosure.json`). With the panel, `python src/lp_witness_export.py` writes them to `results/lp_witnesses.jsonl.gz` (every clique with positive weight, as vertex numbers, its integer weight and the denominator 10^6). Then `python src/verify_lp_witness.py` checks them without our other code or any solver: it rebuilds each graph with pandas, checks that every listed set is a clique of distinct in-range vertices and that every vertex is covered, and checks that the saved set in `results/sweep_sets.jsonl` has distinct in-range vertices, is independent and is as large as the bound. It accepts only the documented denominator 10^6, requires each date that `results/lp_certificate.csv` reports as LP-certified to appear exactly once, and exits nonzero if any window or date check fails; `python src/test_verify_lp_witness.py` runs its regression tests. Our run passes all 542 (`results/lp_witnesses_verify.json`).

## Setup

Python 3.14 with the packages in `requirements.txt`. The theta computation (`src/theta.py`, `src/theta_rerun.py`) needs cvxpy with SCS in a separate environment, because cvxpy's highspy conflicts with OR-Tools.

The solver benchmark also uses three external codes, built from these commits (see `results/software_versions.json`):

- KaMIS, https://github.com/KarlsruheMIS/KaMIS, commit 2e4b386, with `src/kamis_print_status.patch` so the program reports whether the search finished;
- VCSolver (Akiba and Iwata), https://github.com/wata-orz/vertex_cover, commit e6f6bb2, Java 21;
- PMC, https://github.com/ryanrossi/pmc, commit 06594a0, with `src/pmc_build.patch` for OpenMP on macOS.

Place them under `external/` (`external/KaMIS`, `external/vertex_cover`, `external/pmc`).

## Scripts by section of the paper

Run from `src/`. Long runs append to their CSV and skip finished rows, so they can be stopped and restarted.

| Paper | Script | Output in `results/` |
|---|---|---|
| Sections 2 and 4, exact record | `sweep.py` (CP-SAT on the clique model) | `sweep.csv`, `sweep_sets.jsonl` |
| Sections 2 and 4, verification and certification | `verify.py`, `independent_builder.py`, `highs_exact.py`, `dense_clique_check.py`, `kamis_exact.py`, `lp_certificate.py` | `results_table.csv`, `verify_summary.json`, `*_summary.json` |
| Section 2, solver tests; Section 3, Lemmas 2 and 3 and Theorem 1 | `test_exact_bruteforce.py`, `test_cap.py` | `test_exact_bruteforce.json`, `test_cap.json` |
| Section 4, the record and the simple bounds | `note_numbers.py`, `sub30_accounting.py`, `tiebreak_spread.py`, `make_tables.py`, `make_figure.py` | `note_numbers.json`, `table2_runtime_by_decile.csv`, figure |
| Section 2 and online appendix, linear relaxation | `ablation2.py`, `lp_relax.py` | `ablation2_summary.json`, `lp_relax_summary.json` |
| Section 5, five solvers | `benchmark.py`, `make_table3.py` | `benchmark.csv`, `benchmark_tables.json` |
| Section 5, random-graph controls | `null_extra.py`, `null_summary.py`, `kernel_size.py` | `null_summary.json`, `kernel_size_summary.json` |
| Section 5, uniform graphs with the real degrees (switch chain, 10 per window, all 206 sample windows) | `switch_chain.c` (compile with `cc -O2 -o external/switch_chain src/switch_chain.c`), `rewire10.py` | `rewire10.csv`, `rewire10_summary.json` |
| Section 5, reduction-rule ablation with VCS+ | `ablation.py` | `ablation.csv`, `ablation_summary.json` |
| Section 5, simulated factor models (synthetic, no CRSP data) | `factor_sim.py` | `factor_sim.csv`, `factor_sim_summary.json` |
| Section 5, population graphs matched to the sample graphs' edge counts (synthetic) | `factor_matched.py` | `factor_matched.csv`, `factor_matched_summary.json` |
| Section 5 and appendix, mixing check of the switch chain (longer chains, Havel-Hakimi start) | `mixing_check.py` | `mixing_check.csv`, `mixing_check_summary.json` |
| Appendix, a degree statistic and search effort | `degree_predictor.py` | `degree_predictor.csv`, `degree_predictor_summary.json` |
| Appendix, LP certificate files and their stand-alone check | `lp_witness_export.py`, `verify_lp_witness.py`, `test_verify_lp_witness.py`, `witness_disclosure.py` | `lp_witnesses.jsonl.gz` (generated locally, not shipped), `lp_witnesses_verify.json`, `lp_witnesses_disclosure.json` |
| Appendix tables (VCS+ runs, simulation by strength, normalised splittance) | `appendix_tables.py` | `vcsp_runs_table.json`, `factor_sim_by_strength.json`, `splittance_normalized.json` |
| Section 5 and appendix, small graphs on which VCS+ with reduced rule sets is wrong | `vcsp_repro.py` | `vcsp_wrong_values/` |
| Section 3, size of N in Proposition 2 for the estimated graphs | `code_bound.py` | `code_bound.json` |
| Section 3, induced 5-cycles (graphs not perfect) | `odd_holes.py` | `odd_holes.csv`, `odd_holes_summary.json`, `odd_holes_theta_summary.json` |
| Earlier 206-window rewiring with networkx swaps (kept for the record) | `controls206.py` | `controls206.csv`, `controls206_summary.json` |
| Earlier 30-window rewiring runs (kept for the record) | `rewire2.py` | `rewire2_summary.json` |
| Section 3, factor structure | `margin.py`, `rfactor_matched.py`, `deletion_lower_bound.py`, `splittance.py`, `theta.py`, `theta_rerun.py`, `theta_vs_lp.py` | `margin_summary.json`, `rfactor_matched_summary.json`, `theta_summary.json`, `theta_vs_lp_summary.json`, etc. |
| Section 6, sensitivity | `sensitivity.py`, `second_pass.py`, `edge_stability_reps.py` | `sensitivity_summary.json`, `edge_stability_reps_summary.json` |
| Sections 4–6, third proof, rewiring timings, cutoff and window grids | `round3_runs.py` (VCSolver on all windows and grids; quiet-machine rewiring), `round3_summary.py` | `vcs_all.csv`, `vcs_grid.csv`, `rewire_timing.csv`, `round3_summary.json` |
| All numbers | `derived_round2.py`, `check_numbers.py` | `derived_round2.json`, check report |

Other scripts in `src/` are earlier or supporting analyses whose results are kept for the record.

VCS+ (Stallmann, Ho and Goodrich's extension of VCSolver, MIT licence) is not included: clone https://github.com/mfms-ncsu/VC-BR at commit `bf6f4cd` into `external/vc-br` and run `VCS-plus/build.sh`. Its single-rule and no-reduction modes returned wrong values on some of our graphs, so `ablation.py` only removes rules from the full set and checks every value. Reported upstream as https://github.com/mfms-ncsu/VC-BR/issues/2.

Settings: CP-SAT with one worker and linearization level 2; HiGHS with relative gap zero; one solve at a time for the benchmark. Seeds are listed in `results/software_versions.json`.

## Licence and citation

Code: MIT licence (`LICENSE`). If you use the code or results, please cite the note.
