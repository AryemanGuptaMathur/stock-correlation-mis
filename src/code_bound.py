"""
code_bound.py
-------------
Size of N in Proposition 2 for the estimated graphs. A 60-day sample correlation
matrix is the Gram matrix of unit vectors in R^59 and tau = 0.5, so with
delta = sqrt(2) - 1 every vertex is heavy and N is the largest number of unit
vectors in R^59 with pairwise inner products below 1/2. Vectors x/sqrt(59),
x in a binary code of length 59 and minimum distance 15, have inner products
at most (59 - 2*15)/59 = 29/59 < 1/2. The Gilbert-Varshamov bound gives such a
code with at least 2^59 / V(59, 14) words.
Output: results/code_bound.json
"""
import json, os
from math import comb
from common import RES
L, d = 59, 15
V = sum(comb(L, k) for k in range(d))
S = dict(length=L, min_distance=d, max_inner_product=(L - 2 * d) / L, gv_lower_bound=2**L // V)
json.dump(S, open(os.path.join(RES, "code_bound.json"), "w"), indent=2); print(S)
