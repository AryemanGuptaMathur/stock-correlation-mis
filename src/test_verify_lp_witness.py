"""
test_verify_lp_witness.py
-------------------------
Regression tests for verify_lp_witness.check on hand-made graphs (no data needed).
The triangle case is the bug found in review: a repeated vertex [0, 0] with a
valid clique-cover bound of two must not certify alpha = 2 (the true value is 1).
Run: python test_verify_lp_witness.py   (exit status 1 on any failure)
"""
import sys
from verify_lp_witness import check, check_dates

D=10**6
def rec(n,edges,cliques):
    tot=sum(w for w,_ in cliques)
    return dict(n=n,edges=edges,denominator=D,sum_weights=tot,certified_value=tot//D,cliques=[dict(weight=w,vertices=q) for w,q in cliques])

tri=[{1,2},{0,2},{0,1}]
cases=[
 ("triangle, valid certificate of 1, set [0]", tri, rec(3,3,[(D,[0,1,2])]), [0], True),
 ("triangle, bound 2 from singletons, set [0,0]", tri, rec(3,3,[(D,[0,1]),(D,[2])]), [0,0], False),
 ("triangle, bound 2, set [0,1] not independent", tri, rec(3,3,[(D,[0,1]),(D,[2])]), [0,1], False),
 ("triangle, set with out-of-range vertex", tri, rec(3,3,[(D,[0,1,2])]), [5], False),
 ("triangle, non-integer vertex", tri, rec(3,3,[(D,[0,1,2])]), ["0"], False),
 ("path 0-1-2, valid cover {0,1},{2}, set [0,2]", [{1},{0,2},{1}], rec(3,2,[(D,[0,1]),(D,[2])]), [0,2], True),
 ("path, weight too small", [{1},{0,2},{1}], rec(3,2,[(D-1,[0,1]),(D,[2])]), [0,2], False),
 ("path, non-clique {0,2}", [{1},{0,2},{1}], rec(3,2,[(D,[0,2]),(D,[1])]), [0,2], False),
 ("record overstates the certified value", tri, dict(rec(3,3,[(D,[0,1,2])]),certified_value=2), [0], False),
 # review 2026-11-29: one vertex, empty cover, denominator -1 claimed alpha = 0 (true alpha = 1)
 ("one vertex, empty cover, denominator -1, empty set", [set()], dict(n=1,edges=0,denominator=-1,sum_weights=0,certified_value=0,cliques=[]), [], False),
 ("one vertex, denominator 1 (not the documented 10^6)", [set()], dict(n=1,edges=0,denominator=1,sum_weights=1,certified_value=1,cliques=[dict(weight=1,vertices=[0])]), [0], False),
 ("one vertex, denominator given as a float", [set()], dict(n=1,edges=0,denominator=1e6,sum_weights=D,certified_value=1,cliques=[dict(weight=D,vertices=[0])]), [0], False),
 ("one vertex, valid certificate", [set()], rec(1,0,[(D,[0])]), [0], True),
]
fail=0
for name,adj,r,S,ok in cases:
    e=check(adj,r,S); passed=(not e)==ok
    print(("ok  " if passed else "FAIL"),name,e); fail+=not passed
for name,seen,exp,ok in [("dates: exact match",["a","b"],["a","b"],True),("dates: one missing",["a"],["a","b"],False),
                         ("dates: duplicated",["a","a","b"],["a","b"],False),("dates: unexpected extra",["a","b","c"],["a","b"],False)]:
    e=check_dates(seen,exp); passed=(not e)==ok
    print(("ok  " if passed else "FAIL"),name,e); fail+=not passed
sys.exit(1 if fail else 0)
