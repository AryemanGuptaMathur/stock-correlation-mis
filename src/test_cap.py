"""
test_cap.py
-----------
Exact check of Lemma 2 and Theorem 1 (sec_structure.tex).

Part (a), the grid step: random rectilinear drawings of graphs of maximum
degree 3 (random subgraphs of a grid; a chosen set of grid nodes are the
vertices, maximal chains between them are the edges) are scaled by 12 and each
edge is replaced by points at steps 3,2,2,2,3,3,3,... along its polyline. The
points, joined when their squared distance is at most 9, must give exactly the
intended subdivision, with an even number of new vertices on every edge, and
alpha(U) = alpha(G) + (number of new vertices)/2 on the small instances.

Part (b), the cap step: the same points are mapped to positive rational
3-vectors (inverse stereographic projection, Householder reflection, scaling);
the cutoff graph of the vectors must equal the distance graph exactly, with
positive entries and norms below 1, in exact rational arithmetic.

Part (c), the online appendix: the cutoff fixed at 1/2 by a rational scale rho,
for r = 3 and, with two appended coordinates, r = 5.

Output: results/test_cap.json
"""
import os, json, random
from fractions import Fraction as F
import networkx as nx
from math import isqrt
from common import RES

STEP_FIRST = [3, 2, 2, 2, 3]   # first unit of every edge: 5 steps
STEP_REST = [3, 3, 3, 3]       # every later unit: 4 steps
L, K = 12, 9


def random_drawing(w, h, rng, p_edge=0.55, p_vertex=0.3):
    H = nx.Graph()
    for x in range(w):
        for y in range(h):
            if x + 1 < w and rng.random() < p_edge: H.add_edge((x, y), (x + 1, y))
            if y + 1 < h and rng.random() < p_edge: H.add_edge((x, y), (x, y + 1))
    for v in list(H):                      # maximum degree 3
        while H.degree(v) > 3: H.remove_edge(v, rng.choice(list(H[v])))
    H.remove_nodes_from([v for v in list(H) if H.degree(v) == 0])
    S = {v for v in H if H.degree(v) != 2 or rng.random() < p_vertex}
    while True:                            # chains between vertices, no loops
        chains, seen, fix = [], set(), None
        for s in S:
            for nb in H[s]:
                if frozenset((s, nb)) in seen: continue
                path = [s, nb]
                while path[-1] not in S:
                    nxt = [u for u in H[path[-1]] if u != path[-2]][0]
                    path.append(nxt)
                for a, b in zip(path, path[1:]): seen.add(frozenset((a, b)))
                if path[0] == path[-1]: fix = path[len(path) // 2]
                chains.append(path)
        rest = [e for e in H.edges if frozenset(e) not in seen]
        if rest: fix = rest[0][0]          # a cycle with no vertex on it
        if fix is None: return S, chains
        S.add(fix)


def build_points(S, chains):
    pts, idx, intended = [], {}, set()
    for v in sorted(S):
        idx[v] = len(pts); pts.append((L * v[0], L * v[1]))
    new = 0
    for path in chains:
        steps = STEP_FIRST + STEP_REST * (len(path) - 2)
        ids, d = [idx[path[0]]], 0
        for s in steps[:-1]:
            d += s; u, o = divmod(d, L)
            (x0, y0), (x1, y1) = path[u], path[u + 1]
            pts.append((L * x0 + o * (x1 - x0), L * y0 + o * (y1 - y0))); ids.append(len(pts) - 1)
        ids.append(idx[path[-1]]); new += len(ids) - 2
        assert (len(ids) - 2) % 2 == 0
        intended |= {frozenset(e) for e in zip(ids, ids[1:])}
    return pts, intended, new


def distance_edges(pts, k=K):
    n = len(pts)
    return {frozenset((i, j)) for i in range(n) for j in range(i + 1, n)
            if (pts[i][0] - pts[j][0]) ** 2 + (pts[i][1] - pts[j][1]) ** 2 <= k}


def mis(adj):
    """Exact independence number by branch and reduce (degree <= 1 rule, branch on max degree)."""
    if not adj: return 0
    for v, nb in adj.items():
        if len(nb) <= 1:
            drop = {v} | nb
            return 1 + mis({u: n - drop for u, n in adj.items() if u not in drop})
    v = max(adj, key=lambda u: len(adj[u]))
    without = mis({u: n - {v} for u, n in adj.items() if u != v})
    drop = {v} | adj[v]
    return max(without, 1 + mis({u: n - drop for u, n in adj.items() if u not in drop}))


def alpha(n, edges):
    adj = {i: set() for i in range(n)}
    for e in edges:
        a, b = tuple(e); adj[a].add(b); adj[b].add(a)
    return mis(adj)


# cap step: (0,0,-1) -> v = (2/3,2/3,1/3) by a rational Householder reflection
V = (F(2, 3), F(2, 3), F(1, 3)); U = (F(0) - V[0], F(0) - V[1], F(-1) - V[2]); UU = sum(u * u for u in U)


def cap(pts, k=K):
    cx = sorted(p[0] for p in pts)[len(pts) // 2]; cy = sorted(p[1] for p in pts)[len(pts) // 2]
    q = [(x - cx, y - cy) for x, y in pts]
    D = 1 + max(isqrt(x * x + y * y) + 1 for x, y in q)
    s = F(1, 8 * D * k); out = []
    for x, y in q:
        qx, qy = s * x, s * y; n2 = qx * qx + qy * qy
        z = (2 * qx / (n2 + 1), 2 * qy / (n2 + 1), (n2 - 1) / (n2 + 1))
        c = 2 * sum(a * b for a, b in zip(U, z)) / UU
        out.append(tuple(F(1, 2) * (a - c * u) for a, u in zip(z, U)))
    return out, F(1, 4) * (1 - 2 * s * s * k)


TRIALS = 300


def cap_fixed(pts, tau0, r, k=K):
    """Online appendix: cutoff fixed at tau0, r >= 3 factors, everything rational."""
    from math import ceil, isqrt
    if r > 3:
        mu = min(tau0, 1 - tau0); e = F(1, r * ceil(1 / mu)); t3 = tau0 - (r - 3) * e * e
    else:
        e, t3 = None, tau0
    cx = sorted(p[0] for p in pts)[len(pts) // 2]; cy = sorted(p[1] for p in pts)[len(pts) // 2]
    q = [(x - cx, y - cy) for x, y in pts]
    D = 1 + max(isqrt(x * x + y * y) + 1 for x, y in q)
    M = ceil(1 / (1 - t3)); s = F(1, 8 * D * k * M); x = s * s * D * D
    C = 4 * s * s * k; Cp = 4 * s * s * (k + 1) / (1 + x) ** 2
    a = t3 / (1 - C / 2); b = t3 / (1 - Cp / 2)
    Q = ceil(2 / (t3 * s * s))
    m = isqrt(int(a * Q * Q)); 
    while F(m, Q) ** 2 < a: m += 1
    rho = F(m, Q); assert a <= rho * rho < b < 1
    out = []
    for qx0, qy0 in q:
        qx, qy = s * qx0, s * qy0; n2 = qx * qx + qy * qy
        z = (2 * qx / (n2 + 1), 2 * qy / (n2 + 1), (n2 - 1) / (n2 + 1))
        c = 2 * sum(u * w for u, w in zip(U, z)) / UU
        h = [rho * (w - c * u) for w, u in zip(z, U)]
        out.append(tuple(h + ([e] * (r - 3) if r > 3 else [])))
    return out


def main(seed=1):
    rng = random.Random(seed); dot = lambda a, b: sum(p * q for p, q in zip(a, b))
    grid_ok = grid_n = alpha_ok = alpha_n = cap_ok = cap_n = 0; max_pts = max_bits = 0
    for t in range(TRIALS):
        w, h = rng.randint(2, 9), rng.randint(2, 9)
        S, chains = random_drawing(w, h, rng)
        if not chains: continue
        pts, intended, new = build_points(S, chains)
        grid_n += 1; grid_ok += distance_edges(pts) == intended; max_pts = max(max_pts, len(pts))
        if len(pts) <= 70:
            G = nx.Graph(); G.add_nodes_from(S); G.add_edges_from((p[0], p[-1]) for p in chains)
            a_g = alpha(len(G), {frozenset((list(G).index(a), list(G).index(b))) for a, b in G.edges})
            alpha_n += 1; alpha_ok += alpha(len(pts), intended) == a_g + new // 2
        if t % 3 == 0 and len(pts) <= 400:
            Z, tau = cap(pts); n = len(Z)
            capE = {frozenset((i, j)) for i in range(n) for j in range(i + 1, n) if dot(Z[i], Z[j]) >= tau}
            ok = capE == intended and 0 < tau < 1 and all(a > 0 for z in Z for a in z) and all(dot(z, z) == F(1, 4) for z in Z)
            cap_n += 1; cap_ok += ok
            max_bits = max(max_bits, max(max(a.numerator.bit_length(), a.denominator.bit_length()) for z in Z for a in z))
    fixed_n = fixed_ok = 0; rng2 = random.Random(seed + 1)
    for t in range(40):
        S, chains = random_drawing(rng2.randint(2, 7), rng2.randint(2, 7), rng2)
        if not chains: continue
        pts, intended, _ = build_points(S, chains)
        for r in (3, 5):
            Z = cap_fixed(pts, F(1, 2), r); n = len(Z)
            E = {frozenset((i, j)) for i in range(n) for j in range(i + 1, n) if dot(Z[i], Z[j]) >= F(1, 2)}
            fixed_n += 1; fixed_ok += E == intended and all(a > 0 for z in Z for a in z) and all(dot(z, z) < 1 for z in Z)
    out = dict(drawings=grid_n, grid_graph_identical=grid_ok, alpha_checked=alpha_n, alpha_formula_holds=alpha_ok,
               cap_checked=cap_n, cap_graph_identical=cap_ok, max_points=max_pts, max_bits_per_coordinate=max_bits,
               fixed_cutoff_half_checked=fixed_n, fixed_cutoff_half_identical=fixed_ok)
    json.dump(out, open(os.path.join(RES, "test_cap.json"), "w"), indent=2); print(out)


if __name__ == "__main__": main()
