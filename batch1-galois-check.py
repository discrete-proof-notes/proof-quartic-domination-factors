"""Offline check of the alternating quartic classification and the affine example.

Run with Python 3.10+ and NetworkX. No computer algebra package or download is used.
Coefficients throughout are in ascending order.
"""
from array import array
from collections import Counter
from functools import cache
from itertools import product
from math import isqrt

import networkx as nx


def closed_masks(graph):
    return [sum(1 << u for u in {v, *graph.neighbors(v)}) for v in range(len(graph))]


def domination(masks):
    n = len(masks)
    size = 1 << n
    covered = array("I", [0]) * size if n > 15 else [0] * size
    counts = [0] * (n + 1)
    for s in range(1, size):
        bit = s & -s
        covered[s] = covered[s ^ bit] | masks[bit.bit_length() - 1]
        if covered[s] == size - 1:
            counts[s.bit_count()] += 1
    return tuple(counts)


def value(poly, x):
    result = 0
    for a in reversed(poly):
        result = result * x + a
    return result


@cache
def divisors(n):
    assert n != 0
    values = set()
    for k in range(1, isqrt(abs(n)) + 1):
        if n % k == 0:
            values.update((k, -k, n // k, -n // k))
    return tuple(sorted(values))


def quotient(poly, monic):
    remainder = list(poly)
    q = [0] * (len(poly) - len(monic) + 1)
    for i in range(len(q) - 1, -1, -1):
        q[i] = remainder[i + len(monic) - 1]
        for j, a in enumerate(monic):
            remainder[i + j] -= q[i] * a
    return tuple(q) if not any(remainder) else None


def strip_linear(poly):
    while len(poly) > 1 and poly[0] == 0:
        poly = poly[1:]
    for t in divisors(poly[0]):
        while len(poly) > 1 and value(poly, t) == 0:
            poly = quotient(poly, (-t, 1))
    return poly


def possible_cofactors(h):
    k = len(h) - 5
    if k == 0:
        yield (1,)
    if k == 2:
        for c, positive in product(divisors(h[0]), divisors(value(h, 1))):
            yield (c, positive - 1 - c, 1)
    if k == 3:
        values = (divisors(h[0]), divisors(value(h, 1)), divisors(value(h, -1)))
        for c, positive, negative in product(*values):
            if (positive + negative) % 2 == 0:
                a = (positive + negative) // 2 - c
                b = positive - 1 - c - a
                yield (c, b, a, 1)
    # Degree one is impossible after stripping all rational roots.
    assert k <= 3


def alternates(quartic):
    d, c, b, a, leading = quartic
    assert leading == 1
    u, v, w = -b, a*c - 4*d, 4*b*d - a*a*d - c*c
    disc = u*u*v*v - 4*v**3 - 4*u**3*w - 27*w*w + 18*u*v*w
    if disc <= 0 or isqrt(disc)**2 != disc or w == 0:
        return False
    resolvent = (w, v, u, 1)
    return all(value(resolvent, t) != 0 for t in divisors(w))


@cache
def alternating_factors(poly):
    h = strip_linear(poly)
    hits = set()
    for cofactor in possible_cofactors(h):
        f = quotient(h, cofactor)
        if f and alternates(f):
            hits.add(f)
    return frozenset(hits)


def as_graph(masks):
    g = nx.empty_graph(len(masks))
    for i, mask in enumerate(masks):
        g.add_edges_from((i, j) for j in range(i) if mask & (1 << j))
    return g


def small_census():
    atlas = [g for g in nx.graph_atlas_g()[1:] if nx.is_connected(g)]
    counts = Counter(len(g) for g in atlas)
    assert [counts[n] for n in range(1, 8)] == [1, 1, 2, 6, 21, 112, 853]
    small_polynomials = {domination(closed_masks(g)) for g in atlas}
    assert len(small_polynomials) == 362
    assert all(not alternating_factors(p) for p in small_polynomials)
    print("Orders 1 through 7:", len(atlas), "connected classes; no A4 quartic.")

    matching = nx.complete_bipartite_graph(4, 4)
    matching.add_edges_from([(4, 6), (5, 7)])
    path = matching.copy()
    path.add_edge(4, 7)
    witnesses = {18: matching, 19: path}
    f = (10, 16, 14, 6, 1)
    d = (0, 0, 20, 52, 70, 56, 28, 8, 1)
    assert quotient(d, f) == (0, 0, 2, 2, 1)
    for witness in witnesses.values():
        assert domination(closed_masks(witness)) == d
        assert alternating_factors(d) == {f}

    # Deleting a leaf of a spanning tree leaves a connected graph on seven vertices.
    # Thus adding a vertex with every nonempty neighborhood covers all connected graphs on eight.
    extensions = 0
    edge_count = Counter()
    for g in atlas:
        if len(g) != 7:
            continue
        original = closed_masks(g)
        for neighbors in range(1, 128):
            masks = [m | (128 if neighbors & (1 << i) else 0)
                     for i, m in enumerate(original)]
            masks.append(128 | neighbors)
            extensions += 1
            poly = domination(masks)
            if alternating_factors(poly):
                assert poly == d
                graph = as_graph(masks)
                edges = graph.number_of_edges()
                assert edges in witnesses and nx.is_isomorphic(graph, witnesses[edges])
                edge_count[edges] += 1
    assert extensions == 108331 and set(edge_count) == {18, 19}
    print("Order 8:", extensions, "one-vertex extensions; two isomorphism classes.")
    print("Successful extension records by edge count:", dict(sorted(edge_count.items())))


def affine_seed():
    # Published 21-vertex witness at -4, from trureturing issue 25239.
    edges = [(0,5),(0,6),(0,7),(0,13),(1,3),(1,4),(1,5),(1,6),
             (2,3),(2,4),(3,13),(4,13),(5,6),(7,8),(7,9),(7,10),
             (7,11),(7,12),(13,14),(13,15),(13,16),(16,17),(16,19),
             (17,18),(19,20)]
    seed = nx.empty_graph(21)
    seed.add_edges_from(edges)
    assert nx.is_connected(seed) and seed.number_of_edges() == 25
    poly = domination(closed_masks(seed))
    assert value(poly, -4) == 0 and quotient(poly, (4, 1)) is not None
    print("Order 21:", 2**21, "subsets checked; D(-4) = 0.")


if __name__ == "__main__":
    small_census()
    affine_seed()
