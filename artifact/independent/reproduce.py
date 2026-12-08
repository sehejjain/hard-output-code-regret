"""Enumerate exact half-quota arrangement faces, then solve each decision game."""
import itertools
import json
import os
import resource
import signal
import warnings
from fractions import Fraction

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"
signal.alarm(120)
resource.setrlimit(resource.RLIMIT_CPU, (120, 120))

import numpy as np
from scipy.optimize import OptimizeWarning, linprog


def bits(mask, k):
    return [int(bool(mask & (1 << i))) for i in range(k)]


def intersect(rows):
    """Exact Gaussian elimination on augmented hyperplane equations."""
    a = [list(map(Fraction, row)) for row in rows]
    for j in range(len(a)):
        i = next((i for i in range(j, len(a)) if a[i][j]), None)
        if i is None:
            return None
        a[j], a[i] = a[i], a[j]
        a[j] = [x / a[j][j] for x in a[j]]
        for i in range(len(a)):
            if i != j:
                a[i] = [x - a[i][j] * y for x, y in zip(a[i], a[j])]
    return tuple(row[-1] for row in a)


def enumerate_faces(k, masks):
    coordinate = [bits(1 << i, k) + [0] for i in range(k)]
    quota = [bits(mask, k) + [Fraction(1, 2)] for mask in masks]
    vertices = set()
    for active in itertools.combinations(coordinate + quota, k - 1):
        p = intersect([[1] * k + [1], *active])
        if p is not None and min(p) >= 0:
            vertices.add(p)
    checks = {}
    for p in sorted(vertices):
        values = [sum(p[i] for i in range(k) if mask & (1 << i)) for mask in masks]
        checks[p] = tuple(int(2*x > 1) - int(2*x < 1) for x in values)
    for pattern in itertools.product((-1, 0, 1), repeat=len(masks)):
        compatible = [p for p, signs in checks.items()
                      if all(x == 0 or x == y for x, y in zip(signs, pattern))]
        # A strict witness exists iff the vertex barycenter has every requested sign.
        if compatible and all(any(checks[p][j] == y for p in compatible)
                              for j, y in enumerate(pattern)):
            yield pattern, compatible


def top_class(k, masks, pattern):
    whole = (1 << k) - 1
    signs = {0: -1, whole: 1}
    for mask, value in zip(masks, pattern):
        signs[mask], signs[whole ^ mask] = value, -value
    return [i for i in range(k) if all(
        signs[s | (1 << i)] >= signs[s | (1 << j)]
        for j in range(k) for s in range(whole + 1) if not s & ((1 << i) | (1 << j)))]


def audit(k, full):
    masks = list(range(1, 1 << (k-1))) if full else [1 << i for i in range(k)]
    records = []
    worst_pure = worst_random = max_discrepancy = 0.
    for pattern, vertices in enumerate_faces(k, masks):
        v = np.array(vertices, dtype=float)
        best = np.max(v, axis=1)
        # For each vertex, the worst comparator action has value best[v].
        rows = -np.column_stack((v, np.ones(len(v))))
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Unrecognized options detected",
                                    category=OptimizeWarning)
            lp = linprog([0]*k + [1], A_ub=rows, b_ub=-best,
                         A_eq=[[1]*k + [0]], b_eq=[1], bounds=(0, None),
                         method="highs", options={"threads": 1})
        assert lp.success, lp.message
        risk = lp.fun
        pure = np.min(np.max(best[:, None] - v, axis=0))
        if full:
            support = top_class(k, masks, pattern)
        else:
            support = [i for i, sign in enumerate(pattern) if sign == max(pattern)]
        assert support
        uniform = np.max(best - np.mean(v[:, support], axis=1))
        assert abs(uniform - risk) < 1e-9
        max_discrepancy = max(max_discrepancy, abs(uniform-risk))
        worst_pure = max(worst_pure, pure)
        worst_random = max(worst_random, risk)
        records.append(dict(pattern=list(pattern), vertices=len(v), support=support,
                            randomized=round(float(risk)+0., 12), pure=round(float(pure)+0., 12)))
    expected = 0 if k == 2 else (1/6 if full else (k-2)/(2*k))
    assert abs(worst_random - expected) < 1e-9
    assert abs(worst_pure - (0 if k == 2 else .5)) < 1e-9
    return dict(masks=masks, cells=len(records), tie_cells=sum(0 in r["pattern"] for r in records),
                randomized_supremum=round(float(worst_random), 12),
                deterministic_supremum=round(float(worst_pure), 12),
                max_lp_uniform_difference=round(float(max_discrepancy), 12), records=records)


if __name__ == "__main__":
    print(json.dumps({str(k): {mode: audit(k, mode == "full") for mode in ("full", "singleton")}
                      for k in (2, 3, 4)}, indent=2, sort_keys=True))
