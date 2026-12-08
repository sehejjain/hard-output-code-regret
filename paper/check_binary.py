"""Check every weakly feasible two-valued full transcript for K=2, 3, 4."""

from fractions import Fraction
from itertools import product
from pathlib import Path
import sys
import warnings

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "artifact" / "independent"))
from reproduce import OptimizeWarning, enumerate_faces, linprog, np


def audit(k):
    masks = range(1, 1 << (k - 1))
    # Every weak-polytope vertex is an arrangement vertex. The frozen checker
    # gives all of these as closure vertices of realizable ternary cells.
    faces = dict(enumerate_faces(k, masks))
    vertices = sorted({p for face in faces.values() for p in face})
    signs = {
        p: tuple(2 * sum(p[i] for i in range(k) if mask & (1 << i)) - 1
                 for mask in masks)
        for p in vertices
    }
    cells = tie_required = 0
    worst_uniform = worst_pure = max_lp_difference = 0
    for pattern in product((-1, 1), repeat=len(masks)):
        compatible = [p for p in vertices if all(t * s >= 0 for t, s in zip(pattern, signs[p]))]
        if not compatible:
            continue
        cells += 1
        tie_required += pattern not in faces
        agreement = [sum(t == (1 if mask & (1 << i) else -1)
                         for t, mask in zip(pattern, masks)) for i in range(k)]
        top = [i for i in range(k) if agreement[i] == max(agreement)]
        uniform = max(max(p) - sum(p[i] for i in top) / len(top) for p in compatible)
        pure = min(max(max(p) - p[i] for p in compatible) for i in range(k))

        v = np.array(compatible, dtype=float)
        rows = -np.column_stack((v, np.ones(len(v))))
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Unrecognized options detected",
                                    category=OptimizeWarning)
            lp = linprog([0] * k + [1], A_ub=rows, b_ub=-v.max(axis=1),
                         A_eq=[[1] * k + [0]], b_eq=[1], bounds=(0, None),
                         method="highs", options={"threads": 1})
        assert lp.success, (pattern, lp.message)
        difference = abs(float(uniform) - lp.fun)
        assert difference < 1e-9, pattern
        assert all(max(max(p) - p[i] for p in compatible) == pure for i in top), pattern
        max_lp_difference = max(max_lp_difference, difference)
        worst_uniform = max(worst_uniform, uniform)
        worst_pure = max(worst_pure, pure)

    return cells, tie_required, worst_uniform, worst_pure, max_lp_difference


if __name__ == "__main__":
    for k, expected_counts in ((2, (2, 0)), (3, (7, 3)), (4, (60, 48))):
        cells, tie_required, randomized, deterministic, delta = audit(k)
        assert (cells, tie_required) == expected_counts
        assert randomized == (0 if k == 2 else Fraction(1, 6))
        assert deterministic == (0 if k == 2 else Fraction(1, 2))
        print(f"K={k}: {cells} feasible, {tie_required} require ties; "
              f"randomized={randomized}, deterministic={deterministic}; max LP difference={delta:.3g}")
