"""Exact check of both observation models through K = 5, plus posterior checks to K = 8.

It implements the manuscript's statements directly, shares no code with the frozen checkers
and uses only the standard library, so every comparison is exact rational arithmetic.

For every realizable transcript of the exhaustive code it checks
  * Theorem 1: C(t) holds a maximum of every feasible posterior and weakly dominates the
    other labels, the uniform action on C(t) is exactly minimax, and every pure action in
    C(t) is a best pure action;
  * Lemma 2: a <= 2b on the closed cell, strictly on every observed-tie cell;
  * Theorem 3: the values 1/6 and 1/2 (zero at K = 2), attained in the binary model and
    strict in the observed-tie model, with inequality (4) and the bound 1/8 for |C| = 2.
It also checks Proposition 4 for singleton-versus-rest signs with K = 2..6, and the
posterior-level statements and conditioned-pair rule on rational grids for K = 6..8.
Vertex counts, transcript counts and the worst regret for each size of C(t) are asserted
against recorded values, so a check that silently lost cases would fail.

Minimaxity is certified without a linear program. Let v be a worst vertex for the uniform
action on a set C whose permutations preserve the closed cell. Against any action q the mean
regret over the orbit of v is max(v) - q.mean(orbit) >= max(v) - max(mean(orbit)). When this
bound equals the uniform action's worst regret, no action does better.
"""

from fractions import Fraction
from itertools import combinations, permutations, product

HALF = Fraction(1, 2)
# K: arrangement vertices, then for the observed-tie and the binary model
#    (transcripts, those with a tie or requiring one, worst uniform regret for |C| = 1, 2, ...)
EXPECTED = {
    2: (3, (3, 1, "0 0"), (2, 0, "0")),
    3: (6, (10, 6, "0 0 1/6"), (7, 3, "0 0 1/6")),
    4: (11, (53, 41, "0 0 1/6 0"), (60, 48, "0 0 1/6")),
    5: (25, (626, 545, "0 1/12 1/6 0 2/15"), (2196, 2115, "0 1/12 1/6 0 2/15")),
}
# K: singleton-interface transcripts in the observed-tie and the binary model
SINGLETON_CELLS = {2: (3, 2), 3: (10, 7), 4: (15, 11), 5: (21, 16), 6: (28, 22)}
# K: (grid totals, (cases, full-support posteriors, observed-tie cases with positive regret,
#     binary cases with positive regret, binary cases with a = 2b, worst observed-tie regret,
#     worst binary regret))
POSTERIOR_GRIDS = {
    6: (range(2, 19), (16190, 227, 111, 447, 95, Fraction(7, 51), Fraction(1, 6))),
    7: (range(2, 16), (14760, 66, 58, 348, 88, Fraction(2, 15), Fraction(1, 6))),
    8: (range(2, 14), (3947, 19, 33, 248, 80, Fraction(5, 39), Fraction(1, 6))),
}


def solve(rows):
    """Solve a square system given as augmented rows, or return None if it is singular."""
    a = [list(row) for row in rows]
    for column in range(len(a)):
        pivot = next((r for r in range(column, len(a)) if a[r][column]), None)
        if pivot is None:
            return None
        a[column], a[pivot] = a[pivot], a[column]
        a[column] = [x / a[column][column] for x in a[column]]
        for r in range(len(a)):
            if r != column and a[r][column]:
                a[r] = [x - a[r][column] * y for x, y in zip(a[r], a[column])]
    return tuple(row[-1] for row in a)


def mass(p, mask):
    return sum(x for i, x in enumerate(p) if mask >> i & 1)


def arrangement_vertices(k, masks):
    """All points of the simplex on K-1 independent boundary or half-mass hyperplanes.

    Every vertex of every closed cell is among them, since its active constraints have rank K-1.
    """
    planes = [[Fraction(i == j) for j in range(k)] + [Fraction(0)] for i in range(k)]
    planes += [[Fraction(mask >> j & 1) for j in range(k)] + [HALF] for mask in masks]
    found = set()
    for active in combinations(planes, k - 1):
        p = solve([[Fraction(1)] * (k + 1), *active])
        if p is not None and min(p) >= 0:
            found.add(p)
    return sorted(found)


class Arrangement:
    """Vertices of the half-mass arrangement, with realizable transcripts as vertex bitsets."""

    def __init__(self, k, masks):
        self.k, self.masks = k, masks
        self.vertices = arrangement_vertices(k, masks)
        signs = [[(2 * mass(p, mask) > 1) - (2 * mass(p, mask) < 1) for p in self.vertices]
                 for mask in masks]
        self.on = [{s: sum(1 << v for v, x in enumerate(row) if x == s) for s in (-1, 0, 1)}
                   for row in signs]
        self.closed = [{-1: on[-1] | on[0], 0: on[0], 1: on[1] | on[0]} for on in self.on]

    def select(self, bitset):
        return [p for v, p in enumerate(self.vertices) if bitset >> v & 1]

    def meets_cell(self, pattern, bitset):
        """Whether the barycenter of these closure vertices keeps every strict answer."""
        return all(s == 0 or bitset & self.on[j][s] for j, s in enumerate(pattern))

    def transcripts(self, ternary):
        """Yield (pattern, bitset of closure vertices) for every realizable transcript.

        A closed cell is the hull of the arrangement vertices that satisfy its weak constraints.
        An observed-tie pattern is realizable exactly when each strict answer holds at one of
        them. A binary pattern only needs a weakly feasible point.
        """
        def extend(pattern, bitset):
            if len(pattern) == len(self.masks):
                yield tuple(pattern), bitset
                return
            for s in ((-1, 0, 1) if ternary else (-1, 1)):
                rest = bitset & self.closed[len(pattern)][s]
                if rest and (not ternary or self.meets_cell(pattern + [s], rest)):
                    yield from extend(pattern + [s], rest)
        yield from extend([], (1 << len(self.vertices)) - 1)

    def feasible(self, pattern, p):
        return all(2 * mass(p, mask) == 1 if s == 0 else s * (2 * mass(p, mask) - 1) >= 0
                   for mask, s in zip(self.masks, pattern))

    def strictly_below(self, pattern, bitset, value, bound):
        """Check a linear function is at most `bound` on the closed cell and below it on the cell."""
        tight = 0
        for v, p in enumerate(self.vertices):
            if bitset >> v & 1:
                assert value(p) <= bound, (pattern, p)
                tight |= (value(p) == bound) << v
        assert not (tight and self.meets_cell(pattern, tight)), pattern


def full_table(k, masks, pattern):
    whole = (1 << k) - 1
    table = {0: -1, whole: 1}
    for mask, s in zip(masks, pattern):
        table[mask], table[whole ^ mask] = s, -s
    return table


def top_set(k, table):
    scores = [sum(table[s | 1 << i] - table[s] for s in range(1 << k) if not s >> i & 1)
              for i in range(k)]
    return [i for i in range(k) if scores[i] == max(scores)]


def replacements(k, table, i, j):
    return [table[s | 1 << i] - table[s | 1 << j]
            for s in range(1 << k) if not (s >> i & 1 or s >> j & 1)]


def certified_uniform_risk(vertices, support, feasible):
    """Exact worst regret of the uniform action on `support`, certified to be minimax."""
    regrets = [max(p) - sum(p[i] for i in support) / len(support) for p in vertices]
    worst = vertices[regrets.index(max(regrets))]
    orbit = set()
    for image in permutations(support):
        q = list(worst)
        for source, target in zip(support, image):
            q[target] = worst[source]
        orbit.add(tuple(q))
    assert all(feasible(q) for q in orbit)
    mean = [sum(column) / len(orbit) for column in zip(*orbit)]
    assert max(worst) - max(mean) == max(regrets)
    return max(regrets)


def check_full(k, ternary):
    arrangement = Arrangement(k, list(range(1, 1 << (k - 1))))
    cells = with_tie = needs_tie = 0
    worst_uniform = worst_pure = Fraction(0)
    by_size = {}
    for pattern, bitset in arrangement.transcripts(ternary):
        vertices = arrangement.select(bitset)
        table = full_table(k, arrangement.masks, pattern)
        top = top_set(k, table)
        m = len(top)
        cells += 1
        with_tie += 0 in pattern
        needs_tie += not arrangement.meets_cell(pattern, bitset)

        # Dominance, which puts a maximum of every posterior in C, and the lemma are linear
        # in the posterior, so closure vertices suffice.
        for p in vertices:
            assert all(p[i] >= p[j] for i in top for j in range(k) if j not in top)
            assert m == 1 or (m + 1) * max(p[i] for i in top) <= 2 * sum(p[i] for i in top)
        for i, j in combinations(top, 2):
            if any(replacements(k, table, i, j)):
                # Equal scores with opposite replacements need tied answers and pin p_i = p_j.
                assert not ternary and all(p[i] == p[j] for p in vertices)

        uniform = certified_uniform_risk(
            vertices, top, lambda q: arrangement.feasible(pattern, q))
        pure = [max(max(p) - p[i] for p in vertices) for i in range(k)]
        assert all(pure[i] == min(pure) for i in top)
        assert uniform <= Fraction(m - 1, m * (m + 1))
        assert m != 2 or uniform <= Fraction(1, 8)

        if ternary:
            for i in top:
                if m > 1:
                    arrangement.strictly_below(
                        pattern, bitset, lambda p: (m + 1) * p[i] - 2 * sum(p[c] for c in top), 0)
                if k > 2:
                    arrangement.strictly_below(
                        pattern, bitset, lambda p: p[i] - sum(p[c] for c in top) / m,
                        Fraction(1, 6))
                    for j in range(k):
                        arrangement.strictly_below(pattern, bitset, lambda p: p[j] - p[i], HALF)

        by_size[m] = max(by_size.get(m, Fraction(0)), uniform)
        worst_uniform, worst_pure = max(worst_uniform, uniform), max(worst_pure, min(pure))

    sizes = " ".join(str(by_size[m]) for m in sorted(by_size))
    assert sorted(by_size) == list(range(1, len(by_size) + 1))
    assert len(arrangement.vertices) == EXPECTED[k][0]
    assert (cells, with_tie if ternary else needs_tie, sizes) == EXPECTED[k][2 - ternary]
    assert worst_uniform == (0 if k == 2 else Fraction(1, 6))
    assert worst_pure == (0 if k == 2 else HALF)
    return cells, with_tie if ternary else needs_tie, worst_uniform, worst_pure, sizes


def check_singleton(k, ternary):
    masks = [1] if k == 2 else [1 << i for i in range(k)]
    arrangement = Arrangement(k, masks)
    cells = 0
    worst_uniform = worst_pure = Fraction(0)
    for pattern, bitset in arrangement.transcripts(ternary):
        vertices = arrangement.select(bitset)
        table = full_table(k, masks, pattern)
        answers = [table[1 << i] for i in range(k)]
        certified = [i for i in range(k) if answers[i] == max(answers)]
        support = certified if max(answers) >= 0 else list(range(k))
        uniform = certified_uniform_risk(
            vertices, support, lambda q: arrangement.feasible(pattern, q))
        assert max(answers) < 0 or uniform == 0
        pure = min(max(max(p) - p[i] for p in vertices) for i in range(k))
        cells += 1
        worst_uniform, worst_pure = max(worst_uniform, uniform), max(worst_pure, pure)
    assert cells == SINGLETON_CELLS[k][not ternary]
    assert worst_uniform == (0 if k == 2 else HALF - Fraction(1, k))
    assert worst_pure == (0 if k == 2 else HALF)
    return cells, worst_uniform, worst_pure


def descending(total, size, cap):
    if size == 1:
        if total <= cap:
            yield (total,)
        return
    for first in range(min(total, cap), -1, -1):
        for rest in descending(total - first, size - 1, first):
            yield (first,) + rest


def check_conditioned_pairs(weights):
    """Bound every label's win count over arbitrary answers on equal and zero-mass pairs."""
    forced = [0] * len(weights)
    possible = [0] * len(weights)
    for i, j in combinations(range(len(weights)), 2):
        pair_mass = weights[i] + weights[j]
        left = Fraction(weights[i], pair_mass) if pair_mass else HALF
        forced[i] += left > HALF
        forced[j] += left < HALF
        possible[i] += left >= HALF
        possible[j] += left <= HALF
    best = max(weights)
    least_bayes_wins = min(wins for weight, wins in zip(weights, forced) if weight == best)
    most_other_wins = max((wins for weight, wins in zip(weights, possible) if weight < best), default=-1)
    assert most_other_wins < least_bayes_wins, weights


def check_posteriors(k, totals):
    """Posterior-level statements on rational grids, under many resolutions of every tie.

    Each multiset of weights is placed on the labels in a fixed order that is not sorted, so
    a label's index says nothing about its weight. Up to eight tied partitions are resolved
    in every way. Beyond that a fixed family of resolutions is used. The returned counts
    show that the unequal and extremal cases actually occur.
    """
    whole = (1 << k) - 1
    order = sorted(range(k), key=lambda i: (5 * i + 2) % k)
    cases = full_support = tight = 0
    positive = {True: 0, False: 0}
    worst = {True: Fraction(0), False: Fraction(0)}
    for total in totals:
        for parts in descending(total, k, total):
            weights = [0] * k
            for label, weight in zip(order, parts):
                weights[label] = weight
            check_conditioned_pairs(weights)
            full_support += min(weights) > 0
            masses = [sum(w for i, w in enumerate(weights) if s >> i & 1) for s in range(1 << k)]
            observed = {s: (2 * x > total) - (2 * x < total) for s, x in enumerate(masses)}
            observed[0], observed[whole] = -1, 1
            tied = [s for s in range(1, 1 << (k - 1)) if observed[s] == 0]
            if len(tied) <= 8:
                resolutions = list(product((-1, 1), repeat=len(tied)))
            else:
                resolutions = [tuple(sign for _ in tied) for sign in (-1, 1)]
                resolutions += [tuple(1 if s >> i & 1 else -1 for s in tied) for i in range(k - 1)]
                resolutions += [tuple(-x for x in r) for r in resolutions[2:]]
                resolutions += [tuple(1 if bin(s).count("1") % 2 else -1 for s in tied)]
            for resolution in [None, *resolutions]:
                ternary = resolution is None
                table = dict(observed)
                for s, answer in zip(tied, resolution or ()):
                    table[s], table[whole ^ s] = answer, -answer
                top = top_set(k, table)
                m = len(top)
                a = max(weights[i] for i in top)
                inside = sum(weights[i] for i in top)
                regret = Fraction(max(weights) * m - inside, total * m)
                assert a == max(weights) and (2 * a <= total or m == 1)
                assert all(weights[i] >= weights[j] for i in top for j in range(k) if j not in top)
                assert m == 1 or (m + 1) * a <= 2 * inside
                assert regret <= Fraction(m - 1, m * (m + 1)) and (m != 2 or regret <= Fraction(1, 8))
                if ternary:
                    assert all(i in top for i in range(k) if weights[i] == a)
                    assert m == 1 or (m + 1) * a < 2 * inside
                    assert regret < Fraction(1, 6) and 2 * (a - min(weights[i] for i in top)) < total
                cases += 1
                positive[ternary] += regret > 0
                tight += not ternary and m > 1 and (m + 1) * a == 2 * inside
                worst[ternary] = max(worst[ternary], regret)
    return cases, full_support, positive[True], positive[False], tight, worst[True], worst[False]


if __name__ == "__main__":
    for k in sorted(EXPECTED):
        for ternary in (True, False):
            cells, ties, randomized, deterministic, sizes = check_full(k, ternary)
            kind = ("observed: {} cells, {} with ties" if ternary
                    else "binary: {} feasible, {} require ties").format(cells, ties)
            print(f"full K={k} {kind}; randomized={randomized}, deterministic={deterministic}; "
                  f"worst by |C|: {sizes}")
    for k in sorted(SINGLETON_CELLS):
        for ternary in (True, False):
            cells, randomized, deterministic = check_singleton(k, ternary)
            print(f"singleton K={k} {'observed' if ternary else 'binary'}: {cells} cells; "
                  f"randomized={randomized}, deterministic={deterministic}")
    for k, (totals, expected) in POSTERIOR_GRIDS.items():
        result = check_posteriors(k, totals)
        assert result == expected, result
        cases, support, observed, binary, tight, worst_observed, worst_binary = result
        print(f"posteriors K={k}: {cases} cases, {support} full-support posteriors; positive "
              f"regret in {observed} observed and {binary} binary cases, a=2b in {tight}; "
              f"worst observed={worst_observed}, binary={worst_binary}")
