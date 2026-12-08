import json
from fractions import Fraction
from itertools import permutations
from math import comb


def compositions(total, size):
    if size == 1:
        yield (total,)
        return
    for value in range(total + 1):
        for tail in compositions(total - value, size - 1):
            yield (value,) + tail


def sign(value):
    return int(value > 0) - int(value < 0)


def transcript(weights):
    total = sum(weights)
    subset_masses = [0]
    for weight in weights:
        subset_masses.extend([weight + subtotal for subtotal in subset_masses])
    return tuple(sign(2 * mass - total) for mass in subset_masses)


def pivotal_top(table, bits):
    scores = [
        sum(table[mask | bit] - response for mask, response in enumerate(table) if not mask & bit)
        for bit in bits
    ]
    return tuple(i for i, score in enumerate(scores) if score == max(scores))


def direct_top(table, bits):
    beaten = set()
    for i, left in enumerate(bits):
        for j in range(i + 1, len(bits)):
            right = bits[j]
            for mask in range(len(table)):
                if mask & (left | right):
                    continue
                comparison = table[mask | left] - table[mask | right]
                if comparison:
                    beaten.add(j if comparison > 0 else i)
                    break
    return tuple(i for i in range(len(bits)) if i not in beaten)


def check_grid(size, total):
    bits = [1 << i for i in range(size)]
    cells = {}
    top_sizes = set()
    randomized_max = singleton_max = Fraction(0)
    tie_points = majority_points = 0
    count = 0

    for weights in compositions(total, size):
        count += 1
        largest = max(weights)
        table = transcript(weights)
        if table not in cells:
            top = pivotal_top(table, bits)
            assert top == direct_top(table, bits)
            cells[table] = (top, [0] * size, Fraction(0))
        top, action_losses, prior_top_loss = cells[table]
        top_sizes.add(len(top))
        assert all(i in top for i, weight in enumerate(weights) if weight == largest)
        if len(top) > 1:
            assert largest * (len(top) - 1) <= 2 * (sum(weights[i] for i in top) - largest)

        regret = Fraction(largest * len(top) - sum(weights[i] for i in top), total * len(top))
        assert regret <= (Fraction(0) if size == 2 else Fraction(1, 6))
        randomized_max = max(randomized_max, regret)
        for i, weight in enumerate(weights):
            action_losses[i] = max(action_losses[i], largest - weight)
        cells[table] = (top, action_losses, max(prior_top_loss, regret))

        revealed = [i for i, bit in enumerate(bits) if table[bit] >= 0]
        singleton_loss = Fraction(0) if revealed else Fraction(largest, total) - Fraction(1, size)
        assert singleton_loss <= Fraction(size - 2, 2 * size)
        singleton_max = max(singleton_max, singleton_loss)
        if revealed:
            assert all(weights[i] == largest for i in revealed)
            assert regret == 0
        majority_points += int(2 * largest > total)
        tie_points += int(0 in table)

        by_score = max(range(size), key=weights.__getitem__)
        by_pair = next(i for i, weight in enumerate(weights) if all(sign(weight - w) >= 0 for w in weights))
        assert weights[by_score] == weights[by_pair] == largest

    assert count == comb(total + size - 1, size - 1)
    worst_deterministic = Fraction(0)
    for top, action_losses, observed_loss in cells.values():
        best_pure = min(action_losses)
        assert all(action_losses[i] == best_pure for i in top)
        assert observed_loss <= Fraction(best_pure, total)
        worst_deterministic = max(worst_deterministic, Fraction(best_pure, total))
    assert worst_deterministic <= Fraction(1, 2)
    return {
        "compositions": count,
        "sign_cells_on_grid": len(cells),
        "sign_tie_points": tie_points,
        "strict_majority_points": majority_points,
        "top_sizes": sorted(top_sizes),
        "full_randomized_regret": str(randomized_max),
        "full_deterministic_regret": str(worst_deterministic),
        "singleton_randomized_regret": str(singleton_max),
        "score_and_conditioned_pair_regret": "0",
    }


def check_lower_bounds(size):
    limiting_rows = {}
    for denominator in (8, 32, 128, 512):
        epsilon = Fraction(1, denominator)
        outside_mass = epsilon**2 if size > 3 else Fraction(0)
        outsiders = (outside_mass / (size - 3),) * (size - 3) if size > 3 else ()
        maximum = (1 - epsilon - outside_mass) / 2
        family = {
            weights + outsiders for weights in permutations((maximum, maximum, epsilon))
        }
        tables = {transcript(weights) for weights in family}
        assert len(tables) == 1 and 0 not in next(iter(tables))
        assert all(all(weight > 0 for weight in weights) for weights in family)
        assert pivotal_top(next(iter(tables)), [1 << i for i in range(size)]) == (0, 1, 2)
        average = tuple(sum(column) / len(family) for column in zip(*family))
        assert max(average) == (1 - outside_mass) / 3
        random_lower = maximum - max(average)
        pure_lower = min(max(maximum - weights[i] for weights in family) for i in range(size))
        assert random_lower == Fraction(1, 6) - epsilon / 2 - outside_mass / 6
        assert pure_lower == maximum - epsilon == Fraction(1, 2) - 3 * epsilon / 2 - outside_mass / 2
        limiting_rows[str(denominator)] = [str(random_lower), str(pure_lower)]
    return limiting_rows


if __name__ == "__main__":
    print(json.dumps({
        "grid_denominator": 18,
        "grid": {size: check_grid(size, 18) for size in range(2, 7)},
        "strict_shared_transcript_lower_bounds": {size: check_lower_bounds(size) for size in range(3, 7)},
    }, indent=2, sort_keys=True))
