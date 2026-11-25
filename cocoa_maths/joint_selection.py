from fractions import Fraction
from itertools import combinations


def enumerate_teams(probabilities, costs, rule, price=0, permitted=None):
    if not costs or any(Fraction(str(cost)) < 0 for cost in costs):
        raise ValueError("Supply a nonempty vector of nonnegative execution costs")
    law = {tuple(pattern): Fraction(str(mass)) for pattern, mass in probabilities.items()}
    if any(len(pattern) != len(costs) or set(pattern) - {0, 1} or mass < 0
           for pattern, mass in law.items()) or sum(law.values()) != 1:
        raise ValueError("Expected a normalized joint distribution on correctness bits")
    if rule not in {"coverage", "majority"}:
        raise ValueError("Rule must be coverage or majority")
    unit_costs = list(map(lambda x: Fraction(str(x)), costs))
    penalty = Fraction(str(price))
    values = []
    for size in range(1, len(costs) + 1):
        for team in combinations(range(len(costs)), size):
            if permitted is not None and not permitted(team):
                continue
            minimum = 1 if rule == "coverage" else size // 2 + 1
            cost = sum(unit_costs[i] for i in team)
            reliability = sum(mass for pattern, mass in law.items()
                              if sum(pattern[i] for i in team) >= minimum)
            values.append((cost, reliability - penalty * cost, team))
    return values


def exact_allocation(frontiers, weights, budget):
    # Keep only nondominated exact rational states after processing each cluster.
    weights = [Fraction(str(weight)) for weight in weights]
    cap = Fraction(str(budget))
    if len(weights) != len(frontiers) or not weights or min(weights) < 0 or sum(weights) != 1:
        raise ValueError("Cluster weights must be nonnegative and sum to one")
    states = [(Fraction(), Fraction(), ())]
    for options, weight in zip(frontiers, weights):
        candidates = []
        options = [(Fraction(str(c)), Fraction(str(v)), team) for c, v, team in options]
        if any(cost < 0 for cost, _, _ in options):
            raise ValueError("Team costs must be nonnegative")
        for used, value, chosen in states:
            for cost, reliability, team in options:
                total = used + weight * cost
                if total <= cap:
                    candidates.append((total, value + weight * reliability, chosen + (team,)))
        best = None
        states = []
        for total, score, choice in sorted(candidates, key=lambda x: (x[0], -x[1])):
            if best is None or score > best:
                states.append((total, score, choice))
                best = score
        if not states:
            return None
    return states[-1]


def binary_product_mixture(weights, successes):
    from itertools import product
    from math import prod

    w = [Fraction(str(value)) for value in weights]
    p = [[Fraction(str(value)) for value in row] for row in successes]
    if (not p or not p[0] or len(w) != len(p) or sum(w) != 1 or min(w) < 0
            or any(len(row) != len(p[0]) or any(not 0 <= v <= 1 for v in row) for row in p)):
        raise ValueError("Invalid mixture weights or success probabilities")
    return {bits: sum(weight * prod(value if bit else 1 - value for value, bit in zip(row, bits))
                      for weight, row in zip(w, p)) for bits in product((0, 1), repeat=len(p[0]))}


def verify_report_calculations():
    pool1 = {(0, 0): ".077", (0, 1): ".273", (1, 0): ".273", (1, 1): ".377"}
    pool2_bde = binary_product_mixture([.5, .3, .2], [[.8, .6, .5], [.7, .5, .8], [.5, .9, .7]])
    pool2_cde = binary_product_mixture([.5, .3, .2], [[.7, .6, .5], [.9, .5, .8], [.6, .9, .7]])
    first = enumerate_teams(pool1, [.5, .5], "coverage")[-1]
    second = enumerate_teams(pool2_bde, [1, .6, .4], "coverage")[-1]
    third = enumerate_teams(pool2_cde, [.8, .6, .4], "coverage")[-1]
    assert (first[1] + second[1]) / 2 == Fraction(".9455")
    assert (first[1] + third[1]) / 2 - Fraction(".08") * (first[0] + third[0]) / 2 == Fraction(".8318")
    assert enumerate_teams(pool1, [.5, .5], "majority")[-1][1] == Fraction(".377")
    assert exact_allocation([[first], [second, third]], [.5, .5], 1.5)[:2] == (
        Fraction("1.5"), Fraction(".9455"))
    assert exact_allocation([[first], [second, third]], [.5, .5], 1.35) is None


if __name__ == "__main__":
    verify_report_calculations()
    print("The PDF's reported pair and triple calculations passed in exact rational arithmetic.")
