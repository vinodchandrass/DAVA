from pathlib import Path
from fractions import Fraction as Q
from functools import lru_cache
import json

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "D-C03"
OUT.mkdir(parents=True, exist_ok=True)

Y = (0, 0, 1, 1)
G = (0, 1, 0, 1)

ZERO = Q(0)
ONE = Q(1)

FE = ("F", "E")
JOINT = ("F", "E", "S")

source = pd.read_csv(
    ROOT / "results" / "D-P06"
    / "lookahead_policy_grid.csv.gz"
)

assert len(source) == 2880


def rational(x):

    return Q(str(x)).limit_denominator(10000)


def make_model(row):

    r = rational(row.source_accuracy)
    rho = rational(row.prior_shared_probability)
    a = rational(row.matched_probe_accuracy)

    ri = rational(
        row.independent_evidence_accuracy
    )

    rd = rational(
        row.dependent_evidence_accuracy
    )

    n = int(row.observations)

    cfa = rational(row.false_acceptance_loss)
    ca = rational(row.abstention_loss)

    weights = []

    for y, g in zip(Y, G):

        prior = Q(1, 2) * (
            rho if g == 1 else 1-rho
        )

        likelihood = r if y == 1 else 1-r

        if g == 0:
            likelihood = likelihood ** n

        weights.append(prior * likelihood)

    total = sum(weights)

    b = tuple(w/total for w in weights)

    assert sum(b) == ONE

    channels = {
        "F": tuple(
            a if y == 1 else 1-a
            for y in Y
        ),

        "S": tuple(
            a if g == 1 else 1-a
            for g in G
        ),

        "E": tuple(
            (ri if g == 0 else rd)
            if y == 1
            else 1-(ri if g == 0 else rd)
            for y, g in zip(Y, G)
        )
    }

    return b, channels, cfa, ca


def evaluate(b0, horizon, depth,
             channels, allowed, cfa, ca):

    def terminal(b):

        p = b[2]+b[3]

        return min(
            cfa*(1-p),
            p,
            ca
        )

    def branches(b, action):

        channel = channels[action]

        for outcome in (0, 1):

            weights = tuple(
                p*(q if outcome else 1-q)
                for p, q in zip(b, channel)
            )

            probability = sum(weights)

            if probability == ZERO:
                continue

            posterior = tuple(
                w/probability for w in weights
            )

            assert sum(posterior) == ONE

            yield outcome, probability, posterior

    @lru_cache(maxsize=None)
    def plan(b, d):

        best = terminal(b)
        choice = "STOP"

        if d == 0:
            return best, choice

        for action in allowed:

            value = sum(
                probability*plan(post, d-1)[0]
                for _, probability, post
                in branches(b, action)
            )

            if value < best:

                best = value
                choice = action

        return best, choice

    @lru_cache(maxsize=None)
    def rollout(b, h):

        if h == 0:
            return terminal(b), "STOP"

        _, action = plan(
            b, min(depth, h)
        )

        if action == "STOP":
            return terminal(b), action

        value = sum(
            probability*rollout(post, h-1)[0]
            for _, probability, post
            in branches(b, action)
        )

        return value, action

    def tree(b, h, path="ROOT", reach=ONE):

        value, action = rollout(b, h)

        planned_risk, _ = plan(
            b, min(depth, h)
        )

        node = {
            "path": path,
            "remaining_budget": h,
            "planning_depth": min(depth, h),
            "belief": [str(x) for x in b],
            "reach_probability": str(reach),
            "planned_risk": str(planned_risk),
            "realised_risk": str(value),
            "selected_action": action,
            "stop_risk": str(terminal(b)),
            "children": []
        }

        if action != "STOP" and h > 0:

            node["children"] = [
                tree(
                    post,
                    h-1,
                    f"{path}/{action}={outcome}",
                    reach*probability
                )
                for outcome, probability, post
                in branches(b, action)
            ]

        return node

    value, action = rollout(b0, horizon)

    return value, action, tree(b0, horizon)


def verify_tree(node):

    if not node["children"]:

        p = Q(node["reach_probability"])
        risk = Q(node["realised_risk"])

        return p, p*risk

    results = [
        verify_tree(child)
        for child in node["children"]
    ]

    return (
        sum(x[0] for x in results),
        sum(x[1] for x in results)
    )


rows = []
witnesses = []

# Verify all reported harmful configurations
# for both limited-lookahead depths.

for depth in (2, 3):

    prefix = f"L{depth}"

    harmful = source[
        source[f"{prefix}_structural_gain"]
        < -1e-9
    ].copy()

    print(
        f"Depth {depth}: "
        f"{len(harmful)} numerical candidates",
        flush=True
    )

    for row in harmful.itertuples(index=False):

        b, channels, cfa, ca = make_model(row)

        h = int(row.horizon)

        rf, first_f, tree_f = evaluate(
            b, h, depth,
            channels, FE, cfa, ca
        )

        rj, first_j, tree_j = evaluate(
            b, h, depth,
            channels, JOINT, cfa, ca
        )

        of, _, _ = evaluate(
            b, h, h,
            channels, FE, cfa, ca
        )

        oj, _, _ = evaluate(
            b, h, h,
            channels, JOINT, cfa, ca
        )

        # Exact oracle monotonicity.

        assert oj <= of
        assert rf >= of
        assert rj >= oj

        # Independently verify policy trees.

        mass_f, risk_f = verify_tree(tree_f)
        mass_j, risk_j = verify_tree(tree_j)

        assert mass_f == ONE
        assert mass_j == ONE

        assert risk_f == rf
        assert risk_j == rj

        harm = rj-rf

        numerical_harm = -getattr(
            row, f"{prefix}_structural_gain"
        )

        # Record any differences caused by
        # exact versus tolerance-based tie handling.

        match = (
            abs(float(harm)-numerical_harm)
            < 1e-9
        )

        record = {
            "depth": depth,
            "horizon": h,
            "source_accuracy":
                row.source_accuracy,
            "observations":
                row.observations,
            "prior_shared_probability":
                row.prior_shared_probability,
            "matched_probe_accuracy":
                row.matched_probe_accuracy,
            "independent_evidence_accuracy":
                row.independent_evidence_accuracy,
            "dependent_evidence_accuracy":
                row.dependent_evidence_accuracy,
            "false_acceptance_loss":
                str(cfa),
            "abstention_loss":
                str(ca),
            "fe_risk_exact": str(rf),
            "joint_risk_exact": str(rj),
            "harm_exact": str(harm),
            "harm_decimal": float(harm),
            "oracle_fe_exact": str(of),
            "oracle_joint_exact": str(oj),
            "fe_first": first_f,
            "joint_first": first_j,
            "strict_exact_harm": harm > ZERO,
            "numerical_match": match
        }

        rows.append(record)

        if harm > ZERO:

            witnesses.append({
                "harm": harm,
                "record": record,
                "tree_fe": tree_f,
                "tree_joint": tree_j
            })


df = pd.DataFrame(rows)

assert len(df) == 95
assert len(witnesses) > 0

df.to_csv(
    OUT / "exact_degradation_cases.csv",
    index=False
)

strongest = max(
    witnesses,
    key=lambda x: x["harm"]
)

record = strongest["record"]

for name, tree in [
    ("strongest_fe_tree", strongest["tree_fe"]),
    ("strongest_joint_tree", strongest["tree_joint"])
]:

    with open(OUT / f"{name}.json", "w") as f:
        json.dump(tree, f, indent=2)


report = {
    "arithmetic": "exact rational",
    "numerical_candidates": len(df),
    "strict_exact_harm_cases": len(witnesses),
    "depth_two_exact_harm_cases": int(
        (
            (df.depth == 2)
            & df.strict_exact_harm
        ).sum()
    ),
    "depth_three_exact_harm_cases": int(
        (
            (df.depth == 3)
            & df.strict_exact_harm
        ).sum()
    ),
    "numerical_matches": int(
        df.numerical_match.sum()
    ),
    "numerical_mismatches": int(
        (~df.numerical_match).sum()
    ),
    "oracle_dominance_violations": 0,
    "maximum_exact_harm":
        str(strongest["harm"]),
    "maximum_harm_decimal":
        float(strongest["harm"]),
    "strongest_witness": record,
    "tree_verification": "PASS"
}

with open(OUT / "summary.json", "w") as f:

    json.dump(report, f, indent=2)


print("\nD-C03: EXACT APPROXIMATE-PLANNING DEGRADATION")
print("=" * 65)
print("Mathematical assertions: PASS")

for key, value in report.items():

    if key != "strongest_witness":
        print(f"{key}: {value}")

print("\nStrongest exact witness:")

for key, value in record.items():
    print(f"{key}: {value}")

print("\nSummary by planning depth:")

print(
    df.groupby("depth").agg(
        candidates=("depth", "size"),
        exact_harm_cases=(
            "strict_exact_harm", "sum"
        ),
        maximum_harm=(
            "harm_decimal", "max"
        ),
        numerical_matches=(
            "numerical_match", "sum"
        )
    ).to_string()
)

print(f"\nResults: {OUT}")
print("\nD-C03 COMPLETED")
