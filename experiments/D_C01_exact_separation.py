from pathlib import Path
from fractions import Fraction as Q
from functools import lru_cache
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "D-C01"
OUT.mkdir(parents=True, exist_ok=True)

Y = (0, 0, 1, 1)
G = (0, 1, 0, 1)

ZERO = Q(0)
ONE = Q(1)

r = Q(4, 5)
rho = Q(1, 10)
a = Q(4, 5)
ri = Q(19, 20)
rd = Q(1, 2)
n = 2


def initial_belief():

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

    return tuple(w / total for w in weights)


b0 = initial_belief()

assert sum(b0) == ONE

assert b0 == (
    Q(9, 178),
    Q(5, 178),
    Q(144, 178),
    Q(20, 178)
)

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


def truth_probability(b):

    return sum(
        p for p, y in zip(b, Y)
        if y == 1
    )


def terminal(b, cfa, ca):

    p = truth_probability(b)

    losses = {
        "ACCEPT": cfa * (1-p),
        "REJECT": p,
        "ABSTAIN": ca
    }

    action = min(losses, key=losses.get)

    return losses[action], action


def branches(b, action):

    channel = channels[action]

    for outcome in (0, 1):

        weights = tuple(
            p * (q if outcome else 1-q)
            for p, q in zip(b, channel)
        )

        probability = sum(weights)

        if probability == ZERO:
            continue

        posterior = tuple(
            w / probability for w in weights
        )

        assert sum(posterior) == ONE

        yield outcome, probability, posterior


@lru_cache(maxsize=None)
def solve(b, h, allowed, cfa, ca):

    best, _ = terminal(b, cfa, ca)
    choice = "STOP"

    if h == 0:
        return best, choice

    for action in allowed:

        value = sum(
            probability * solve(
                post, h-1, allowed, cfa, ca
            )[0]
            for _, probability, post
            in branches(b, action)
        )

        if value < best:

            best = value
            choice = action

    return best, choice


def action_value(b, h, action, allowed, cfa, ca):

    return sum(
        probability * solve(
            post, h-1, allowed, cfa, ca
        )[0]
        for _, probability, post
        in branches(b, action)
    )


def decision_tree(
    b, h, allowed, cfa, ca,
    path="ROOT", reach=ONE
):

    value, action = solve(
        b, h, allowed, cfa, ca
    )

    stop_risk, stop_decision = terminal(
        b, cfa, ca
    )

    node = {
        "path": path,
        "remaining_budget": h,
        "reach_probability": str(reach),
        "belief": [str(x) for x in b],
        "posterior_truth":
            str(truth_probability(b)),
        "optimal_risk": str(value),
        "optimal_risk_decimal": float(value),
        "stop_risk": str(stop_risk),
        "selected_action": action
    }

    if h == 0 or action == "STOP":

        node["terminal_decision"] = stop_decision
        node["children"] = []

        return node

    node["candidate_action_risks"] = {
        q: str(
            action_value(
                b, h, q, allowed, cfa, ca
            )
        )
        for q in allowed
    }

    node["children"] = [
        decision_tree(
            post,
            h-1,
            allowed,
            cfa,
            ca,
            path=f"{path}/{action}={outcome}",
            reach=reach*probability
        )
        for outcome, probability, post
        in branches(b, action)
    ]

    return node


def verify_tree(node):

    children = node["children"]

    if not children:

        reach = Q(node["reach_probability"])
        loss = Q(node["optimal_risk"])

        return reach, reach * loss

    results = [
        verify_tree(child)
        for child in children
    ]

    return (
        sum(x[0] for x in results),
        sum(x[1] for x in results)
    )


rows = []
witnesses = []

FE = ("F", "E")
JOINT = ("F", "E", "S")

# Recover the loss setting associated with
# the strongest D-P04 configuration.

for cfa in (Q(4), Q(19)):
    for ca in (Q(1, 5), Q(2, 5)):

        for h in (1, 2, 3):

            rf, first_f = solve(
                b0, h, FE, cfa, ca
            )

            rj, first_j = solve(
                b0, h, JOINT, cfa, ca
            )

            gain = rf-rj

            assert gain >= ZERO

            if h == 1:
                assert gain == ZERO

            rows.append({
                "false_acceptance_loss": str(cfa),
                "abstention_loss": str(ca),
                "horizon": h,
                "fe_risk_exact": str(rf),
                "joint_risk_exact": str(rj),
                "gain_exact": str(gain),
                "fe_risk": float(rf),
                "joint_risk": float(rj),
                "gain": float(gain),
                "fe_first": first_f,
                "joint_first": first_j
            })

            if gain > ZERO:

                witnesses.append(
                    (gain, h, cfa, ca)
                )


assert len(witnesses) > 0

gain, h, cfa, ca = max(witnesses)

rf, first_f = solve(
    b0, h, FE, cfa, ca
)

rj, first_j = solve(
    b0, h, JOINT, cfa, ca
)

assert rf > rj
assert first_j == "S"

assert abs(
    float(gain) - 0.028126404494381724
) < 1e-12

tree_fe = decision_tree(
    b0, h, FE, cfa, ca
)

tree_joint = decision_tree(
    b0, h, JOINT, cfa, ca
)

mass_fe, risk_fe = verify_tree(tree_fe)
mass_joint, risk_joint = verify_tree(tree_joint)

assert mass_fe == ONE
assert mass_joint == ONE

assert risk_fe == rf
assert risk_joint == rj


def print_tree(node, indent=0):

    prefix = " " * indent

    print(
        prefix
        + node["path"]
        + " | action="
        + node["selected_action"]
        + " | risk="
        + node["optimal_risk"]
    )

    if "terminal_decision" in node:

        print(
            prefix
            + "  Decision: "
            + node["terminal_decision"]
        )

    for child in node["children"]:
        print_tree(child, indent+4)


df = pd.DataFrame(rows)

df.to_csv(
    OUT / "exact_counterexamples.csv",
    index=False
)

for name, tree in [
    ("fe_decision_tree", tree_fe),
    ("joint_decision_tree", tree_joint)
]:

    with open(OUT / f"{name}.json", "w") as f:
        json.dump(tree, f, indent=2)


report = {
    "arithmetic": "exact rational",
    "initial_belief": [str(x) for x in b0],
    "configurations": len(df),
    "strict_separation_cases": len(witnesses),
    "horizon": h,
    "false_acceptance_loss": str(cfa),
    "abstention_loss": str(ca),
    "fe_risk_exact": str(rf),
    "joint_risk_exact": str(rj),
    "gain_exact": str(gain),
    "gain_decimal": float(gain),
    "relative_gain": float(gain/rf),
    "fe_first": first_f,
    "joint_first": first_j,
    "fe_tree_probability_mass": str(mass_fe),
    "joint_tree_probability_mass": str(mass_joint),
    "tree_risk_verification": "PASS"
}

with open(OUT / "summary.json", "w") as f:
    json.dump(report, f, indent=2)

print("\nD-C01: EXACT SEQUENTIAL SEPARATION")
print("=" * 65)
print("Mathematical assertions: PASS")

for key, value in report.items():
    print(f"{key}: {value}")

print("\nRoot action values:")

for action in JOINT:

    value = action_value(
        b0, h, action, JOINT, cfa, ca
    )

    print(
        f"{action}: {value}"
        f" = {float(value):.12f}"
    )

print("\nFACTUAL+EVIDENCE OPTIMAL TREE:")
print_tree(tree_fe)

print("\nJOINT OPTIMAL TREE:")
print_tree(tree_joint)

print(f"\nResults: {OUT}")
print("\nD-C01 AND D-C02 COMPLETED")
