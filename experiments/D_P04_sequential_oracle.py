from pathlib import Path
from itertools import product
from functools import lru_cache
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "D-P04"
OUT.mkdir(parents=True, exist_ok=True)

Y = np.array([0, 0, 1, 1])
G = np.array([0, 1, 0, 1])

TOL = 1e-9


def initial_belief(r, n, rho):

    prior = 0.5 * np.where(G == 1, rho, 1-rho)

    accuracy = np.where(Y == 1, r, 1-r)

    likelihood = np.where(
        G == 1, accuracy, accuracy**n
    )

    weights = prior * likelihood

    return weights / weights.sum()


def terminal_risk(b, cfa, ca):

    p = b[Y == 1].sum()

    return min(
        cfa * (1-p),
        p,
        ca
    )


def make_channels(af, ast, ri, rd):

    factual = np.where(
        Y == 1, af, 1-af
    )

    structural = np.where(
        G == 1, ast, 1-ast
    )

    reliability = np.where(
        G == 0, ri, rd
    )

    evidence = np.where(
        Y == 1,
        reliability,
        1-reliability
    )

    return {
        "F": factual,
        "S": structural,
        "E": evidence
    }


def solve(b, horizon, channels, allowed, cfa, ca):

    @lru_cache(maxsize=None)
    def recurse(state, h):

        belief = np.asarray(state)

        best = terminal_risk(
            belief, cfa, ca
        )

        choice = "STOP"

        if h == 0:
            return best, choice

        for action in allowed:

            positive = channels[action]
            expected = 0.0

            for outcome in [0, 1]:

                likelihood = (
                    positive if outcome == 1
                    else 1-positive
                )

                weights = belief * likelihood
                probability = weights.sum()

                if probability <= 0:
                    continue

                posterior = weights / probability

                value, _ = recurse(
                    tuple(posterior),
                    h-1
                )

                expected += probability * value

            if expected < best-TOL:

                best = expected
                choice = action

        return best, choice

    return recurse(tuple(b), horizon)


# Mathematical verification

b = initial_belief(0.8, 3, 0.5)

assert np.isclose(b.sum(), 1)
assert np.all(b >= 0)

channels = make_channels(
    0.8, 0.8, 0.95, 0.5
)

base = terminal_risk(b, 9, 0.2)

zero, _ = solve(
    b, 0, channels,
    ("F", "S", "E"), 9, 0.2
)

assert np.isclose(zero, base)

perfect = make_channels(
    1.0, 0.8, 0.95, 0.5
)

perfect_risk, _ = solve(
    b, 1, perfect,
    ("F",), 9, 0.2
)

assert np.isclose(perfect_risk, 0)


# Main parameter grid

rows = []

for r, n, rho, a, ri, rd, cfa, ca in product(
    [0.7, 0.8, 0.9],
    [2, 5],
    [0.1, 0.5, 0.9],
    [0.65, 0.8],
    [0.85, 0.95],
    [0.5, 0.6],
    [4, 19],
    [0.2, 0.4]
):

    b = initial_belief(r, n, rho)

    # Matched factual and structural accuracy
    channels = make_channels(
        a, a, ri, rd
    )

    base = terminal_risk(
        b, cfa, ca
    )

    previous_joint = base

    for h in [1, 2, 3]:

        rf, first_f = solve(
            b, h, channels,
            ("F",), cfa, ca
        )

        rfe, first_fe = solve(
            b, h, channels,
            ("F", "E"), cfa, ca
        )

        rj, first_j = solve(
            b, h, channels,
            ("F", "E", "S"), cfa, ca
        )

        assert rf <= base + TOL
        assert rfe <= rf + TOL
        assert rj <= rfe + TOL
        assert rj <= previous_joint + TOL

        # One-step Blackwell boundary
        if h == 1:
            assert np.isclose(
                rj, rfe, atol=TOL, rtol=0
            )

        previous_joint = rj

        gain = rfe-rj

        rows.append({
            "source_accuracy": r,
            "observations": n,
            "prior_shared_probability": rho,
            "posterior_shared_probability":
                b[G == 1].sum(),
            "posterior_truth":
                b[Y == 1].sum(),
            "matched_probe_accuracy": a,
            "independent_evidence_accuracy": ri,
            "dependent_evidence_accuracy": rd,
            "false_acceptance_loss": cfa,
            "abstention_loss": ca,
            "horizon": h,
            "stop_risk": base,
            "factual_only_risk": rf,
            "factual_evidence_risk": rfe,
            "joint_risk": rj,
            "factual_first": first_f,
            "factual_evidence_first": first_fe,
            "joint_first": first_j,
            "structural_incremental_gain": gain,
            "strict_structural_gain": gain > TOL
        })


df = pd.DataFrame(rows)

assert len(df) == 1728

df.to_csv(
    OUT / "sequential_oracle_grid.csv",
    index=False
)

summary = df.groupby("horizon").agg(
    configurations=("joint_risk", "size"),
    mean_stop_risk=("stop_risk", "mean"),
    mean_factual_risk=("factual_only_risk", "mean"),
    mean_factual_evidence_risk=(
        "factual_evidence_risk", "mean"
    ),
    mean_joint_risk=("joint_risk", "mean"),
    strict_structural_cases=(
        "strict_structural_gain", "sum"
    ),
    mean_structural_gain=(
        "structural_incremental_gain", "mean"
    ),
    maximum_structural_gain=(
        "structural_incremental_gain", "max"
    )
)

summary.to_csv(
    OUT / "horizon_summary.csv"
)

strict = df[df.strict_structural_gain]

strict.to_csv(
    OUT / "strict_structural_advantage.csv",
    index=False
)

first_actions = pd.crosstab(
    df.horizon,
    df.joint_first
)

first_actions.to_csv(
    OUT / "first_action_distribution.csv"
)

report = {
    "configurations": int(len(df)),
    "strict_structural_cases": int(len(strict)),
    "maximum_structural_gain": float(
        df.structural_incremental_gain.max()
    ),
    "structural_first_cases": int(
        (df.joint_first == "S").sum()
    ),
    "one_step_dominance_violations": int(
        df.loc[
            df.horizon == 1,
            "strict_structural_gain"
        ].sum()
    )
}

with open(OUT / "summary.json", "w") as f:
    json.dump(report, f, indent=2)

print("\nD-P04: EXACT SEQUENTIAL ACQUISITION ORACLE")
print("=" * 65)
print("Mathematical assertions: PASS")

for key, value in report.items():
    print(f"{key}: {value}")

print("\nSummary by horizon:")
print(summary.round(8).to_string())

print("\nFirst-action distribution:")
print(first_actions.to_string())

print("\nStrongest structural advantage cases:")

columns = [
    "horizon",
    "source_accuracy",
    "observations",
    "prior_shared_probability",
    "matched_probe_accuracy",
    "independent_evidence_accuracy",
    "dependent_evidence_accuracy",
    "factual_evidence_risk",
    "joint_risk",
    "structural_incremental_gain",
    "joint_first"
]

print(
    strict.nlargest(
        10, "structural_incremental_gain"
    )[columns].round(8).to_string(index=False)
)

print(f"\nResults: {OUT}")
print("\nD-P04 COMPLETED")
