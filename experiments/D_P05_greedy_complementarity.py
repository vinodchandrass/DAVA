from pathlib import Path
from functools import lru_cache
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "D-P05"
FIG = ROOT / "figures" / "D-P05"

OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

Y = np.array([0, 0, 1, 1])
G = np.array([0, 1, 0, 1])
TOL = 1e-9

source = pd.read_csv(
    ROOT / "results" / "D-P04"
    / "sequential_oracle_grid.csv"
)

assert len(source) == 1728


def initial_belief(r, n, rho):

    prior = 0.5 * np.where(
        G == 1, rho, 1-rho
    )

    accuracy = np.where(
        Y == 1, r, 1-r
    )

    likelihood = np.where(
        G == 1, accuracy, accuracy**n
    )

    weights = prior * likelihood

    return weights / weights.sum()


def risk(b, cfa, ca):

    p = b[Y == 1].sum()

    return min(
        cfa * (1-p),
        p,
        ca
    )


def channels_for(row):

    a = row.matched_probe_accuracy

    reliability = np.where(
        G == 0,
        row.independent_evidence_accuracy,
        row.dependent_evidence_accuracy
    )

    return {
        "F": np.where(Y == 1, a, 1-a),
        "S": np.where(G == 1, a, 1-a),
        "E": np.where(
            Y == 1,
            reliability,
            1-reliability
        )
    }


def branches(b, channel):

    for outcome in [0, 1]:

        likelihood = (
            channel if outcome == 1
            else 1-channel
        )

        weights = b * likelihood
        probability = weights.sum()

        if probability > 0:

            yield (
                probability,
                weights / probability
            )


def one_step(b, action, channels, cfa, ca):

    return sum(
        probability * risk(post, cfa, ca)
        for probability, post in branches(
            b, channels[action]
        )
    )


def greedy(b, horizon, channels,
           allowed, cfa, ca):

    @lru_cache(maxsize=None)
    def recurse(state, h):

        belief = np.asarray(state)
        base = risk(belief, cfa, ca)

        if h == 0:
            return base, "STOP"

        best = base
        choice = "STOP"

        for action in allowed:

            value = one_step(
                belief, action,
                channels, cfa, ca
            )

            if value < best-TOL:

                best = value
                choice = action

        if choice == "STOP":
            return base, choice

        expected = 0.0

        for probability, post in branches(
            belief, channels[choice]
        ):

            value, _ = recurse(
                tuple(post), h-1
            )

            expected += probability * value

        return expected, choice

    return recurse(tuple(b), horizon)


def fixed_sequence_risk(
    b, sequence, channels, cfa, ca
):

    if not sequence:
        return risk(b, cfa, ca)

    action = sequence[0]

    return sum(
        probability * fixed_sequence_risk(
            post,
            sequence[1:],
            channels,
            cfa,
            ca
        )
        for probability, post in branches(
            b, channels[action]
        )
    )


rows = []

for row in source.itertuples(index=False):

    b = initial_belief(
        row.source_accuracy,
        row.observations,
        row.prior_shared_probability
    )

    channels = channels_for(row)

    h = int(row.horizon)
    cfa = row.false_acceptance_loss
    ca = row.abstention_loss

    base = risk(b, cfa, ca)

    gf, first_gf = greedy(
        b, h, channels,
        ("F", "E"), cfa, ca
    )

    gj, first_gj = greedy(
        b, h, channels,
        ("F", "E", "S"), cfa, ca
    )

    of = row.factual_evidence_risk
    oj = row.joint_risk

    assert np.isclose(
        base, row.stop_risk
    )

    assert gf >= of-TOL
    assert gj >= oj-TOL

    if h == 1:

        assert np.isclose(
            gf, of, atol=TOL, rtol=0
        )

        assert np.isclose(
            gj, oj, atol=TOL, rtol=0
        )

    value_s = base - one_step(
        b, "S", channels, cfa, ca
    )

    value_e = base - one_step(
        b, "E", channels, cfa, ca
    )

    risk_se = fixed_sequence_risk(
        b, ("S", "E"),
        channels, cfa, ca
    )

    risk_es = fixed_sequence_risk(
        b, ("E", "S"),
        channels, cfa, ca
    )

    # Fixed observation channels commute
    # under conditional independence.
    assert np.isclose(
        risk_se, risk_es, atol=TOL
    )

    value_se = base-risk_se

    complementarity = (
        value_se-value_s-value_e
    )

    record = row._asdict()

    record.update({
        "greedy_fe_risk": gf,
        "greedy_joint_risk": gj,
        "greedy_fe_first": first_gf,
        "greedy_joint_first": first_gj,
        "greedy_fe_regret": gf-of,
        "greedy_joint_regret": gj-oj,
        "greedy_joint_failure":
            gj-oj > TOL,
        "greedy_structural_gain": gf-gj,
        "structural_evsi": value_s,
        "evidence_evsi": value_e,
        "joint_sequence_evsi": value_se,
        "structural_complementarity":
            complementarity,
        "positive_complementarity":
            complementarity > TOL,
        "zero_myopic_structural_value":
            value_s <= TOL,
        "oracle_structural_first":
            row.joint_first == "S",
        "missed_structural_first":
            row.joint_first == "S"
            and first_gj != "S"
    })

    rows.append(record)


df = pd.DataFrame(rows)

assert len(df) == 1728

df.to_csv(
    OUT / "greedy_comparison.csv",
    index=False
)

summary = df.groupby("horizon").agg(
    configurations=("joint_risk", "size"),
    greedy_fe_mean=("greedy_fe_risk", "mean"),
    greedy_joint_mean=(
        "greedy_joint_risk", "mean"
    ),
    oracle_fe_mean=(
        "factual_evidence_risk", "mean"
    ),
    oracle_joint_mean=("joint_risk", "mean"),
    greedy_failure_cases=(
        "greedy_joint_failure", "sum"
    ),
    mean_greedy_regret=(
        "greedy_joint_regret", "mean"
    ),
    max_greedy_regret=(
        "greedy_joint_regret", "max"
    ),
    missed_structural_first=(
        "missed_structural_first", "sum"
    )
)

summary.to_csv(
    OUT / "horizon_summary.csv"
)

# Complementarity is horizon-independent.
# Count each underlying configuration once.

unique = df[df.horizon == 2].copy()

assert len(unique) == 576

positive = unique[
    unique.positive_complementarity
]

latent_value = unique[
    unique.positive_complementarity
    & unique.zero_myopic_structural_value
]

positive.to_csv(
    OUT / "positive_complementarity.csv",
    index=False
)

latent_value.to_csv(
    OUT / "latent_structural_value.csv",
    index=False
)

failures = df[df.greedy_joint_failure]

failures.to_csv(
    OUT / "greedy_failure_cases.csv",
    index=False
)

report = {
    "configurations": int(len(df)),
    "unique_parameter_settings": int(len(unique)),
    "greedy_joint_failure_cases":
        int(len(failures)),
    "maximum_greedy_joint_regret":
        float(df.greedy_joint_regret.max()),
    "mean_greedy_joint_regret":
        float(df.greedy_joint_regret.mean()),
    "positive_complementarity_cases":
        int(len(positive)),
    "zero_myopic_positive_complementarity":
        int(len(latent_value)),
    "maximum_complementarity":
        float(unique.structural_complementarity.max()),
    "missed_structural_first_cases":
        int(df.missed_structural_first.sum()),
    "greedy_joint_worse_than_greedy_fe":
        int((df.greedy_structural_gain < -TOL).sum()),
    "oracle_dominance_violations":
        int((df.greedy_joint_regret < -TOL).sum())
}

with open(OUT / "summary.json", "w") as f:
    json.dump(report, f, indent=2)

# Figure 1: policy risk comparison

fig, ax = plt.subplots(figsize=(8, 5))

for column, label in [
    ("greedy_fe_mean", "Greedy FE"),
    ("greedy_joint_mean", "Greedy joint"),
    ("oracle_fe_mean", "Oracle FE"),
    ("oracle_joint_mean", "Oracle joint")
]:

    ax.plot(
        summary.index,
        summary[column],
        marker="o",
        label=label
    )

ax.set_xticks([1, 2, 3])
ax.set_xlabel("Acquisition horizon")
ax.set_ylabel("Mean terminal decision risk")
ax.legend()
ax.grid(alpha=0.2)

fig.tight_layout()

fig.savefig(
    FIG / "greedy_oracle_comparison.png",
    dpi=600, bbox_inches="tight"
)

plt.close(fig)

# Figure 2: complementarity distribution

fig, ax = plt.subplots(figsize=(8, 5))

ax.hist(
    unique.structural_complementarity,
    bins=40,
    edgecolor="black",
    linewidth=0.4
)

ax.axvline(0, linestyle="--")

ax.set_xlabel("Structural-evidence complementarity")
ax.set_ylabel("Number of configurations")

fig.tight_layout()

fig.savefig(
    FIG / "complementarity_distribution.png",
    dpi=600, bbox_inches="tight"
)

plt.close(fig)

print("\nD-P05: GREEDY FAILURE AND COMPLEMENTARITY")
print("=" * 65)
print("Mathematical assertions: PASS")

for key, value in report.items():
    print(f"{key}: {value}")

print("\nSummary by horizon:")
print(summary.round(8).to_string())

print("\nStrongest greedy failure cases:")

columns = [
    "horizon",
    "source_accuracy",
    "observations",
    "prior_shared_probability",
    "matched_probe_accuracy",
    "independent_evidence_accuracy",
    "dependent_evidence_accuracy",
    "greedy_joint_risk",
    "joint_risk",
    "greedy_joint_regret",
    "greedy_joint_first",
    "joint_first"
]

print(
    failures.nlargest(
        10, "greedy_joint_regret"
    )[columns].round(8).to_string(index=False)
)

print(f"\nResults: {OUT}")
print(f"Figures: {FIG}")
print("\nD-P05 COMPLETED")
