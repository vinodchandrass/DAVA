from pathlib import Path
from functools import lru_cache
from time import perf_counter
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "D-P06"
FIG = ROOT / "figures" / "D-P06"

OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

Y = np.array([0, 0, 1, 1])
G = np.array([0, 1, 0, 1])
TOL = 1e-9

source = pd.read_csv(
    ROOT / "results" / "D-P04"
    / "sequential_oracle_grid.csv"
)

settings = source[
    source.horizon == 1
].copy()

assert len(settings) == 576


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


def terminal_risk(b, cfa, ca):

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


def evaluate_policy(
    b, horizon, depth,
    channels, allowed, cfa, ca
):

    start = perf_counter()

    @lru_cache(maxsize=None)
    def plan(state, d):

        belief = np.asarray(state)

        best = terminal_risk(
            belief, cfa, ca
        )

        choice = "STOP"

        if d == 0:
            return best, choice

        for action in allowed:

            expected = 0.0

            for probability, post in branches(
                belief, channels[action]
            ):

                value, _ = plan(
                    tuple(post), d-1
                )

                expected += probability * value

            if expected < best-TOL:

                best = expected
                choice = action

        return best, choice

    @lru_cache(maxsize=None)
    def rollout(state, remaining):

        belief = np.asarray(state)

        if remaining == 0:

            return (
                terminal_risk(
                    belief, cfa, ca
                ),
                0.0,
                0.0,
                "STOP"
            )

        d = min(depth, remaining)

        _, action = plan(state, d)

        if action == "STOP":

            return (
                terminal_risk(
                    belief, cfa, ca
                ),
                0.0,
                0.0,
                action
            )

        expected_risk = 0.0
        expected_calls = 1.0

        expected_structural = float(
            action == "S"
        )

        for probability, post in branches(
            belief, channels[action]
        ):

            value, calls, structural, _ = rollout(
                tuple(post), remaining-1
            )

            expected_risk += probability * value
            expected_calls += probability * calls
            expected_structural += (
                probability * structural
            )

        return (
            expected_risk,
            expected_calls,
            expected_structural,
            action
        )

    result = rollout(tuple(b), horizon)

    elapsed = perf_counter()-start

    return {
        "risk": result[0],
        "expected_calls": result[1],
        "expected_structural_calls": result[2],
        "first_action": result[3],
        "planning_states":
            plan.cache_info().misses,
        "rollout_states":
            rollout.cache_info().misses,
        "runtime_seconds": elapsed
    }


rows = []

for index, row in enumerate(
    settings.itertuples(index=False), 1
):

    b = initial_belief(
        row.source_accuracy,
        row.observations,
        row.prior_shared_probability
    )

    channels = channels_for(row)

    cfa = row.false_acceptance_loss
    ca = row.abstention_loss

    base = terminal_risk(
        b, cfa, ca
    )

    for h in [1, 2, 3, 4, 5]:

        policies = {
            "G_FE": (1, ("F", "E")),
            "G_JOINT": (1, ("F", "E", "S")),
            "L2_FE": (2, ("F", "E")),
            "L2_JOINT": (2, ("F", "E", "S")),
            "L3_FE": (3, ("F", "E")),
            "L3_JOINT": (3, ("F", "E", "S")),
            "O_FE": (h, ("F", "E")),
            "O_JOINT": (h, ("F", "E", "S"))
        }

        results = {}

        for name, (depth, allowed) in policies.items():

            results[name] = evaluate_policy(
                b, h, depth,
                channels, allowed,
                cfa, ca
            )

        oracle_fe = results["O_FE"]["risk"]
        oracle_joint = results["O_JOINT"]["risk"]

        assert oracle_joint <= oracle_fe+TOL

        for name, result in results.items():

            assert result["risk"] <= base+TOL

            assert result["expected_calls"] <= h+TOL

            assert (
                result["expected_structural_calls"]
                <= result["expected_calls"]+TOL
            )

            oracle = (
                oracle_joint
                if name.endswith("JOINT")
                else oracle_fe
            )

            assert result["risk"] >= oracle-TOL

        # Full-depth lookahead must equal the oracle.
        for depth in [1, 2, 3]:

            if depth >= h:

                prefix = (
                    "G" if depth == 1
                    else f"L{depth}"
                )

                for suffix in ["FE", "JOINT"]:

                    assert np.isclose(
                        results[
                            f"{prefix}_{suffix}"
                        ]["risk"],
                        results[
                            f"O_{suffix}"
                        ]["risk"],
                        atol=TOL,
                        rtol=0
                    )

        if h == 1:

            assert np.isclose(
                oracle_joint,
                oracle_fe,
                atol=TOL,
                rtol=0
            )

        record = row._asdict()
        record["horizon"] = h
        record["stop_risk"] = base

        for name, result in results.items():

            for key, value in result.items():

                record[f"{name}_{key}"] = value

        for prefix in ["G", "L2", "L3", "O"]:

            record[f"{prefix}_structural_gain"] = (
                results[f"{prefix}_FE"]["risk"]
                - results[f"{prefix}_JOINT"]["risk"]
            )

        for prefix in ["G", "L2", "L3"]:

            record[f"{prefix}_joint_regret"] = (
                results[f"{prefix}_JOINT"]["risk"]
                - oracle_joint
            )

        rows.append(record)

    if index % 50 == 0:

        print(
            f"Completed {index}/576 settings",
            flush=True
        )


df = pd.DataFrame(rows)

assert len(df) == 2880

# Independent cross-check against D-P04.

keys = [
    "source_accuracy",
    "observations",
    "prior_shared_probability",
    "matched_probe_accuracy",
    "independent_evidence_accuracy",
    "dependent_evidence_accuracy",
    "false_acceptance_loss",
    "abstention_loss",
    "horizon"
]

check = df[df.horizon <= 3].merge(
    source,
    on=keys,
    suffixes=("_new", "_old"),
    validate="one_to_one"
)

assert len(check) == 1728

assert np.allclose(
    check.O_JOINT_risk,
    check.joint_risk_old,
    atol=TOL,
    rtol=0
)

assert np.allclose(
    check.O_FE_risk,
    check.factual_evidence_risk_old,
    atol=TOL,
    rtol=0
)

df.to_csv(
    OUT / "lookahead_policy_grid.csv.gz",
    index=False,
    compression="gzip"
)

summary_rows = []

for h, group in df.groupby("horizon"):

    for name in [
        "G_FE", "G_JOINT",
        "L2_FE", "L2_JOINT",
        "L3_FE", "L3_JOINT",
        "O_FE", "O_JOINT"
    ]:

        oracle = (
            "O_JOINT"
            if name.endswith("JOINT")
            else "O_FE"
        )

        regret = (
            group[f"{name}_risk"]
            - group[f"{oracle}_risk"]
        )

        summary_rows.append({
            "horizon": h,
            "policy": name,
            "configurations": len(group),
            "mean_risk":
                group[f"{name}_risk"].mean(),
            "mean_regret": regret.mean(),
            "maximum_regret": regret.max(),
            "oracle_match_cases":
                int((regret <= TOL).sum()),
            "mean_expected_calls":
                group[
                    f"{name}_expected_calls"
                ].mean(),
            "mean_structural_calls":
                group[
                    f"{name}_expected_structural_calls"
                ].mean(),
            "mean_planning_states":
                group[
                    f"{name}_planning_states"
                ].mean(),
            "mean_runtime_seconds":
                group[
                    f"{name}_runtime_seconds"
                ].mean()
        })

summary = pd.DataFrame(summary_rows)

summary.to_csv(
    OUT / "policy_summary.csv",
    index=False
)

gain_rows = []

for h, group in df.groupby("horizon"):

    for prefix in ["G", "L2", "L3", "O"]:

        gain = group[
            f"{prefix}_structural_gain"
        ]

        gain_rows.append({
            "horizon": h,
            "policy": prefix,
            "positive_cases":
                int((gain > TOL).sum()),
            "negative_cases":
                int((gain < -TOL).sum()),
            "mean_gain": gain.mean(),
            "maximum_gain": gain.max(),
            "minimum_gain": gain.min()
        })

gains = pd.DataFrame(gain_rows)

gains.to_csv(
    OUT / "structural_gain_summary.csv",
    index=False
)

# Figure 1: policy risk

fig, ax = plt.subplots(figsize=(8, 5))

for name in [
    "G_JOINT", "L2_JOINT",
    "L3_JOINT", "O_JOINT"
]:

    subset = summary[
        summary.policy == name
    ]

    ax.plot(
        subset.horizon,
        subset.mean_risk,
        marker="o",
        label=name
    )

ax.set_xticks([1, 2, 3, 4, 5])
ax.set_xlabel("Acquisition horizon")
ax.set_ylabel("Mean terminal decision risk")
ax.legend()
ax.grid(alpha=0.2)

fig.tight_layout()

fig.savefig(
    FIG / "lookahead_risk.png",
    dpi=600, bbox_inches="tight"
)

plt.close(fig)

# Figure 2: structural contribution

fig, ax = plt.subplots(figsize=(8, 5))

for name in ["G", "L2", "L3", "O"]:

    subset = gains[
        gains.policy == name
    ]

    ax.plot(
        subset.horizon,
        subset.mean_gain,
        marker="o",
        label=name
    )

ax.axhline(0, linestyle="--")
ax.set_xticks([1, 2, 3, 4, 5])
ax.set_xlabel("Acquisition horizon")
ax.set_ylabel("Matched-depth structural gain")
ax.legend()

fig.tight_layout()

fig.savefig(
    FIG / "structural_gain.png",
    dpi=600, bbox_inches="tight"
)

plt.close(fig)

# Figure 3: computational trade-off

fig, ax = plt.subplots(figsize=(8, 5))

for name in [
    "G_JOINT", "L2_JOINT",
    "L3_JOINT", "O_JOINT"
]:

    subset = summary[
        summary.policy == name
    ]

    ax.plot(
        subset.horizon,
        subset.mean_planning_states,
        marker="o",
        label=name
    )

ax.set_yscale("log")
ax.set_xticks([1, 2, 3, 4, 5])
ax.set_xlabel("Acquisition horizon")
ax.set_ylabel("Mean planning-state evaluations")
ax.legend()

fig.tight_layout()

fig.savefig(
    FIG / "computational_tradeoff.png",
    dpi=600, bbox_inches="tight"
)

plt.close(fig)

report = {
    "configurations": int(len(df)),
    "unique_settings": int(len(settings)),
    "policies": 8,
    "policy_evaluations": int(len(df)*8),
    "D_P04_crosscheck_cases": int(len(check)),
    "oracle_dominance_violations": int(
        (df.O_structural_gain < -TOL).sum()
    ),
    "maximum_oracle_structural_gain":
        float(df.O_structural_gain.max()),
    "maximum_L2_structural_gain":
        float(df.L2_structural_gain.max()),
    "maximum_L3_structural_gain":
        float(df.L3_structural_gain.max())
}

with open(OUT / "summary.json", "w") as f:

    json.dump(report, f, indent=2)

print("\nD-P06: LIMITED LOOKAHEAD ACQUISITION")
print("=" * 65)
print("Mathematical assertions: PASS")

for key, value in report.items():

    print(f"{key}: {value}")

print("\nMean policy risk by horizon:")

print(
    summary.pivot(
        index="horizon",
        columns="policy",
        values="mean_risk"
    ).round(8).to_string()
)

print("\nStructural gain by matched planning depth:")

print(
    gains.round(8).to_string(index=False)
)

print("\nHorizon-five computational comparison:")

print(
    summary[
        summary.horizon == 5
    ].round(8).to_string(index=False)
)

print(f"\nResults: {OUT}")
print(f"Figures: {FIG}")
print("\nD-P06 COMPLETED")
