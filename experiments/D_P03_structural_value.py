from pathlib import Path
from itertools import product
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "D-P03"
FIGURES = ROOT / "figures" / "D-P03"

RESULTS.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)


# State ordering:
# (Y=0,G=0), (Y=0,G=1),
# (Y=1,G=0), (Y=1,G=1)
#
# G=0: independent origins
# G=1: one shared origin

Y = np.array([0, 0, 1, 1])
G = np.array([0, 1, 0, 1])


def initial_belief(r, n, rho):
    prior = np.where(G == 1, rho, 1-rho) * 0.5

    accuracy = np.where(Y == 1, r, 1-r)

    likelihood = np.where(
        G == 1,
        accuracy,
        accuracy ** n
    )

    weights = prior * likelihood

    return weights / weights.sum()


def risk(b, cfa, cfr, ca):
    p = b[Y == 1].sum()

    return min(
        cfa * (1-p),
        cfr * p,
        ca
    )


def probe_risk(b, variable, accuracy, cfa, cfr, ca):
    expected = 0.0

    for outcome in [0, 1]:

        likelihood = np.where(
            variable == outcome,
            accuracy,
            1-accuracy
        )

        weights = b * likelihood
        probability = weights.sum()

        if probability > 0:
            posterior = weights / probability

            expected += probability * risk(
                posterior, cfa, cfr, ca
            )

    return expected


# Basic mathematical checks
b = initial_belief(0.8, 3, 0.5)

assert np.isclose(b.sum(), 1.0)
assert np.all(b >= 0)

base = risk(b, 9, 1, 0.2)

assert np.isclose(
    probe_risk(b, Y, 0.5, 9, 1, 0.2),
    base
)

assert np.isclose(
    probe_risk(b, G, 0.5, 9, 1, 0.2),
    base
)

assert np.isclose(
    probe_risk(b, Y, 1.0, 9, 1, 0.2),
    0.0
)

rows = []

for r, n, rho, cfa, ca in product(
    [0.6, 0.7, 0.8, 0.9],
    [2, 3, 5, 10],
    [0.1, 0.3, 0.5, 0.7, 0.9],
    [1, 4, 9, 19],
    [0.1, 0.2, 0.4]
):

    b = initial_belief(r, n, rho)

    cfr = 1.0
    base = risk(b, cfa, cfr, ca)

    factual_values = {}
    structural_values = {}

    for af in [0.55, 0.65, 0.75, 0.85, 0.95]:
        factual_values[af] = base - probe_risk(
            b, Y, af, cfa, cfr, ca
        )

    for ast in [0.55, 0.65, 0.75, 0.85, 0.95, 1.0]:
        structural_values[ast] = base - probe_risk(
            b, G, ast, cfa, cfr, ca
        )

    for af, ast, cf, cs in product(
        factual_values,
        structural_values,
        [0.0, 0.005, 0.01, 0.02],
        [0.0, 0.005, 0.01, 0.02]
    ):

        evsi_f = factual_values[af]
        evsi_s = structural_values[ast]

        assert evsi_f >= -1e-10
        assert evsi_s >= -1e-10

        vf = evsi_f - cf
        vs = evsi_s - cs

        best = max(0.0, vf, vs)

        tol = 1e-10

        if best <= tol:
            choice = "STOP"
        elif abs(vf-vs) <= tol:
            choice = "TIE"
        elif vs > vf:
            choice = "STRUCTURAL"
        else:
            choice = "FACTUAL"

        factual_only = max(0.0, vf)
        joint_gain = best - factual_only

        rows.append((
            r, n, rho,
            b[G == 1].sum(),
            b[Y == 1].sum(),
            cfa, ca,
            af, ast, cf, cs,
            base, evsi_f, evsi_s,
            vf, vs, choice,
            joint_gain
        ))


columns = [
    "source_accuracy",
    "observations",
    "prior_shared_probability",
    "posterior_shared_probability",
    "posterior_truth",
    "false_acceptance_loss",
    "abstention_loss",
    "factual_accuracy",
    "structural_accuracy",
    "factual_cost",
    "structural_cost",
    "initial_risk",
    "factual_evsi",
    "structural_evsi",
    "factual_net_value",
    "structural_net_value",
    "optimal_choice",
    "joint_gain_over_factual_only"
]

df = pd.DataFrame(rows, columns=columns)

assert len(df) == 460800

assert (
    df.joint_gain_over_factual_only >= -1e-10
).all()

df.to_csv(
    RESULTS / "decision_value_grid.csv.gz",
    index=False,
    compression="gzip"
)

counts = df.optimal_choice.value_counts()

summary = {
    "configurations": int(len(df)),
    "structural_preferred": int(
        counts.get("STRUCTURAL", 0)
    ),
    "factual_preferred": int(
        counts.get("FACTUAL", 0)
    ),
    "stop_preferred": int(
        counts.get("STOP", 0)
    ),
    "ties": int(counts.get("TIE", 0)),
    "maximum_structural_evsi": float(
        df.structural_evsi.max()
    ),
    "maximum_joint_gain": float(
        df.joint_gain_over_factual_only.max()
    ),
    "mean_joint_gain": float(
        df.joint_gain_over_factual_only.mean()
    )
}

with open(RESULTS / "summary.json", "w") as f:
    json.dump(summary, f, indent=2)

# Strict structural advantage under equal costs
matched = df[
    np.isclose(df.factual_cost, df.structural_cost)
]

matched_structural = matched[
    matched.optimal_choice == "STRUCTURAL"
]

# Strict structural advantage under equal probe
# accuracy and equal costs
equal = matched[
    np.isclose(
        matched.factual_accuracy,
        matched.structural_accuracy
    )
]

equal_structural = equal[
    equal.optimal_choice == "STRUCTURAL"
]

matched_structural.nlargest(
    100, "joint_gain_over_factual_only"
).to_csv(
    RESULTS / "matched_cost_structural_advantage.csv",
    index=False
)

equal_structural.nlargest(
    100, "joint_gain_over_factual_only"
).to_csv(
    RESULTS / "matched_cost_accuracy_advantage.csv",
    index=False
)

# Figure: structural preference by probe accuracy
subset = matched.copy()

subset["structural_preferred"] = (
    subset.optimal_choice == "STRUCTURAL"
)

heatmap = subset.pivot_table(
    index="structural_accuracy",
    columns="factual_accuracy",
    values="structural_preferred",
    aggfunc="mean"
)

heatmap.to_csv(
    RESULTS / "structural_preference_heatmap.csv"
)

fig, ax = plt.subplots(figsize=(8, 6))

im = ax.imshow(
    heatmap.values,
    origin="lower",
    aspect="auto",
    cmap="viridis",
    vmin=0,
    vmax=1
)

ax.set_xticks(
    range(len(heatmap.columns)),
    heatmap.columns
)

ax.set_yticks(
    range(len(heatmap.index)),
    heatmap.index
)

ax.set_xlabel("Factual probe accuracy")
ax.set_ylabel("Structural probe accuracy")
ax.set_title("Structural verification preference")

fig.colorbar(
    im, ax=ax,
    label="Fraction of matched-cost configurations"
)

fig.tight_layout()

fig.savefig(
    FIGURES / "structural_preference.png",
    dpi=600,
    bbox_inches="tight"
)

plt.close(fig)

print("\nD-P03: STRUCTURAL VERIFICATION VALUE")
print("=" * 60)
print("Mathematical assertions: PASS")

for key, value in summary.items():
    print(f"{key}: {value}")

print("\nPolicy distribution (%):")
print(
    (df.optimal_choice.value_counts(
        normalize=True
    ) * 100).round(4).to_string()
)

print("\nMatched-cost analysis:")
print(f"Configurations: {len(matched):,}")
print(
    f"Structural preferred: "
    f"{len(matched_structural):,}"
)

print("\nMatched-cost and matched-accuracy analysis:")
print(f"Configurations: {len(equal):,}")
print(
    f"Structural preferred: "
    f"{len(equal_structural):,}"
)

print("\nStrongest matched-cost structural cases:")

show = [
    "source_accuracy",
    "observations",
    "prior_shared_probability",
    "false_acceptance_loss",
    "abstention_loss",
    "factual_accuracy",
    "structural_accuracy",
    "factual_cost",
    "factual_net_value",
    "structural_net_value",
    "joint_gain_over_factual_only"
]

print(
    matched_structural.nlargest(
        5, "joint_gain_over_factual_only"
    )[show].round(6).to_string(index=False)
)

print(f"\nResults: {RESULTS}")
print(f"Figures: {FIGURES}")
print("\nD-P03 COMPLETED")
