from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.special import xlogy
from scipy.stats import spearmanr
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path.cwd()
SOURCE = ROOT / "results" / "D-P04" / "sequential_oracle_grid.csv"
OUT = ROOT / "results" / "D-A01-1"
FIG = ROOT / "figures" / "D-A01-1"

OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

TOL = 1e-9

print("=" * 70)
print("DAVA V1 - D-A01.1 ANCESTRY-RELEVANCE DIAGNOSTICS")
print("=" * 70)

if not SOURCE.is_file():
    raise FileNotFoundError(SOURCE)

df = pd.read_csv(SOURCE)

required = [
    "source_accuracy",
    "observations",
    "prior_shared_probability",
    "posterior_shared_probability",
    "posterior_truth",
    "matched_probe_accuracy",
    "independent_evidence_accuracy",
    "dependent_evidence_accuracy",
    "false_acceptance_loss",
    "abstention_loss",
    "horizon",
    "factual_evidence_risk",
    "joint_risk",
]

missing = sorted(set(required) - set(df.columns))

if missing:
    raise ValueError(f"Missing columns: {missing}")

if not np.isfinite(df[required].to_numpy(dtype=float)).all():
    raise ValueError("Non-finite input values detected")

r = df["source_accuracy"].to_numpy(dtype=float)
n = df["observations"].to_numpy(dtype=int)
rho = df["prior_shared_probability"].to_numpy(dtype=float)

# State order:
# (Y=0,G=0), (Y=0,G=1),
# (Y=1,G=0), (Y=1,G=1)

weights = np.column_stack([
    0.5 * (1-rho) * (1-r)**n,
    0.5 * rho * (1-r),
    0.5 * (1-rho) * r**n,
    0.5 * rho * r,
])

b = weights / weights.sum(axis=1, keepdims=True)

p = b[:, 2] + b[:, 3]
g = b[:, 1] + b[:, 3]

truth_error = float(np.max(np.abs(
    p - df["posterior_truth"].to_numpy()
)))

ancestry_error = float(np.max(np.abs(
    g - df["posterior_shared_probability"].to_numpy()
)))

normalisation_error = float(np.max(np.abs(
    b.sum(axis=1) - 1.0
)))

assert truth_error < TOL
assert ancestry_error < TOL
assert normalisation_error < TOL

ri = df["independent_evidence_accuracy"].to_numpy()
rd = df["dependent_evidence_accuracy"].to_numpy()
a = df["matched_probe_accuracy"].to_numpy()

cfa = df["false_acceptance_loss"].to_numpy()
ca = df["abstention_loss"].to_numpy()

# Preliminary D-P04 model uses C_FR = 1.
cfr = 1.0

tau0 = cfa / (cfa + cfr)
tau_r = np.minimum(tau0, ca / cfr)
tau_a = np.maximum(tau0, 1.0 - ca / cfa)

entropy = -(
    xlogy(g, g) + xlogy(1-g, 1-g)
)

reliability_gap = np.abs(ri-rd)

reliability_variance = (
    g * (1-g) * (ri-rd)**2
)

boundary_distance = np.minimum(
    np.abs(p-tau_r),
    np.abs(p-tau_a),
)

# Product of posterior marginals.
independent_b = np.column_stack([
    (1-p)*(1-g),
    (1-p)*g,
    p*(1-g),
    p*g,
])

# Mutual information in nats.
mi = np.sum(
    xlogy(b, b) - xlogy(b, independent_b),
    axis=1,
)

mi = np.maximum(mi, 0.0)

gain = (
    df["factual_evidence_risk"].to_numpy()
    - df["joint_risk"].to_numpy()
)

assert float(gain.min()) >= -TOL

gain = np.maximum(gain, 0.0)
positive = (gain > TOL).astype(int)

features = {
    "posterior_ancestry": g,
    "ancestry_entropy": entropy,
    "reliability_gap": reliability_gap,
    "reliability_variance": reliability_variance,
    "structural_probe_accuracy": a,
    "decision_boundary_distance": boundary_distance,
    "truth_ancestry_mi": mi,
    "acquisition_horizon": df["horizon"].to_numpy(),
}

# Preserve source configuration and add diagnostics.
result = df.copy()

for i, name in enumerate([
    "belief_y0_g0",
    "belief_y0_g1",
    "belief_y1_g0",
    "belief_y1_g1",
]):
    result[name] = b[:, i]

for name, values in features.items():
    result[name] = values

result["optimal_structural_gain"] = gain
result["positive_structural_gain"] = positive
result["rejection_threshold"] = tau_r
result["acceptance_threshold"] = tau_a

result.to_csv(
    OUT / "diagnostic_grid.csv",
    index=False,
)

# A smaller boundary distance is hypothesised
# to indicate greater decision sensitivity.
directions = {
    "decision_boundary_distance": -1.0,
}

records = []

# Report pooled and horizon-specific associations.
for horizon in ["ALL", 1, 2, 3]:

    if horizon == "ALL":
        mask = np.ones(len(df), dtype=bool)
    else:
        mask = df["horizon"].to_numpy() == horizon

    y = positive[mask]
    target = gain[mask]

    for name, values in features.items():

        x = np.asarray(values)[mask]
        score = directions.get(name, 1.0) * x

        if np.unique(x).size > 1 and np.unique(target).size > 1:
            correlation = float(
                spearmanr(x, target).statistic
            )
        else:
            correlation = np.nan

        if np.unique(y).size == 2:
            auc = float(roc_auc_score(y, score))
            ap = float(average_precision_score(y, score))
        else:
            auc = np.nan
            ap = np.nan

        records.append({
            "horizon": horizon,
            "predictor": name,
            "configurations": int(mask.sum()),
            "positive_cases": int(y.sum()),
            "positive_prevalence": float(y.mean()),
            "spearman_rho": correlation,
            "roc_auc": auc,
            "average_precision": ap,
        })

diagnostics = pd.DataFrame(records)

diagnostics.to_csv(
    OUT / "predictor_performance.csv",
    index=False,
)

horizon_summary = (
    result.groupby("horizon")
    .agg(
        configurations=("positive_structural_gain", "size"),
        positive_cases=("positive_structural_gain", "sum"),
        positive_prevalence=("positive_structural_gain", "mean"),
        mean_gain=("optimal_structural_gain", "mean"),
        max_gain=("optimal_structural_gain", "max"),
    )
    .reset_index()
)

horizon_summary.to_csv(
    OUT / "horizon_summary.csv",
    index=False,
)

# Plot reliability heterogeneity against
# exact optimal structural gain.
fig, ax = plt.subplots(figsize=(7.5, 5.2))

for h in sorted(result["horizon"].unique()):
    subset = result[result["horizon"] == h]
    ax.scatter(
        subset["reliability_variance"],
        subset["optimal_structural_gain"],
        s=16,
        alpha=0.55,
        label=f"Horizon {h}",
    )

ax.set_xlabel("Ancestry-conditioned reliability variance")
ax.set_ylabel("Optimal incremental structural benefit")
ax.legend()
ax.grid(alpha=0.2)

fig.tight_layout()
fig.savefig(
    FIG / "reliability_variance_vs_gain.png",
    dpi=600,
    bbox_inches="tight",
)
plt.close(fig)

# Pooled exploratory average precision.
pooled = diagnostics[
    diagnostics["horizon"] == "ALL"
].sort_values("average_precision")

fig, ax = plt.subplots(figsize=(8, 5.2))

ax.barh(
    pooled["predictor"],
    pooled["average_precision"],
)

ax.axvline(
    positive.mean(),
    linestyle="--",
    label="Positive-class prevalence",
)

ax.set_xlabel("Average precision")
ax.legend()
ax.grid(axis="x", alpha=0.2)

fig.tight_layout()
fig.savefig(
    FIG / "diagnostic_average_precision.png",
    dpi=600,
    bbox_inches="tight",
)
plt.close(fig)

summary = {
    "experiment": "D-A01.1",
    "status": "PASS",
    "configurations": int(len(df)),
    "positive_structural_cases": int(positive.sum()),
    "positive_prevalence": float(positive.mean()),
    "maximum_structural_gain": float(gain.max()),
    "mean_structural_gain": float(gain.mean()),
    "maximum_truth_posterior_error": truth_error,
    "maximum_ancestry_posterior_error": ancestry_error,
    "maximum_normalisation_error": normalisation_error,
    "predictor_count": len(features),
    "independent_test_evaluation": False,
    "analysis_type": "exploratory",
}

with open(OUT / "summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print("\nSUMMARY")
print(json.dumps(summary, indent=2))

print("\nHORIZON SUMMARY")
print(horizon_summary.to_string(index=False))

print("\nPOOLED PREDICTOR PERFORMANCE")
print(
    diagnostics[diagnostics["horizon"] == "ALL"]
    .sort_values("average_precision", ascending=False)
    .to_string(index=False)
)

print("\nHORIZON 2 AND 3 PREDICTOR PERFORMANCE")
print(
    diagnostics[diagnostics["horizon"].isin([2, 3])]
    .sort_values(
        ["horizon", "average_precision"],
        ascending=[True, False],
    )
    .to_string(index=False)
)

print("\nResults:", OUT)
print("Figures:", FIG)
print("\nD-A01.1: PASS")
