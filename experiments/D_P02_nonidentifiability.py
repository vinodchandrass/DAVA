from pathlib import Path
from itertools import product
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "D-P02"
FIGURES = ROOT / "figures" / "D-P02"

RESULTS.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

OUTCOMES = list(product([0, 1], repeat=2))


def independent_likelihood(x, y, r):
    return np.prod([
        r if xi == y else 1 - r
        for xi in x
    ])


def shared_likelihood(x, y, r):
    if x[0] != x[1]:
        return 0.0
    return r if x[0] == y else 1 - r


def mixture_likelihood(x, y, r, rho):
    return (
        rho * shared_likelihood(x, y, r)
        + (1 - rho) * independent_likelihood(x, y, r)
    )


def marginal(x, r, rho):
    return sum(
        0.5 * mixture_likelihood(x, y, r, rho)
        for y in [0, 1]
    )


def posterior(x, r, rho):
    numerator = 0.5 * mixture_likelihood(x, 1, r, rho)
    denominator = marginal(x, r, rho)
    return numerator / denominator if denominator > 0 else np.nan


# World A: independent sources with accuracy 0.80
r_a = 0.80
rho_a = 0.0

# World B: less accurate sources with partial shared ancestry
r_b = 0.60

# Match the marginal disagreement probability:
# (1-rho) * r * (1-r)
rho_b = 1 - (
    (1 - rho_a) * r_a * (1 - r_a)
    / (r_b * (1 - r_b))
)

assert 0 <= rho_b <= 1

rows = []

for x in OUTCOMES:
    ma = marginal(x, r_a, rho_a)
    mb = marginal(x, r_b, rho_b)

    pa = posterior(x, r_a, rho_a)
    pb = posterior(x, r_b, rho_b)

    rows.append({
        "observation": "".join(map(str, x)),
        "marginal_A": ma,
        "marginal_B": mb,
        "posterior_A": pa,
        "posterior_B": pb,
        "posterior_gap": abs(pa - pb)
    })

df = pd.DataFrame(rows)

# Exact observational equivalence
assert np.allclose(
    df.marginal_A, df.marginal_B, atol=1e-12
)

assert np.isclose(df.marginal_A.sum(), 1.0)
assert np.isclose(df.marginal_B.sum(), 1.0)

# Distinct posterior probabilities
assert df.posterior_gap.max() > 0.1

tv_distance = (
    0.5 * abs(df.marginal_A - df.marginal_B).sum()
)

posterior_gap = df.posterior_gap.max()
minimax_bound = posterior_gap / 2

# Decision disagreement at confidence threshold 0.80
threshold = 0.80

df["accept_A"] = df.posterior_A >= threshold
df["accept_B"] = df.posterior_B >= threshold

df["decision_disagreement"] = (
    df.accept_A != df.accept_B
)

disagreement_probability = df.loc[
    df.decision_disagreement, "marginal_A"
].sum()

df.to_csv(
    RESULTS / "observational_equivalence.csv",
    index=False
)

summary = {
    "world_A_accuracy": r_a,
    "world_A_shared_probability": rho_a,
    "world_B_accuracy": r_b,
    "world_B_shared_probability": rho_b,
    "total_variation_distance": float(tv_distance),
    "maximum_posterior_gap": float(posterior_gap),
    "pointwise_minimax_error_lower_bound": float(minimax_bound),
    "acceptance_threshold": threshold,
    "decision_disagreement_probability": float(
        disagreement_probability
    )
}

with open(RESULTS / "summary.json", "w") as f:
    json.dump(summary, f, indent=2)

# Figure 1: identical observable distributions
x = np.arange(len(df))
width = 0.35

fig, ax = plt.subplots(figsize=(7, 5))

ax.bar(
    x - width/2, df.marginal_A,
    width, label="World A"
)

ax.bar(
    x + width/2, df.marginal_B,
    width, label="World B"
)

ax.set_xticks(x, df.observation)
ax.set_xlabel("Observed evidence")
ax.set_ylabel("Marginal probability")
ax.set_title("Observational equivalence")
ax.legend()

fig.tight_layout()
fig.savefig(
    FIGURES / "observational_equivalence.png",
    dpi=600, bbox_inches="tight"
)
plt.close(fig)

# Figure 2: different latent truth posteriors
fig, ax = plt.subplots(figsize=(7, 5))

ax.bar(
    x - width/2, df.posterior_A,
    width, label="World A"
)

ax.bar(
    x + width/2, df.posterior_B,
    width, label="World B"
)

ax.axhline(
    threshold, linestyle="--",
    label="Acceptance threshold"
)

ax.set_xticks(x, df.observation)
ax.set_xlabel("Observed evidence")
ax.set_ylabel("Posterior probability of truth")
ax.set_ylim(0, 1.05)
ax.set_title("Different posteriors despite identical observations")
ax.legend()

fig.tight_layout()
fig.savefig(
    FIGURES / "posterior_nonidentifiability.png",
    dpi=600, bbox_inches="tight"
)
plt.close(fig)

print("\nD-P02: OBSERVATIONAL NON-IDENTIFIABILITY")
print("=" * 60)
print("Mathematical assertions: PASS")
print(df.round(8).to_string(index=False))

print("\nSummary:")
for key, value in summary.items():
    print(f"{key}: {value:.8f}")

print(f"\nResults: {RESULTS}")
print(f"Figures: {FIGURES}")
print("\nD-P02 COMPLETED")
