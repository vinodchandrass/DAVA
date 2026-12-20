from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "D-P01"
FIGURES = ROOT / "figures" / "D-P01"

RESULTS.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)


def posterior(r, k, prior=0.5):
    """Exact posterior for k independent positive origins."""
    return float(expit(logit(prior) + k * logit(r)))


# Mathematical verification
assert np.isclose(posterior(0.8, 1), 0.8)
assert np.isclose(posterior(0.8, 3), 64 / 65)
assert np.isclose(posterior(0.5, 10), 0.5)
assert np.isclose(posterior(0.8, 0), 0.5)

rows = []

for r, n, prior in product(
    [0.55, 0.60, 0.70, 0.80, 0.90, 0.95],
    range(1, 21),
    [0.25, 0.50, 0.75]
):
    for k in range(1, n + 1):

        p_naive = posterior(r, n, prior)
        p_true = posterior(r, k, prior)

        assert p_naive >= p_true - 1e-12

        rows.append({
            "source_accuracy": r,
            "observations": n,
            "independent_origins": k,
            "prior": prior,
            "dependency_fraction": 1 - k / n,
            "naive_posterior": p_naive,
            "correct_posterior": p_true,
            "confidence_inflation": p_naive - p_true,
            "threshold_disagreement_90":
                p_naive >= 0.90 and p_true < 0.90,
            "threshold_disagreement_95":
                p_naive >= 0.95 and p_true < 0.95,
            "threshold_disagreement_99":
                p_naive >= 0.99 and p_true < 0.99
        })

df = pd.DataFrame(rows)

df.to_csv(
    RESULTS / "posterior_grid.csv",
    index=False
)

summary = df.groupby("source_accuracy").agg(
    configurations=("confidence_inflation", "size"),
    mean_inflation=("confidence_inflation", "mean"),
    maximum_inflation=("confidence_inflation", "max"),
    disagreement_90=("threshold_disagreement_90", "mean"),
    disagreement_95=("threshold_disagreement_95", "mean"),
    disagreement_99=("threshold_disagreement_99", "mean")
)

summary.to_csv(RESULTS / "summary.csv")

# Figure 1: posterior confidence under different ancestry
n_values = np.arange(1, 21)

fig, ax = plt.subplots(figsize=(8, 5))

for k in [1, 2, 3, 5, 10, 20]:
    values = [
        posterior(0.8, min(k, int(n)))
        for n in n_values
    ]
    ax.plot(n_values, values, marker="o",
            markersize=3, label=f"At most {k} origins")

ax.axhline(0.95, linestyle="--",
           label="Acceptance threshold (0.95)")

ax.set_xlabel("Number of agreeing observations")
ax.set_ylabel("Posterior probability")
ax.set_title("Posterior confidence under evidence dependence")
ax.set_ylim(0.75, 1.01)
ax.legend(fontsize=8)
ax.grid(alpha=0.2)

fig.tight_layout()
fig.savefig(
    FIGURES / "posterior_confidence.png",
    dpi=600, bbox_inches="tight"
)
plt.close(fig)

# Figure 2: confidence inflation
matrix = np.full((20, 20), np.nan)

for n in range(1, 21):
    for k in range(1, n + 1):
        matrix[k-1, n-1] = (
            posterior(0.8, n) - posterior(0.8, k)
        )

fig, ax = plt.subplots(figsize=(8, 6))

im = ax.imshow(
    matrix,
    origin="lower",
    aspect="auto",
    extent=[0.5, 20.5, 0.5, 20.5],
    cmap="viridis"
)

ax.set_xlabel("Agreeing observations")
ax.set_ylabel("Independent origins")
ax.set_title("Confidence inflation from hidden dependence")

fig.colorbar(im, ax=ax, label="Posterior overstatement")

fig.tight_layout()
fig.savefig(
    FIGURES / "confidence_inflation.png",
    dpi=600, bbox_inches="tight"
)
plt.close(fig)

print("\nD-P01: EXACT BAYESIAN VALIDATION")
print("=" * 55)
print("Mathematical assertions: PASS")
print(f"Configurations evaluated: {len(df):,}")
print(f"Maximum inflation: {df.confidence_inflation.max():.6f}")

print("\nReference case:")
print(f"Independent posterior: {posterior(0.8, 3):.6f}")
print(f"Copied-source posterior: {posterior(0.8, 1):.6f}")
print(f"Confidence inflation: "
      f"{posterior(0.8, 3)-posterior(0.8, 1):.6f}")

print("\nSummary by source accuracy:")
print(summary.round(6).to_string())

print(f"\nResults: {RESULTS}")
print(f"Figures: {FIGURES}")
print("\nD-P01 COMPLETED")
