# DAVA manuscript V1.3 diagnostic extension (M10.4)

This directory supplements the unchanged historical public deposit at commit 062c64b12c11c634a045ec14a26fd62538b87ed1. The calculations were added in response to internal manuscript review, using exact rational arithmetic and archived outputs. No historical policy execution, LLM inference, refitting, source annotation or web retrieval was performed.

## Verification

From the repository root, use Python 3.11 or later:

    python verify_release.py --witness

or check the new exact extension independently:

    python diagnostics/V1.3/review_diagnostics.py --check-exact

Both modes use only the standard library and do not modify archived files. The exact output establishes structural-first preference at the original ancestry prior 0.10, shared-mode accuracy 0.50, 0.55 and 0.60, common cost 0.005 and horizon three, and checks positive-cost horizon non-monotonicity and executed depth-two degradation. The twenty points and strict margins are a local sensitivity calculation, not a global parameter characterization.

With NumPy and pandas installed, the following checks the publicly available archived Llama and Qwen policy grids and the frozen independent parameter-horizon design:

    python diagnostics/V1.3/review_diagnostics.py --check-public

This reaggregates recorded losses/posteriors and positive-case medians without executing the policies. It does not validate or reproduce the external claim-level data.

The complete diagnostic script also accepts the path to the verified private original archive as its first argument (run in a separate writable copy; the script writes the derived JSON beside itself). That mode reaggregates the original AVeriTeC and constructed-family replay outputs, including the 427 matched-claim bootstrap with 10,000 resamples and seed 20261221. The source archive, external claim-level records and caches, evidence texts, and reviewer submissions are not distributed. Access to eligible restricted materials is subject to applicable permissions. Thus the external and constructed-family statistics are publicly inspectable aggregates, not publicly reconstructible row-level analyses.

## Interpretation

- The supported-claim primary cap-three posterior medians were 0.4185, and maxima 0.6674 (independent) and 0.5458 (adaptive), below the original 0.9667 acceptance threshold. These numbers explain the threshold crossing, not the causal contribution of calibration or extraction.
- Relative acquisition saving was 20.64% (post hoc paired percentile 95% interval 18.51–22.78%); no affirmative-decision or noninferiority benefit is established.
- Paired sign tests exclude ties. Their two-sided p-values were 0.50 and 1.00; the Llama nominal and paired outcomes are identical. They do not establish a statistically reliable protection effect.
- The exact-copy structural-eligible count was 2,700, with no structural acquisitions. Natural-ancestry validation remains unresolved.

Code and documentation are MIT licensed; author-owned numerical and aggregate JSON outputs are CC BY 4.0. No third-party materials are redistributed. The original data and results remain pinned by the root manifest. These new diagnostic files do not resolve the historical environment lock or the missing exclusion workflow.
