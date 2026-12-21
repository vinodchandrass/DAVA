# Released evidence index

| Path under aggregates/ | Corresponding experiment and scope |
|---|---|
| D-A01-1/horizon_summary.csv | Development design: horizon-specific structural expansion gains |
| D-A01-3/horizon_summary.csv | Independent within-range design: structural-value frequency |
| D-A01-3/independent_model_performance.csv | Screening model performance on the independent design |
| D-A01-3/independent_screening_performance.csv | Budgeted screening coverage |
| D-A03-5C/aggregate_summary.csv | Matched per-decision state-cap comparisons |
| D-A03-5C/horizon_summary.csv | Horizon-specific state-cap comparisons |
| D-A04/summary.csv | Finite perturbation ensembles and conditional baseline-relative protection |
| D-A05-3/summary.csv | Simulated network loss and acquisition counts |
| D-A06-4/selected_aggregate.json | Llama 3.2 3B textual-network summaries and original paired intervals |
| D-A06-5/evaluation/selected_aggregate.json | Qwen3 4B summaries on the same synthetic networks |
| D-A07-3-A08/metrics.csv | AVeriTeC gold-evidence binary replay at original costs |
| D-A07-4BC/metrics.csv | Controlled-copy family policy replay |
| D-A08-R1/metrics.csv | Exploratory loss-function sensitivity |
| M09_1_reviewed_decision_counts.csv | Descriptive decision counts from preserved outcomes |

The experimental identifiers are unchanged. The CSVs copied from the source archive retain their original bytes. The selected model summaries preserve aggregate fields only; the reviewed decision-count table was derived descriptively from archived policy outcomes. The manifest records original member names and hashes without exposing omitted content.

All confidence intervals supplied in the released model summaries are the original reported intervals. The released aggregates do not include every interval, candidate exclusion table, raw record, or historical implementation reported in the companion article. See the article and supplement for complete reported numerical interpretation, including the alternate-resampling caveat in the external replay.


## V1.4.0 diagnostic extension

| Path | Scope |
|---|---|
| diagnostics/V1.3/exact_extension.json | Exact zero/positive-price witness, bounded-lookahead trace, horizon gains and twenty local sensitivity points |
| diagnostics/V1.3/review_diagnostics.json | Saved post hoc aggregate posterior summaries, paired acquisition bootstrap, paired sign tests, structural-eligible count and positive-case summaries |
| diagnostics/V1.3/review_diagnostics.py | Exact checker and read-only archived-output diagnostic calculations |

The additional post hoc confidence intervals are distinguished from the original archived intervals; no historical empirical experiment is repeated.
