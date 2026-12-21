# DAVA: Dependency-Aware Verification under Limited Lookahead

**Companion artifact for:** *The Sequential Value of Evidence Ancestry: Dependency-Aware Verification under Limited Lookahead* (revised manuscript V1.3; proposed title).  
**Author:** Vinod Chandra S S, Department of Computer Science, University of Kerala, India.  
**Artifact version:** 1.4.0 (manuscript V1.3 diagnostic extension)

## Scope

DAVA studies when evidence ancestry is worth acquiring in sequential verification with limited lookahead. This repository contains the recovered historical experiment implementations and available numerical outputs, as well as an exact rational witness checker and the published aggregate tables. The evidence is substantially expanded, but full end-to-end reproduction remains conditional on recovering original missing files. The companion manuscript and Supplement V1.3 provide the formal model, proofs, protocols, reported comparisons, and limitations.

- `proof/`: the original standard-library rational arithmetic checker and its saved output.
- [diagnostics/V1.3/README.md](diagnostics/V1.3/README.md): exact positive-cost extension, local sensitivity, and post hoc archived-output diagnostics.
- `aggregates/`: preserved aggregate CSV/JSON evidence, including matched-budget comparisons, protection and textual-network experiments, AVeriTeC gold-evidence replay, controlled-copy replay, and sensitivity results.
- `experiments/`: 45 historical Python implementations (original bytes).
- `results/` and `archived_results/`: available numerical result files; large files are compressed losslessly and can be restored with the supplied utility.
- `figure_sources/`: five manuscript figure scripts, adapted to the repository layout.
- `audit/`: experiment register, source pins, manuscript mapping, execution order and documented missing inputs.
- [M09.11_RECOVERY.md](M09.11_RECOVERY.md): recovery verification, 13 saved-output reconciliations, remaining limits and controlled-data publication.
- [REPRODUCE.md](REPRODUCE.md): setup, figure reconstruction, and recovery instructions.
- `manifest.json`: source archive provenance and SHA-256 checksums for the released files.
- `verify_release.py`: offline integrity checking and optional exact-witness verification.
- `RESULTS_INDEX.md`: mapping from released aggregate files to the reported experiments.

## Quick start

Python 3.11 or later is recommended. The verification utilities use only the Python standard library. No API keys, model downloads, inference, GPU, or external services are needed.

After cloning or downloading the repository, open a terminal in its root:

```bash
python verify_release.py
python verify_release.py --witness
```

The first command checks file integrity and validates the saved rational witness's positive-cost bound. The second also executes the original and revised deterministic exact arithmetic checkers and compares their outputs with the archived JSON. This is verification of the mathematical witness, not a rerun of the empirical experiments. Sample output is a PASS status and the number of verified files; with `--witness` the exact output must also match.

To inspect the original witness independently:

```bash
python proof/DAVA_M03_exact_verification.py
```

The zero-price forced-first risks imply the positive common acquisition cost bound: min(F,E,2/5) - S = 8833/445000, and division by the three-query cap gives 8833/1335000. This strict sufficient bound is analytic; no new policy simulation is needed.

## Manuscript V1.3 diagnostic extension

Version 1.4.0 adds the 20-point local rational sensitivity analysis and checks of the positive acquisition cost 0.005. It also supplies archived-output aggregate posterior diagnostics, acquisition-saving intervals, paired sign tests and positive-case medians. These are post hoc manuscript-level analyses, not independent empirical replications. Their scope and commands are documented in [the diagnostic guide](diagnostics/V1.3/README.md). The previous controlled payload remains unchanged.

## Interpretation and availability

The aggregate tables are archived observations, not independent repeated trials. Multiple horizons, policies, cost settings and controlled variants reuse underlying configurations or claims. The AVeriTeC replay uses gold evidence; it is not a measurement of open-web retrieval or a validated real-world ancestry controller. No directed natural-ancestry edge was independently verified, and the semantic preparation pilot did not yield accepted scenarios. Results must be interpreted with the sampling design and the negative findings in the paper.

No external claim-level inputs or predictions, original source text, human reviewer submissions, reviewer identifiers, private caches, generated rejected evidence, or historical private archives are distributed. Numerical outputs for the controlled/synthetic experiments are included where recovered. The public artifact supports exact witness verification, figure reconstruction, and inspection of archived numerical results. Original frozen models, grids, corpora and caches were subsequently recovered and verified. Public controlled/synthetic payload transfer is documented in [the recovery report](M09.11_RECOVERY.md); restricted external data remain private. The historical D-A07.3-R1 sensitivity implementation and exact original execution environment remain unverified. There is no claim of a successful independent empirical rerun.

## License and citation

The author-approved code and repository documentation are licensed under MIT (see [LICENSE](LICENSE)). The author-owned aggregate tables and saved numerical results are licensed under CC BY 4.0 (see [DATA_LICENSE.md](DATA_LICENSE.md) and [LICENSE-CC-BY-4.0.txt](LICENSE-CC-BY-4.0.txt)). No third-party source-content rights are granted. AVeriTeC is a separate dataset; consult its original distribution for its terms.

Please cite the companion article when bibliographic details are available and cite this software/data artifact using [CITATION.cff](CITATION.cff). The artifact version is separate from the manuscript version; use the exact Git commit to identify the material inspected.
