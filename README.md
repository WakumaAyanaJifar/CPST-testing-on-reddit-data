# Testing the Cyber-Physical-Social-Thinking quadspace on Reddit data

Code, lexicons, de-identified author-level features, and results for:

> "Are the cyber-physical-social-thinking spaces separately measurable?
> A validation protocol and evidence from Reddit behavioural traces,"
> manuscript submitted, 2026.

The study examines whether the four CPST spaces (cyber, physical,
social, and thinking) can be measured separately using digital
behavioural traces. It analyses 935,329 Reddit records from 2,595
authors across eight communities (2023–2025) and evaluates indicator
reliability, separability, coupling, cross-method convergence,
predictive information, and circadian inference.

The CPST grouping exhibits stronger within-group associations than
random partitions. However, its separability relative to data-source
groupings depends on the assignment of boundary indicators.
Cross-method convergence varies with composite weighting, community
composition, posting role, and the substantive alignment of
behavioural and textual proxies.

The physical indicators distinguish daily activity rhythms from
posting tempo. Circadian estimates are evaluated through record-level
associations and comparisons with alternative offset assignments.

The findings support treating CPST indicator assignments as testable
measurement hypotheses. The relative contributions of trait and
method variance remain unresolved.

## Repository contents

| Folder | Contents |
|---|---|
| `scripts/` | Original analysis pipeline, from data collection to visualisation. |
| `lexicons/` | Lexicons and keyword lists used in the analysis. |
| `data/` | De-identified author-level features and data dictionary. |
| `results/` | Original machine-readable results, including JSON, CSV, and LaTeX tables. |
| `figures/` | Original publication figures in PDF and PNG formats. |
| `revision_20261223/` | Additional revision analyses, replication scripts, aggregate results, and documentation. |

## Original analysis pipeline

| Script | Role | Needs the private database? |
|---|---|---|
| `fomo_collector_v6.py` | Four-stage collection through the Reddit Data API | Creates it |
| `recover_and_expand.py` | Thread completion, author expansion, control cohort | Yes |
| `extract_cpst_features.py` | Builds the 71 initial features; supports split-half extraction and matching | Yes |
| `prepare_public_data.py` | Writes the de-identified files in `data/` | No (requires private feature files) |
| `analyze_spaces_v2.py` | Separability, canonical coupling, offset distribution, record-level validation | Only for the record-level test |
| `analyze_validity.py` | Reliability, partition test, known groups, redundancy | No |
| `mh_robustness.py` | Cluster bootstrap, anchor sensitivity, placebo-window analysis | Yes |
| `make_figures.py` | Original figures and corpus description table | Partially |
| `revision_analyses.py` | Physical subgroups, mapping sensitivity, half-sampling intervals, role-matched known groups, circadian subsample profile, automated-account screen | Partially (`--skip-db` runs public-data analyses) |
| `revision_b1_check.py` | Physical subgroup analysis with definitionally linked feature pairs excluded | No |
| `revision_b7_loadings.py` | Half-sample stability of canonical structure coefficients | No |
| `revision2_channel.py` | CPST versus data-channel partition, restricted null, cross-channel features, shared-component exclusion, conservative redundancy, and clustering benchmark | Only for lexicon counts (`--skip-db` runs the remaining analyses) |
| `revision3_checks.py` | Paired partition comparison, multitrait-multimethod analysis, rhythm/tempo construction checks, weekly reliability, and circadian offset baselines | Yes |
| `r4_power.py` | Model-based simulation of the sensitivity of decision rule R4 | No |
| `revision4_final.py` | Paired bootstrap of offset comparisons, social construction null, community-block replication, and MTMM positive control | Yes |

## Reproducing the original results from public data

Python 3.10 or later is required.

Install the dependencies:

```bash
pip install -r requirements.txt
```

Set the data directory.

Linux/macOS:

```bash
export CPST_BASE_DIR="$(pwd)/data"
```

Windows PowerShell:

```powershell
$env:CPST_BASE_DIR = "$PWD\data"
```

Run the original public-data analyses:

```bash
python scripts/analyze_validity.py
python scripts/analyze_spaces_v2.py --skip-records
python scripts/analyze_spaces_v2.py --drop-counts --tag _nocounts --skip-records
python scripts/analyze_spaces_v2.py --drop-counts --drop-partial --tag _core --skip-records

python scripts/revision_analyses.py --skip-db
python scripts/revision_b1_check.py
python scripts/revision_b7_loadings.py
python scripts/revision2_channel.py --skip-db
python scripts/r4_power.py
```

Week-block split halves are constructed from the private database:

```bash
python scripts/extract_cpst_features.py --half 1 --split week
python scripts/extract_cpst_features.py --half 2 --split week
```

Outputs are written to `data/paper1/`.

These analyses reproduce the original reliability, separability,
physical subgroup analysis, canonical coupling, known-groups validity,
redundancy, partition comparisons, mapping sensitivity, and offset
distribution results.

The original `revision_analyses.py` provides a numerical self-check
for the archived analysis specification.

Permutation and cross-validation procedures use fixed random seeds.
Small numerical differences may arise from differences in software
versions or computational environments.

The record-level circadian validation, circadian subsample profile,
and automated-account screen require access to individual records
and cannot be reproduced using the public author-level feature
files alone.

Archived outputs are available in:

- `results/mh_robustness.json`
- `results/mh_placebo.json`
- `results/results_v2.json`
- `results/revision_analyses.json`
- `results/revision2_channel.json`
- `results/revision3_checks.json`
- `results/revision4_final.json`

## Revised analyses (December 2026)

The `revision_20261223/` directory contains additional analyses
conducted during manuscript revision.

| Directory | Contents |
|---|---|
| `revision_20261223/R1/` | Alternative partition assignments, restricted permutation tests, paired comparisons, and expanded simulation analyses. |
| `revision_20261223/DB/` | Composite weighting sensitivity, community-composition and posting-role adjustment, lexical and behavioural facet comparisons, and within-author sleep-language validation. |
| `revision_20261223/weekly/` | Alternating-week reliability analyses, matched-cohort comparisons, component diagnostics, and reliability sensitivity analyses. |

The revised analyses include:

- Sensitivity to alternative assignments of boundary indicators.
- Expanded model-based simulations of decision rule R4.
- Paired author-level bootstrap intervals for convergence contrasts.
- Alternative composite weighting specifications.
- Sensitivity to community composition and posting role.
- Separate native-side and text-side convergence contrasts.
- Social convergence sensitivity to parent-link coverage.
- Within-author validation of time-specific first-person sleep expressions.
- Alternating-record and alternating-week reliability comparisons.
- Indicator-level correlations, component loadings, explained variance,
  and effective sample sizes.

The expanded simulation supersedes the simulation percentages
reported in the original manuscript. The archived code and its outputs
are retained for reproducibility.

Detailed reproduction instructions and aggregate results are provided
in the README files within the revision directory.

The original analysis files are preserved to maintain transparency
and reproducibility. For interpretation of the revised findings,
refer to the revised manuscript and supplementary materials.

## Data availability and reproducibility

The repository provides de-identified author-level features,
analysis scripts, lexicons, and aggregate results.

Analyses based exclusively on the public feature files can be
reproduced directly. Analyses requiring individual records,
private feature splits, or record-level lexical processing require
authorised access to the restricted research dataset.

Exact reproduction of those analyses is therefore conditional on
access to the required private inputs.

## What is not released, and why

To reduce the risk of re-identification, the following materials
are not publicly distributed:

- **Record text.** Individual sentences may be searchable and linked
  to their original authors.

- **Platform record identifiers.** These may allow retrieval of
  original usernames and record content. Access is subject to
  applicable data-use agreements and restrictions.

- **Author hashes and hashing salts.** Public feature files use
  randomly assigned identifiers instead of the original author hashes.

- **Exact timestamps.** Detailed posting timestamps, including
  first and last posting times, may increase re-identification risk.

- **Private databases, intermediate caches, and feature splits
  containing restricted identifiers.** These are not included in
  the public replication materials.

To collect a comparable corpus, configure the following environment
variables and use the collection scripts, subject to Reddit's current
access requirements and applicable research ethics obligations:

- `REDDIT_CLIENT_ID`
- `REDDIT_CLIENT_SECRET`

Credentials should not be stored in source code or committed to
the repository.

## Licence

Code is released under the MIT Licence (`LICENSE`).

Data, lexicons, results, and figures are released under Creative
Commons Attribution 4.0 (`LICENSE-DATA`), subject to applicable
third-party rights and data-use restrictions.

Use of the released materials must comply with applicable platform
terms and research ethics requirements.