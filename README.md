# VEIN: code and data for the manuscript

This archive contains the code, the data snapshot and the result files from which the numbers,
tables and figures of the manuscript "Counterfactual Attribution of Crypto Systemic Stress on a
Ledger-Specified Candidate Causal Graph: Methods and a Reproducible Benchmark" are generated.
The method is the VEIN pipeline: an observed on-chain flow graph between labelled entities, a
structural causal model fitted to hourly stress states, out-of-sample and counterfactual
attribution, and the uncertainty and robustness analyses reported in the manuscript.

## Contents

| Path | Purpose |
| --- | --- |
| `vein/` | Library: data layer (BigQuery SQL builders, cache and cost guard), entity labels, flow graph, stress panel, SCM fit, risk measures, uncertainty, out-of-sample and validation routines. |
| `run_*.py` | Analysis scripts. Each writes one or more files to `results/`. |
| `manuscript/make_figures.py` | Writes the figures to `manuscript/figures/`. |
| `manuscript/source/build_ms.py` | Fills the number tokens of `ms_template.tex` from `results/*.json`. |
| `manuscript/source/ms_template.tex` | Manuscript body with number tokens (`@@ID@@`). |
| `results/` | Result files used by the manuscript, the redistributable label table and the data snapshot. |
| `results/data_snapshot/` | Raw BigQuery and market inputs of every hourly and daily context, with a manifest. |
| `tests/` | Unit and regression tests. Run with `python -m pytest -q tests`. |
| `requirements.txt` | Python dependencies. |

## Requirements

* Python 3.13 (the archive was run with CPython 3.13).
* `pip install -r requirements.txt`
* `make_figures.py` also needs `matplotlib`.
* Rebuilding the data from BigQuery needs a Google Cloud project with the BigQuery API enabled. The
  reference rebuild billed about 621 GiB of query bytes over two billing months (the ledger is recorded
  in `results/data_build.json`). The BigQuery free tier includes 1 TiB of query processing per month.
  The rebuild is not needed for the offline run.

## Reproducing the results offline

Every analysis script can run without cloud access when the environment variable `VEIN_SNAPSHOT=1`
is set. In this mode the flows, prices and TVL series are read from `results/data_snapshot/`, which
holds the inputs exactly as the BigQuery rebuild produced them; `manifest.json` lists each file.
Run the scripts from the archive root, in this order:

| Step | Command | Writes | Feeds |
| --- | --- | --- | --- |
| 1 | `VEIN_SNAPSHOT=1 python run_best.py` | `results/final_results.json`, `results/hourly_scm_export.json` | main ranking, attribution, falsification, placebo and backtest results |
| 2 | `VEIN_SNAPSHOT=1 python run_evaluation.py` | `results/results.json` | entity-resolution statistics and daily backtests |
| 3 | `VEIN_SNAPSHOT=1 python run_uncertainty.py` | `results/uncertainty.json`, `results/uncertainty_draws.npz` | intervals for shares, ranks and attributions |
| 4 | `VEIN_SNAPSHOT=1 python run_uncertainty_decomp.py` | `results/uncertainty_decomposition.json`, `results/blocklen.json` | uncertainty decomposition and block-length sensitivity |
| 5 | `VEIN_SNAPSHOT=1 python run_oos.py` | `results/oos_r2.json`, `results/oos_r2_draws.npz` | out-of-sample R-squared and gains over the autoregressive benchmark |
| 6 | `VEIN_SNAPSHOT=1 python run_revision.py` | `results/revision.json` | edge-type falsification, lagged-flow comparison, resolution coverage |
| 7 | `VEIN_SNAPSHOT=1 python run_revision3.py` | `results/revision3.json` | latent-shock sensitivity |
| 8 | `VEIN_SNAPSHOT=1 python run_topk.py` | `results/topk_sensitivity.json` | sensitivity to the number of top-ranked entities |
| 9 | `VEIN_SNAPSHOT=1 python run_multievent.py` | `results/multievent.json` | FTX and USDC/SVB event analyses |
| 10 | `VEIN_SNAPSHOT=1 python run_coverage.py` | `results/coverage.json`, `results/coverage_v2.json` | label coverage of each extract |
| 11 | `VEIN_SNAPSHOT=1 python run_benchmark.py` | `results/benchmark.json` | benchmark risk measures and incremental gains |
| 12 | `VEIN_SNAPSHOT=1 python run_retail.py` | `results/retail.json` | retail-node aggregation checks |
| 13 | `VEIN_SNAPSHOT=1 python run_confounding.py` | `results/confounding.json` | confounding checks |
| 14 | `VEIN_SNAPSHOT=1 python run_analytics.py` | `results/analytics.json` | multiplier tightness and SCM diagnostics (needs steps 1, 2) |
| 15 | `VEIN_SNAPSHOT=1 python run_abduction_lesson.py` | `results/abduction_lesson.json` | abduction-mode comparison (needs steps 1, 3) |
| 16 | `VEIN_SNAPSHOT=1 python run_multiplicity.py` | `results/multiplicity.json` | multiplicity correction across ordered pairs (needs steps 1, 3, 5, 9) |

Some scripts also write Markdown summaries to `results/`. They are not part of the archive and are
regenerated on every run.

The data build (`run_build_data.py`) and the snapshot (`run_snapshot.py`) are not needed for this
order: the snapshot and the build outputs (`results/data_build.json`, `results/labels_open.csv.gz`)
are already included.

Random seeds are fixed in `vein/config.py` and in the scripts that simulate, so repeated offline runs
give the same numbers on the same software versions. Floating-point results can differ in the last digits across
BLAS builds.

## Regenerating the figures and the numbers

```
python manuscript/make_figures.py          # writes manuscript/figures/*.pdf
python manuscript/source/build_ms.py       # writes manuscript/vein_manuscript.tex
```

`build_ms.py` resolves every token `@@ID@@` of `ms_template.tex` through a curated path into the
result files (for example `final_results.json`, path `["settings", "n_sims"]`), or through a stated
formula applied to those files, or through a constant defined in the script. It writes the filled
LaTeX to `manuscript/vein_manuscript.tex` and prints the path it wrote. The LaTeX document class and the
bibliography style are not part of this archive, so the generated file is for inspection and
comparison; compiling it requires the journal class and bibliography.

## Rebuilding the data from BigQuery

The data layer reads the public dataset `bigquery-public-data.crypto_ethereum` (token transfers and
traces). The rebuild writes its tables to a dataset in your own project.

1. Set `GCP_PROJECT_ID` to your project. Authenticate either with a service-account key encoded as
   base64 in `GCP_SA_KEY_B64`, or with `gcloud auth application-default login`.
2. `VEIN_BACKEND` defaults to `bigquery`; leave it unset or set it to `bigquery`.
3. Run `python run_snapshot.py` to write `results/data_snapshot/` and `python run_build_data.py`
   to write `results/data_build.json`, `results/coverage.json` and `results/labels_open.csv.gz`.
   `run_build_data.py` also clones the label repositories listed in `vein/config.py` at the commits
   pinned there, under `data_cache/labels_src/`.

Cost controls are set by environment variables read in `vein/config.py`:
`VEIN_BQ_MAX_GIB_PER_QUERY` (default 150), `VEIN_BQ_HARD_CAP_GIB` (default 800) and
`VEIN_BQ_MONTHLY_CAP_GIB` (default 950). Every query is dry-run first, and a ledger of billed bytes is
kept in `data_cache/bq_ledger.json`. Query results are cached by SQL text under `data_cache/`, so a
repeated run does not bill again. The cache directory is created on demand and is not included.

Label sources. The open exchange-label table `results/labels_open.csv.gz` is built from two MIT-licensed
repositories (`dawsbot/eth-labels` and `brianleect/etherscan-labels`), each pinned to a commit. A third
source, the centralised-exchange address list of the Dune Spellbook repository, is licensed under the
Business Source License 1.1. It is fetched at run time at a pinned commit, used internally to resolve
addresses, and never written to the redistributed table. It is therefore not included in this archive.
The table fingerprint recorded in `results/data_build.json` identifies the label set that was used.

## Runtime and limits

* The offline order above runs on a single machine without cloud access. Runtimes depend on the
  hardware; the bootstrap and simulation steps (`run_best.py`, `run_uncertainty.py`, `run_oos.py`,
  `run_multiplicity.py`) take the longest.
* The Dune code path (`VEIN_BACKEND=dune`) is not used by any script in the order above and is not
  documented here.
* `results/spec_comparison.json` is a precomputed output of a comparison between two specifications.
  Its generating script needs an archived result directory that is not part of this archive, so the
  file is included as produced and is not regenerated here.

## Tests

```
python -m pytest -q tests
```

The tests cover the SQL builders, cost guard, label normalisation, snapshot integrity and the
analysis helpers. They read only files in this archive.
