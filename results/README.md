# Research Results

This directory contains the original research evaluation
results, historical Mood Indices, market validation
results, and deployment demonstration outputs.

## Directory Structure

| Directory | Contents |
|---|---|
| metrics/finfe/ | FinFE baseline and deep learning evaluation |
| metrics/guba/ | Cross-domain validation and attention ablation |
| metrics/mood_index/ | Original historical Mood Index results |
| metrics/market/ | Original market correlation analysis |
| figures/finfe/ | FinFE evaluation figures |
| figures/guba/ | Guba validation figures |
| figures/mood_index/ | Historical Mood Index figures |
| figures/market/ | Market validation figures |

## Research Coverage

The project evaluates six sentiment classification models:

- B0: Majority baseline
- B1: Lexicon baseline
- B2: TF-IDF with Logistic Regression
- B3: TF-IDF with Naive Bayes
- DL-01: BiGRU
- DL-02: BiGRU with Attention

Five models (excluding B0) are used for historical
Mood Index construction.

The primary model is DL-02.

The historical study covers 267 trading days, including
266 observed trading days and 207 valid Mood Index days.

## Demonstration Outputs

Files beginning with `demo_` contain synthetic
pretrained inference demonstration results.

Files beginning with `full_research_` contain historical
Mood Index results reconstructed from existing daily
sentiment aggregation.

Files beginning with `deployment_` contain implementation
and deployment validation reports.

These files are distinct from the original research
evaluation results stored in the categorized directories.

## Artifact Integrity

`research_export_manifest.csv` records the source file,
repository destination, file size, and SHA-256 checksum
for each exported research artifact.

The selected original research artifacts are copied
without modifying their numerical values.

## Interpretation

The market validation evaluates historical associations
between sentiment indicators and market indicators.

These results do not establish causality or validated
next-day market prediction performance.

The exported market correlation tables are original
research outputs. Their independent recalculation
is a separate demonstration stage.

## Data Availability

Original Guba titles and full post-level prediction
datasets are not included in this research results export.

Redistribution of derived research artifacts remains
subject to the applicable source-data terms.

<!-- MARKET_DEMO_START -->

## Historical Market Validation Demo

Run the Full Research Demo before executing:

    python demo/market_validation_demo.py

The market validation demo reproduces Pearson and Spearman
correlations for five sentiment models using 207 common
valid trading days.

### Generated Results

- `market_demo_full_dataset.csv`
- `market_demo_common_dataset.csv`
- `market_demo_correlations.csv`
- `market_demo_model_comparison.csv`
- `market_demo_attention_ablation.csv`
- `metrics/deployment_market_reproduction.csv`
- `figures/market_demo_correlation_comparison.png`
- `figures/market_demo_primary_scatter.png`

The original correlation results are used only as
numerical validation references.

The analysis evaluates contemporaneous associations,
not forecasting performance or causality.

Conventional correlation p-values are not adjusted
for serial dependence.

No model retraining or additional inference is required.

<!-- MARKET_DEMO_END -->
