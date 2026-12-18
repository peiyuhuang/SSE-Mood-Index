# Data

This directory is a placeholder for original research datasets.

The portable demos do not require the complete raw datasets.

## Original Research Datasets

| Dataset | Purpose |
| --- | --- |
| FinFE | Supervised sentiment classification |
| Guba | Cross-domain evaluation and historical sentiment |
| Market data | Daily return and market breadth validation |

### Sources

- FinFE financial sentiment dataset (source URL pending confirmation).
- East Money Guba financial discussion dataset (source URL pending confirmation).
- [AKShare](https://github.com/akfamily/akshare).

## Portable Demonstration Inputs

The portable demonstration files are located under `demo/`.

- `demo/sample_titles.csv`: synthetic financial titles.
- `demo/sample_trading_calendar.csv`: demonstration calendar.
- `demo/research_data/daily_sentiment_aggregation.csv`:
  historical daily sentiment aggregates.
- `demo/research_data/original_mood_index_reference.csv`:
  original reference mood indicators.
- `demo/research_data/trading_calendar.csv`:
  historical trading calendar.
- `demo/market_daily_indicators.csv`:
  previously prepared daily market indicators.

The historical reconstruction does not require the
original post-level titles.

## Redistribution

The original datasets are not automatically redistributed
with this repository.

Users should obtain original datasets from their
authorized sources and follow the applicable licenses
and usage conditions.

Redistribution permissions must also be confirmed
for derived research artifacts where applicable.

---

<!-- CELL15:DATA_SOURCES:START -->

## Confirmed Project Data Sources

### FinFE

- Repository: https://github.com/supersymmetry-technologies/BBT-FinCUGE-Applications
- Dataset directory: `FinCUGE_Publish/finfe`

The original dataset contains 18,177 records.

Original FinFE JSON files and cleaned text datasets
are not distributed in this repository.

### Historical Guba Dataset

- Repository: https://github.com/algosenses/Stock_Market_Sentiment_Analysis
- Original platform: East Money Guba

Original Guba discussion texts and post-level inference
datasets are excluded from this repository.

### Market Data

- AkShare: https://github.com/akfamily/akshare

Financial data remains subject to the applicable
original data-provider terms.

### Included Research Artifacts

The complete research submission retains the validated
synthetic demonstration data, historical aggregated
sentiment indicators, Mood Index reference data,
market validation inputs, and research results.

The inclusion of these artifacts in the local submission
package does not establish verified redistribution rights.

See [Publication Status](../PUBLICATION.md).

<!-- CELL15:DATA_SOURCES:END -->
