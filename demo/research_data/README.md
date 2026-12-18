# Full Research Demo Data

These files contain derived research-level data used to
reconstruct the historical Shanghai Composite Mood Index.

## Files

| File | Description |
|---|---|
| daily_sentiment_aggregation.csv | Original daily sentiment aggregation for five models |
| original_mood_index_reference.csv | Six original Mood Index indicators for numerical validation |
| trading_calendar.csv | Complete 267-day research trading calendar |

## Research Coverage

- Study period: 2017-03-30 to 2018-05-04
- Original Guba dataset: 483,430 titles
- Research models: B1, B2, B3, DL-01, DL-02
- Daily aggregation records: 1,335
- Trading days per model: 267
- Observed trading days per model: 266
- Valid Mood Index days per model: 207

## Reproducibility

The demonstration reconstructs the original Mood Indices
from previously generated daily sentiment aggregation.

It does not repeat full-dataset inference or model training.

The reference file is used only for numerical comparison,
not as input to Mood Index construction.

Original Guba titles are not included.

## Data Availability

These are derived research artifacts rather than the
original source datasets. Redistribution of these artifacts
should be consistent with the applicable source-data terms.

Refer to the main repository README for source attribution.
