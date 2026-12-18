> **Full Research Submission — Cell 15**
>
> This repository preserves the validated complete research
> implementation and associated research artifacts.
>
> The complete research submission package has been requested. Some redistribution and review requirements remain unverified.
>
> The Cell 15 publication status and model download sections
> supersede earlier release-candidate status statements.
>
> See [Publication Status](PUBLICATION.md).

# Shanghai Composite Mood Index

**Financial Sentiment Classification and Market Mood Analysis**

University of Washington · EE P 596C · Autumn 2026

> **Release status: documentation draft.** Public distribution checks remain pending. See the release notes below.


## Project Overview

This project investigates whether investor sentiment expressed
in online financial discussions is associated with movements
in the Shanghai Composite stock market.

We compare traditional machine learning methods and recurrent
neural networks for three-class financial sentiment
classification. The selected model is used to construct
daily investor mood indicators and examine their relationships
with daily market returns and market breadth.

The primary model is a bidirectional gated recurrent unit
network with masked attention pooling (BiGRU + Attention).

### Main Contributions

- Comparison of six financial sentiment classification models.
- Cross-domain evaluation using 300 manually annotated Guba titles.
- Historical analysis based on 483,430 cleaned and aligned
  financial discussion titles.
- Construction of daily bullishness, emotion, and attention
  indicators using a 60-trading-day rolling normalization.
- Comparison of sentiment indicators with daily market returns
  and market breadth.
- Portable demonstrations for model inference, historical
  Mood Index reconstruction, and market validation.

## Key Results

- FinFE test Macro-F1:
  TF-IDF + Logistic Regression achieves
  0.6921.
- Guba Macro-F1:
  BiGRU + Attention achieves
  0.5968.
- The historical study covers 267
  trading days, including 207
  common valid trading days.
- The primary Mood Index has a Pearson correlation of
  0.4896
  with daily market returns and
  0.4786
  with market breadth.

These results indicate contemporaneous associations rather
than demonstrated predictive or causal relationships.

## Quick Start

Clone the repository and install the core dependencies.

```bash
git clone https://github.com/peiyuhuang/SSE-Mood-Index.git
cd SSE-Mood-Index
```

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Download and install the pretrained model package using the
instructions in the [Pretrained Models](#pretrained-models)
section.

Then run:

```bash
python demo/demo.py --model DL-02 --device cpu
python demo/full_research_demo.py
python demo/market_validation_demo.py
```

The historical reconstruction and market validation demos
use existing aggregate data and do not require model retraining.

## Repository Structure

```text
SSE-Mood-Index/
├── README.md
├── requirements.txt
├── requirements-notebook.txt
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── model.py
│   ├── utils.py
│   └── main.py
├── data/
│   └── README.md
├── checkpoints/
│   └── README.md
├── demo/
│   ├── demo.py
│   ├── demo.ipynb
│   ├── full_research_demo.py
│   ├── market_validation_demo.py
│   ├── sample_titles.csv
│   ├── sample_trading_calendar.csv
│   ├── market_daily_indicators.csv
│   └── research_data/
│       ├── README.md
│       ├── daily_sentiment_aggregation.csv
│       ├── original_mood_index_reference.csv
│       └── trading_calendar.csv
└── results/
    ├── metrics/
    ├── figures/
    └── generated demonstration outputs
```

The pretrained weights are distributed separately.
The checkpoints directory is a placeholder until the
model package is installed.

## Setup Instructions

### Python Environment

The repository was validated in the following environment:

- Python: 3.13.18
- Operating system: Linux
- PyTorch: 2.14.1+cpu
- Default inference device: CPU

Python 3.10 or newer is proposed for portable installation.
The minimum Python version and every supported package
combination have not been independently tested.

### Create a Virtual Environment

```bash
python -m venv .venv
```

Activate on Linux or macOS:

```bash
source .venv/bin/activate
```

Activate on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### Install Core Dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For platform-specific PyTorch installation, refer to
[PyTorch installation instructions](https://pytorch.org/get-started/locally/).

### Install Notebook Dependencies

Notebook users can install the additional dependencies with:

```bash
python -m pip install -r requirements-notebook.txt
jupyter notebook demo/demo.ipynb
```

The notebook requirements file includes the core requirements.

### Validated Dependency Versions

| Package | Validated Version | Portable Requirement |
| --- | --- | --- |
| matplotlib | 3.10.0 | matplotlib>=3.7,<4 |
| numpy | 2.4.6 | numpy>=1.26,<3 |
| pandas | 2.2.3 | pandas>=2.1,<4 |
| scipy | 1.16.3 | scipy>=1.11,<2 |
| torch | 2.14.1+cpu | torch>=2.6,<3 |

Exact installed versions are recorded in
[deployment_environment_versions.csv](results/metrics/deployment_environment_versions.csv).

The requirements files use proposed compatibility ranges,
rather than a complete environment lock file.

## Pretrained Models

### Download

**Download link pending.** The archive has been prepared locally, but its public download URL has not yet been configured.

- Archive: `SSE-Mood-Index-Pretrained-Models.zip`
- Size: approximately 19.08 MiB
- SHA-256:

```text
fe349f6a37438c03c37f794b1fc21cbb6bf31da3d32a9460c9dacc5921d822f9
```

The package contains the trained BiGRU and BiGRU + Attention
checkpoints, character vocabulary, configuration files,
and original baseline artifacts.

The portable inference interface supports DL-01 and DL-02.
The baseline artifacts are retained for research reference;
the public inference demo does not execute all baseline models.

### Verify the Archive

Place the downloaded ZIP file in the repository root.

Run the following Python code to calculate its SHA-256 hash:

```python
from pathlib import Path
import hashlib

path = Path(
    "SSE-Mood-Index-Pretrained-Models.zip"
)

print(
    hashlib.sha256(
        path.read_bytes()
    ).hexdigest()
)
```

The resulting hash should match the value listed above.

### Install Model Files

Extract the archive and copy its contents into the
`checkpoints/` directory.

The following Python code performs the extraction and
handles an optional enclosing archive directory.

Run it from the repository root:

```python
from pathlib import Path
from zipfile import ZipFile
import shutil
import tempfile

archive_path = Path(
    "SSE-Mood-Index-Pretrained-Models.zip"
)

destination = Path("checkpoints")
destination.mkdir(exist_ok=True)

with tempfile.TemporaryDirectory() as temp:
    temp_path = Path(temp)

    with ZipFile(archive_path) as archive:
        archive.extractall(temp_path)

    manifests = list(
        temp_path.rglob("manifest.json")
    )

    assert len(manifests) == 1

    package_root = manifests[0].parent

    assert (
        package_root
        / "finfe_bigru"
        / "bigru_attention_best.pt"
    ).is_file()

    shutil.copytree(
        package_root,
        destination,
        dirs_exist_ok=True,
    )

print("Pretrained models installed.")
```

The resulting directory should contain:

```text
checkpoints/
├── README.md
├── manifest.json
├── finfe_bigru/
│   ├── bigru_best.pt
│   ├── bigru_attention_best.pt
│   ├── finfe_char_vocab.json
│   └── model configuration files
└── finfe_baselines/
    └── original baseline artifacts
```

The model loader uses strict checkpoint loading and
verifies vocabulary compatibility.

### Available Neural Models

| Model | Best Epoch | Validation Macro-F1 | Parameters |
| --- | --- | --- | --- |
| DL-01 | 8 | 0.6916 | 790,659 |
| DL-02 | 9 | 0.6977 | 823,683 |

The default model is DL-02.

## How to Run

All commands below should be executed from the repository root.

### 1. Quick Inference Demo

This demonstration loads pretrained weights and performs
financial sentiment classification on synthetic Chinese titles.

#### Single-Text Prediction

```bash
python -m src.main --text "今天股市大涨" --model DL-02
```

#### Example Output

The command prints the predicted sentiment, class probabilities, confidence, and sentiment scores, and writes a prediction CSV.

#### Batch Prediction and Mood Index

```bash
python -m src.main --input demo/sample_titles.csv --text-column title --model DL-02 --mood-index --calendar demo/sample_trading_calendar.csv
```

#### Complete Quick Demo

```bash
python demo/demo.py --model DL-02 --device cpu
```

The quick demo uses 240 synthetic titles
distributed across 80 trading days.

It demonstrates preprocessing, neural inference, probability
scoring, daily aggregation, rolling normalization, and plotting.

The synthetic data are intended to demonstrate functionality,
not to measure model accuracy or historical market behavior.

#### Expected Outputs

- [`results/demo_predictions.csv`](results/demo_predictions.csv)
- [`results/demo_mood_index.csv`](results/demo_mood_index.csv)
- [`results/figures/demo_sentiment_distribution.png`](results/figures/demo_sentiment_distribution.png)
- [`results/figures/demo_mood_index.png`](results/figures/demo_mood_index.png)

![Quick demo sentiment distribution](results/figures/demo_sentiment_distribution.png)

### 2. Full Research Demo

```bash
python demo/full_research_demo.py
```

This demonstration reconstructs historical mood indicators
for five models using the original daily sentiment aggregates.

It does not repeat inference on all 483,430 original titles.

The reconstruction covers:

- Study period: 2017-03-30 to 2018-05-04.
- Historical trading calendar: 267 trading days.
- Observed trading days per model: 266.
- Common valid trading days: 207.
- Valid period: 2017-06-29 to 2018-05-04.
- Rolling normalization window: 60 trading days.

The reconstruction passed
30 of 30
numerical comparisons against the original research results.

The recorded maximum absolute reconstruction error is
0.000e+00.

#### Expected Outputs

- [`results/full_research_mood_index.csv`](results/full_research_mood_index.csv)
- [`results/full_research_primary_mood_index.csv`](results/full_research_primary_mood_index.csv)
- [`results/full_research_primary_valid_mood_index.csv`](results/full_research_primary_valid_mood_index.csv)
- [`results/metrics/full_research_reproduction.csv`](results/metrics/full_research_reproduction.csv)
- [`results/metrics/full_research_model_summary.csv`](results/metrics/full_research_model_summary.csv)
- [`results/figures/full_research_primary_mood_index.png`](results/figures/full_research_primary_mood_index.png)
- [`results/figures/full_research_cross_model_bullishness.png`](results/figures/full_research_cross_model_bullishness.png)

![Historical primary Mood Index](results/figures/full_research_primary_mood_index.png)

### 3. Market Validation Demo

Run the full research demo before the market validation demo
to ensure that the required reconstructed Mood Index is available.

```bash
python demo/full_research_demo.py
python demo/market_validation_demo.py
```

The market validation demo aligns the reconstructed bullishness
indicators with existing daily market returns and market breadth.

It calculates Pearson and Spearman correlations on the
207 common valid trading days and compares the results
with the original reference statistics.

No new market data are downloaded.

#### Expected Outputs

- [`results/market_demo_full_dataset.csv`](results/market_demo_full_dataset.csv)
- [`results/market_demo_common_dataset.csv`](results/market_demo_common_dataset.csv)
- [`results/market_demo_correlations.csv`](results/market_demo_correlations.csv)
- [`results/market_demo_model_comparison.csv`](results/market_demo_model_comparison.csv)
- [`results/market_demo_attention_ablation.csv`](results/market_demo_attention_ablation.csv)
- [`results/figures/market_demo_correlation_comparison.png`](results/figures/market_demo_correlation_comparison.png)
- [`results/figures/market_demo_primary_scatter.png`](results/figures/market_demo_primary_scatter.png)

![Market correlation comparison](results/figures/market_demo_correlation_comparison.png)

### 4. Integrated Jupyter Notebook

```bash
python -m pip install -r requirements-notebook.txt
jupyter notebook demo/demo.ipynb
```

Open [demo/demo.ipynb](demo/demo.ipynb) and execute the
cells in order.

The notebook contains the quick inference demo,
full historical reconstruction, and market validation.

The pretrained model files must be installed before
running the neural inference section.

## Datasets

### FinFE Financial Sentiment Dataset

Source: FinFE financial sentiment dataset (source URL pending confirmation).

FinFE is used for supervised financial sentiment
classification.

The original dataset contains 18,177 records.
Duplicate texts and conflicting annotations were
examined before constructing the cleaned dataset.

The cleaned dataset contains 11,498 distinct examples.

| Split | Samples |
| --- | --- |
| Training | 9,198 |
| Validation | 1,150 |
| Test | 1,150 |
| Total | 11,498 |

The data preparation procedure uses majority voting
for repeated annotations and removes unresolved ties.

The model uses the following working label mapping:

| Class ID | Sentiment |
| --- | --- |
| 0 | Bearish |
| 1 | Neutral |
| 2 | Bullish |

This mapping is consistent with the saved project
configuration. The original dataset's numeric label
semantics should be checked against its source documentation.

### Guba Financial Discussion Dataset

Source: East Money Guba financial discussion dataset (source URL pending confirmation).

The historical analysis uses 483,430 cleaned and aligned
financial discussion titles covering the study period
from 2017-03-30 to 2018-05-04.

A separate set of 300 manually annotated titles is used
for cross-domain evaluation.

The annotation process includes two initial annotations
and a final resolved label.

Raw discussion titles are not required for the historical
reconstruction demo and are not included in its
daily aggregate input files.

### Market Data

Historical market data were collected using
[AKShare](https://github.com/akfamily/akshare).

The market validation focuses on:

- Daily market return.
- Market breadth, representing the balance of advancing
  and declining stocks.

The market demo uses the previously prepared daily
market indicators rather than downloading new data.

### Demonstration Data

The quick inference demo uses manually constructed
synthetic titles.

The full research demo uses daily sentiment aggregates
and reference mood indicators.

The market demo uses daily market indicators.

See [data/README.md](data/README.md) for details.

## Model Architecture

### Compared Models

| ID | Model |
| --- | --- |
| B0 | Majority Class |
| B1 | Lexicon |
| B2 | TF-IDF + Logistic Regression |
| B3 | TF-IDF + Naive Bayes |
| DL-01 | BiGRU |
| DL-02 | BiGRU + Attention |

### Primary Model: BiGRU + Attention

The primary model consists of character-level embeddings,
a two-layer bidirectional GRU, masked additive attention
pooling, and a three-class output layer.

```text
Chinese financial title
        |
Character tokenization
        |
Embedding layer
        |
Bidirectional GRU
        |
Masked attention pooling
        |
Classification layer
        |
Bearish / Neutral / Bullish
```

### Architecture Configuration

| Parameter | Value |
| --- | --- |
| Vocabulary size | 2307 |
| Maximum sequence length | 64 |
| Embedding dimension | 128 |
| GRU hidden dimension | 128 |
| GRU layers | 2 |
| Dropout | 0.3 |
| Attention dimension | 128 |
| Output classes | 3 |
| Trainable parameters | 823,683 |

### Text Preprocessing

The portable preprocessing pipeline performs:

- Unicode NFKC normalization.
- Removal of selected invisible Unicode characters.
- Whitespace normalization.
- Character-level tokenization.
- Unknown-character mapping.
- Right truncation and right padding to a maximum
  sequence length of 64.

Padding positions are excluded from attention pooling.

## Training Configuration

The neural models were trained on the cleaned FinFE
training split and selected using validation Macro-F1.

The saved training configuration is:

| Parameter | Value |
| --- | --- |
| Batch Size | 128 |
| Optimizer | AdamW |
| Learning Rate | 0.001 |
| Weight Decay | 0.0001 |
| Max Epochs | 30 |
| Early Stopping Patience | 5 |
| Early Stopping Min Delta | 0.0001 |
| Loss Function | Weighted Cross-Entropy |
| Class Weight Source | training_set_only |
| Class Weights | [1.4006395614435816, 1.5407035175879398, 0.6108786610878661] |
| Label Smoothing | 0.05 |
| Gradient Clip Norm | 1.0 |
| Selection Metric | val_macro_f1 |
| Selection Mode | max |
| Target Macro F1 | 0.7 |
| Random Seed | 42 |
| Device | cuda |

### Selected Checkpoints

| Model | Best Epoch | Validation Macro-F1 | Parameters |
| --- | --- | --- | --- |
| DL-01 | 8 | 0.6916 | 790,659 |
| DL-02 | 9 | 0.6977 | 823,683 |

The complete model and training configuration is available
in [src/config.py](src/config.py).

No retraining is required to run the public demos.

## Research Methodology

### 1. Post-Level Sentiment Scoring

Each neural prediction produces three class probabilities:

- p_bearish
- p_neutral
- p_bullish

The post-level sentiment score is:

```text
sentiment_score = p_bullish - p_bearish
```

The emotion score represents non-neutral probability:

```text
emotion_score = p_bullish + p_bearish
```

Prediction confidence is the maximum class probability.

### 2. Daily Sentiment Aggregation

Posts are grouped by their previously aligned trading dates.

For each trading day, the model probabilities are aggregated
into bearish, neutral, and bullish probability masses.

Let:

- P = total bullish probability mass.
- N = total bearish probability mass.
- U = total neutral probability mass.
- C = number of posts.

### 3. Raw Mood Indicators

The daily raw indicators are defined as:

```text
Bullishness = log(1 + P) - log(1 + N)
Emotion     = 1 - U / C
Attention   = log(C)
```

These formulas are consistent with the historical
Mood Index reconstruction.

### 4. Rolling Standardization

Each raw indicator is standardized using a rolling window
of 60 trading days.

```text
z_t = (x_t - rolling_mean_t) / rolling_std_t
```

The rolling window includes the current trading day and
uses population standard deviation (ddof = 0).

At least 60 valid observations are required.
Missing observations and zero-variance windows are
retained as missing standardized values.

The rolling calculation does not use future observations.

The primary SSE Mood Index is the standardized
bullishness indicator produced by DL-02.

### 5. Market Validation

The historical mood indicators are aligned with
daily market returns and market breadth.

Pearson and Spearman correlations are calculated
using the common valid trading-day sample.

This is a contemporaneous market association analysis,
not a next-day forecasting experiment.

## Research Results

### Sentiment Classification

| Model | Architecture | FinFE Test Macro-F1 | Guba Macro-F1 |
| --- | --- | --- | --- |
| B0 | Majority Class | 0.2352 | 0.0920 |
| B1 | Lexicon | 0.4704 | 0.5093 |
| B2 | TF-IDF + Logistic Regression | **0.6921** | 0.5834 |
| B3 | TF-IDF + Naive Bayes | 0.6603 | 0.5578 |
| DL-01 | BiGRU | 0.6445 | 0.5618 |
| DL-02 | BiGRU + Attention | 0.6740 | **0.5968** |

TF-IDF with logistic regression achieves the highest
Macro-F1 on the FinFE test set.

BiGRU with attention achieves the highest Macro-F1
on the manually annotated Guba evaluation set.

Therefore, DL-02 is selected as the primary model
for historical Mood Index construction.

### Attention Ablation: Classification

Adding attention to BiGRU improves Macro-F1 by:

- FinFE test set:
  +2.95 percentage points.
- Guba evaluation set:
  +3.50 percentage points.

These are observed performance differences between
the evaluated checkpoints.

### Historical Mood Index

The historical reconstruction produces 267 calendar
trading-day records for each of the five deployed
research models.

The primary model has 207 valid standardized
Mood Index observations.

![Historical Mood Index](results/figures/full_research_primary_mood_index.png)

### Market Correlation

| Model | Return Pearson | Return Spearman | Breadth Pearson | Breadth Spearman |
| --- | --- | --- | --- | --- |
| B1 | 0.4784 | 0.4697 | 0.4881 | 0.4737 |
| B2 | 0.4864 | 0.5019 | **0.5082** | **0.5047** |
| B3 | 0.3971 | 0.4104 | 0.4659 | 0.4695 |
| DL-01 | 0.4885 | 0.4911 | 0.4922 | 0.4876 |
| DL-02 | **0.4896** | **0.5020** | 0.4786 | 0.4839 |

All five historical sentiment models show positive
associations with both market indicators.

The highest return Pearson correlation is achieved by
BiGRU + Attention.

The highest breadth Pearson correlation is achieved by
TF-IDF + Logistic Regression.

Higher sentiment classification performance does not
necessarily imply stronger correlations with every
market indicator.

### Attention Ablation: Market Association

| Metric | BiGRU | BiGRU + Attention | Difference |
| --- | --- | --- | --- |
| Return Pearson | 0.4885 | 0.4896 | +0.0011 |
| Return Spearman | 0.4911 | 0.5020 | +0.0109 |
| Breadth Pearson | 0.4922 | 0.4786 | -0.0136 |
| Breadth Spearman | 0.4876 | 0.4839 | -0.0037 |

Attention improves the observed return correlations
but slightly reduces the observed market breadth
correlations in this experiment.

The statistical significance of differences between
model correlations has not been established.

![Primary market scatter plots](results/figures/market_demo_primary_scatter.png)

## Reproducibility

The repository provides three distinct levels of
demonstration and reproduction.

| Component | Reproduction Scope | Retraining Required |
| --- | --- | --- |
| Quick inference | Pretrained neural model inference | No |
| Historical Mood Index | Reconstruction from daily aggregates | No |
| Market validation | Correlation and p-value reproduction | No |

The historical reconstruction passed all
30 reference comparisons.

The original classification metrics are exported
research results. Running the public demos does not
retrain the six classifiers or repeat their full
classification evaluation.

The portable repository uses relative paths and
does not require Google Drive or Google Colab.

The environment validation confirmed that all
directly imported third-party modules and eight
repository modules could be imported successfully
in the existing environment.

A complete fresh-environment installation and
integrated notebook execution test is a separate
release validation step.

## Limitations and Future Work

- Financial sentiment can be ambiguous, especially for
  neutral, sarcastic, or context-dependent titles.
- The cross-domain evaluation contains only 300
  manually annotated Guba titles.
- Differences between FinFE and Guba introduce
  domain-shift challenges.
- The historical study covers a limited market period.
- Same-day correlations do not establish causality
  or out-of-sample forecasting ability.
- The public historical demo begins with existing
  daily aggregates rather than raw post-level inference.
- The quick demo has a fixed number of synthetic posts
  per day, so its attention indicator has zero variance
  and cannot produce valid rolling attention z-scores.
- GPU execution and all proposed dependency-version
  combinations have not been independently validated.

Future work may investigate next-day forecasting,
out-of-sample validation, lead-lag relationships,
alternative financial language models, and more
comprehensive cross-domain annotation.

## Acknowledgments

We acknowledge the datasets, software libraries,
and research resources that supported this project.

- FinFE financial sentiment dataset (source URL pending confirmation).
- East Money Guba financial discussion dataset (source URL pending confirmation).
- Original stock market sentiment analysis repository (source URL pending confirmation).
- [AKShare](https://github.com/akfamily/akshare)
  for financial market data access.
- [PyTorch](https://pytorch.org/)
  for neural network development.
- [scikit-learn](https://scikit-learn.org/)
  for traditional machine learning baselines.
- [NumPy](https://numpy.org/),
  [pandas](https://pandas.pydata.org/),
  [SciPy](https://scipy.org/), and
  [Matplotlib](https://matplotlib.org/)
  for data processing, statistical analysis,
  and visualization.

This project was developed as part of
EE P 596C at the University of Washington
during Autumn 2026.

## Contributors

- Pei-Yu Huang
- Hao Wang

## Data and Model Distribution

The original datasets, third-party source code,
and pretrained artifacts may be subject to their
respective licenses and usage restrictions.

Public availability of this repository does not
automatically grant redistribution rights to
third-party datasets or model artifacts.

### Release Status

- Pretrained model download URL is missing.
- Public model download accessibility has not been verified.
- Data and model redistribution permissions have not been verified.
- Source URLs require confirmation: FinFE dataset, Guba dataset, Original research repository

The project is intended for academic research and
educational demonstration, not investment recommendations.

<!-- FINAL_RELEASE_START -->

## Final Release and End-to-End Validation

This section records the final validation and publication status and supersedes earlier pre-release status statements.

**Release status:** `RELEASE_CANDIDATE`

### End-to-End Validation Results

| Validation item | Result |
|---|---:|
| Technical validation checks | 533 / 533 PASS |
| Numerical comparisons | 96 / 96 PASS |
| Independent Python processes | 8 / 8 PASS |
| Notebook code cells executed | 16 / 16 PASS |
| Quick inference demo | PASS |
| Full historical research demo | PASS |
| Market validation demo | PASS |
| Pretrained model archive reinstallation | PASS |
| Maximum absolute error | 0 |
| Original repository integrity | PASS |
| Fresh environment installation in Cell 13 | Not tested |

The validation was performed in an independent temporary repository using the existing Linux CPU Python environment.

The complete notebook and standalone demos produced numerically consistent outputs. The tests did not repeat model training or full-dataset inference.

Historical reconstruction starts from previously generated daily sentiment aggregates. It does not reproduce the entire raw-data collection and model-training pipeline.

### Validation Evidence

- [End-to-end summary](results/validation/deployment_e2e_summary.json)
- [Technical validation report](results/validation/deployment_e2e_validation.csv)
- [Numerical comparison report](results/validation/deployment_e2e_numerical_comparison.csv)

### Pretrained Model Download

**Archive:** `SSE-Mood-Index-Pretrained-Models.zip`

**SHA-256:** `fe349f6a37438c03c37f794b1fc21cbb6bf31da3d32a9460c9dacc5921d822f9`

**Download URL pending.**

The pretrained archive has been created and validated locally but is not yet configured for public download.

Extract the contents of the model archive into the repository's `checkpoints/` directory, preserving the original relative paths.

The pretrained model weights are intentionally excluded from the GitHub repository.

### Source Attribution

- FinFE dataset: source URL pending confirmation.
- Guba dataset: source URL pending confirmation.
- Original research repository: source URL pending confirmation.

### Publication Readiness

This package is a private release candidate and must not be publicly uploaded until the following items are resolved:

- Pretrained model download URL is missing or invalid.
- Public pretrained model download accessibility has not been verified.
- Pretrained model redistribution permissions have not been verified.
- Historical aggregate data, market data, and derived result redistribution permissions have not been verified.
- Third-party code and artifact permissions have not been verified.
- Manual review of all public files, metadata, figures, and sensitive information is incomplete.
- Source URLs require confirmation: FinFE dataset, Guba dataset, Original research repository
- Source attribution and citation details have not been verified.

### Research Limitations

- The historical analysis measures contemporaneous market associations.
- The results do not establish predictive performance or causality.
- The quick inference demo uses synthetic titles.
- Constant synthetic posting activity makes the rolling attention z-score undefined.
- Cross-platform and fresh-environment compatibility are not established by Cell 13.
- The original Guba post-level dataset is not included.
- The original research notebooks are not required for the portable demonstrations.

<!-- FINAL_RELEASE_END -->

---

<!-- CELL15:MODEL_DOWNLOAD:START -->

## Pretrained Model Download

The pretrained model archive is maintained separately
from the source code repository.

- Archive: `SSE-Mood-Index-Pretrained-Models.zip`
- Archive size: 19.08 MiB
- SHA-256: `fe349f6a37438c03c37f794b1fc21cbb6bf31da3d32a9460c9dacc5921d822f9`

Download locations for the prepared submission package:

- [Google Drive sharing page](https://drive.google.com/file/d/1nx2Y32zYBCcnZ9GCPfKAtLuiuM-HGjk0/view?usp=sharing)
- [Direct model download](https://drive.google.com/uc?export=download&id=1nx2Y32zYBCcnZ9GCPfKAtLuiuM-HGjk0)

Anonymous download verification is recorded as a
user-confirmed status and is not independently tested
by this release preparation notebook.

The download link does not establish redistribution
authorization.

Review [Publication Status](PUBLICATION.md) before
unrestricted public distribution of the archive.

### Installation

Download the model archive and extract its contents.

Locate the extracted directory containing `manifest.json`.

Copy the contents of that directory into the repository's
`checkpoints/` directory.

The expected primary model structure is:

```text
checkpoints/
├── manifest.json
└── finfe_bigru/
    ├── bigru_best.pt
    ├── bigru_attention_best.pt
    └── finfe_char_vocab.json
```

The complete archive also contains supporting artifacts
from the original research experiments.

Verify the archive SHA-256 before installation.

<!-- CELL15:MODEL_DOWNLOAD:END -->

---

<!-- CELL15:SOURCE_ATTRIBUTION:START -->

## Acknowledgments and Data Sources

This project acknowledges the following datasets,
repositories, software libraries, and research resources.

### FinFE Dataset

- Source: BBT-FinCUGE-Applications
- Organization: Supersymmetry Technologies
- Repository:
  https://github.com/supersymmetry-technologies/BBT-FinCUGE-Applications
- Dataset directory: `FinCUGE_Publish/finfe`

The FinFE dataset was used for supervised financial
sentiment classification.

The original dataset used in this project contains
16,157 training records and 2,020 evaluation records,
for a total of 18,177 records.

The dataset was subsequently cleaned, deduplicated,
and reorganized into training, validation, and test
partitions for the project experiments.

### Guba Dataset

- Source: Stock Market Sentiment Analysis
- Repository owner: algosenses
- Repository:
  https://github.com/algosenses/Stock_Market_Sentiment_Analysis

The repository provided historical stock discussion
data originating from East Money Guba.

The historical Guba dataset was used to construct
daily investor sentiment indicators and the Shanghai
Composite Mood Index.

The original repository is also acknowledged as a
methodological reference for stock market sentiment
analysis and sentiment index construction.

### Original Stock Discussion Platform

East Money Guba is acknowledged as the original platform
of the historical stock discussion data.

### Market Data

- AkShare:
  https://github.com/akfamily/akshare

AkShare was used to retrieve historical financial market
data for Shanghai Composite Index analysis, market breadth
construction, and market validation.

The software license of AkShare does not automatically
extend to financial data obtained from its interfaces.

### Software and Scientific Computing Libraries

The implementation uses the following libraries:

- PyTorch
- NumPy
- pandas
- SciPy
- Matplotlib
- scikit-learn for the original baseline experiments
- Jupyter

These libraries remain subject to their respective
software licenses.

### Project Contributors

- Pei-Yu Huang
- Hao Wang

Developed for EE P 596C at the University of Washington,
Autumn 2026.

All original datasets, third-party resources, and software
remain subject to their respective licenses and terms of use.

<!-- CELL15:SOURCE_ATTRIBUTION:END -->

---

<!-- CELL15:PUBLICATION_STATUS:START -->

## Final Submission Preparation

- Release scope: `FULL_RESEARCH`
- Public release requested: `True`
- Publication authorization recorded:
  `False`

The complete research submission package has been requested. Some redistribution and review requirements remain unverified.

### Outstanding Publication Requirements

- Model redistribution
- Historical data redistribution
- Third-party permissions
- Manual public file review
- Source attribution
- Coauthor publication consent
- Model archive text inspection

### Technical Validation

The validated implementation is preserved from Cell 14.

The previous end-to-end validation recorded:

- 533/533
  successful technical checks
- 96/
  96
  successful numerical comparisons
- Maximum finite numerical error: 0.0
- 8/
  8
  independent processes
- 16/
  16
  executed notebook code cells

Comparisons without finite observations are documented
separately and retain their original validation status.

See [Publication Status](PUBLICATION.md) for detailed
publication and redistribution notes.

No original raw dataset is included in the release.
No automatic public upload is performed.

<!-- CELL15:PUBLICATION_STATUS:END -->
