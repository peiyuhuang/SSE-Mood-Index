# Shanghai Composite Mood Index

**Financial Sentiment Analysis Using BiGRU with Attention**

University of Washington | EE P 596C | Autumn 2026

**Contributors:** Pei-Yu Huang and Hao Wang

## 1. Project Overview

This project investigates the relationship between investor sentiment expressed in online financial discussions and the Shanghai Composite Index.

We compare six sentiment classification models and construct daily bullishness, emotion, and attention indicators from 483,430 historical Guba discussion titles using a 60-trading-day rolling normalization.

BiGRU with Attention is selected as the primary model based on its cross-domain performance on 300 manually annotated Guba titles.

The project provides reproducible demonstrations of sentiment inference, historical Mood Index construction, and market correlation analysis.

## 2. Repository Structure

```text
SSE-Mood-Index/
├── README.md
├── requirements.txt
├── requirements-notebook.txt
├── PUBLICATION.md
├── src/
│   ├── main.py
│   ├── utils.py
│   ├── model.py
│   └── config.py
├── data/
├── checkpoints/
├── demo/
│   ├── demo.py
│   ├── demo.ipynb
│   ├── full_research_demo.py
│   └── market_validation_demo.py
└── results/
    ├── metrics/
    └── figures/
```

## 3. Setup Instructions

### Step 1: Clone the Repository

```bash
git clone https://github.com/peiyuhuang/SSE-Mood-Index.git
cd SSE-Mood-Index
```

### Step 2: Create a Virtual Environment

```bash
python -m venv .venv
```

Activate on Linux/macOS:

```bash
source .venv/bin/activate
```

Activate on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### Step 3: Install Dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For Jupyter Notebook support (optional):

```bash
python -m pip install -r requirements-notebook.txt
```

**Tested environment:** Python 3.13.18, PyTorch 2.14.1+cpu, Linux, CPU inference.

Fresh-environment installation and GPU execution have not been independently tested.

## 4. Pre-trained Models

**Model package:** SSE-Mood-Index-Pretrained-Models.zip (19.08 MiB)

[Download Pre-trained Models — Google Drive](https://drive.google.com/uc?export=download&id=1nx2Y32zYBCcnZ9GCPfKAtLuiuM-HGjk0)

[Alternative Download Page](https://drive.google.com/file/d/1nx2Y32zYBCcnZ9GCPfKAtLuiuM-HGjk0/view?usp=sharing)

### Installation

1. Download and extract the ZIP archive.
2. Locate the directory containing `manifest.json`.
3. Copy its contents into `checkpoints/`, preserving the directory structure.

The required neural model files are:

```text
checkpoints/
├── manifest.json
└── finfe_bigru/
    ├── bigru_best.pt
    ├── bigru_attention_best.pt
    └── finfe_char_vocab.json
```

| Model ID | Architecture |
|---|---|
| DL-01 | BiGRU |
| DL-02 | BiGRU + Attention (Default) |

No retraining is required. See [checkpoints/README.md](checkpoints/README.md) for additional installation and verification information.

## 5. How to Run

Run all commands from the repository root.

### Quick Demo

```bash
python demo/demo.py --model DL-02 --device cpu
```

This demo performs sentiment classification, daily sentiment aggregation, rolling Mood Index construction, and visualization using 240 synthetic financial titles.

### Single-Text Prediction

```bash
python -m src.main --text "今天股市大涨" --model DL-02
```

### Historical Research and Market Validation

```bash
python demo/full_research_demo.py
python demo/market_validation_demo.py
```

These scripts reconstruct historical mood indicators and reproduce market correlations using existing daily aggregates and market data.

### Jupyter Notebook

```bash
jupyter notebook demo/demo.ipynb
```

The integrated notebook includes all three demonstrations.

## 6. Expected Output

### Sentiment Prediction Example

Input: `今天股市大涨`

| Output | Value |
|---|---:|
| Predicted Sentiment | Bullish |
| Bearish Probability | 0.0571 |
| Neutral Probability | 0.0249 |
| Bullish Probability | 0.9180 |
| Confidence | 0.9180 |
| Sentiment Score | 0.8609 |

### Generated Results

The demonstrations generate CSV files, evaluation metrics, and visualization figures in `results/`.

Key outputs include:

- `demo_predictions.csv`: Sentiment predictions and probabilities.
- `demo_mood_index.csv`: Daily sentiment indicators.
- `full_research_mood_index.csv`: Reconstructed historical mood indicators.
- `market_demo_correlations.csv`: Market correlation results.

See [results/](results/) for research outputs and figures.

## 7. Model Configuration and Research Results

### Primary Model Configuration

| Parameter | Value |
|---|---|
| Architecture | BiGRU + Attention |
| Vocabulary Size | 2,307 |
| Maximum Sequence Length | 64 |
| Embedding / Hidden Dimension | 128 / 128 |
| GRU Layers | 2 |
| Dropout | 0.3 |
| Optimizer | AdamW |
| Learning Rate | 0.001 |
| Batch Size | 128 |
| Maximum Epochs | 30 |
| Random Seed | 42 |

Full model and training settings are available in [src/config.py](src/config.py).

### Sentiment Classification Results

| Model | FinFE Macro-F1 | Guba Macro-F1 |
|---|---:|---:|
| Majority Class | 0.2352 | 0.0920 |
| Lexicon | 0.4704 | 0.5093 |
| TF-IDF + LR | **0.6921** | 0.5834 |
| TF-IDF + NB | 0.6603 | 0.5578 |
| BiGRU | 0.6445 | 0.5618 |
| BiGRU + Attention | 0.6740 | **0.5968** |

### Market Validation Results

| Metric | Result |
|---|---:|
| Historical Trading Days | 267 |
| Common Valid Trading Days | 207 |
| Mood Index vs. Daily Return (Pearson) | 0.4896 |
| Mood Index vs. Market Breadth (Pearson) | 0.4786 |

The results show positive contemporaneous associations between investor sentiment and market behavior. Better sentiment classification does not necessarily lead to stronger correlations with every market indicator.

The standalone demonstrations and integrated notebook passed 533 technical checks and 96 numerical comparisons in the tested environment.

The study does not establish causality or out-of-sample forecasting ability.

## 8. Acknowledgments

We acknowledge the following datasets, research resources, and software libraries:

- **FinFE:** [BBT-FinCUGE-Applications](https://github.com/supersymmetry-technologies/BBT-FinCUGE-Applications) — financial sentiment classification dataset.
- **Guba:** [Stock Market Sentiment Analysis](https://github.com/algosenses/Stock_Market_Sentiment_Analysis) — historical financial discussion data and methodological reference.
- **East Money Guba** — original financial discussion platform.
- **AKShare:** [AKShare Repository](https://github.com/akfamily/akshare) — historical market data access.
- **Software:** PyTorch, scikit-learn, NumPy, pandas, SciPy, Matplotlib, and Jupyter.

This project was developed for academic research and educational purposes at the University of Washington.

Original datasets are not included. Third-party resources and model artifacts remain subject to their respective licenses and terms of use. Redistribution permissions remain subject to confirmation.

See [PUBLICATION.md](PUBLICATION.md) for publication and distribution information.
