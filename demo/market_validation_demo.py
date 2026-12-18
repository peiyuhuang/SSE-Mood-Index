"""Reproduce historical market correlations without model inference."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import pearsonr, spearmanr

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt


REPO_ROOT = Path(__file__).resolve().parents[1]

MODEL_ORDER = ["B1", "B2", "B3", "DL-01", "DL-02"]

MODEL_NAMES = {
    "B1": "Lexicon",
    "B2": "TF-IDF + LR",
    "B3": "TF-IDF + NB",
    "DL-01": "BiGRU",
    "DL-02": "BiGRU + Attention",
}

MOOD_COLUMNS = {
    "B1": "bullishness_z60_b1",
    "B2": "bullishness_z60_b2",
    "B3": "bullishness_z60_b3",
    "DL-01": "bullishness_z60_dl_01",
    "DL-02": "bullishness_z60_dl_02",
}

MARKET_TARGETS = {
    "daily_return": "SSE Daily Return",
    "market_breadth": "Adjusted Market Breadth",
}

DEFAULT_MOOD_INPUT = REPO_ROOT / "results/full_research_mood_index.csv"

DEFAULT_MARKET_INPUT = (
    REPO_ROOT / "demo" / "market_daily_indicators.csv"
)

DEFAULT_REFERENCE = (
    REPO_ROOT
    / "results"
    / "metrics"
    / "market_demo_reference_correlations.csv"
)

DEFAULT_OUTPUT_DIR = REPO_ROOT / "results"

COEFFICIENT_ATOL = 1e-6
PVALUE_ATOL = 1e-20
PVALUE_RTOL = 1e-5


def normalize_dates(dataframe):

    dataframe = dataframe.copy()

    dataframe["trading_date"] = pd.to_datetime(
        dataframe["trading_date"],
        errors="raise",
    ).dt.normalize()

    if dataframe["trading_date"].isna().any():
        raise ValueError("Missing trading dates")

    return (
        dataframe
        .sort_values("trading_date")
        .reset_index(drop=True)
    )


def validate_daily_data(dataframe, numeric_columns):

    if len(dataframe) != 267:
        raise ValueError("Expected 267 trading days")

    if not dataframe["trading_date"].is_unique:
        raise ValueError("Duplicate trading dates")

    for column in numeric_columns:

        dataframe[column] = pd.to_numeric(
            dataframe[column],
            errors="raise",
        )

    if np.isinf(
        dataframe[numeric_columns].to_numpy(dtype=float)
    ).any():
        raise ValueError("Infinite numeric values")

    return dataframe


def load_mood_index(path):

    dataframe = pd.read_csv(
        path,
        parse_dates=["trading_date"],
        float_precision="round_trip",
    )

    dataframe = normalize_dates(dataframe)

    long_columns = {
        "trading_date",
        "model_id",
        "bullishness_z60",
    }

    if long_columns.issubset(dataframe.columns):

        if len(dataframe) != 1335:
            raise ValueError("Expected 1,335 model-date rows")

        if set(dataframe["model_id"]) != set(MODEL_ORDER):
            raise ValueError("Unexpected sentiment models")

        if dataframe.duplicated(
            ["trading_date", "model_id"]
        ).any():
            raise ValueError("Duplicate model-date rows")

        dataframe = (
            dataframe.pivot(
                index="trading_date",
                columns="model_id",
                values="bullishness_z60",
            )
            .rename(columns=MOOD_COLUMNS)
            .reset_index()
        )

    required = [
        "trading_date",
        *MOOD_COLUMNS.values(),
    ]

    if not set(required).issubset(dataframe.columns):
        raise ValueError("Unsupported Mood Index schema")

    dataframe = normalize_dates(
        dataframe[required]
    )

    return validate_daily_data(
        dataframe,
        list(MOOD_COLUMNS.values()),
    )


def load_market_indicators(path):

    dataframe = pd.read_csv(
        path,
        parse_dates=["trading_date"],
        float_precision="round_trip",
    )

    required = [
        "trading_date",
        *MARKET_TARGETS.keys(),
    ]

    if not set(required).issubset(dataframe.columns):
        raise ValueError("Missing market indicator columns")

    dataframe = normalize_dates(
        dataframe[required]
    )

    return validate_daily_data(
        dataframe,
        list(MARKET_TARGETS),
    )


def align_market_and_mood(mood, market):

    if not mood["trading_date"].equals(
        market["trading_date"]
    ):
        raise ValueError("Mood and market calendars differ")

    full = mood.merge(
        market,
        on="trading_date",
        how="left",
        validate="one_to_one",
    )

    required = [
        *MOOD_COLUMNS.values(),
        *MARKET_TARGETS.keys(),
    ]

    full["is_common_valid"] = (
        full[required].notna().all(axis=1)
    )

    common = (
        full.loc[full["is_common_valid"]]
        .copy()
        .reset_index(drop=True)
    )

    if len(full) != 267:
        raise ValueError("Expected 267 historical days")

    if len(common) != 207:
        raise ValueError(
            f"Expected 207 valid days, got {len(common)}"
        )

    if full["trading_date"].min() != pd.Timestamp(
        "2017-03-30"
    ):
        raise ValueError("Unexpected study start date")

    if common["trading_date"].min() != pd.Timestamp(
        "2017-06-29"
    ):
        raise ValueError("Unexpected first valid date")

    if common["trading_date"].max() != pd.Timestamp(
        "2018-05-04"
    ):
        raise ValueError("Unexpected study end date")

    if not np.isfinite(
        common[required].to_numpy(dtype=float)
    ).all():
        raise ValueError("Non-finite common observations")

    return full, common


def calculate_market_correlations(common):

    records = []

    for model_id in MODEL_ORDER:

        x = common[
            MOOD_COLUMNS[model_id]
        ].to_numpy(dtype=float)

        for target, target_name in MARKET_TARGETS.items():

            y = common[target].to_numpy(dtype=float)

            if np.std(x) == 0 or np.std(y) == 0:
                raise ValueError("Constant correlation input")

            pearson_r, pearson_p = pearsonr(x, y)
            spearman_r, spearman_p = spearmanr(x, y)

            records.append({
                "model_id": model_id,
                "model_name": MODEL_NAMES[model_id],
                "mood_indicator": "bullishness_z60",
                "market_target": target,
                "market_target_name": target_name,
                "n_obs": len(x),
                "pearson_r": float(pearson_r),
                "pearson_p": float(pearson_p),
                "spearman_r": float(spearman_r),
                "spearman_p": float(spearman_p),
            })

    return pd.DataFrame(records)


def compare_with_reference(actual, reference):

    keys = [
        "model_id",
        "mood_indicator",
        "market_target",
    ]

    merged = actual.merge(
        reference,
        on=keys,
        how="outer",
        suffixes=("_actual", "_original"),
        indicator=True,
        validate="one_to_one",
    )

    if len(merged) != 10:
        raise ValueError("Expected ten reference pairs")

    if not merged["_merge"].eq("both").all():
        raise ValueError("Reference correlation keys differ")

    records = []

    for _, row in merged.iterrows():

        same_count = (
            int(row["n_obs_actual"])
            == int(row["n_obs_original"])
            == 207
        )

        for metric in [
            "pearson_r",
            "pearson_p",
            "spearman_r",
            "spearman_p",
        ]:

            original = float(
                row[f"{metric}_original"]
            )

            reproduced = float(
                row[f"{metric}_actual"]
            )

            if metric.endswith("_p"):
                atol = PVALUE_ATOL
                rtol = PVALUE_RTOL
            else:
                atol = COEFFICIENT_ATOL
                rtol = 0.0

            passed = (
                same_count
                and np.isfinite(original)
                and np.isfinite(reproduced)
                and np.isclose(
                    reproduced,
                    original,
                    atol=atol,
                    rtol=rtol,
                )
            )

            records.append({
                "model_id": row["model_id"],
                "market_target": row["market_target"],
                "metric": metric,
                "original_value": original,
                "reproduced_value": reproduced,
                "absolute_error": abs(
                    reproduced - original
                ),
                "status": "PASS" if passed else "FAIL",
            })

    return pd.DataFrame(records)


def build_model_comparison(correlations):

    records = []

    for model_id in MODEL_ORDER:

        subset = (
            correlations.loc[
                correlations["model_id"].eq(model_id)
            ]
            .set_index("market_target")
        )

        records.append({
            "model_id": model_id,
            "model_name": MODEL_NAMES[model_id],
            "n_obs": 207,
            "return_pearson": subset.loc[
                "daily_return", "pearson_r"
            ],
            "return_spearman": subset.loc[
                "daily_return", "spearman_r"
            ],
            "breadth_pearson": subset.loc[
                "market_breadth", "pearson_r"
            ],
            "breadth_spearman": subset.loc[
                "market_breadth", "spearman_r"
            ],
        })

    return pd.DataFrame(records)


def build_attention_ablation(comparison):

    indexed = comparison.set_index("model_id")

    records = []

    for metric in [
        "return_pearson",
        "return_spearman",
        "breadth_pearson",
        "breadth_spearman",
    ]:

        without = float(indexed.loc["DL-01", metric])
        with_attention = float(indexed.loc["DL-02", metric])

        delta = with_attention - without

        records.append({
            "metric": metric,
            "without_attention": without,
            "with_attention": with_attention,
            "delta": delta,
            "direction": (
                "Increased" if delta > 0
                else "Decreased" if delta < 0
                else "Unchanged"
            ),
        })

    return pd.DataFrame(records)


def plot_market_comparison(comparison, output_path):

    x = np.arange(len(comparison))
    width = 0.34

    fig, axes = plt.subplots(
        1, 2,
        figsize=(12, 4.8),
    )

    for ax, method in zip(
        axes,
        ["pearson", "spearman"],
    ):

        bars_return = ax.bar(
            x - width / 2,
            comparison[f"return_{method}"],
            width,
            label="Daily Return",
            color="#4C78A8",
        )

        bars_breadth = ax.bar(
            x + width / 2,
            comparison[f"breadth_{method}"],
            width,
            label="Market Breadth",
            color="#72B7B2",
        )

        ax.bar_label(
            bars_return,
            fmt="%.3f",
            fontsize=8,
            padding=3,
        )

        ax.bar_label(
            bars_breadth,
            fmt="%.3f",
            fontsize=8,
            padding=3,
        )

        values = comparison[
            [
                f"return_{method}",
                f"breadth_{method}",
            ]
        ].to_numpy()

        lower = min(0.0, float(values.min()) - 0.08)
        upper = max(0.65, float(values.max()) + 0.08)

        ax.set_ylim(lower, upper)
        ax.set_xticks(x)
        ax.set_xticklabels(comparison["model_id"])
        ax.set_title(f"{method.title()} Correlation")
        ax.set_ylabel("Correlation coefficient")
        ax.axhline(0, color="black", linewidth=0.7)
        ax.grid(axis="y", alpha=0.2)
        ax.legend(fontsize=8)

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle(
        "Historical Market Correlation Across Five Models\n"
        "207 Common Valid Trading Days"
    )

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)


def plot_primary_scatter(common, correlations, output_path):

    fig, axes = plt.subplots(
        1, 2,
        figsize=(11, 4.5),
    )

    x = common["bullishness_z60_dl_02"].to_numpy()

    for ax, (target, name) in zip(
        axes,
        MARKET_TARGETS.items(),
    ):

        y = common[target].to_numpy()

        result = correlations.loc[
            correlations["model_id"].eq("DL-02")
            & correlations["market_target"].eq(target)
        ].iloc[0]

        ax.scatter(
            x,
            y,
            alpha=0.55,
            s=22,
            color="#4C78A8",
            edgecolors="none",
        )

        slope, intercept = np.polyfit(x, y, 1)

        line_x = np.linspace(
            x.min(),
            x.max(),
            100,
        )

        ax.plot(
            line_x,
            slope * line_x + intercept,
            color="#E45756",
            linewidth=2,
        )

        ax.set_xlabel("DL-02 Bullishness Z60")
        ax.set_ylabel(name)

        ax.set_title(
            f"Pearson r = {result['pearson_r']:.3f}\n"
            f"Spearman r = {result['spearman_r']:.3f}"
        )

        ax.grid(alpha=0.2)

    fig.suptitle(
        "Primary Mood Index and Historical Market Indicators"
    )

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)


def run_market_demo(
    mood_path=DEFAULT_MOOD_INPUT,
    market_path=DEFAULT_MARKET_INPUT,
    reference_path=DEFAULT_REFERENCE,
    output_dir=DEFAULT_OUTPUT_DIR,
):

    output_dir = Path(output_dir)

    metrics_dir = output_dir / "metrics"
    figures_dir = output_dir / "figures"

    for directory in [
        output_dir,
        metrics_dir,
        figures_dir,
    ]:
        directory.mkdir(parents=True, exist_ok=True)

    mood = load_mood_index(mood_path)
    market = load_market_indicators(market_path)

    full, common = align_market_and_mood(
        mood,
        market,
    )

    correlations = calculate_market_correlations(
        common
    )

    reference = pd.read_csv(
        reference_path,
        float_precision="round_trip",
    )

    reproduction = compare_with_reference(
        correlations,
        reference,
    )

    reproduction.to_csv(
        metrics_dir / "deployment_market_reproduction.csv",
        index=False,
        float_format="%.17g",
    )

    if not reproduction["status"].eq("PASS").all():

        failed = reproduction.loc[
            reproduction["status"].ne("PASS")
        ]

        raise AssertionError(
            "Market reproduction failed:\n"
            + failed.to_string(index=False)
        )

    comparison = build_model_comparison(correlations)

    ablation = build_attention_ablation(comparison)

    output_tables = {
        "market_demo_full_dataset.csv": full,
        "market_demo_common_dataset.csv": common,
        "market_demo_correlations.csv": correlations,
        "market_demo_model_comparison.csv": comparison,
        "market_demo_attention_ablation.csv": ablation,
    }

    for filename, dataframe in output_tables.items():

        dataframe.to_csv(
            output_dir / filename,
            index=False,
            date_format="%Y-%m-%d",
            float_format="%.17g",
        )

    plot_market_comparison(
        comparison,
        figures_dir / "market_demo_correlation_comparison.png",
    )

    plot_primary_scatter(
        common,
        correlations,
        figures_dir / "market_demo_primary_scatter.png",
    )

    return {
        "full_dataset": full,
        "common_dataset": common,
        "correlations": correlations,
        "reproduction": reproduction,
        "model_comparison": comparison,
        "attention_ablation": ablation,
    }


def main():

    parser = argparse.ArgumentParser(
        description="Reproduce historical market correlations."
    )

    parser.add_argument(
        "--mood-input",
        type=Path,
        default=DEFAULT_MOOD_INPUT,
    )

    parser.add_argument(
        "--market-input",
        type=Path,
        default=DEFAULT_MARKET_INPUT,
    )

    parser.add_argument(
        "--reference",
        type=Path,
        default=DEFAULT_REFERENCE,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )

    args = parser.parse_args()

    result = run_market_demo(
        mood_path=args.mood_input,
        market_path=args.market_input,
        reference_path=args.reference,
        output_dir=args.output_dir,
    )

    print("=" * 65)
    print("Shanghai Composite Mood Index - Market Validation")
    print("=" * 65)

    print("Full trading days:", len(result["full_dataset"]))
    print("Common valid days:", len(result["common_dataset"]))
    print("Correlation pairs:", len(result["correlations"]))

    print(
        "Numerical validation:",
        result["reproduction"]["status"].eq("PASS").sum(),
        "/",
        len(result["reproduction"]),
    )

    print("\nModel comparison:")
    print(result["model_comparison"].to_string(index=False))

    print("\nAttention ablation:")
    print(result["attention_ablation"].to_string(index=False))

    print("\nMarket validation completed successfully.")

    print(
        "Scope: contemporaneous association, "
        "not forecasting or causality."
    )


if __name__ == "__main__":
    main()
