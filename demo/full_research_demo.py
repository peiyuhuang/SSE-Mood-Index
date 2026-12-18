
"""Reproduce historical SSE Mood Indices from daily aggregation."""

import argparse
import json
import sys

from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


REPO_ROOT = Path(__file__).resolve().parents[1]

if str(REPO_ROOT) not in sys.path:

    sys.path.insert(0, str(REPO_ROOT))


from src.utils import (
    construct_raw_mood_indices,
    standardize_mood_indices,
)


MODEL_IDS = [
    "B1",
    "B2",
    "B3",
    "DL-01",
    "DL-02",
]

MODEL_NAMES = {
    "B1": "Lexicon",
    "B2": "TF-IDF + Logistic Regression",
    "B3": "TF-IDF + Naive Bayes",
    "DL-01": "BiGRU",
    "DL-02": "BiGRU + Attention",
}

PRIMARY_MODEL = "DL-02"

INDICATORS = [
    "bullishness_raw",
    "emotion_raw",
    "attention_raw",
    "bullishness_z60",
    "emotion_z60",
    "attention_z60",
]

ATOL = 1e-6

EXPECTED_TRADING_DAYS = 267

EXPECTED_OBSERVED_DAYS = 266

EXPECTED_VALID_DAYS = 207


# ============================================================
# Research Data Loading
# ============================================================

def load_research_data(data_dir):

    data_dir = Path(data_dir)

    daily = pd.read_csv(
        data_dir / "daily_sentiment_aggregation.csv",
        float_precision="round_trip",
        parse_dates=["trading_date"],
    )

    reference = pd.read_csv(
        data_dir / "original_mood_index_reference.csv",
        float_precision="round_trip",
        parse_dates=["trading_date"],
    )

    calendar_df = pd.read_csv(
        data_dir / "trading_calendar.csv",
        parse_dates=["trading_date"],
    )

    calendar = pd.DatetimeIndex(
        calendar_df["trading_date"]
    ).normalize()

    if (
        len(calendar) != EXPECTED_TRADING_DAYS
        or calendar.has_duplicates
        or calendar.hasnans
        or not calendar.is_monotonic_increasing
    ):

        raise ValueError(
            "Invalid historical trading calendar."
        )

    for name, dataframe in [
        ("daily", daily),
        ("reference", reference),
    ]:

        dataframe["trading_date"] = (
            dataframe["trading_date"].dt.normalize()
        )

        if dataframe.duplicated(
            ["model_id", "trading_date"]
        ).any():

            raise ValueError(
                f"Duplicate model-date records: {name}"
            )

        if set(dataframe["model_id"]) != set(MODEL_IDS):

            raise ValueError(
                f"Unexpected model coverage: {name}"
            )

        if len(dataframe) != (
            len(MODEL_IDS) * len(calendar)
        ):

            raise ValueError(
                f"Unexpected record count: {name}"
            )

    return daily, reference, calendar


# ============================================================
# Mood Index Reconstruction
# ============================================================

def reconstruct_model_mood(
    daily,
    model_id,
    calendar,
):

    model_daily = (
        daily.loc[
            daily["model_id"].eq(model_id)
        ]
        .copy()
        .sort_values("trading_date")
        .reset_index(drop=True)
    )

    if not pd.DatetimeIndex(
        model_daily["trading_date"]
    ).equals(calendar):

        raise ValueError(
            f"Trading calendar mismatch: {model_id}"
        )

    # Use the same validated implementation as the
    # original deployment reproduction in Cell 7B.

    raw_mood = construct_raw_mood_indices(
        model_daily
    )

    mood = standardize_mood_indices(
        raw_mood,
        trading_calendar=calendar,
    )

    mood = (
        mood.sort_values("trading_date")
        .reset_index(drop=True)
    )

    mood["model_id"] = model_id

    if not pd.DatetimeIndex(
        mood["trading_date"]
    ).equals(calendar):

        raise ValueError(
            f"Reconstructed calendar mismatch: {model_id}"
        )

    observed_days = int(
        mood["has_observation"].sum()
    )

    valid_days = int(
        mood["valid_mood_index"].sum()
    )

    if observed_days != EXPECTED_OBSERVED_DAYS:

        raise ValueError(
            f"Unexpected observed days: {model_id}"
        )

    if valid_days != EXPECTED_VALID_DAYS:

        raise ValueError(
            f"Unexpected valid Mood Index days: {model_id}"
        )

    return mood


# ============================================================
# Numerical Reproduction Validation
# ============================================================

def compare_with_reference(
    reconstructed,
    reference,
    model_id,
):

    expected = (
        reference.loc[
            reference["model_id"].eq(model_id)
        ]
        .sort_values("trading_date")
        .reset_index(drop=True)
    )

    actual = (
        reconstructed
        .sort_values("trading_date")
        .reset_index(drop=True)
    )

    if not pd.DatetimeIndex(
        actual["trading_date"]
    ).equals(
        pd.DatetimeIndex(
            expected["trading_date"]
        )
    ):

        raise ValueError(
            f"Reference date mismatch: {model_id}"
        )

    records = []

    for column in INDICATORS:

        expected_values = (
            expected[column]
            .to_numpy(dtype=np.float64)
        )

        actual_values = (
            actual[column]
            .to_numpy(dtype=np.float64)
        )

        missing_mask_match = np.array_equal(
            np.isnan(expected_values),
            np.isnan(actual_values),
        )

        finite_mask_match = np.array_equal(
            np.isfinite(expected_values),
            np.isfinite(actual_values),
        )

        finite_mask = (
            np.isfinite(expected_values)
            & np.isfinite(actual_values)
        )

        passed = bool(
            missing_mask_match
            and finite_mask_match
            and finite_mask.any()
            and np.allclose(
                expected_values,
                actual_values,
                atol=ATOL,
                rtol=0,
                equal_nan=True,
            )
        )

        if finite_mask.any():

            errors = np.abs(
                actual_values[finite_mask]
                - expected_values[finite_mask]
            )

            max_error = float(errors.max())

            mean_error = float(errors.mean())

        else:

            max_error = np.nan

            mean_error = np.nan

        records.append({
            "model_id": model_id,
            "indicator": column,
            "comparison_rows": int(finite_mask.sum()),
            "missing_mask_match": missing_mask_match,
            "finite_mask_match": finite_mask_match,
            "max_absolute_error": max_error,
            "mean_absolute_error": mean_error,
            "absolute_tolerance": ATOL,
            "status": "PASS" if passed else "FAIL",
        })

    return records


# ============================================================
# Research Visualization
# ============================================================

def plot_primary_mood_index(
    primary_mood,
    output_path,
):

    dates = pd.to_datetime(
        primary_mood["trading_date"]
    )

    indicators = [
        (
            "bullishness_z60",
            "Bullishness",
            "#4C72B0",
        ),
        (
            "emotion_z60",
            "Emotion",
            "#DD8452",
        ),
        (
            "attention_z60",
            "Attention",
            "#55A868",
        ),
    ]

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(12, 9),
        sharex=True,
    )

    for ax, (column, label, color) in zip(
        axes,
        indicators,
    ):

        ax.plot(
            dates,
            primary_mood[column],
            color=color,
            linewidth=1.4,
            label=label,
        )

        ax.axhline(
            0,
            color="gray",
            linewidth=0.8,
        )

        ax.set_ylabel("Z-score")

        ax.set_title(label, loc="left")

        ax.grid(alpha=0.2)

    axes[-1].set_xlabel("Trading Date")

    fig.suptitle(
        "Shanghai Composite Mood Index\n"
        "DL-02: BiGRU with Attention",
        fontsize=15,
    )

    fig.autofmt_xdate()

    fig.tight_layout(
        rect=[0, 0, 1, 0.94]
    )

    fig.savefig(
        output_path,
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(fig)


def plot_cross_model_bullishness(
    all_mood,
    output_path,
):

    fig, ax = plt.subplots(
        figsize=(12, 5),
    )

    for model_id in MODEL_IDS:

        model_mood = (
            all_mood.loc[
                all_mood["model_id"].eq(model_id)
            ]
            .sort_values("trading_date")
        )

        is_primary = (
            model_id == PRIMARY_MODEL
        )

        ax.plot(
            pd.to_datetime(
                model_mood["trading_date"]
            ),
            model_mood["bullishness_z60"],
            linewidth=2.0 if is_primary else 1.0,
            alpha=1.0 if is_primary else 0.65,
            label=(
                f"{model_id}: "
                f"{MODEL_NAMES[model_id]}"
            ),
        )

    ax.axhline(
        0,
        color="gray",
        linewidth=0.8,
    )

    ax.set_title(
        "Cross-Model Bullishness Comparison"
    )

    ax.set_ylabel("Bullishness Z60")

    ax.set_xlabel("Trading Date")

    ax.legend(
        fontsize=8,
        ncol=2,
    )

    ax.grid(alpha=0.2)

    fig.autofmt_xdate()

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(fig)


def plot_raw_mood_components(
    primary_mood,
    output_path,
):

    dates = pd.to_datetime(
        primary_mood["trading_date"]
    )

    indicators = [
        (
            "bullishness_raw",
            "Raw Bullishness",
            "#4C72B0",
        ),
        (
            "emotion_raw",
            "Raw Emotion",
            "#DD8452",
        ),
        (
            "attention_raw",
            "Raw Attention",
            "#55A868",
        ),
    ]

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(12, 9),
        sharex=True,
    )

    for ax, (column, label, color) in zip(
        axes,
        indicators,
    ):

        ax.plot(
            dates,
            primary_mood[column],
            color=color,
            linewidth=1.2,
        )

        ax.set_title(label, loc="left")

        ax.set_ylabel("Raw Index")

        ax.grid(alpha=0.2)

    axes[-1].set_xlabel("Trading Date")

    fig.suptitle(
        "Original Daily Mood Index Components — DL-02",
        fontsize=15,
    )

    fig.autofmt_xdate()

    fig.tight_layout(
        rect=[0, 0, 1, 0.95]
    )

    fig.savefig(
        output_path,
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(fig)


# ============================================================
# Full Research Demo
# ============================================================

def run_full_research_demo(
    data_dir=None,
    output_dir=None,
):

    if data_dir is None:

        data_dir = (
            REPO_ROOT
            / "demo"
            / "research_data"
        )

    if output_dir is None:

        output_dir = (
            REPO_ROOT / "results"
        )

    data_dir = Path(data_dir)

    output_dir = Path(output_dir)

    metrics_dir = output_dir / "metrics"

    figures_dir = output_dir / "figures"

    for directory in [
        output_dir,
        metrics_dir,
        figures_dir,
    ]:

        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

    print("=" * 65)

    print("Shanghai Composite Mood Index — Full Research Demo")

    print("=" * 65)

    print(
        "Source: Previously generated "
        "daily sentiment aggregation"
    )

    print("Full-dataset inference: Not repeated")

    print("Model retraining: Not required")

    daily, reference, calendar = load_research_data(
        data_dir
    )

    print(
        f"\nDaily aggregation records: "
        f"{len(daily):,}"
    )

    print(
        f"Trading days: {len(calendar)}"
    )

    print(
        f"Research models: {len(MODEL_IDS)}"
    )

    all_results = []

    comparison_records = []

    model_summary_records = []

    for model_id in MODEL_IDS:

        print(f"\n[{model_id}] {MODEL_NAMES[model_id]}")

        mood = reconstruct_model_mood(
            daily,
            model_id,
            calendar,
        )

        comparisons = compare_with_reference(
            mood,
            reference,
            model_id,
        )

        all_results.append(mood)

        comparison_records.extend(
            comparisons
        )

        model_summary_records.append({
            "model_id": model_id,
            "model_name": MODEL_NAMES[model_id],
            "trading_days": len(mood),
            "observed_days": int(
                mood["has_observation"].sum()
            ),
            "valid_mood_days": int(
                mood["valid_mood_index"].sum()
            ),
            "passed_indicators": sum(
                row["status"] == "PASS"
                for row in comparisons
            ),
            "max_absolute_error": max(
                row["max_absolute_error"]
                for row in comparisons
            ),
        })

        print(
            f"Trading days : {len(mood)}"
        )

        print(
            f"Observed days: "
            f"{mood['has_observation'].sum()}"
        )

        print(
            f"Valid days   : "
            f"{mood['valid_mood_index'].sum()}"
        )

        for record in comparisons:

            print(
                f"{record['indicator']:<25}: "
                f"{record['status']} "
                f"| max error="
                f"{record['max_absolute_error']:.3e}"
            )

    all_mood = pd.concat(
        all_results,
        ignore_index=True,
    )

    comparison_df = pd.DataFrame(
        comparison_records
    )

    model_summary = pd.DataFrame(
        model_summary_records
    )

    if len(comparison_df) != 30:

        raise RuntimeError(
            "Expected 30 numerical comparisons."
        )

    if not comparison_df["status"].eq("PASS").all():

        raise RuntimeError(
            "Historical Mood Index reproduction failed."
        )

    primary_mood = (
        all_mood.loc[
            all_mood["model_id"].eq(PRIMARY_MODEL)
        ]
        .copy()
        .reset_index(drop=True)
    )

    primary_valid = (
        primary_mood.loc[
            primary_mood["valid_mood_index"]
        ]
        .copy()
        .reset_index(drop=True)
    )

    if len(primary_valid) != EXPECTED_VALID_DAYS:

        raise RuntimeError(
            "Unexpected primary valid Mood Index count."
        )

    if not np.allclose(
        primary_mood["sse_mood_index"],
        primary_mood["bullishness_z60"],
        atol=ATOL,
        rtol=0,
        equal_nan=True,
    ):

        raise RuntimeError(
            "Headline Mood Index definition mismatch."
        )

    # --------------------------------------------------------
    # Export reconstructed historical results
    # --------------------------------------------------------

    all_mood.to_csv(
        output_dir
        / "full_research_mood_index.csv",
        index=False,
        float_format="%.17g",
    )

    primary_mood.to_csv(
        output_dir
        / "full_research_primary_mood_index.csv",
        index=False,
        float_format="%.17g",
    )

    primary_valid.to_csv(
        output_dir
        / "full_research_primary_valid_mood_index.csv",
        index=False,
        float_format="%.17g",
    )

    comparison_df.to_csv(
        metrics_dir
        / "full_research_reproduction.csv",
        index=False,
    )

    model_summary.to_csv(
        metrics_dir
        / "full_research_model_summary.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Generate research figures
    # --------------------------------------------------------

    plot_primary_mood_index(
        primary_mood,
        figures_dir
        / "full_research_primary_mood_index.png",
    )

    plot_cross_model_bullishness(
        all_mood,
        figures_dir
        / "full_research_cross_model_bullishness.png",
    )

    plot_raw_mood_components(
        primary_mood,
        figures_dir
        / "full_research_raw_mood_components.png",
    )

    # --------------------------------------------------------
    # Export research reproduction summary
    # --------------------------------------------------------

    summary = {
        "demo_type": "full_historical_reproduction",
        "primary_model": PRIMARY_MODEL,
        "research_models": MODEL_IDS,
        "source_aggregation_records": len(daily),
        "reconstructed_records": len(all_mood),
        "trading_days": len(calendar),
        "observed_days_per_model": EXPECTED_OBSERVED_DAYS,
        "valid_days_per_model": EXPECTED_VALID_DAYS,
        "study_start": str(calendar.min().date()),
        "study_end": str(calendar.max().date()),
        "primary_first_valid_date": str(
            primary_valid["trading_date"].min().date()
        ),
        "primary_last_valid_date": str(
            primary_valid["trading_date"].max().date()
        ),
        "rolling_window": 60,
        "rolling_ddof": 0,
        "comparison_count": len(comparison_df),
        "passed_comparisons": int(
            comparison_df["status"].eq("PASS").sum()
        ),
        "maximum_absolute_error": float(
            comparison_df["max_absolute_error"].max()
        ),
        "absolute_tolerance": ATOL,
        "original_titles_included": False,
        "model_retraining_performed": False,
        "full_dataset_inference_performed": False,
        "market_correlation_recomputed": False,
    }

    (
        metrics_dir
        / "full_research_demo_summary.json"
    ).write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    print("\nResearch Model Summary")

    print("-" * 65)

    print(
        model_summary.to_string(index=False)
    )

    print("\nPrimary Mood Index Preview")

    print("-" * 65)

    print(
        primary_valid[
            [
                "trading_date",
                "bullishness_z60",
                "emotion_z60",
                "attention_z60",
            ]
        ]
        .head(10)
        .round(6)
        .to_string(index=False)
    )

    print("\n" + "=" * 65)

    print("Full research demo completed successfully.")

    print(
        f"Numerical comparisons: "
        f"{summary['passed_comparisons']}/30"
    )

    print(
        f"Maximum absolute error: "
        f"{summary['maximum_absolute_error']:.3e}"
    )

    print(
        f"Primary valid Mood Index days: "
        f"{len(primary_valid)}"
    )

    print("=" * 65)

    return {
        "all_mood": all_mood,
        "primary_mood": primary_mood,
        "primary_valid": primary_valid,
        "comparison": comparison_df,
        "model_summary": model_summary,
        "summary": summary,
    }


# ============================================================
# Command-Line Entry Point
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Reproduce the full historical "
            "Shanghai Composite Mood Index."
        )
    )

    parser.add_argument(
        "--data-dir",
        type=Path,
        default=(
            REPO_ROOT
            / "demo"
            / "research_data"
        ),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "results",
    )

    args = parser.parse_args()

    run_full_research_demo(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":

    main()
