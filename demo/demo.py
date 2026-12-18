
"""Run the pretrained SSE Mood Index demonstration."""

import argparse
import sys

from pathlib import Path

import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


REPO_ROOT = Path(__file__).resolve().parents[1]

if str(REPO_ROOT) not in sys.path:

    sys.path.insert(0, str(REPO_ROOT))


from src.main import (
    create_parser,
    run_pipeline,
)


def plot_sentiment_distribution(predictions, output_path):

    labels = ["Bearish", "Neutral", "Bullish"]

    counts = (

        predictions["pred_sentiment"]

        .value_counts()

        .reindex(labels, fill_value=0)
    )

    fig, ax = plt.subplots(figsize=(7, 4))

    bars = ax.bar(

        labels,

        counts.values,

        color=["#C44E52", "#9CA3AF", "#55A868"],
    )

    ax.bar_label(bars, padding=3)

    ax.set_title("Predicted Sentiment Distribution")

    ax.set_ylabel("Number of Synthetic Titles")

    ax.set_xlabel("Predicted Sentiment")

    ax.set_ylim(

        0,

        max(counts.max() * 1.15, 1),
    )

    fig.tight_layout()

    output_path.parent.mkdir(

        parents=True,

        exist_ok=True,
    )

    fig.savefig(

        output_path,

        dpi=160,

        bbox_inches="tight",
    )

    plt.close(fig)


def plot_mood_index(mood_df, output_path):

    dates = pd.to_datetime(

        mood_df["trading_date"]
    )

    fig, axes = plt.subplots(

        2,

        1,

        figsize=(11, 7),

        sharex=True,
    )

    axes[0].plot(

        dates,

        mood_df["bullishness_raw"],

        color="#4C72B0",

        label="Raw Bullishness",
    )

    axes[0].axhline(

        0,

        color="gray",

        linewidth=0.8,
    )

    axes[0].set_title(

        "Daily Raw Bullishness"
    )

    axes[0].set_ylabel("Raw Index")

    axes[0].legend()

    axes[1].plot(

        dates,

        mood_df["bullishness_z60"],

        color="#4C72B0",

        label="Bullishness Z60",
    )

    axes[1].plot(

        dates,

        mood_df["emotion_z60"],

        color="#DD8452",

        label="Emotion Z60",
    )

    axes[1].axhline(

        0,

        color="gray",

        linewidth=0.8,
    )

    axes[1].set_title(

        "60-Trading-Day Standardized Mood Indices"
    )

    axes[1].set_ylabel("Z-score")

    axes[1].set_xlabel("Trading Date")

    axes[1].legend()

    fig.suptitle(

        "SSE Mood Index — Synthetic Demonstration"
    )

    fig.autofmt_xdate()

    fig.tight_layout()

    output_path.parent.mkdir(

        parents=True,

        exist_ok=True,
    )

    fig.savefig(

        output_path,

        dpi=160,

        bbox_inches="tight",
    )

    plt.close(fig)


def run_demo(model_id="DL-02", device="cpu", output_dir=None):

    if output_dir is None:

        output_dir = REPO_ROOT / "results"

    output_dir = Path(output_dir)

    output_dir.mkdir(

        parents=True,

        exist_ok=True,
    )

    print("=" * 60)

    print("Shanghai Composite Mood Index Demo")

    print("=" * 60)

    print("Data source: Synthetic demonstration")

    print("Not historical market sentiment.")

    parser = create_parser()

    args = parser.parse_args([

        "--input",

        str(REPO_ROOT / "demo" / "sample_titles.csv"),

        "--model",

        model_id,

        "--device",

        device,

        "--mood-index",

        "--calendar",

        str(

            REPO_ROOT

            / "demo"

            / "sample_trading_calendar.csv"
        ),

        "--output",

        str(output_dir / "demo_predictions.csv"),

        "--mood-output",

        str(output_dir / "demo_mood_index.csv"),
    ])

    result = run_pipeline(args)

    predictions = result["predictions"]

    mood_df = result["mood_index"]

    figure_dir = output_dir / "figures"

    distribution_path = (

        figure_dir

        / "demo_sentiment_distribution.png"
    )

    mood_figure_path = (

        figure_dir

        / "demo_mood_index.png"
    )

    plot_sentiment_distribution(

        predictions,

        distribution_path,
    )

    plot_mood_index(

        mood_df,

        mood_figure_path,
    )

    print("\nDemo outputs:")

    print(result["prediction_path"])

    print(result["mood_path"])

    print(distribution_path)

    print(mood_figure_path)

    print(

        "\nAttention Z60 may be undefined because "

        "the synthetic dataset has a constant daily post count."
    )

    print("\nDemo completed successfully.")

    return result


def main():

    parser = argparse.ArgumentParser(

        description="Run the pretrained SSE Mood Index demo."
    )

    parser.add_argument(

        "--model",

        choices=["DL-01", "DL-02"],

        default="DL-02",
    )

    parser.add_argument(

        "--device",

        choices=["cpu", "cuda", "auto"],

        default="cpu",
    )

    parser.add_argument(

        "--output-dir",

        type=Path,

        default=REPO_ROOT / "results",
    )

    args = parser.parse_args()

    run_demo(

        model_id=args.model,

        device=args.device,

        output_dir=args.output_dir,
    )


if __name__ == "__main__":

    main()
