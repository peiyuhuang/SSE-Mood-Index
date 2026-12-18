
"""Command-line interface for the Shanghai Composite Mood Index."""

import argparse
import json
import sys

from pathlib import Path

import pandas as pd
import torch


# Support both execution methods:
#
# python -m src.main
# python src/main.py

if __package__ in (None, ""):

    sys.path.insert(
        0,
        str(Path(__file__).resolve().parents[1]),
    )


from src.config import (
    PRIMARY_MODEL,
    DEVICE,
    INFERENCE_BATCH_SIZE,
    MODEL_PATHS,
    VOCAB_PATH,
    SAMPLE_DATA_PATH,
    DEMO_PREDICTIONS_PATH,
    DEMO_MOOD_INDEX_PATH,
)

from src.utils import (
    load_vocabulary,
    predict_dataframe,
    build_mood_index,
    validate_trading_calendar,
)


SUPPORTED_MODELS = (
    "DL-01",
    "DL-02",
)


# ============================================================
# Command-Line Arguments
# ============================================================

def create_parser():

    parser = argparse.ArgumentParser(

        description=(
            "Shanghai Composite Mood Index: "
            "pretrained financial sentiment inference "
            "and daily Mood Index construction."
        ),

        formatter_class=(
            argparse.ArgumentDefaultsHelpFormatter
        ),
    )

    input_group = (
        parser.add_mutually_exclusive_group()
    )

    input_group.add_argument(

        "--text",

        type=str,

        help="Single financial text for sentiment inference.",
    )

    input_group.add_argument(

        "--input",

        type=Path,

        help="Input CSV file containing financial texts.",
    )

    parser.add_argument(

        "--model",

        choices=SUPPORTED_MODELS,

        default=PRIMARY_MODEL,

        help="Pretrained sentiment classification model.",
    )

    parser.add_argument(

        "--text-column",

        type=str,

        default="title",

        help="Input CSV text column.",
    )

    parser.add_argument(

        "--normalized",

        action="store_true",

        help="Indicate that input texts are already normalized.",
    )

    parser.add_argument(

        "--batch-size",

        type=int,

        default=INFERENCE_BATCH_SIZE,

        help="Inference batch size.",
    )

    parser.add_argument(

        "--device",

        choices=["cpu", "cuda", "auto"],

        default=DEVICE,

        help="Inference device.",
    )

    parser.add_argument(

        "--output",

        type=Path,

        default=DEMO_PREDICTIONS_PATH,

        help="Prediction output CSV path.",
    )

    parser.add_argument(

        "--mood-index",

        action="store_true",

        help="Construct daily Mood Index components.",
    )

    parser.add_argument(

        "--calendar",

        type=Path,

        default=None,

        help=(
            "CSV containing a complete trading calendar "
            "with a trading_date column."
        ),
    )

    parser.add_argument(

        "--mood-output",

        type=Path,

        default=DEMO_MOOD_INDEX_PATH,

        help="Mood Index output CSV path.",
    )

    parser.add_argument(

        "--quiet",

        action="store_true",

        help="Suppress progress messages.",
    )

    return parser


# ============================================================
# Runtime Configuration
# ============================================================

def resolve_device(device):

    if device == "auto":

        return (
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

    if (
        device == "cuda"
        and not torch.cuda.is_available()
    ):

        raise RuntimeError(
            "CUDA is unavailable. "
            "Use --device cpu instead."
        )

    return device


def validate_model_files(model_id):

    checkpoint_path = MODEL_PATHS[model_id]

    missing_files = [

        path

        for path in [
            checkpoint_path,
            VOCAB_PATH,
        ]

        if not path.is_file()
    ]

    if missing_files:

        missing_text = "\n".join(
            str(path)
            for path in missing_files
        )

        raise FileNotFoundError(

            "Required pretrained model files are missing:\n"

            f"{missing_text}\n"

            "Download and extract the pretrained model "
            "package into checkpoints/ as described "
            "in README.md."
        )

    return checkpoint_path


def validate_arguments(args):

    if args.batch_size <= 0:

        raise ValueError(
            "--batch-size must be greater than zero."
        )

    if (
        args.calendar is not None
        and not args.mood_index
    ):

        raise ValueError(
            "--calendar requires --mood-index."
        )

    if (
        args.text is not None
        and args.mood_index
    ):

        raise ValueError(

            "Daily Mood Index construction requires "
            "CSV input with a trading_date column."
        )

    if args.mood_index:

        if (
            args.output.resolve()
            == args.mood_output.resolve()
        ):

            raise ValueError(
                "Prediction and Mood Index outputs "
                "must use different file paths."
            )


# ============================================================
# Input Data Loading
# ============================================================

def load_input_data(args):

    if args.text is not None:

        dataframe = pd.DataFrame({

            "post_id": ["single_001"],

            args.text_column: [args.text],
        })

        return dataframe, "single_text"

    input_path = (

        args.input

        if args.input is not None

        else SAMPLE_DATA_PATH
    )

    if not input_path.is_file():

        raise FileNotFoundError(

            f"Input CSV not found: {input_path}"
        )

    dataframe = pd.read_csv(

        input_path,

        encoding="utf-8-sig",

        dtype={
            args.text_column: "string",
        },
    )

    if dataframe.empty:

        raise ValueError(
            "Input CSV contains no observations."
        )

    if args.text_column not in dataframe.columns:

        raise KeyError(

            f"Missing text column: {args.text_column}"
        )

    if dataframe[args.text_column].isna().any():

        raise ValueError(

            "Input CSV contains missing texts."
        )

    if (
        args.mood_index
        and "trading_date" not in dataframe.columns
    ):

        raise KeyError(

            "Mood Index construction requires "
            "a trading_date column."
        )

    return dataframe, str(input_path)


def load_trading_calendar(calendar_path):

    if calendar_path is None:

        return None

    if not calendar_path.is_file():

        raise FileNotFoundError(

            f"Trading calendar not found: {calendar_path}"
        )

    calendar_df = pd.read_csv(

        calendar_path,

        encoding="utf-8-sig",
    )

    if "trading_date" not in calendar_df.columns:

        raise KeyError(

            "Trading calendar CSV must contain "
            "a trading_date column."
        )

    return validate_trading_calendar(

        calendar_df["trading_date"]
    )


# ============================================================
# Output Management
# ============================================================

def save_dataframe(dataframe, output_path):

    output_path = Path(output_path)

    output_path.parent.mkdir(

        parents=True,

        exist_ok=True,
    )

    dataframe.to_csv(

        output_path,

        index=False,

        encoding="utf-8-sig",
    )

    return output_path


def print_prediction_summary(predictions):

    print("\nSentiment Distribution")
    print("-" * 60)

    counts = (

        predictions["pred_sentiment"]

        .value_counts()

        .reindex(

            [
                "Bearish",
                "Neutral",
                "Bullish",
            ],

            fill_value=0,
        )
    )

    for label, count in counts.items():

        ratio = (

            count / len(predictions)
        )

        print(

            f"{label:<12}: "

            f"{count:>6,} "

            f"({ratio:.2%})"
        )

    print(

        f"\nMean confidence: "

        f"{predictions['confidence'].mean():.6f}"
    )

    preview_columns = [

        "title_normalized",

        "pred_sentiment",

        "p_bearish",

        "p_neutral",

        "p_bullish",

        "confidence",
    ]

    print("\nPrediction Preview")
    print("-" * 60)

    print(

        predictions[preview_columns]

        .head(10)

        .round(6)

        .to_string(index=False)
    )


def print_mood_summary(mood_df):

    print("\nMood Index Summary")
    print("-" * 60)

    print(

        f"Daily observations : "

        f"{len(mood_df):,}"
    )

    print(

        f"Observed days      : "

        f"{mood_df['has_observation'].sum():,}"
    )

    preview_columns = [

        "trading_date",

        "post_count",

        "bullishness_raw",

        "emotion_raw",

        "attention_raw",
    ]

    if "valid_mood_index" in mood_df.columns:

        valid_days = int(

            mood_df["valid_mood_index"].sum()
        )

        print(

            f"Valid rolling days : {valid_days:,}"
        )

        preview_columns.extend([

            "bullishness_z60",

            "emotion_z60",

            "attention_z60",
        ])

        if valid_days == 0:

            print(

                "Note: No valid 60-day rolling window "

                "is available in the supplied data."
            )

    else:

        print(

            "Rolling standardization was not applied "

            "because no trading calendar was provided."
        )

    print("\nMood Index Preview")
    print("-" * 60)

    print(

        mood_df[preview_columns]

        .head(10)

        .round(6)

        .to_string(index=False)
    )


# ============================================================
# Main Pipeline
# ============================================================

def run_pipeline(args):

    validate_arguments(args)

    device = resolve_device(
        args.device
    )

    checkpoint_path = validate_model_files(

        args.model
    )

    dataframe, input_description = (

        load_input_data(args)
    )

    trading_calendar = load_trading_calendar(

        args.calendar
    )

    # Protect input files from accidental overwrite.

    protected_paths = {

        checkpoint_path.resolve(),

        VOCAB_PATH.resolve(),
    }

    if args.text is None:

        input_path = (

            args.input

            if args.input is not None

            else SAMPLE_DATA_PATH
        )

        protected_paths.add(
            input_path.resolve()
        )

    if args.calendar is not None:

        protected_paths.add(
            args.calendar.resolve()
        )

    if args.output.resolve() in protected_paths:

        raise ValueError(
            "Prediction output would overwrite an input file."
        )

    if (

        args.mood_index

        and args.mood_output.resolve() in protected_paths
    ):

        raise ValueError(
            "Mood Index output would overwrite an input file."
        )

    if not args.quiet:

        print("=" * 60)

        print("Shanghai Composite Mood Index")

        print("=" * 60)

        print(f"Model      : {args.model}")

        print(f"Device     : {device}")

        print(f"Batch size : {args.batch_size}")

        print(f"Input      : {input_description}")

        print(f"Texts      : {len(dataframe):,}")

        print(f"Checkpoint : {checkpoint_path.name}")

    vocabulary = load_vocabulary()

    predictions = predict_dataframe(

        dataframe=dataframe,

        model_id=args.model,

        text_column=args.text_column,

        batch_size=args.batch_size,

        device=device,

        normalize=not args.normalized,

        vocabulary=vocabulary,
    )

    mood_df = None

    if args.mood_index:

        mood_df = build_mood_index(

            predictions,

            trading_calendar=trading_calendar,
        )

    prediction_path = save_dataframe(

        predictions,

        args.output,
    )

    mood_path = None

    if mood_df is not None:

        mood_path = save_dataframe(

            mood_df,

            args.mood_output,
        )

    if not args.quiet:

        print_prediction_summary(

            predictions
        )

        print(

            f"\nPredictions saved to: {prediction_path}"
        )

        if mood_df is not None:

            print_mood_summary(

                mood_df
            )

            print(

                f"\nMood Index saved to: {mood_path}"
            )

    if args.text is not None:

        row = predictions.iloc[0]

        single_result = {

            "model_id": str(row["model_id"]),

            "text": str(row["title_normalized"]),

            "pred_sentiment": str(row["pred_sentiment"]),

            "p_bearish": float(row["p_bearish"]),

            "p_neutral": float(row["p_neutral"]),

            "p_bullish": float(row["p_bullish"]),

            "confidence": float(row["confidence"]),

            "sentiment_score": float(row["sentiment_score"]),

            "emotion_score": float(row["emotion_score"]),
        }

        print(

            json.dumps(

                single_result,

                indent=2,

                ensure_ascii=False,
            )
        )

    return {

        "predictions": predictions,

        "mood_index": mood_df,

        "prediction_path": prediction_path,

        "mood_path": mood_path,
    }


# ============================================================
# Program Entry Point
# ============================================================

def main(argv=None):

    parser = create_parser()

    args = parser.parse_args(argv)

    try:

        run_pipeline(args)

    except (

        FileNotFoundError,

        ValueError,

        TypeError,

        KeyError,

        RuntimeError,

        OSError,

    ) as error:

        print(

            f"Error: {error}",

            file=sys.stderr,
        )

        return 1

    if not args.quiet:

        print("\nExecution completed successfully.")

    return 0


if __name__ == "__main__":

    raise SystemExit(main())
