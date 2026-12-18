
"""Reusable preprocessing, inference, and Mood Index utilities."""

import hashlib
import json
import re
import unicodedata

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .config import (
    PRIMARY_MODEL,
    VOCAB_PATH,
    VOCAB_SHA256,
    MAX_SEQ_LEN,
    PAD_ID,
    UNK_ID,
    LABEL_MAPPING,
)

from .model import (
    load_model,
    predict_probabilities,
)


# ============================================================
# Mood Index Configuration
# ============================================================

ROLLING_WINDOW = 60
ROLLING_MIN_PERIODS = 60
ROLLING_DDOF = 0
ROLLING_CENTER = False

ZERO_STD_TOLERANCE = 1e-12

BULLISHNESS_SMOOTHING = 1.0

ATTENTION_WINDOW = 20

DEFAULT_BATCH_SIZE = 128

PROBABILITY_COLUMNS = [
    "p_bearish",
    "p_neutral",
    "p_bullish",
]

RAW_MOOD_COLUMNS = [
    "bullishness_raw",
    "emotion_raw",
    "attention_raw",
]

STANDARDIZED_MOOD_COLUMNS = [
    "bullishness_z60",
    "emotion_z60",
    "attention_z60",
]


# ============================================================
# Text Preprocessing
# ============================================================

def normalize_text(text):
    """Normalize raw text using the original Guba procedure."""

    if not isinstance(text, str):
        raise TypeError("Input text must be a string.")

    text = unicodedata.normalize("NFKC", text)

    text = re.sub(
        r"[\u200b-\u200d\u2060\ufeff]",
        "",
        text,
    )

    text = re.sub(r"\s+", " ", text)

    return text.strip()


def validate_text(text):
    """Reject invalid or empty input text."""

    if not isinstance(text, str):
        raise TypeError("Input text must be a string.")

    if not text.strip():
        raise ValueError("Empty text is not allowed.")

    return text


# ============================================================
# Vocabulary
# ============================================================

def load_vocabulary(vocab_path=VOCAB_PATH):
    """Load and verify the original character vocabulary."""

    vocab_path = Path(vocab_path)

    if not vocab_path.is_file():
        raise FileNotFoundError(
            f"Vocabulary not found: {vocab_path}"
        )

    checksum = hashlib.sha256(
        vocab_path.read_bytes()
    ).hexdigest()

    if checksum != VOCAB_SHA256:
        raise ValueError(
            "Vocabulary checksum mismatch."
        )

    with vocab_path.open(
        encoding="utf-8"
    ) as f:
        vocabulary = json.load(f)

    if not isinstance(vocabulary, dict):
        raise TypeError(
            "Vocabulary must be a dictionary."
        )

    ids = list(vocabulary.values())

    if not all(
        isinstance(value, int)
        for value in ids
    ):
        raise ValueError(
            "Vocabulary IDs must be integers."
        )

    if set(ids) != set(range(len(vocabulary))):
        raise ValueError(
            "Vocabulary IDs are not contiguous."
        )

    if len(ids) != len(set(ids)):
        raise ValueError(
            "Duplicate vocabulary IDs detected."
        )

    return vocabulary


# ============================================================
# Character-Level Encoding
# ============================================================

def encode_text(text, vocabulary):
    """Encode normalized text using the original vocabulary."""

    text = validate_text(text)

    token_ids = [
        vocabulary.get(char, UNK_ID)
        for char in text[:MAX_SEQ_LEN]
    ]

    sequence_length = len(token_ids)

    token_ids += [PAD_ID] * (
        MAX_SEQ_LEN - sequence_length
    )

    return token_ids, sequence_length


def encode_batch(texts, vocabulary):
    """Encode a batch of normalized texts."""

    texts = list(texts)

    if not texts:
        raise ValueError("Input batch is empty.")

    encoded = [
        encode_text(text, vocabulary)
        for text in texts
    ]

    input_ids = torch.tensor(
        [item[0] for item in encoded],
        dtype=torch.long,
    )

    lengths = torch.tensor(
        [item[1] for item in encoded],
        dtype=torch.long,
    )

    attention_mask = input_ids.ne(PAD_ID)

    if not torch.equal(
        attention_mask.sum(dim=1),
        lengths,
    ):
        raise ValueError(
            "Attention mask and sequence lengths differ."
        )

    if input_ids.min().item() < 0:
        raise ValueError("Negative token ID.")

    if input_ids.max().item() >= len(vocabulary):
        raise ValueError("Token ID exceeds vocabulary.")

    return input_ids, lengths, attention_mask


# ============================================================
# Sentiment Probability Validation
# ============================================================

def validate_probabilities(probabilities):
    """Validate three-class sentiment probabilities."""

    probabilities = np.asarray(
        probabilities,
        dtype=np.float64,
    )

    if (
        probabilities.ndim != 2
        or probabilities.shape[1] != 3
    ):
        raise ValueError(
            "Expected probability shape (N, 3)."
        )

    if not np.isfinite(probabilities).all():
        raise ValueError(
            "Non-finite probabilities detected."
        )

    if (
        (probabilities < 0).any()
        or (probabilities > 1).any()
    ):
        raise ValueError(
            "Probabilities must be between zero and one."
        )

    if not np.allclose(
        probabilities.sum(axis=1),
        1.0,
        atol=1e-6,
        rtol=0,
    ):
        raise ValueError(
            "Class probabilities must sum to one."
        )

    return probabilities


# ============================================================
# Post-Level Sentiment Scores
# ============================================================

def calculate_sentiment_scores(probabilities):
    """Construct post-level sentiment diagnostics."""

    probabilities = validate_probabilities(
        probabilities
    )

    labels = probabilities.argmax(axis=1)

    result = pd.DataFrame(
        probabilities,
        columns=PROBABILITY_COLUMNS,
    )

    result["pred_label"] = labels

    result["pred_sentiment"] = [
        LABEL_MAPPING[int(label)]
        for label in labels
    ]

    result["hard_sentiment_score"] = labels - 1

    result["hard_emotion_score"] = (
        labels != 1
    ).astype(int)

    result["sentiment_score"] = (
        probabilities[:, 2]
        - probabilities[:, 0]
    )

    result["emotion_score"] = (
        probabilities[:, 2]
        + probabilities[:, 0]
    )

    result["confidence"] = probabilities.max(
        axis=1
    )

    result["score_type"] = "probability_based"

    result["emotion_score_type"] = (
        "non_neutral_probability"
    )

    return result


# ============================================================
# Batch Model Inference
# ============================================================

def predict_dataframe(
    dataframe,
    model_id=PRIMARY_MODEL,
    text_column="title_normalized",
    batch_size=DEFAULT_BATCH_SIZE,
    device="cpu",
    normalize=False,
    model=None,
    vocabulary=None,
):
    """
    Perform sentiment inference on a dataframe.

    Set normalize=True when using raw text.

    Set normalize=False for text already normalized
    using the original Guba preprocessing pipeline.
    """

    if model_id not in ("DL-01", "DL-02"):
        raise ValueError(
            "Supported models: DL-01 and DL-02."
        )

    if text_column not in dataframe.columns:
        raise KeyError(
            f"Missing text column: {text_column}"
        )

    if len(dataframe) == 0:
        raise ValueError("Input dataframe is empty.")

    if (
        not isinstance(batch_size, int)
        or batch_size <= 0
    ):
        raise ValueError(
            "Batch size must be a positive integer."
        )

    result = dataframe.copy().reset_index(drop=True)

    texts = result[text_column].tolist()

    if normalize:
        texts = [
            normalize_text(text)
            for text in texts
        ]

    texts = [
        validate_text(text)
        for text in texts
    ]

    result["title_normalized"] = texts

    if vocabulary is None:
        vocabulary = load_vocabulary()

    if model is None:
        model = load_model(
            model_id=model_id,
            device=device,
        )

    model.eval()

    probability_batches = []

    for start in range(
        0,
        len(texts),
        batch_size,
    ):

        batch_texts = texts[
            start:start + batch_size
        ]

        input_ids, lengths, attention_mask = (
            encode_batch(
                batch_texts,
                vocabulary,
            )
        )

        probabilities = predict_probabilities(
            model=model,
            input_ids=input_ids,
            lengths=lengths,
            attention_mask=attention_mask,
        )

        probability_batches.append(
            probabilities.detach().cpu().numpy()
        )

    probabilities = np.concatenate(
        probability_batches,
        axis=0,
    )

    scores = calculate_sentiment_scores(
        probabilities
    )

    result["model_id"] = model_id

    for column in scores.columns:
        result[column] = scores[column].to_numpy()

    return result


def predict_sentiment(
    text,
    model_id=PRIMARY_MODEL,
    device="cpu",
):
    """Predict sentiment for a single raw text."""

    dataframe = pd.DataFrame({
        "text": [text],
    })

    result = predict_dataframe(
        dataframe,
        model_id=model_id,
        text_column="text",
        normalize=True,
        device=device,
    )

    return result.iloc[0].to_dict()


# ============================================================
# Trading Calendar Validation
# ============================================================

def validate_trading_calendar(trading_calendar):
    """Validate a complete, ordered trading calendar."""

    calendar = pd.DatetimeIndex(
        pd.to_datetime(
            trading_calendar,
            errors="raise",
        )
    ).normalize()

    if len(calendar) == 0:
        raise ValueError("Trading calendar is empty.")

    if calendar.hasnans:
        raise ValueError("Invalid trading dates.")

    if calendar.has_duplicates:
        raise ValueError("Duplicate trading dates.")

    if not calendar.is_monotonic_increasing:
        raise ValueError(
            "Trading calendar must be sorted."
        )

    return calendar


# ============================================================
# Daily Probability Mass Aggregation
# ============================================================

def aggregate_daily_mood(
    predictions,
    trading_calendar=None,
):
    """
    Aggregate predictions by existing aligned trading date.

    Missing trading dates remain NaN.

    The function does not realign calendar dates
    or infer exchange holidays.
    """

    required_columns = [
        "trading_date",
        "model_id",
        *PROBABILITY_COLUMNS,
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in predictions.columns
    ]

    if missing_columns:
        raise KeyError(
            f"Missing columns: {missing_columns}"
        )

    if predictions.empty:
        raise ValueError("Predictions are empty.")

    work = predictions.copy()

    if (
        work["model_id"].isna().any()
        or work["model_id"].nunique() != 1
    ):
        raise ValueError(
            "Aggregate one model at a time."
        )

    model_id = work["model_id"].iloc[0]

    if "post_id" in work.columns:

        if (
            work["post_id"].isna().any()
            or not work["post_id"].is_unique
        ):
            raise ValueError(
                "Post IDs must be valid and unique."
            )

    work["trading_date"] = pd.to_datetime(
        work["trading_date"],
        errors="raise",
    ).dt.normalize()

    if work["trading_date"].isna().any():
        raise ValueError("Missing trading dates.")

    probabilities = validate_probabilities(
        work[PROBABILITY_COLUMNS].to_numpy()
    )

    scores = calculate_sentiment_scores(
        probabilities
    )

    for column in scores.columns:
        work[column] = scores[column].to_numpy()

    work["is_bearish"] = (
        work["pred_label"] == 0
    ).astype(int)

    work["is_neutral"] = (
        work["pred_label"] == 1
    ).astype(int)

    work["is_bullish"] = (
        work["pred_label"] == 2
    ).astype(int)

    daily = work.groupby(
        "trading_date",
        sort=True,
    ).agg(

        post_count=("model_id", "size"),

        bearish_count=("is_bearish", "sum"),

        neutral_count=("is_neutral", "sum"),

        bullish_count=("is_bullish", "sum"),

        negative_mass=("p_bearish", "sum"),

        neutral_mass=("p_neutral", "sum"),

        positive_mass=("p_bullish", "sum"),

        sentiment_sum=("sentiment_score", "sum"),

        sentiment_mean=("sentiment_score", "mean"),

        sentiment_std=(
            "sentiment_score",
            lambda x: x.std(ddof=0),
        ),

        emotion_mean=("emotion_score", "mean"),

        hard_sentiment_mean=(
            "hard_sentiment_score",
            "mean",
        ),

        hard_emotion_mean=(
            "hard_emotion_score",
            "mean",
        ),

        mean_confidence=("confidence", "mean"),
    )

    for label in [
        "bearish",
        "neutral",
        "bullish",
    ]:

        daily[f"{label}_ratio"] = (
            daily[f"{label}_count"]
            / daily["post_count"]
        )

    daily["mean_p_bearish"] = (
        daily["negative_mass"]
        / daily["post_count"]
    )

    daily["mean_p_neutral"] = (
        daily["neutral_mass"]
        / daily["post_count"]
    )

    daily["mean_p_bullish"] = (
        daily["positive_mass"]
        / daily["post_count"]
    )

    if trading_calendar is not None:

        calendar = validate_trading_calendar(
            trading_calendar
        )

        if not daily.index.isin(calendar).all():
            raise ValueError(
                "Prediction dates fall outside "
                "the supplied trading calendar."
            )

        daily = daily.reindex(calendar)

    daily.index.name = "trading_date"

    daily["has_observation"] = (
        daily["post_count"].notna()
    )

    for column in [
        "post_count",
        "bearish_count",
        "neutral_count",
        "bullish_count",
    ]:

        daily[column] = daily[column].astype(
            "Int64"
        )

    daily["model_id"] = model_id

    daily["probability_source"] = (
        "predicted_probability"
    )

    return daily.reset_index()


# ============================================================
# Raw Mood Index Construction
# ============================================================

def construct_raw_mood_indices(daily_df):
    """Construct the three original raw Mood Index components."""

    result = daily_df.copy()

    result["trading_date"] = pd.to_datetime(
        result["trading_date"],
        errors="raise",
    ).dt.normalize()

    result = result.sort_values(
        "trading_date"
    ).reset_index(drop=True)

    validate_trading_calendar(
        result["trading_date"]
    )

    observed = result["post_count"].notna()

    result["has_observation"] = observed

    n = result.loc[
        observed,
        "post_count"
    ].to_numpy(dtype=np.float64)

    negative_mass = result.loc[
        observed,
        "negative_mass"
    ].to_numpy(dtype=np.float64)

    neutral_mass = result.loc[
        observed,
        "neutral_mass"
    ].to_numpy(dtype=np.float64)

    positive_mass = result.loc[
        observed,
        "positive_mass"
    ].to_numpy(dtype=np.float64)

    mass = np.column_stack([
        negative_mass,
        neutral_mass,
        positive_mass,
    ])

    if (
        not np.isfinite(n).all()
        or (n <= 0).any()
    ):
        raise ValueError(
            "Observed post counts must be positive."
        )

    if (
        not np.isfinite(mass).all()
        or (mass < 0).any()
    ):
        raise ValueError(
            "Invalid probability mass."
        )

    if not np.allclose(
        mass.sum(axis=1),
        n,
        atol=1e-6,
        rtol=1e-6,
    ):
        raise ValueError(
            "Probability mass conservation failed."
        )

    for column in RAW_MOOD_COLUMNS:
        result[column] = np.nan

    result.loc[
        observed,
        "bullishness_raw"
    ] = (
        np.log(
            BULLISHNESS_SMOOTHING
            + positive_mass
        )
        - np.log(
            BULLISHNESS_SMOOTHING
            + negative_mass
        )
    )

    result.loc[
        observed,
        "emotion_raw"
    ] = 1.0 - neutral_mass / n

    result.loc[
        observed,
        "attention_raw"
    ] = np.log(n)

    return result


# ============================================================
# Rolling Standardization
# ============================================================

def calculate_rolling_zscore(series):
    """Apply the original trailing 60-day z-score."""

    values = series.astype("float64")

    rolling = values.rolling(
        window=ROLLING_WINDOW,
        min_periods=ROLLING_MIN_PERIODS,
        center=ROLLING_CENTER,
    )

    rolling_mean = rolling.mean()

    rolling_std = rolling.std(
        ddof=ROLLING_DDOF
    )

    valid_std = rolling_std.where(
        rolling_std > ZERO_STD_TOLERANCE
    )

    zscore = (
        values - rolling_mean
    ) / valid_std

    zscore = zscore.where(
        values.notna()
    )

    return rolling_mean, rolling_std, zscore


def standardize_mood_indices(
    raw_df,
    trading_calendar,
):
    """Standardize all three raw Mood Index components."""

    result = raw_df.copy()

    result = result.sort_values(
        "trading_date"
    ).reset_index(drop=True)

    calendar = validate_trading_calendar(
        trading_calendar
    )

    if not pd.DatetimeIndex(
        result["trading_date"]
    ).equals(calendar):

        raise ValueError(
            "Daily data does not match "
            "the supplied trading calendar."
        )

    for component in [
        "bullishness",
        "emotion",
        "attention",
    ]:

        raw_column = f"{component}_raw"

        mean, std, zscore = (
            calculate_rolling_zscore(
                result[raw_column]
            )
        )

        result[
            f"{component}_rolling_mean60"
        ] = mean

        result[
            f"{component}_rolling_std60"
        ] = std

        result[
            f"{component}_z60"
        ] = zscore

    result["attention_ma20"] = (
        result["attention_raw"]
        .rolling(
            window=ATTENTION_WINDOW,
            min_periods=ATTENTION_WINDOW,
            center=False,
        )
        .mean()
    )

    result["attention_deviation20"] = (
        result["attention_raw"]
        - result["attention_ma20"]
    )

    result["valid_mood_index"] = (
        result[STANDARDIZED_MOOD_COLUMNS]
        .notna()
        .all(axis=1)
    )

    if (
        "model_id" in result.columns
        and result["model_id"].eq(
            PRIMARY_MODEL
        ).all()
    ):

        result["sse_mood_index"] = (
            result["bullishness_z60"]
        )

    return result


def build_mood_index(
    predictions,
    trading_calendar=None,
):
    """
    Construct daily raw and standardized Mood Indices.

    A complete trading calendar is required for
    research-consistent rolling standardization.

    Without a calendar, return raw indices only.
    """

    daily = aggregate_daily_mood(
        predictions,
        trading_calendar=trading_calendar,
    )

    raw = construct_raw_mood_indices(
        daily
    )

    if trading_calendar is None:
        return raw

    return standardize_mood_indices(
        raw,
        trading_calendar=trading_calendar,
    )
