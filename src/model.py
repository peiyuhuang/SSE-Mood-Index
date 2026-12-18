"""
Reusable FinFE BiGRU sentiment classification models.

Exported from:
07_FinFE_BiGRU_Models.ipynb
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.nn.utils.rnn import (
    pack_padded_sequence,
    pad_packed_sequence,
)

VOCAB_SIZE = 2307
PAD_ID = 0
UNK_ID = 1
MAX_SEQ_LEN = 64
EMBED_DIM = 128
HIDDEN_DIM = 128
NUM_LAYERS = 2
NUM_CLASSES = 3
DROPOUT = 0.3
ATTENTION_DIM = 128
BIDIRECTIONAL = True
GRU_OUTPUT_DIM = 256


class BiGRUClassifier(nn.Module):

    def __init__(
        self,
        vocab_size=VOCAB_SIZE,
        embedding_dim=EMBED_DIM,
        hidden_dim=HIDDEN_DIM,
        num_layers=NUM_LAYERS,
        num_classes=NUM_CLASSES,
        dropout=DROPOUT,
        pad_id=PAD_ID,
    ):

        super().__init__()

        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_classes = num_classes
        self.pad_id = pad_id

        self.output_dim = hidden_dim * 2

        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=pad_id,
        )

        self.embedding_dropout = nn.Dropout(
            dropout
        )

        self.gru = nn.GRU(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.classifier_dropout = nn.Dropout(
            dropout
        )

        self.classifier = nn.Linear(
            self.output_dim,
            num_classes,
        )

    def forward(
        self,
        input_ids,
        lengths,
        attention_mask=None,
    ):

        embedded = self.embedding_dropout(
            self.embedding(input_ids)
        )

        packed_input = pack_padded_sequence(
            embedded,
            lengths.detach().cpu(),
            batch_first=True,
            enforce_sorted=False,
        )

        _, hidden = self.gru(
            packed_input
        )

        representation = torch.cat(
            [hidden[-2], hidden[-1]],
            dim=1,
        )

        logits = self.classifier(
            self.classifier_dropout(
                representation
            )
        )

        return logits


class MaskedAttentionPooling(nn.Module):

    def __init__(
        self,
        input_dim,
        attention_dim=ATTENTION_DIM,
    ):

        super().__init__()

        self.projection = nn.Linear(
            input_dim,
            attention_dim,
        )

        self.score = nn.Linear(
            attention_dim,
            1,
            bias=False,
        )

    def forward(
        self,
        hidden_states,
        attention_mask,
    ):

        projected = torch.tanh(
            self.projection(
                hidden_states
            )
        )

        scores = self.score(
            projected
        ).squeeze(-1)

        scores = scores.masked_fill(
            ~attention_mask,
            float("-inf"),
        )

        attention_weights = torch.softmax(
            scores,
            dim=1,
        )

        context = torch.sum(
            hidden_states
            * attention_weights.unsqueeze(-1),
            dim=1,
        )

        return context, attention_weights


class BiGRUAttentionClassifier(BiGRUClassifier):

    def __init__(
        self,
        vocab_size=VOCAB_SIZE,
        embedding_dim=EMBED_DIM,
        hidden_dim=HIDDEN_DIM,
        num_layers=NUM_LAYERS,
        num_classes=NUM_CLASSES,
        dropout=DROPOUT,
        pad_id=PAD_ID,
        attention_dim=ATTENTION_DIM,
    ):

        super().__init__(
            vocab_size=vocab_size,
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            num_classes=num_classes,
            dropout=dropout,
            pad_id=pad_id,
        )

        self.attention_dim = attention_dim

        self.attention = MaskedAttentionPooling(
            input_dim=self.output_dim,
            attention_dim=attention_dim,
        )

    def forward(
        self,
        input_ids,
        lengths,
        attention_mask=None,
        return_attention=False,
    ):

        if attention_mask is None:

            attention_mask = (
                torch.arange(
                    input_ids.size(1),
                    device=input_ids.device,
                ).unsqueeze(0)
                <
                lengths.to(
                    input_ids.device
                ).unsqueeze(1)
            )

        attention_mask = attention_mask.bool()

        embedded = self.embedding_dropout(
            self.embedding(input_ids)
        )

        packed_input = pack_padded_sequence(
            embedded,
            lengths.detach().cpu(),
            batch_first=True,
            enforce_sorted=False,
        )

        packed_output, _ = self.gru(
            packed_input
        )

        gru_output, _ = pad_packed_sequence(
            packed_output,
            batch_first=True,
            total_length=input_ids.size(1),
        )

        representation, attention_weights = (
            self.attention(
                gru_output,
                attention_mask,
            )
        )

        logits = self.classifier(
            self.classifier_dropout(
                representation
            )
        )

        if return_attention:

            return logits, attention_weights

        return logits

# ============================================================
# Portable Model Loading Interface
# ============================================================

from pathlib import Path

from .config import (
    PRIMARY_MODEL,
    MODEL_PATHS,
    MODEL_ARCHITECTURES,
    MODEL_PARAMETER_COUNTS,
    VOCAB_SHA256,
    DEVICE,
)


def count_parameters(model):
    """Return the total number of model parameters."""

    return sum(
        parameter.numel()
        for parameter in model.parameters()
    )


def build_model(model_id=PRIMARY_MODEL):
    """Construct a model using the original architecture."""

    if model_id not in MODEL_ARCHITECTURES:

        raise ValueError(
            f"Unsupported deep learning model: {model_id}. "
            "Supported models: DL-01 and DL-02."
        )

    architecture = MODEL_ARCHITECTURES[model_id]

    if model_id == "DL-01":

        model = BiGRUClassifier(
            **architecture
        )

    elif model_id == "DL-02":

        model = BiGRUAttentionClassifier(
            **architecture
        )

    expected_parameters = MODEL_PARAMETER_COUNTS[
        model_id
    ]

    actual_parameters = count_parameters(model)

    if actual_parameters != expected_parameters:

        raise RuntimeError(
            f"Parameter count mismatch for {model_id}: "
            f"{actual_parameters} != {expected_parameters}"
        )

    return model


def load_model(
    model_id=PRIMARY_MODEL,
    checkpoint_path=None,
    device=DEVICE,
):
    """
    Load a pretrained sentiment classification model.

    Parameters
    ----------
    model_id : str
        DL-01 or DL-02.

    checkpoint_path : str or Path, optional
        Custom checkpoint location.

    device : str
        Inference device. CPU is used by default.

    Returns
    -------
    torch.nn.Module
        Pretrained model in evaluation mode.
    """

    if model_id not in MODEL_ARCHITECTURES:

        raise ValueError(
            f"Unsupported deep learning model: {model_id}"
        )

    if checkpoint_path is None:

        checkpoint_path = MODEL_PATHS[model_id]

    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.is_file():

        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}. "
            "Download and extract the pretrained model "
            "package into the checkpoints directory."
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    if checkpoint.get("experiment_id") != model_id:

        raise ValueError(
            "Checkpoint experiment ID does not match "
            f"the requested model: {model_id}"
        )

    if checkpoint.get("vocab_sha256") != VOCAB_SHA256:

        raise ValueError(
            "Checkpoint vocabulary checksum mismatch."
        )

    if "model_state_dict" not in checkpoint:

        raise KeyError(
            "Checkpoint does not contain model_state_dict."
        )

    model = build_model(model_id)

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model = model.to(device)

    model.eval()

    model.requires_grad_(False)

    return model


def predict_probabilities(
    model,
    input_ids,
    lengths,
    attention_mask=None,
):
    """Return class probabilities in the original class order."""

    model.eval()

    device = next(model.parameters()).device

    input_ids = input_ids.to(device)

    lengths = lengths.to(device)

    if attention_mask is not None:

        attention_mask = attention_mask.to(device)

    with torch.inference_mode():

        logits = model(
            input_ids=input_ids,
            lengths=lengths,
            attention_mask=attention_mask,
        )

        probabilities = torch.softmax(
            logits,
            dim=-1,
        )

    return probabilities
