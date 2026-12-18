"""
Portable configuration for the SSE Mood Index project.

Derived from the original verified research configuration.

Training was performed using CUDA.
The standalone demo uses CPU inference by default.
"""

from pathlib import Path

# ============================================================
# Repository Paths
# ============================================================

REPO_ROOT = Path(__file__).resolve().parents[1]

SRC_DIR = REPO_ROOT / "src"
DATA_DIR = REPO_ROOT / "data"
CHECKPOINT_DIR = REPO_ROOT / "checkpoints"
DEMO_DIR = REPO_ROOT / "demo"
RESULTS_DIR = REPO_ROOT / "results"

SAMPLE_DATA_PATH = DEMO_DIR / "sample_titles.csv"

DEMO_PREDICTIONS_PATH = RESULTS_DIR / "demo_predictions.csv"
DEMO_MOOD_INDEX_PATH = RESULTS_DIR / "demo_mood_index.csv"

# ============================================================
# Model Selection
# ============================================================

PRIMARY_MODEL = "DL-02"

AVAILABLE_MODELS = (
    "B0", "B1", "B2", "B3", "DL-01", "DL-02"
)

DEVICE = "cpu"
INFERENCE_BATCH_SIZE = 128

# ============================================================
# Checkpoint Paths
# ============================================================

MODEL_RELATIVE_PATHS = {'B0': 'finfe_baselines/B0_majority.joblib',
 'B1': 'finfe_baselines/B1_lexicon.json',
 'B2': 'finfe_baselines/B2_logistic_regression.joblib',
 'B3': 'finfe_baselines/B3_naive_bayes.joblib',
 'DL-01': 'finfe_bigru/bigru_best.pt',
 'DL-02': 'finfe_bigru/bigru_attention_best.pt'}

MODEL_PATHS = {
    model_id: CHECKPOINT_DIR / relative_path
    for model_id, relative_path in MODEL_RELATIVE_PATHS.items()
}

VOCAB_PATH = (
    CHECKPOINT_DIR / "finfe_bigru" / "finfe_char_vocab.json"
)

TFIDF_VECTORIZER_PATH = (
    CHECKPOINT_DIR /
    "finfe_baselines" /
    "tfidf_vectorizer.joblib"
)

MODEL_MANIFEST_PATH = CHECKPOINT_DIR / "manifest.json"

MODEL_ZIP_NAME = "SSE-Mood-Index-Pretrained-Models.zip"

MODEL_ZIP_SHA256 = 'fe349f6a37438c03c37f794b1fc21cbb6bf31da3d32a9460c9dacc5921d822f9'

VOCAB_SHA256 = 'f288f9d0fce250cf4f6da75f676e2737322edda58e4bc95fbdf7bb1ee83c7dd6'

# ============================================================
# Label Mapping
# ============================================================

LABEL_MAPPING = {0: 'Bearish', 1: 'Neutral', 2: 'Bullish'}

LABEL_TO_ID = {
    label: index
    for index, label in LABEL_MAPPING.items()
}

CLASS_ORDER = (0, 1, 2)

CLASS_NAMES = (
    "Bearish",
    "Neutral",
    "Bullish"
)

PROBABILITY_COLUMNS = (
    "p_bearish",
    "p_neutral",
    "p_bullish"
)

LABEL_MAPPING_STATUS = 'Working mapping; official numeric label definition not independently verified'

# ============================================================
# Character Tokenization
# ============================================================

VOCAB_SIZE = 2307
PAD_ID = 0
UNK_ID = 1
MAX_SEQ_LEN = 64

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"

TOKENIZATION_METHOD = "character-level"
PADDING_DIRECTION = "right"
TRUNCATION_DIRECTION = "right"
EMPTY_TEXT_POLICY = "reject"

# ============================================================
# Model Architecture
# ============================================================

EMBED_DIM = 128
HIDDEN_DIM = 128
NUM_LAYERS = 2
NUM_CLASSES = 3
DROPOUT = 0.3
ATTENTION_DIM = 128
BIDIRECTIONAL = True
GRU_OUTPUT_DIM = 256

MODEL_CONFIG = {'vocab_size': 2307,
 'pad_id': 0,
 'unk_id': 1,
 'max_seq_len': 64,
 'embedding_dim': 128,
 'hidden_dim': 128,
 'num_layers': 2,
 'dropout': 0.3,
 'bidirectional': True,
 'gru_output_dim': 256,
 'attention_dim': 128,
 'num_classes': 3}

MODEL_ARCHITECTURES = {'DL-01': {'vocab_size': 2307,
           'embedding_dim': 128,
           'hidden_dim': 128,
           'num_layers': 2,
           'num_classes': 3,
           'pad_id': 0,
           'dropout': 0.3},
 'DL-02': {'vocab_size': 2307,
           'embedding_dim': 128,
           'hidden_dim': 128,
           'num_layers': 2,
           'num_classes': 3,
           'pad_id': 0,
           'dropout': 0.3,
           'attention_dim': 128}}

MODEL_CLASSES = {
    "DL-01": "BiGRUClassifier",
    "DL-02": "BiGRUAttentionClassifier",
}

MODEL_PARAMETER_COUNTS = {
    "DL-01": 790659,
    "DL-02": 823683,
}

# ============================================================
# Original Training Configuration
# ============================================================

TRAINING_CONFIG = {'batch_size': 128,
 'optimizer': 'AdamW',
 'learning_rate': 0.001,
 'weight_decay': 0.0001,
 'max_epochs': 30,
 'early_stopping_patience': 5,
 'early_stopping_min_delta': 0.0001,
 'loss_function': 'Weighted Cross-Entropy',
 'class_weight_source': 'training_set_only',
 'class_weights': [1.4006395614435816, 1.5407035175879398, 0.6108786610878661],
 'label_smoothing': 0.05,
 'gradient_clip_norm': 1.0,
 'selection_metric': 'val_macro_f1',
 'selection_mode': 'max',
 'target_macro_f1': 0.7,
 'random_seed': 42,
 'device': 'cuda'}

DATASET_SIZES = {'train': 9198, 'validation': 1150, 'test': 1150}

RANDOM_SEED = 42

# ============================================================
# Research Checkpoint Metadata
# ============================================================

BEST_EPOCHS = {
    "DL-01": 8,
    "DL-02": 9,
}

BEST_VALIDATION_MACRO_F1 = {
    "DL-01": 0.6916414568660226,
    "DL-02": 0.6976902175708313,
}

# ============================================================
# Inference Protocol
# ============================================================

STRICT_CHECKPOINT_LOADING = True
MODEL_EVALUATION_MODE = True
RETRAINING_REQUIRED = False
