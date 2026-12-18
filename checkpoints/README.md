# Pretrained Model Checkpoints

The trained model files are distributed separately from
the GitHub source code.

## Download

**Download link pending.** The archive has been prepared locally, but its public download URL has not yet been configured.

Archive: `SSE-Mood-Index-Pretrained-Models.zip`

Size: 19.08 MiB

SHA-256:

```text
fe349f6a37438c03c37f794b1fc21cbb6bf31da3d32a9460c9dacc5921d822f9
```

## Installation

Follow the extraction instructions in the
[main README](../README.md#pretrained-models).

The installed directory should contain:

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

## Supported Inference Models

| Model | Best Epoch | Validation Macro-F1 | Parameters |
| --- | --- | --- | --- |
| DL-01 | 8 | 0.6916 | 790,659 |
| DL-02 | 9 | 0.6977 | 823,683 |

The default inference model is DL-02.

The original baseline artifacts are provided for research
reference, subject to redistribution permissions.

The portable inference implementation supports the
two neural models.

## Model Loading

The model loader uses:

- CPU inference by default.
- Strict state dictionary loading.
- Vocabulary compatibility validation.
- Evaluation mode.
- Disabled gradient computation.

No retraining is required.

## Version and Integrity

The model architecture and training configuration are
defined in [src/config.py](../src/config.py).

The archive contains a manifest for artifact integrity.

Public download accessibility and redistribution
permissions must be verified before release.

---

<!-- CELL15:PRETRAINED_MODELS:START -->

## Pretrained Model Archive

The pretrained model package is stored separately.

- Filename: `SSE-Mood-Index-Pretrained-Models.zip`
- Size: 19.08 MiB
- SHA-256: `fe349f6a37438c03c37f794b1fc21cbb6bf31da3d32a9460c9dacc5921d822f9`

Download locations for the prepared submission:

- [Google Drive sharing page](https://drive.google.com/file/d/1nx2Y32zYBCcnZ9GCPfKAtLuiuM-HGjk0/view?usp=sharing)
- [Direct model download](https://drive.google.com/uc?export=download&id=1nx2Y32zYBCcnZ9GCPfKAtLuiuM-HGjk0)

After downloading and extracting the archive, locate
the directory containing `manifest.json`.

Copy its contents into this `checkpoints/` directory.

The model archive includes the pretrained deep learning
checkpoints, vocabulary, and supporting research artifacts.

The primary demonstration model is DL-02:
BiGRU with Attention.

DL-01 is retained for model comparison.

### Publication Status

Model redistribution permission verified:
`False`

Model archive text scan clean:
`False`

The original model archive has been preserved unchanged.

See [Publication Status](../PUBLICATION.md) for
outstanding authorization and manual review requirements.

<!-- CELL15:PRETRAINED_MODELS:END -->
