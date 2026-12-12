# Transformer from Scratch: English → French

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Task](https://img.shields.io/badge/Task-Machine%20Translation-6f42c1)
![Dataset](https://img.shields.io/badge/Dataset-OPUS%20Books-2ea44f)

A modular PyTorch implementation of an encoder–decoder Transformer, trained from scratch for English-to-French machine translation on the [OPUS Books](https://huggingface.co/datasets/Helsinki-NLP/opus_books) parallel corpus.

## Table of Contents

- [Highlights](#highlights)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Usage](#usage)
- [Training Configuration](#training-configuration)
- [Implementation Notes](#implementation-notes)
- [Performance Tips](#performance-tips)

## Highlights

- **Modular design:** embeddings, attention, feed-forward, encoder and decoder components are separated into readable modules.
- **Subword tokenization:** 16k-vocabulary BPE tokenizers for English and French.
- **Complete training loop:** teacher forcing, Noam scheduling, label smoothing, gradient clipping and best-model checkpointing.
- **Interactive inference:** greedy decoding with a command-line translation prompt.

## Architecture

```mermaid
flowchart LR
    A[English text] --> B[BPE tokenizer]
    B --> C[Embeddings + positional encoding]
    C --> D[Encoder stack]
    D -- cross-attention --> E[Decoder stack]
    F[French tokens so far] --> E
    E --> G[Output projection]
    G --> H[Next French token]
```

## Project Structure

```text
transformer_from_scratch/
├── encoder/
│   ├── __init__.py
│   ├── embeddings.py      # Scaled token embeddings + sinusoidal positional encoding
│   ├── attention.py       # Scaled dot-product and multi-head attention
│   ├── feed_forward.py    # Position-wise two-layer feed-forward network
│   └── encoder.py         # EncoderLayer stack + source padding mask helper
├── decoder/
│   ├── __init__.py
│   └── decoder.py         # Masked self-attention, cross-attention, FFN and target mask
├── opus_en_fr_data/       # Saved Hugging Face Arrow dataset splits
├── checkpoints/           # Saved model checkpoints (e.g., best_transformer.pt)
├── data.py                # Downloads and splits the dataset
├── dataset.py             # Trains/loads BPE tokenizers and builds padded DataLoaders
├── transformer.py         # Top-level encoder–decoder wrapper with Xavier init
├── train.py               # Training loop, LR schedule, label smoothing and evaluation
└── translate.py           # Checkpoint loader, greedy decoder and interactive CLI
```

## Getting Started

### Prerequisites

- Python 3 and `pip`
- A CUDA-capable GPU is recommended for training

### Installation

```bash
git clone https://github.com/rrithishr77-cpu/transformer_from_scratch.git
cd transformer_from_scratch
pip install torch datasets tokenizers
```

## Usage

Run the steps below in order.

### 1. Prepare the dataset

```bash
python data.py
```

Downloads `Helsinki-NLP/opus_books` (`en-fr`), creates a train/validation split and saves it to `./opus_en_fr_data`.

### 2. Train the tokenizers

```bash
python dataset.py
```

Trains the BPE tokenizers (`tokenizer_en.json`, `tokenizer_fr.json`) with `[PAD]`, `[UNK]`, `[SOS]` and `[EOS]` special tokens, then verifies batch tensor shapes.

### 3. Train the model

```bash
python train.py
```

A checkpoint is saved to `checkpoints/` whenever validation loss improves.

### 4. Translate

```bash
python translate.py
```

Loads `checkpoints/best_transformer.pt` and both tokenizers, runs sample translations and opens an interactive prompt.

## Training Configuration

| Component | Setting |
| --- | --- |
| Training strategy | Teacher forcing |
| Optimizer | Adam, `betas=(0.9, 0.98)`, `eps=1e-9` |
| LR schedule | Noam (linear warmup, inverse square-root decay) |
| Loss | Cross-entropy, `label_smoothing=0.1`, `ignore_index=PAD_IDX` |
| Regularization | Dropout, label smoothing |
| Stability | Gradient clipping |

## Implementation Notes

### Masking

- `Encoder.make_src_mask` masks `[PAD]` tokens in the source sequence.
- `Decoder.make_tgt_mask` combines the target padding mask with a lower-triangular causal mask to prevent look-ahead leakage.

### Hyperparameter parity

> [!IMPORTANT]
> Keep `D_MODEL`, `NUM_LAYERS`, `NUM_HEADS`, `D_FF`, `MAX_LEN` and `DROPOUT` identical in `train.py` and `translate.py`, otherwise saved weights may fail to load or behave incorrectly.

## Performance Tips

For Google Colab or resource-constrained hardware:

- Copy `opus_en_fr_data` to fast local storage (`/content/`) before training.
- Reduce `D_MODEL`, `NUM_LAYERS` or `D_FF` for faster iteration.
- Use `torch.amp.autocast("cuda")` for mixed-precision training on Tensor Core GPUs.
