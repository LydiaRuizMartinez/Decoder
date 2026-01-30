# 🔮 Transformer Decoder from Scratch (PyTorch)

A **from-scratch implementation** of a **Transformer Decoder** in PyTorch for **autoregressive language modeling** at the **character level**.

The model implements **causal (masked) self-attention**, ensuring that each token can only attend to **past tokens**, which is essential for correct sequence generation.  
This repository is intentionally **clean and minimal**, focusing on the **core decoder logic**, training pipeline, and correctness through testing.

---

## ✨ Key Features

- 🔒 **Causal self-attention** (future tokens are masked)
- 🧩 **Multi-Head Attention** with masking support
- 🧠 **Transformer Decoder Layers** with:
  - Layer Normalization
  - Residual connections
  - Feed-Forward Networks with GELU
- 🧬 **Token + Positional Embeddings**
- ✍️ **Autoregressive language modeling head**
- 🧪 **Unit tests with `pytest`** covering:
  - Shape consistency
  - Mask correctness
  - Decoder behavior with and without causal masking
- 🏋️ **Standalone training script**

---

## 📁 Project Structure

```text
.
├── src/
│   ├── __init__.py
│   ├── decoder.py             # Transformer Decoder implementation
│   ├── data_processing.py     # Tokenizer, dataset and preprocessing utilities
│   └── train.py               # Training script
├── tests/
│   ├── __init__.py
│   └── test_decoder.py        # Unit tests for decoder components
├── requirements.txt
└── README.md
```

Both `src` and `tests` are structured as **Python packages**, enabling clean imports and scalable organization.

---

## 🧠 Implemented Components

### Decoder Architecture
- `AttentionHead` (with causal masking)
- `MultiHeadAttention`
- `FeedForward`
- `TransformerDecoderLayer`
- `TransformerDecoder`
- `TransformerForLanguageModeling`

### Data Utilities
- `load_and_preprocess_data`
- `CharTokenizer`
- `NameDataset`
- `collate_fn`

These utilities support **character-level language modeling** with variable-length sequences.

---

## 🔒 Causal Masking

The decoder applies a **lower-triangular causal mask** so that token *t* cannot attend to tokens *> t*:

```text
✔ Past tokens allowed
✖ Future tokens blocked
```

This behavior is critical for autoregressive decoding and is explicitly validated by the test suite.

---

## 🚀 Installation

Install the required dependencies with:

```bash
pip install -r requirements.txt
```

---

## 🧪 Running the Tests

Run all unit tests using:

```bash
pytest
```

---

## 🏋️ Training the Model

The decoder can be trained using the provided training script:

```bash
python -m src.train
```

The training pipeline includes:
- Text preprocessing and tokenization
- Input/target shifting for next-token prediction
- Cross-entropy loss with padding ignored
- AdamW optimization

> **Note:** Training data is not included in the repository.  
> The training script expects a plain text file with one sequence per line.

---

## ✍️ Example Usage

```python
import torch
from src.decoder import TransformerForLanguageModeling

model = TransformerForLanguageModeling(
    vocab_size=50,
    max_position_embeddings=32,
    d_model=8,
    num_attention_heads=2,
    intermediate_size=32,
    num_hidden_layers=2,
)

input_ids = torch.randint(0, 50, (2, 10))
logits = model(input_ids)

print(logits.shape)  # (2, 10, vocab_size)
```

---

## 🎯 Project Goals

- Understand **decoder-only Transformer architectures**
- Master **causal attention and autoregressive modeling**
- Provide a **clean reference implementation** suitable for:
  - GPT-style experiments
  - Text generation research
  - Educational purposes

---

## 📚 Technologies Used

- Python
- PyTorch
- pytest

---

## 📝 Final Notes

This repository focuses on **explicit, readable implementations** rather than heavy optimization.  
It is designed to help understand how **modern decoder-based language models** work internally.

✨ *If the encoder teaches you how to read, the decoder teaches you how to speak.*
