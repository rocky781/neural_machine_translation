# Neural Machine Translation

English-to-French neural machine translation system built from scratch using PyTorch, following Andrej Karpathy's "Let's build GPT from scratch" tutorial and extending it to sequence-to-sequence translation.

## Project Structure

```
neural_machine_translation/
├── config.py                 # Hyperparameters and settings
├── tokenizer.py              # Word-level tokenizer
├── prepare_data.py           # EN-FR dataset preparation
├── dataset.py                # PyTorch Dataset and DataLoader
├── positional_encoding.py    # Sinusoidal positional encoding
├── attention.py              # Multi-head attention mechanism
├── encoder.py                # Transformer encoder
├── decoder.py                # Transformer decoder with cross-attention
├── model.py                  # Seq2SeqTransformer model
├── utils.py                  # Learning rate scheduler, label smoothing
├── train.py                  # Training loop with evaluation
├── translate.py              # Greedy and beam search decoding
├── evaluate.py               # BLEU score computation
├── demo.py                   # Translation demonstration
├── main.py                   # CLI for interactive translation
├── bigram_baseline.py        # Bigram language model baseline
├── gpt_model.py              # GPT-style decoder-only model
├── rnn_baseline.py           # RNN seq2seq baseline comparison
├── benchmark.py              # Benchmark greedy vs beam search
├── experiments.py            # Hyperparameter experiments
├── visualize.py              # Loss curves and attention plots
├── export.py                 # Model export utilities
├── test.py                   # Unit tests
├── research_notes.md         # Study notes
└── requirements.txt          # Dependencies
```

## Setup

```bash
uv venv
uv pip install -r requirements.txt
```

## Usage

### Train the model
```bash
python train.py
```

### Interactive translation
```bash
python main.py --mode interactive
```

### Translate a sentence
```bash
python main.py --mode translate --text "Hello, how are you?"
```

### Run tests
```bash
python test.py
```

### Run benchmark
```bash
python benchmark.py
```

## Architecture

The model implements the Transformer architecture from "Attention Is All You Need":

- **Encoder**: 4 layers of self-attention + feed-forward
- **Decoder**: 4 layers of masked self-attention + cross-attention + feed-forward
- **Positional Encoding**: Sinusoidal position embeddings
- **Decoding**: Supports both greedy and beam search

## Key Concepts Learned

1. Self-attention and scaled dot-product attention
2. Multi-head attention for diverse attention patterns
3. Encoder-decoder architecture for conditional generation
4. Positional encodings for sequence order
5. Label smoothing and warmup learning rate scheduling
6. BLEU score evaluation for translation quality
7. Comparison between Transformer, RNN, and Bigram baselines

## References

- [Let's build GPT](https://www.youtube.com/watch?v=kCc8FmEb1nY) - Andrej Karpathy
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) - Vaswani et al.
- [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) - Jay Alammar
