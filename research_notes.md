# Research Notes - Neural Machine Translation with Transformers

## Key Concepts from Andrej Karpathy's "Let's build GPT" Tutorial

### Self-Attention Mechanism
- Query, Key, Value matrices learned from input embeddings
- Scaled dot-product attention: softmax(QK^T / sqrt(d_k)) * V
- Prevents gradient explosion with the scaling factor sqrt(d_k)
- Causal masking prevents attending to future tokens in decoder

### Multi-Head Attention
- Multiple attention heads allow model to attend to different positions
- Each head has its own Q, K, V projections
- Outputs are concatenated and projected back to d_model dimensions
- More heads = more diverse attention patterns

### Positional Encoding
- Transformers have no inherent notion of token position
- Sinusoidal positional encodings add position information
- pe(pos, 2i) = sin(pos / 10000^(2i/d_model))
- pe(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
- Allows model to learn relative positions through dot products

### Encoder-Decoder Architecture for Translation
- Encoder processes source language (bidirectional self-attention)
- Decoder generates target language (causal self-attention + cross-attention)
- Cross-attention lets decoder attend to encoder outputs
- Teacher forcing during training: feed ground truth target tokens

### Training Strategies
- Label smoothing prevents overconfident predictions
- Warmup learning rate schedule: linear warmup then decay
- Gradient clipping prevents exploding gradients
- AdamW optimizer with weight decay for regularization

### Bigram Baseline
- Simplest language model: P(next | current)
- Only looks at the immediately preceding token
- No context beyond single character/token
- Useful as lower bound benchmark

### GPT vs Seq2Seq
- GPT: decoder-only, next token prediction, causal masking
- Seq2Seq: encoder-decoder, cross-attention, used for translation
- GPT good for generation, Seq2Seq for conditional generation

### BLEU Score
- Standard metric for machine translation evaluation
- Compares n-gram precision between hypothesis and reference
- Brevity penalty for short translations
- Ranges from 0 to 1 (or 0 to 100 when scaled)

### Key Hyperparameters
- d_model: embedding dimension (256 in our case)
- num_heads: attention heads (8)
- num_layers: transformer blocks (4)
- dropout: regularization rate (0.1)
- learning_rate: base LR with warmup schedule
