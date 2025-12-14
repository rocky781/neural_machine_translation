import torch
import torch.nn as nn

from config import DEVICE


class Seq2SeqRNN(nn.Module):
    def __init__(self, src_vocab_size, tgt_vocab_size, emb_dim=128, hidden_dim=256, num_layers=2, dropout=0.1):
        super().__init__()
        self.src_embedding = nn.Embedding(src_vocab_size, emb_dim)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, emb_dim)

        self.encoder_rnn = nn.GRU(
            emb_dim, hidden_dim, num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0, batch_first=True
        )
        self.decoder_rnn = nn.GRU(
            emb_dim, hidden_dim, num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0, batch_first=True
        )

        self.output_proj = nn.Linear(hidden_dim, tgt_vocab_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, src, tgt, src_mask=None):
        src_emb = self.dropout(self.src_embedding(src))
        tgt_emb = self.dropout(self.tgt_embedding(tgt))

        _, hidden = self.encoder_rnn(src_emb)
        decoder_output, _ = self.decoder_rnn(tgt_emb, hidden)

        logits = self.output_proj(decoder_output)
        return logits

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def compare_architectures(src_vocab, tgt_vocab):
    from model import Seq2SeqTransformer
    from config import N_EMBD, N_HEAD, N_LAYERS, DROPOUT

    transformer = Seq2SeqTransformer(
        src_vocab, tgt_vocab, N_EMBD, N_HEAD, N_LAYERS, DROPOUT
    )
    rnn = Seq2SeqRNN(src_vocab, tgt_vocab)

    print("Architecture Comparison:")
    print(f"  Transformer params: {transformer.count_parameters():,}")
    print(f"  RNN (GRU) params:   {rnn.count_parameters():,}")

    src = torch.randint(0, src_vocab, (4, 15))
    tgt = torch.randint(0, tgt_vocab, (4, 12))

    t_out = transformer(src, tgt)
    r_out = rnn(src, tgt)

    print(f"  Transformer output shape: {t_out.shape}")
    print(f"  RNN output shape:         {r_out.shape}")


if __name__ == "__main__":
    compare_architectures(500, 500)
