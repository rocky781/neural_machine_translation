import torch
import torch.nn as nn

from positional_encoding import PositionalEncoding
from encoder import Encoder
from decoder import Decoder
from tokenizer import PAD_IDX


class Seq2SeqTransformer(nn.Module):
    def __init__(
        self,
        src_vocab_size,
        tgt_vocab_size,
        d_model=256,
        num_heads=8,
        num_layers=4,
        dropout=0.1,
    ):
        super().__init__()
        self.d_model = d_model

        self.src_embedding = nn.Embedding(src_vocab_size, d_model, padding_idx=PAD_IDX)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, d_model, padding_idx=PAD_IDX)
        self.positional_encoding = PositionalEncoding(d_model, dropout=dropout)

        self.encoder = Encoder(num_layers, d_model, num_heads, dropout)
        self.decoder = Decoder(num_layers, d_model, num_heads, dropout)

        self.output_projection = nn.Linear(d_model, tgt_vocab_size)

        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def make_tgt_mask(self, tgt):
        batch_size, tgt_len = tgt.shape
        tgt_pad_mask = (tgt != PAD_IDX).unsqueeze(1).unsqueeze(2)
        tgt_causal_mask = (
            torch.tril(torch.ones(tgt_len, tgt_len, device=tgt.device))
            .bool()
            .unsqueeze(0)
            .unsqueeze(0)
        )
        return tgt_pad_mask & tgt_causal_mask

    def encode(self, src, src_mask=None):
        src_emb = self.positional_encoding(self.src_embedding(src))
        return self.encoder(src_emb, src_mask)

    def decode(self, tgt, encoder_output, src_mask=None, tgt_mask=None):
        tgt_emb = self.positional_encoding(self.tgt_embedding(tgt))
        return self.decoder(tgt_emb, encoder_output, src_mask, tgt_mask)

    def forward(self, src, tgt, src_mask=None):
        tgt_mask = self.make_tgt_mask(tgt)
        encoder_output = self.encode(src, src_mask)
        decoder_output = self.decode(tgt, encoder_output, src_mask, tgt_mask)
        logits = self.output_projection(decoder_output)
        return logits

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
