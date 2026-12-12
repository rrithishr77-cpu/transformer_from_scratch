import torch.nn as nn
from encoder.encoder import Encoder
from decoder.decoder import Decoder


class Transformer(nn.Module):
    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        d_model: int = 512,
        num_layers: int = 6,
        num_heads: int = 8,
        d_ff: int = 2048,
        max_len: int = 5000,
        dropout: float = 0.1,
        pad_idx: int = 0,
    ):
        super().__init__()
        self.pad_idx = pad_idx
        self.encoder = Encoder(
            src_vocab_size, d_model, num_layers, num_heads, d_ff, max_len, dropout
        )
        self.decoder = Decoder(
            tgt_vocab_size, d_model, num_layers, num_heads, d_ff, max_len, dropout
        )

        # Xavier uniform initialization for stable Transformer convergence
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, src, tgt):
        src_mask = self.encoder.make_src_mask(src, self.pad_idx)
        tgt_mask = self.decoder.make_tgt_mask(tgt, self.pad_idx)

        enc_out = self.encoder(src, src_mask)
        logits = self.decoder(tgt, enc_out, src_mask, tgt_mask)
        return logits