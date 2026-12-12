import torch
import torch.nn as nn
from encoder.embeddings import InputEmbeddings, PositionalEncoding
from encoder.attention import MultiHeadAttention
from encoder.feed_forward import PositionwiseFeedForward


class DecoderLayer(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

        self.dropout1 = nn.Dropout(p=dropout)
        self.dropout2 = nn.Dropout(p=dropout)
        self.dropout3 = nn.Dropout(p=dropout)

    def forward(self, x, enc_out, src_mask, tgt_mask):
        # 1. Masked Self-Attention (French -> French)
        self_attn_out = self.self_attn(x, x, x, tgt_mask)
        x = self.norm1(x + self.dropout1(self_attn_out))

        # 2. Cross-Attention (Query = French Decoder, Key & Value = English Encoder)
        cross_attn_out = self.cross_attn(x, enc_out, enc_out, src_mask)
        x = self.norm2(x + self.dropout2(cross_attn_out))

        # 3. Feed-Forward Network
        ffn_out = self.ffn(x)
        x = self.norm3(x + self.dropout3(ffn_out))
        return x


class Decoder(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 512,
        num_layers: int = 6,
        num_heads: int = 8,
        d_ff: int = 2048,
        max_len: int = 5000,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.embed = InputEmbeddings(d_model, vocab_size)
        self.pos_enc = PositionalEncoding(d_model, max_len, dropout)
        self.layers = nn.ModuleList(
            [DecoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)]
        )
        # Projects d_model back to French vocabulary logits
        self.fc_out = nn.Linear(d_model, vocab_size)

    @staticmethod
    def make_tgt_mask(tgt, pad_idx: int = 0):
        # tgt: [batch_size, tgt_len]
        batch_size, tgt_len = tgt.shape
        device = tgt.device

        # Padding mask: [batch_size, 1, 1, tgt_len]
        pad_mask = (tgt != pad_idx).unsqueeze(1).unsqueeze(2)

        # Causal (look-ahead) lower-triangular mask: [1, 1, tgt_len, tgt_len]
        causal_mask = torch.tril(
            torch.ones((tgt_len, tgt_len), device=device, dtype=torch.bool)
        ).unsqueeze(0).unsqueeze(0)

        # Combine both: [batch_size, 1, tgt_len, tgt_len]
        return pad_mask & causal_mask

    def forward(self, tgt, enc_out, src_mask, tgt_mask=None):
        if tgt_mask is None:
            tgt_mask = self.make_tgt_mask(tgt)

        x = self.pos_enc(self.embed(tgt))
        for layer in self.layers:
            x = layer(x, enc_out, src_mask, tgt_mask)

        return self.fc_out(x)