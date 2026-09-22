"""A small causal Transformer with an optional property prefix."""
import torch
from torch import nn


class PolymerLM(nn.Module):
    def __init__(self, vocab_size, d_model=192, n_layers=4, n_heads=6, d_ff=768,
                 dropout=.1, max_length=160, conditional=False):
        super().__init__()
        self.max_length = max_length
        self.conditional = conditional
        self.token_embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.position_embedding = nn.Embedding(max_length + 1, d_model)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, d_ff, dropout,
                                           batch_first=True, norm_first=True, activation="gelu")
        self.transformer = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        # TransformerEncoder starts from clones; independently initialize each layer.
        for block in self.transformer.layers:
            for parameter in block.parameters():
                if parameter.dim() > 1:
                    nn.init.xavier_uniform_(parameter)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        if conditional:
            self.property_encoder = nn.Sequential(nn.Linear(10, 128), nn.GELU(), nn.Linear(128, d_model))

    def encode(self, tokens, values=None, mask=None):
        if tokens.size(1) > self.max_length:
            raise ValueError("Sequence exceeds model context")
        x = self.token_embedding(tokens)
        padding = tokens.eq(0)
        if self.conditional:
            if values is None or mask is None:
                raise ValueError("Conditional model requires values and mask")
            clean = torch.where(mask.bool(), torch.nan_to_num(values), torch.zeros_like(values))
            prefix = self.property_encoder(torch.cat([clean, mask], dim=-1)).unsqueeze(1)
            x = torch.cat([prefix, x], dim=1)
            padding = torch.cat([torch.zeros(tokens.size(0), 1, device=tokens.device, dtype=torch.bool), padding], dim=1)
        positions = torch.arange(x.size(1), device=x.device)
        x = x + self.position_embedding(positions)[None]
        causal = torch.triu(torch.ones(x.size(1), x.size(1), dtype=torch.bool, device=x.device), diagonal=1)
        x = self.transformer(x, mask=causal, src_key_padding_mask=padding)
        if self.conditional:
            x = x[:, 1:]
        return self.norm(x)

    def forward(self, tokens, values=None, mask=None):
        return self.head(self.encode(tokens, values, mask))
