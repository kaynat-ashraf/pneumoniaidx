"""Multimodal fusion of DenseNet121 image tokens and Llama-3 text tokens.

Modes (for the ablation study in proposal Section 8):
  * ``image_only``      - image tokens only (baseline, no text)
  * ``concat``          - mean-pooled image  ||  mean-pooled text
  * ``cross_attention`` - bidirectional cross-attention (PRIMARY strategy):
        text queries attend over the 49 image tokens (what in the image does the
        history point at?) and image queries attend over the text tokens (which
        history terms matter for each region?), then pooled and classified.
"""
from __future__ import annotations

import torch
import torch.nn as nn

MODES = ("image_only", "concat", "cross_attention")


def masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.unsqueeze(-1).to(x.dtype)
    return (x * m).sum(1) / m.sum(1).clamp(min=1.0)


class CrossAttentionFusion(nn.Module):
    def __init__(self, mode: str = "cross_attention", img_dim: int = 1024,
                 txt_dim: int = 2048, d_model: int = 512, n_heads: int = 8,
                 n_tokens: int = 49, dropout: float = 0.1):
        super().__init__()
        assert mode in MODES, f"mode must be one of {MODES}"
        self.mode = mode
        self.img_proj = nn.Sequential(nn.LayerNorm(img_dim), nn.Linear(img_dim, d_model))
        self.pos = nn.Parameter(torch.zeros(1, n_tokens, d_model))
        nn.init.trunc_normal_(self.pos, std=0.02)

        if mode != "image_only":
            self.txt_proj = nn.Sequential(nn.LayerNorm(txt_dim), nn.Linear(txt_dim, d_model))
        if mode == "cross_attention":
            self.text_to_img = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
            self.img_to_text = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
            self.norm_t = nn.LayerNorm(d_model)
            self.norm_i = nn.LayerNorm(d_model)

        in_dim = d_model if mode == "image_only" else 2 * d_model
        self.classifier = nn.Sequential(nn.Linear(in_dim, d_model), nn.GELU(),
                                        nn.Dropout(dropout), nn.Linear(d_model, 1))

    def forward(self, img_tokens: torch.Tensor, txt_tokens: torch.Tensor | None = None,
                txt_mask: torch.Tensor | None = None) -> torch.Tensor:
        """img_tokens (B,49,1024); txt_tokens (B,T,H); txt_mask (B,T) 1=real token.
        Returns logits (B,)."""
        img = self.img_proj(img_tokens) + self.pos[:, : img_tokens.size(1)]
        if self.mode == "image_only":
            return self.classifier(img.mean(1)).squeeze(1)

        assert txt_tokens is not None and txt_mask is not None, "text required for this mode"
        txt = self.txt_proj(txt_tokens)
        if self.mode == "concat":
            feats = torch.cat([img.mean(1), masked_mean(txt, txt_mask)], dim=-1)
        else:
            pad = ~txt_mask.bool()                       # True = ignore
            t_att, _ = self.text_to_img(txt, img, img)
            t = self.norm_t(txt + t_att)
            i_att, _ = self.img_to_text(img, txt, txt, key_padding_mask=pad)
            i = self.norm_i(img + i_att)
            feats = torch.cat([i.mean(1), masked_mean(t, txt_mask)], dim=-1)
        return self.classifier(feats).squeeze(1)
