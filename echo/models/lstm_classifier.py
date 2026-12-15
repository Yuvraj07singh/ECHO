"""Bidirectional LSTM classifier with multi-head self-attention for sign language recognition."""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class EchoLSTM(nn.Module):
    """Bidirectional LSTM with multi-head self-attention for sign-language classification.

    Architecture
    ------------
    Input  → LayerNorm
           → BiLSTM-1 (hidden=256) → Dropout(0.3)
           → BiLSTM-2 (hidden=128)
           → Multi-Head Self-Attention (4 heads)
           → Global Average Pooling
           → FC(256→256) + ReLU + Dropout(0.4)
           → FC(256→128) + ReLU
           → FC(128→num_classes)

    Parameters
    ----------
    num_classes : int
        Number of output classes (signs).
    input_dim : int
        Feature dimension per frame (default 189).
    seq_len : int
        Sequence length (default 30).
    """

    # --------------------------------------------------------------------- #
    #  Inner attention module
    # --------------------------------------------------------------------- #
    class MultiHeadAttention(nn.Module):
        """Scaled dot-product multi-head self-attention with Q/K/V projections."""

        def __init__(self, embed_dim: int, num_heads: int = 4, dropout: float = 0.0):
            super().__init__()
            assert embed_dim % num_heads == 0, (
                f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})"
            )
            self.embed_dim = embed_dim
            self.num_heads = num_heads
            self.head_dim = embed_dim // num_heads
            self.scale = math.sqrt(self.head_dim)

            self.W_q = nn.Linear(embed_dim, embed_dim)
            self.W_k = nn.Linear(embed_dim, embed_dim)
            self.W_v = nn.Linear(embed_dim, embed_dim)
            self.out_proj = nn.Linear(embed_dim, embed_dim)
            self.attn_dropout = nn.Dropout(dropout)

        def forward(
            self, x: torch.Tensor, mask: Optional[torch.Tensor] = None
        ) -> tuple[torch.Tensor, torch.Tensor]:
            """
            Parameters
            ----------
            x : (batch, seq_len, embed_dim)
            mask : optional (batch, seq_len) bool — True means *keep*.

            Returns
            -------
            out : (batch, seq_len, embed_dim)
            attn_weights : (batch, num_heads, seq_len, seq_len)
            """
            B, T, _ = x.shape

            # Project Q, K, V and reshape → (B, heads, T, head_dim)
            Q = self.W_q(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
            K = self.W_k(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
            V = self.W_v(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

            # Scaled dot-product attention
            scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale  # (B, h, T, T)

            if mask is not None:
                # mask: (B, T) → (B, 1, 1, T)
                mask = mask.unsqueeze(1).unsqueeze(2)
                scores = scores.masked_fill(~mask, float("-inf"))

            attn_weights = F.softmax(scores, dim=-1)
            attn_weights = self.attn_dropout(attn_weights)

            context = torch.matmul(attn_weights, V)  # (B, h, T, head_dim)
            context = context.transpose(1, 2).contiguous().view(B, T, self.embed_dim)

            out = self.out_proj(context)
            return out, attn_weights

    # --------------------------------------------------------------------- #
    #  EchoLSTM constructor
    # --------------------------------------------------------------------- #
    def __init__(
        self,
        num_classes: int,
        input_dim: int = 189,
        seq_len: int = 30,
        lstm1_hidden: int = 256,
        lstm2_hidden: int = 128,
        num_heads: int = 4,
        dropout_lstm: float = 0.3,
        dropout_fc: float = 0.4,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.input_dim = input_dim
        self.seq_len = seq_len

        # --- Layer Norm on raw input ---
        self.layer_norm = nn.LayerNorm(input_dim)

        # --- Bidirectional LSTM layer 1 ---
        self.lstm1 = nn.LSTM(
            input_size=input_dim,
            hidden_size=lstm1_hidden,
            batch_first=True,
            bidirectional=True,
        )
        self.dropout1 = nn.Dropout(dropout_lstm)

        # --- Bidirectional LSTM layer 2 ---
        self.lstm2 = nn.LSTM(
            input_size=lstm1_hidden * 2,  # 512 (bidirectional output)
            hidden_size=lstm2_hidden,
            batch_first=True,
            bidirectional=True,
        )

        # --- Multi-Head Self-Attention ---
        attn_dim = lstm2_hidden * 2  # 256
        self.attention = EchoLSTM.MultiHeadAttention(
            embed_dim=attn_dim, num_heads=num_heads, dropout=0.1
        )

        # --- Classifier head ---
        self.fc1 = nn.Linear(attn_dim, 256)
        self.dropout_fc = nn.Dropout(dropout_fc)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, num_classes)

    # --------------------------------------------------------------------- #
    #  Forward
    # --------------------------------------------------------------------- #
    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        x : (batch, seq_len, features)

        Returns
        -------
        logits : (batch, num_classes)
        attn_weights : (batch, num_heads, seq_len, seq_len)
        """
        # Layer normalisation
        x = self.layer_norm(x)  # (B, T, 189)

        # BiLSTM-1
        x, _ = self.lstm1(x)  # (B, T, 512)
        x = self.dropout1(x)

        # BiLSTM-2
        x, _ = self.lstm2(x)  # (B, T, 256)

        # Multi-head self-attention
        attn_out, attn_weights = self.attention(x)  # (B, T, 256), (B, h, T, T)

        # Residual connection
        x = x + attn_out  # (B, T, 256)

        # Global average pooling over time
        x = x.mean(dim=1)  # (B, 256)

        # FC head
        x = F.relu(self.fc1(x))  # (B, 256)
        x = self.dropout_fc(x)
        x = F.relu(self.fc2(x))  # (B, 128)
        logits = self.fc3(x)  # (B, num_classes)

        return logits, attn_weights

    # --------------------------------------------------------------------- #
    #  Predict helper
    # --------------------------------------------------------------------- #
    @torch.no_grad()
    def predict(
        self,
        x: torch.Tensor,
        top_k: int = 5,
        label_map: Optional[dict[int, str]] = None,
    ) -> dict:
        """Run inference on a single or batched input.

        Parameters
        ----------
        x : (seq_len, features) or (batch, seq_len, features)
        top_k : number of top predictions to return.
        label_map : optional mapping from class index → label name.

        Returns
        -------
        dict with keys:
            class_idx  — predicted class index (int or list[int])
            confidence — confidence of top prediction (float or list[float])
            top_k      — list of (class_idx, confidence) or list of list
        """
        self.eval()
        if x.dim() == 2:
            x = x.unsqueeze(0)  # add batch dim

        logits, _ = self.forward(x)
        probs = F.softmax(logits, dim=-1)

        confidences, indices = probs.topk(min(top_k, self.num_classes), dim=-1)

        results: list[dict] = []
        for b in range(x.size(0)):
            top_indices = indices[b].tolist()
            top_confs = confidences[b].tolist()
            top_preds = []
            for idx, conf in zip(top_indices, top_confs):
                name = label_map[idx] if label_map and idx in label_map else idx
                top_preds.append((name, round(conf, 4)))

            results.append(
                {
                    "class_idx": top_indices[0],
                    "confidence": round(top_confs[0], 4),
                    "top_k": top_preds,
                }
            )

        return results[0] if len(results) == 1 else results
