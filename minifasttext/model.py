# -*- coding: utf-8 -*-
"""
MiniFastText PyTorch architecture (B04).

Matches Section 2 of Joulin et al. (EACL 2017) and fastText v0.9.2 initialization:
- EmbeddingBag(num_features, dim, mode="mean", sparse=True) without padding_idx (ID 0 is valid).
- Linear(dim, num_classes, bias=False) -> raw logits [batch, num_classes].
- Input embedding A initialized Uniform(-1/dim, 1/dim); output B initialized to 0.
- Loss: CrossEntropyLoss on raw logits (no softmax before loss).
"""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn


def collate_feature_bags(
    feature_bags: Sequence[Sequence[int]],
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Pack variable-length feature ID lists into flat 1D indices + offsets
    for nn.EmbeddingBag(include_last_offset=False).
    """
    if not feature_bags:
        raise ValueError("feature_bags cannot be empty")

    flat_ids: list[int] = []
    offsets: list[int] = []
    cursor = 0

    for idx, bag in enumerate(feature_bags):
        if len(bag) == 0:
            raise ValueError(f"Empty feature bag at batch index {idx}; EOS must always be present")
        offsets.append(cursor)
        flat_ids.extend(bag)
        cursor += len(bag)

    return (
        torch.tensor(flat_ids, dtype=torch.long),
        torch.tensor(offsets, dtype=torch.long),
    )


class MiniFastText(nn.Module):
    """Low-rank linear text classifier: logits = B * mean(A[bag])."""

    def __init__(
        self,
        num_features: int,
        dim: int = 10,
        num_classes: int = 4,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        if num_features <= 0:
            raise ValueError(f"num_features must be > 0, got {num_features}")
        if dim <= 0:
            raise ValueError(f"dim must be > 0, got {dim}")
        if num_classes <= 0:
            raise ValueError(f"num_classes must be > 0, got {num_classes}")

        self.num_features = num_features
        self.dim = dim
        self.num_classes = num_classes

        self.embedding = nn.EmbeddingBag(
            num_embeddings=num_features,
            embedding_dim=dim,
            mode="mean",
            sparse=True,
            include_last_offset=False,
            dtype=dtype,
        )
        self.fc = nn.Linear(dim, num_classes, bias=False, dtype=dtype)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Match fastText v0.9.2 initialization: A ~ U(-1/h, 1/h), B = 0."""
        bound = 1.0 / float(self.dim)
        with torch.no_grad():
            self.embedding.weight.uniform_(-bound, bound)
            self.fc.weight.zero_()

    def forward_with_hidden(
        self, flat_ids: torch.Tensor, offsets: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.embedding(flat_ids, offsets)
        logits = self.fc(hidden)
        return logits, hidden

    def forward(self, flat_ids: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_hidden(flat_ids, offsets)
        return logits
