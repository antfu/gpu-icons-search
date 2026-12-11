"""The model: a gated bag of hashed word features, a small residual layer, and a word table."""

import math

import torch
import torch.nn.functional as F
from torch import nn

from export import quantize_features, quantize_words


class IconWordModel(nn.Module):
    """Score every word of the word list for each query.

    A word of the query is the weighted mean of the learned vectors of its feature rows.
    Each row has a learned weight, so that rows of rare character pieces can count less.
    A learned gate weighs each word, so that filler words count less.
    The weighted mean of the words goes through one residual layer.
    The score of a target word is the cosine between that result and the row of the word.
    """

    def __init__(self, rows: int, words: int, dim: int, hidden: int, max_scale: float = 23.0):
        super().__init__()
        self.features = nn.Embedding(rows, dim)
        self.feature_gate = nn.Parameter(torch.zeros(rows))
        """Logarithm of the weight of each feature row."""
        self.gate = nn.Linear(dim, 1)
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)
        self.words = nn.Parameter(torch.randn(words, dim) * 0.1)
        self.log_scale = nn.Parameter(torch.tensor(min(3.0, math.log(max_scale))))
        self.max_log_scale = math.log(max_scale)
        self.quantize = False
        """Round the two large tables to their 6-bit storage format in the forward pass."""
        nn.init.normal_(self.features.weight, std=0.1)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def scale(self) -> torch.Tensor:
        """Cosine logit temperature, capped so training cannot compress raw cosines below minScore."""
        return self.log_scale.clamp(max=self.max_log_scale).exp()

    def encode(
        self, rows: torch.Tensor, offsets: torch.Tensor, word_query: torch.Tensor, queries: int
    ) -> torch.Tensor:
        """Return one unit vector per query.

        `rows` and `offsets` describe the feature rows of each query word, as `nn.EmbeddingBag` expects.
        `word_query` gives the query that each word belongs to.
        """
        table = quantize_features(self.features.weight) if self.quantize else self.features.weight
        weights = self.feature_gate.exp()[rows]
        word = F.embedding_bag(rows, table, offsets, mode="sum", per_sample_weights=weights)
        # The word that each feature row belongs to
        owner = torch.zeros(len(rows), device=word.device, dtype=torch.long)
        owner[offsets[1:]] = 1
        owner = owner.cumsum(0)
        total_weight = torch.zeros(len(offsets), device=word.device).index_add_(0, owner, weights)
        word = word / total_weight.unsqueeze(1)
        weight = torch.sigmoid(self.gate(word))
        total = torch.zeros(queries, word.shape[1], device=word.device).index_add_(
            0, word_query, weight * word
        )
        norm = torch.zeros(queries, 1, device=word.device).index_add_(0, word_query, weight)
        pooled = total / (norm + 1e-6)
        hidden = pooled + self.fc2(F.relu(self.fc1(pooled)))
        return F.normalize(hidden, dim=-1)

    def forward(
        self, rows: torch.Tensor, offsets: torch.Tensor, word_query: torch.Tensor, queries: int
    ) -> torch.Tensor:
        """Return the scaled cosine of each query with each word of the word list."""
        words = quantize_words(self.words) if self.quantize else self.words
        units = self.encode(rows, offsets, word_query, queries)
        return self.scale() * units @ F.normalize(words, dim=-1).T
