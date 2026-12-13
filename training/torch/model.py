"""The model: a gated bag of hashed word features + tied word lookup, residual layer, and word table."""

import math

import torch
import torch.nn.functional as F
from torch import nn

from export import quantize_features, quantize_gate, quantize_words


class IconWordModel(nn.Module):
    """Score every word of the word list for each query.

    A word of the query is the weighted mean of the learned vectors of its feature rows,
    optionally enriched with a projected lookup into the tied output word table for in-vocabulary words.
    A learned gate weighs each word, so that filler words count less.
    The weighted mean of the words goes through one residual layer.
    The score of a target word is the cosine between that result and the row of the word.
    """

    def __init__(
        self,
        rows: int,
        words: int,
        dim: int,
        hidden: int,
        max_scale: float = 23.0,
        tied_vocab: bool = True,
        activation: str = "silu",
        bits: int = 6,
        fw_bits: int = 8,
    ):
        super().__init__()
        self.bits = bits
        self.fw_bits = fw_bits
        self.activation = activation
        self.features = nn.Embedding(rows, dim)
        self.feature_gate = nn.Parameter(torch.zeros(rows))
        """Logarithm of the weight of each feature row."""
        self.word_proj = nn.Linear(dim, dim, bias=False) if tied_vocab else None
        self.gate = nn.Linear(dim, 1)
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)
        self.words = nn.Parameter(torch.randn(words, dim) * 0.1)
        self.log_scale = nn.Parameter(torch.tensor(min(3.0, math.log(max_scale))))
        self.max_log_scale = math.log(max_scale)
        self.quantize = False
        """Round the quantized tables to their storage format in the forward pass."""
        nn.init.normal_(self.features.weight, std=0.1)
        if self.word_proj is not None:
            nn.init.eye_(self.word_proj.weight)
            self.word_proj.weight.data.mul_(0.1)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def scale(self) -> torch.Tensor:
        """Cosine logit temperature, capped so training cannot compress raw cosines below minScore."""
        return self.log_scale.clamp(max=self.max_log_scale).exp()

    def normalized_words(self) -> torch.Tensor:
        """Unit-normalized word table, quantized when `self.quantize` is active."""
        words = (
            quantize_words(self.words, self.bits)
            if (self.quantize and self.bits in (5, 6))
            else self.words
        )
        return F.normalize(words, dim=-1)

    def encode(
        self,
        rows: torch.Tensor,
        offsets: torch.Tensor,
        word_query: torch.Tensor,
        queries: int,
        word_vocab: torch.Tensor | None = None,
        norm_words: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return one unit vector per query.

        `rows` and `offsets` describe the feature rows of each query word, as `nn.EmbeddingBag` expects.
        `word_query` gives the query that each word belongs to.
        `word_vocab` gives the vocabulary row of each query word, or -1 if out of vocabulary.
        """
        table = (
            quantize_features(self.features.weight, self.bits)
            if (self.quantize and self.bits in (5, 6))
            else self.features.weight
        )
        gate = (
            quantize_gate(self.feature_gate)
            if (self.quantize and self.fw_bits == 8)
            else self.feature_gate
        )
        weights = gate.exp()[rows]
        word = F.embedding_bag(rows, table, offsets, mode="sum", per_sample_weights=weights)
        owner = torch.zeros(len(rows), device=word.device, dtype=torch.long)
        owner[offsets[1:]] = 1
        owner = owner.cumsum(0)
        total_weight = torch.zeros(len(offsets), device=word.device).index_add_(0, owner, weights)
        word = word / total_weight.unsqueeze(1)
        if self.word_proj is not None and word_vocab is not None:
            valid = word_vocab >= 0
            if valid.any():
                w_table = self.normalized_words() if norm_words is None else norm_words
                proj = self.word_proj(w_table[word_vocab.clamp_min(0)])
                word = word + proj * valid.unsqueeze(1).to(word.dtype)
        weight = torch.sigmoid(self.gate(word))
        total = torch.zeros(queries, word.shape[1], device=word.device).index_add_(
            0, word_query, weight * word
        )
        norm = torch.zeros(queries, 1, device=word.device).index_add_(0, word_query, weight)
        pooled = total / (norm + 1e-6)
        act = F.silu if self.activation == "silu" else F.relu
        hidden = pooled + self.fc2(act(self.fc1(pooled)))
        return F.normalize(hidden, dim=-1)

    def forward_with_units(
        self,
        rows: torch.Tensor,
        offsets: torch.Tensor,
        word_query: torch.Tensor,
        queries: int,
        word_vocab: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(logits, units, normalized_words)` so losses can also use unit vectors directly."""
        norm_words = self.normalized_words()
        units = self.encode(rows, offsets, word_query, queries, word_vocab, norm_words)
        return self.scale() * units @ norm_words.T, units, norm_words

    def forward(
        self,
        rows: torch.Tensor,
        offsets: torch.Tensor,
        word_query: torch.Tensor,
        queries: int,
        word_vocab: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return the scaled cosine of each query with each word of the word list."""
        logits, _, _ = self.forward_with_units(rows, offsets, word_query, queries, word_vocab)
        return logits
