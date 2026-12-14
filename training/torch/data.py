"""Training examples: sample queries, add typing noise, and hash them to feature rows."""

import json
import queue
import random
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from features import MAX_QUERY_WORDS, word_features

LETTERS = "abcdefghijklmnopqrstuvwxyz"

# Words that carry no meaning in a description such as "icon for removing an item"
FILLER_BEFORE = [
    "icon",
    "icon for",
    "icon of",
    "an icon for",
    "icon of a",
    "a",
    "an",
    "the",
    "symbol for",
    "button to",
    "button for",
    "picture of a",
    "image of",
    "show",
    "something for",
    "sign for",
    "logo for",
    "i need a",
]
FILLER_AFTER = ["icon", "icons", "button", "symbol", "sign", "logo", "image", "picture", "item", "thing"]


NOISY_IDENTITY_WEIGHT = 0.5
"""Share of the target weight that the intended word gets when the typed word is cut or misspelled."""


@dataclass
class Batch:
    rows: torch.Tensor
    offsets: torch.Tensor
    word_query: torch.Tensor
    word_vocab: torch.Tensor
    target_ids: torch.Tensor
    target_weights: torch.Tensor
    opp_ids: torch.Tensor
    opp_mask: torch.Tensor


def add_typo(word: str, rng: random.Random) -> str:
    """Apply one typing mistake: swap two letters, drop one, replace one, or insert one."""
    index = rng.randrange(len(word))
    letter = rng.choice(LETTERS)
    kind = rng.randrange(4)
    if kind == 0 and index + 1 < len(word):
        return word[:index] + word[index + 1] + word[index] + word[index + 2 :]
    if kind == 1:
        return word[:index] + word[index + 1 :]
    if kind == 2:
        return word[:index] + letter + word[index + 1 :]
    return word[:index] + letter + word[index:]


def add_noise(word: str, rng: random.Random, prefix: float, typo: float) -> str:
    """Cut a word to a prefix, or add typing mistakes, with the given probabilities."""
    if len(word) < 4:
        return word
    draw = rng.random()
    if draw < prefix:
        return word[: rng.randrange(3, len(word))]
    if draw < prefix + typo:
        word = add_typo(word, rng)
        if len(word) >= 8 and rng.random() < 0.3:
            word = add_typo(word, rng)
    return word


class TrainingData:
    """The queries and targets that the TypeScript script `src/targets.ts` wrote."""

    def __init__(self, file: Path, rows: int, seed: int = 0, phrase_share: float = 0.34):
        data = json.loads(file.read_text())
        self.vocabulary: list[str] = data["vocabulary"]
        self.identity = {word: index for index, word in enumerate(self.vocabulary)}
        self.rows = rows
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed + 1337)
        self.texts = [query["text"].split(" ") for query in data["queries"]]
        width = max(len(query["targets"]) for query in data["queries"])
        self.target_ids = np.zeros((len(self.texts), width), dtype=np.int64)
        self.target_weights = np.zeros((len(self.texts), width), dtype=np.float32)
        max_opp = max((len(query.get("opposites", ())) for query in data["queries"]), default=0)
        opp_width = max(1, min(max_opp, 8))
        self.opp_ids = np.zeros((len(self.texts), opp_width), dtype=np.int64)
        self.opp_mask = np.zeros((len(self.texts), opp_width), dtype=np.float32)
        for index, query in enumerate(data["queries"]):
            for column, (word, weight) in enumerate(query["targets"]):
                self.target_ids[index, column] = word
                self.target_weights[index, column] = weight
            for column, opp in enumerate(query.get("opposites", ())[:opp_width]):
                self.opp_ids[index, column] = opp
                self.opp_mask[index, column] = 1.0
        self.target_weights /= self.target_weights.sum(axis=1, keepdims=True)
        weights = np.array([query["weight"] for query in data["queries"]], dtype=np.float64)
        phrase = np.array([len(text) > 1 for text in self.texts])
        # Phrases are many and each one is rare. Give them a fixed share of the examples.
        weights[phrase] *= phrase_share / weights[phrase].sum()
        weights[~phrase] *= (1.0 - phrase_share) / weights[~phrase].sum()
        self.cumulative = np.cumsum(weights)
        self._feature_cache: dict[str, tuple[list[int], int]] = {}

    def _words(self, index: int, prefix: float, typo: float) -> list[str]:
        """Return the words of one example, with typing noise and filler words."""
        rng = self.rng
        text = self.texts[index]
        if len(text) == 1:
            words = [add_noise(text[0], rng, prefix, typo)]
        elif len(text) == 2:
            longest = max(range(len(text)), key=lambda i: len(text[i]))
            words = [
                add_noise(word, rng, prefix * 0.25 if i == longest else 0.0, typo * 0.4)
                for i, word in enumerate(text)
            ]
        else:
            words = [add_noise(word, rng, 0.0, typo * 0.4) for word in text]
        if rng.random() < 0.15:
            words = rng.choice(FILLER_BEFORE).split(" ") + words
            if rng.random() < 0.4:
                words.append(rng.choice(FILLER_AFTER))
        elif rng.random() < 0.06:
            words.append(rng.choice(FILLER_AFTER))
        return words[:MAX_QUERY_WORDS]

    def encode(
        self, queries: list[list[str]], word_drop: float = 0.0
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Hash the words of each query. Return rows, offsets, query owner, and vocabulary ids."""
        words = [word for query in queries for word in query]
        owner = [index for index, query in enumerate(queries) for _ in query]
        rows, offsets = word_features(words, self.rows)
        rng = self.rng
        identity = self.identity
        if word_drop > 0.0:
            vids = [-1 if rng.random() < word_drop else identity.get(word, -1) for word in words]
        else:
            vids = [identity.get(word, -1) for word in words]
        return (
            torch.from_numpy(rows),
            torch.from_numpy(offsets),
            torch.tensor(owner, dtype=torch.int64),
            torch.tensor(vids, dtype=torch.int64),
        )

    def sample(self, size: int, prefix: float = 0.25, typo: float = 0.2, word_drop: float = 0.0) -> Batch:
        picks = np.searchsorted(self.cumulative, self.np_rng.random(size))
        picks = np.minimum(picks, len(self.texts) - 1)
        queries = [self._words(int(index), prefix, typo) for index in picks]
        rows, offsets, owner, word_vocab = self.encode(queries, word_drop=word_drop)
        target_ids = self.target_ids[picks]
        target_weights = self.target_weights[picks].copy()
        for row, (index, words) in enumerate(zip(picks, queries, strict=True)):
            text = self.texts[int(index)]
            identity = self.identity.get(text[0]) if len(text) == 1 else None
            if identity is not None and text[0] not in words:
                # The typed word is cut or misspelled: the intended word is the main target
                column = np.flatnonzero(target_ids[row] == identity)
                if len(column):
                    target_weights[row] *= 1 - NOISY_IDENTITY_WEIGHT
                    target_weights[row, column[0]] += NOISY_IDENTITY_WEIGHT
        return Batch(
            rows,
            offsets,
            owner,
            word_vocab,
            torch.from_numpy(target_ids),
            torch.from_numpy(target_weights),
            torch.from_numpy(self.opp_ids[picks]),
            torch.from_numpy(self.opp_mask[picks]),
        )


class BatchPrefetcher:
    """Sample batches on a background thread so GPU training does not stall on Python feature hashing."""

    def __init__(
        self,
        data: TrainingData,
        steps: int,
        batch_size: int,
        prefix: float,
        typo: float,
        word_drop: float,
        buffer: int = 4,
    ):
        self._queue: queue.Queue[Batch | None] = queue.Queue(maxsize=buffer)
        self._thread = threading.Thread(
            target=self._run,
            args=(data, steps, batch_size, prefix, typo, word_drop),
            daemon=True,
        )
        self._thread.start()

    def _run(
        self,
        data: TrainingData,
        steps: int,
        batch_size: int,
        prefix: float,
        typo: float,
        word_drop: float,
    ) -> None:
        for _ in range(steps):
            self._queue.put(data.sample(batch_size, prefix, typo, word_drop))
        self._queue.put(None)

    def __iter__(self):
        while True:
            item = self._queue.get()
            if item is None:
                break
            yield item
