# Model card

## Status

The model in `weights/` was promoted on 2026-12-13. Its SHA-256 starts with `06ff47e5098a`. `weights/report.json` records its scores and training settings.

The package is not published. The model was evaluated on WebGPU via Apple Metal-3 in Node (Dawn) and on the CPU runtime. Nobody tested it in a browser on a real GPU.

## Architecture

The model has 1,294,394 parameters (`version: 3` weight format). The two large tables use 6 bits per weight and the log feature weights use 8 bits per row.

1. The CPU splits the query into words. It hashes each word to rows of a feature table with 16,384 rows. The features of a word are the whole word, the word with each single letter removed, every prefix of two or more letters, and every piece of three characters.
2. The vector of a word is the weighted mean of its rows, with 40 numbers per row. Each row has a learned weight. When the word is in the built-in word list, a learned `40 x 40` projection of its tied row in the output word table is added so vocabulary words have a collision-free input signal.
3. A learned gate gives each word of the query a weight. The weighted mean of the word vectors goes through one residual layer with 128 hidden units and SiLU activation.
4. The score of a target word is the cosine between that result and the row of the word in the output word table (15,265 words).

For 1- and 2-word queries, the model scores the whole query and each word (downweighting single-word units on 2-word queries so whole-query matches win attribution); 3+ word descriptions score only the whole query. For out-of-vocabulary words (typos, prefixes, and regular English inflections), the runtime resolves likely vocabulary words via a lightweight deletion/prefix index over the built-in word list and runs a second pass so resolved words contribute clean synonyms. Both the CPU and WebGPU runtimes share the same unit planning and decoding pipeline with zero runtime dependencies.

## Training

Training reads the signals of stages 1, 2 and 3:

- Blended tag co-occurrence from 11 icon sets (listed in `THIRD_PARTY_NOTICES.md`): symmetric co-occurrence (`0.3`) plus a length-normalized (`1 / sqrt(k)`) directed table (`1.1`) that boosts direct `tag -> icon name` pairs (`2.5x`) and diffs Iconify aliases (`circle-plus` vs `circle-add` -> `plus <-> add`).
- Asymmetric Iconify category-to-icon-name co-occurrence (`0.35`) from non-held-out collections (excluding Phosphor and Bootstrap Icons).
- Morphological base inheritance (`0.8`) linking regular English inflections (`-s`, `-es`, `-ies`, `-ing`, `-ed`) to their vocabulary stem, with pure English function stopwords excluded from target weights.
- The 12 closest words by `bge-small-en-v1.5` embedding, with a weight of 0.25, plus truncated SVD of the cached `bge-small-en-v1.5` vocabulary embeddings to initialize the 40-dim output word table.
- Stage 2: search terms, descriptions and opposites that `claude-opus-5-5` wrote for the 5,998 most frequent words (`training/data/claude/pairs.jsonl`). Word-level opposites are restricted to mutual single-word antonyms (1,846 pairs) so multi-word or one-sided contrasts (such as `"office building"` or `"broken heart"`) do not sever valid synonyms, and are enforced with both target pruning and an explicit cosine-margin repulsion loss (`weight = 0.25`, `margin = 0.05`).
- Stage 3: visually similar icons with different names across 240 Iconify collections (159 icon families, 169,001 deduplicated canonical icons), indexed with `sketch-svg-match` (`hybrid` contour descriptors). This adds 6,550 visual query words (24,181 confidence-weighted synonym edges, weight 1.0) and 6,925 visual phrase-to-word pairs (weight 0.2), plus a 0.03 second-hop expansion and 0.12 phrase-target propagation with mutual opposites pruned.

During training, single words receive 66% of updates and phrases 34%; 30% of single words are cut to a prefix and 40% get one or two typing mistakes (for such a word, the intended word gets half of the target weight), and 25% of in-vocabulary query words drop their tied vocabulary id so subword features stay sharp. Two-word phrases get light prefix noise on their longest word; longer descriptions keep full words with lighter typo noise. 15% of the examples get filler words such as "icon for" around them.

The run used PyTorch 2.15.0 on Apple M4 MPS: 18,000 steps with a batch of 1,024, AdamW with a learning rate of 6e-3, cosine logit scale capped at 14.5, 6-bit table / 8-bit log-gate QAT in the last 4,500 steps, and stochastic weight averaging over the last 2,000 steps (21 checkpoints). It took about 9.5 minutes.

## Scores

`evaluate` ran the candidate through the public API on WebGPU (Apple M4 Metal-3 via Dawn). The numbers are the share of queries with a correct icon on the first screen of 50 results.

| Method | alias | transfer | typing | written | overall |
| --- | ---: | ---: | ---: | ---: | ---: |
| `fzf` | 8.1% | 1.7% | 4.5% | 0.0% | 3.6% |
| `fzf+alias`, the current Icones search | 93.2% | 8.6% | 4.6% | 3.7% | 27.5% |
| `fzf+table`, tag counts with no model | 69.2% | 33.6% | 5.3% | 20.6% | 32.2% |
| `fzf+model`, stage 1 only | 61.4% | 31.5% | 23.0% | not measured | not measured |
| `fzf+model`, first promoted model | 71.5% | 37.5% | 21.3% | 61.6% | 48.0% |
| `fzf+model`, stage 2 model (`2860d2c1dc91`), 12 predictions | 76.4% | 41.5% | 31.8% | 64.8% | 53.6% |
| `fzf+model`, stage 3 v2 model (`35ae4a7ee4ec`), 12 predictions | 78.2% | 42.7% | 33.0% | 65.5% | 54.9% |
| `fzf+model`, this v3 model (`06ff47e5098a`), 12 predictions (the default) | 79.5% | 48.0% | 48.3% | 73.9% | 62.4% |

The test sets have 2,643, 3,000, 1,876 and 383 cases. The overall score is the mean of the four sets.

Read the `written` score with care. `claude-opus-5-5` wrote that test set, and it also wrote the stage 2 training pairs, from a different prompt. The maintainer did not review the test set yet. The review page of the playground is the place for that.

The ship gate gives this result:

| Rule | Result |
| --- | --- |
| Overall score above `fzf+alias` and previous model | Pass: 62.4% against 27.5% and 54.9% |
| `alias` not below `fzf+table` or previous model | Pass: 79.5% against 69.2% and 78.2% |
| `transfer` not below `fzf+alias` or previous model | Pass: 48.0% against 8.6% and 42.7% |
| `typing` not below `fzf+alias` or previous model | Pass: 48.3% against 4.6% and 33.0% |
| `written` not below `fzf+alias` or previous model | Pass: 73.9% against 3.7% and 65.5% |
| WebGPU output matches the PyTorch fixtures | Pass: the largest difference is 0.000049, on Apple Metal-3 |
| CPU output matches the PyTorch fixtures | Pass: the largest difference is 0.000049 |
| Compressed size within 1 MB | Pass: 1,012,226 bytes with Brotli |

The `alias` test set comes from the manual alias list of Icones. The `fzf+alias` baseline uses that same list, so it holds the answers of this test set. The maintainer decided on 2026-11-20 to compare this set with `fzf+table` instead. The model finds 79.5% of the alias pairs, and the manual list finds 93.2%. A host that replaces the manual list with the model loses that difference.

Other measurements:

- A warm `predict` call on WebGPU takes 2.38 ms median on Apple Metal-3 in Node (Dawn).
- A warm `predict` call on the CPU, the default backend, takes ~1 ms for short queries.
- The weight file is 1,132,844 bytes raw, 1,036,246 bytes gzip, 1,012,226 bytes Brotli. The word list takes about 118,000 bytes raw.
- The alias table, a smaller download for hosts that do not load the model, is 266,623 bytes, or 91,112 bytes with gzip. It covers the 4,000 most frequent words.
- For the stage 1 candidate and 600 common words, the intended word is in the top 8 predictions for 89% of the prefixes and for 34% of the misspellings.

`training/data/sweep.json` compares three model sizes at 8,000 steps with stage 1 data. The scores rise with the size up to the 1 MB limit.

## Stage 3: look-alike icons

The earlier ablation of 2026-11-20 rendered 137,311 icons from 115 sets as raw 16x16 Resvg bitmaps and added every pair's name words directly into the tag table. Scores went down at every threshold (`alias` 69.2% to 65.5%, `transfer` 33.6% to 30.3%) due to filled-vs-stroked mismatch, shared-container badge false positives (e.g. `basket-plus` vs `basket-x`), and tag-denominator dilution.

`pnpm -C training run lookalike` now uses `sketch-svg-match` (`hybrid` contour descriptors, 164-dim Int8) across 240 visible Iconify collections (159 deduplicated icon families, 169,001 canonical icons; excluding Flags, Logos, and Apps, and isolating Programming sets to avoid brand-to-UI noise). Cross-prefix top-24 visual neighbors are searched via spherical IVF clustering, filtered to mutual neighbors with CSLS hubness weighting, and aggregated into a separate Stage 3 signal with:

- Symmetric 1-to-1 word diffing (e.g. `circle-plus` vs `add-circle` yields `plus <-> add`, `funnel` vs `filter`, `cog` vs `settings`, `envelope` vs `mail`, `ellipsis` vs `more`).
- Standalone contradiction guard and multi-context requirement (`>= 2` distinct shared contexts) to reject badge-on-container pairs.
- Laplace-smoothed Ochiai scoring over distinct icon-family pairs so style forks do not inflate consensus.
- High-consensus visual phrase-to-word links (e.g. `"floppy disk" -> save`, `"magnifying glass" -> search`, `"paper plane" -> send`, `"map pin" -> location`, `"lock open" -> unlock`) with bounded reverse links.

This yields 6,550 visual query words (24,181 directed synonym edges) and 6,925 visual phrases. Training iterations with Stage 3 (12 predictions, default):

| Iteration | Change | alias | transfer | typing | written | overall |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Stage 2 baseline | Previous promoted model (`2860d2c1dc91`) | 76.4% | 41.5% | 31.8% | 64.8% | 53.6% |
| Iter 1 | Add Stage 3 visual pairs (v1: 34k edges, 13.5k phrases), 16k steps | 76.5% | 42.6% | 32.7% | 64.8% | 54.1% |
| Iter 2 | Stricter Laplace smoothing + multi-context guard (14.6k edges, 3k phrases) | 75.5% | 43.0% | 33.2% | 64.0% | 53.9% |
| Iter 3 | Balanced v3 visual set (24k edges, 6.9k phrases), 20k steps, `max_scale=20`, SWA | 76.7% | 42.4% | 34.6% | 62.9% | 54.2% |
| Iter 4 | Clean 3+ word description noise, 36% phrase share, `max_scale=22`, 20k steps, SWA | 75.0% | 42.1% | 32.9% | 66.8% | 54.2% |
| Iter 6 | 16k steps, `max_scale=23`, 32% phrase share, SWA 1.5k | 76.0% | 42.4% | 33.0% | 66.6% | 54.5% |
| Iter 7 | 16k steps, `max_scale=22`, 30% phrase share, SWA 1.5k | 77.0% | 43.2% | 33.7% | 63.2% | 54.3% |
| Iter 8 | Lower `visualPhraseWeight=0.2`, 31% phrase share, `max_scale=23`, 16k steps | 76.2% | 42.0% | 33.0% | 66.8% | 54.5% |
| Iter 10 | Add `secondHopWeight=0.03` (post-hop opposites pruned), `visualWeight=1.0`, 31% phrase | 77.9% | 42.6% | 33.6% | 64.2% | 54.6% |
| Iter 11 (promoted) | Same with 34% phrase share (`35ae4a7ee4ec`) | 78.2% | 42.7% | 33.0% | 65.5% | 54.9% |

## Tuning on the GPU

All runs use the stage 2 data on the re-pinned sources, and the reference implementation. One seed moves the overall score by about 1 point.

| Change | Overall |
| --- | ---: |
| Baseline: 24,000 steps, rate 3e-3, 25% cut, 25% typos | 47.2% |
| Rate 6e-3 | 47.3% |
| 30% cut, 40% typos | 48.4% |
| 35% cut, 55% typos | 48.3% |
| 30% cut, 40% typos, rate 6e-3 | 49.7% |
| The same with 50% typos | 48.5% |
| The same with 48,000 steps | 37.7% |
| The same with 12,000 steps | 49.9% |
| The same with 16,000 steps (promoted) | 50.5% |
| 16,000 steps, other seed | 49.3% |
| Vector length 36 (1.06 MB raw) | 50.2% |
| 128 hidden units | 50.1% |
| Weight average (decay 0.999) | 49.8% |
| Leave out 15% of the feature rows | 49.5% |
| Both | 49.6% |

More typing noise helps the `typing` set. Longer runs overfit and lose on `transfer`. A larger vector, a hidden layer, a weight average and row dropout give nothing beyond the noise of one seed. Those runs score the top 8 predictions.

## Decision point

The plan asks for a discussion if the model does not clearly win against `fzf+table` on test sets 2 to 4. With stage 1 data, the model won only on `typing`. With stage 2 data, it wins on all four sets.

The `alias` score stays below the manual list. Two changes of the integration can raise it:

- Interleave the results of the predicted words. With one block per predicted word, the first word can fill the whole first screen. In an offline measurement on an earlier candidate, interleaving lifts `alias` from 64% to 70%.
- Return more predictions. `predict` now returns up to 12 words by default instead of 8, which lifts the overall score from 50.5% to 53.6%. With 16 words the score is 54.9%.

## Limits

- Descriptions are tested only by the `written` set, which is not reviewed.
- No test checks that opposites stay apart, for example `next` and `previous`.
- The model knows English only.
- A word outside the built-in word list is never predicted.
- The tests ran on a software GPU in Node and in headless Chromium. Nobody tested a browser on a real GPU, Safari or Firefox.
- The CPU runtime is measured in Node and in headless Chromium on a desktop processor. Nobody measured it on a phone.

## Reproduce

```sh
pnpm install
pnpm data
pnpm -C training run train
pnpm evaluate
pnpm promote
```
