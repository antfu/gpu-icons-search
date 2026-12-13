import type { Prediction, PredictionKind } from './types'

/** A part of the query that the model reads as one unit */
export interface QueryUnit {
  /** The words of the unit */
  words: string[]
  /** The typed text that predictions of this unit replace */
  from: string
  /** True for second-pass resolved units whose words were not literally typed by the user */
  expanded?: boolean
}

/** A word of the word list that the model scored for a unit */
export interface ScoredWord {
  /** Index of the unit in the list from `queryUnits` */
  unit: number
  word: string
  /** Cosine between the unit and the word */
  score: number
}

/**
 * Split the words of a query into units.
 * The first unit is the whole query. A query of several words also gets one unit per word,
 * so that a prediction can replace one typed word and keep the others.
 */
export function queryUnits(words: string[]): QueryUnit[] {
  if (words.length === 0)
    return []
  const whole: QueryUnit = {
    words,
    from: words.join(' '),
  }
  return words.length === 1
    ? [whole]
    : [
        whole,
        ...[
          ...new Set(words),
        ].map(word => ({
          words: [word],
          from: word,
        })),
      ]
}

/**
 * Units to run for a search query.
 * Queries of 3 or more words are natural-language descriptions where replacing a single word
 * rarely matches an icon name, so only the whole-query unit is scored.
 */
export function predictUnits(words: string[]): QueryUnit[] {
  if (words.length >= 3) {
    return [
      {
        words,
        from: words.join(' '),
      },
    ]
  }
  return queryUnits(words)
}

/** Downweight single-word units on 2-word queries so whole-query matches win attribution */
export function scaleUnitScores(words: string[], scored: ScoredWord[]): ScoredWord[] {
  if (words.length !== 2)
    return scored
  return scored.map(item => item.unit > 0
    ? { ...item, score: item.score * 0.75 }
    : item)
}

function morphologicalBase(word: string, has: (candidate: string) => boolean): string | undefined {
  if (word.length < 4)
    return undefined
  const candidates: string[] = []
  if (word.endsWith('ies') && word.length >= 5)
    candidates.push(`${word.slice(0, -3)}y`)
  if (word.endsWith('es') && word.length >= 5)
    candidates.push(word.slice(0, -2))
  if (word.endsWith('s') && !word.endsWith('ss'))
    candidates.push(word.slice(0, -1))
  if (word.endsWith('ing') && word.length >= 6)
    addIngStems(word.slice(0, -3), candidates)
  if (word.endsWith('ed') && word.length >= 5)
    addEdStems(word, candidates)
  return candidates.find(candidate => candidate !== word && has(candidate))
}

function addIngStems(stem: string, out: string[]): void {
  out.push(stem, `${stem}e`)
  if (stem.length >= 3 && stem.at(-1) === stem.at(-2))
    out.push(stem.slice(0, -1))
}

function addEdStems(word: string, out: string[]): void {
  out.push(word.slice(0, -2), word.slice(0, -1))
  if (word.endsWith('ied'))
    out.push(`${word.slice(0, -3)}y`)
}

/** Fast lookup over the built-in vocabulary for resolving out-of-vocabulary typos, prefixes and inflections */
export class VocabularyIndex {
  private readonly rank = new Map<string, number>()
  private readonly deletions = new Map<string, number[]>()
  private readonly prefixes = new Map<string, number[]>()

  constructor(private readonly vocabulary: readonly string[]) {
    for (let i = 0; i < vocabulary.length; i++) {
      const word = vocabulary[i]!
      this.rank.set(word, i)
      if (word.length >= 3)
        this.indexWord(word, i)
    }
  }

  private indexWord(word: string, index: number): void {
    const prefix = word.slice(0, 3)
    let bucket = this.prefixes.get(prefix)
    if (!bucket)
      this.prefixes.set(prefix, bucket = [])
    bucket.push(index)
    for (let skip = 0; skip < word.length; skip++) {
      const deleted = word.slice(0, skip) + word.slice(skip + 1)
      let list = this.deletions.get(deleted)
      if (!list)
        this.deletions.set(deleted, list = [])
      list.push(index)
    }
  }

  has(word: string): boolean {
    return this.rank.has(word)
  }

  private editOneMatches(word: string): number[] {
    const found = new Set<number>()
    for (let skip = 0; skip < word.length; skip++) {
      const deleted = word.slice(0, skip) + word.slice(skip + 1)
      const exact = this.rank.get(deleted)
      if (exact !== undefined)
        found.add(exact)
      for (const idx of this.deletions.get(deleted) ?? []) {
        if (isWithinEdits(word, this.vocabulary[idx]!, 1))
          found.add(idx)
      }
    }
    for (const idx of this.deletions.get(word) ?? [])
      found.add(idx)
    return [
      ...found,
    ].sort((a, b) => a - b)
  }

  private prefixMatches(word: string): number[] {
    if (word.length < 3)
      return []
    return (this.prefixes.get(word.slice(0, 3)) ?? [])
      .filter(idx => this.vocabulary[idx]!.startsWith(word) && this.vocabulary[idx] !== word)
  }

  private addScoredMatches(word: string, scored: ScoredWord[], resolved: Map<string, number>): void {
    for (const item of scored) {
      if (item.score < 0.3)
        continue
      const isMatch = item.word.startsWith(word) || (word.length >= 4 && isWithinEdits(word, item.word, 1))
      if (isMatch)
        resolved.set(item.word, Math.max(resolved.get(item.word) ?? 0, item.score + 0.1))
    }
  }

  private addFallbackCandidates(indices: number[], maxExpand: number, score: number, resolved: Map<string, number>): void {
    for (const idx of indices.slice(0, maxExpand)) {
      const candidate = this.vocabulary[idx]!
      if (!resolved.has(candidate))
        resolved.set(candidate, score)
    }
  }

  /** Find likely intended vocabulary words for an out-of-vocabulary typed word */
  resolve(word: string, scored: ScoredWord[], maxExpand = 2, maxTopGate = 0.65): [string, number][] {
    if (this.rank.has(word))
      return []
    const topScore = scored[0]?.score ?? 0
    const resolved = new Map<string, number>()
    const base = morphologicalBase(word, candidate => this.rank.has(candidate))
    if (base)
      resolved.set(base, Math.max(0.85, topScore + 0.1))
    this.addScoredMatches(word, scored, resolved)
    if (word.length >= 4 && (resolved.size === 0 || topScore < maxTopGate))
      this.addFallbackCandidates(this.editOneMatches(word), maxExpand, 0.55, resolved)
    if (word.length >= 3) {
      const prefixes = this.prefixMatches(word)
      if (resolved.size === 0 || (prefixes.length <= 4 && topScore < maxTopGate))
        this.addFallbackCandidates(prefixes, maxExpand, 0.52, resolved)
    }
    return [
      ...resolved.entries(),
    ]
      .sort((a, b) => b[1] - a[1] || (this.rank.get(a[0])! - this.rank.get(b[0])!))
      .slice(0, maxExpand)
  }
}

export interface ExpansionPlan {
  extraUnits: QueryUnit[]
  scales: number[]
  inject: { unitOffset: number, word: string, score: number }[]
}

function buildSingleWordExpansion(typed: string, scored: ScoredWord[], vocabIndex: VocabularyIndex): ExpansionPlan {
  const extraUnits: QueryUnit[] = []
  const scales: number[] = []
  const inject: ExpansionPlan['inject'] = []
  vocabIndex.resolve(typed, scored, 2).forEach(([candidate, conf], index) => {
    const decay = index === 0
      ? 1
      : 0.92
    extraUnits.push({
      words: [candidate],
      from: typed,
      expanded: true,
    })
    scales.push(0.96 * decay)
    inject.push({
      unitOffset: index,
      word: candidate,
      score: Math.min(0.98, Math.max(conf, 0.75) * decay),
    })
  })
  return { extraUnits, scales, inject }
}

function buildMultiWordExpansion(
  words: string[],
  units: QueryUnit[],
  scored: ScoredWord[],
  vocabIndex: VocabularyIndex,
): ExpansionPlan {
  const oov = words.filter(word => !vocabIndex.has(word) && word.length >= 3)
  if (oov.length === 0 || oov.length > 2)
    return { extraUnits: [], scales: [], inject: [] }
  const replacements = new Map<string, string>()
  for (const word of oov) {
    const unitIdx = units.findIndex(unit => unit.words.length === 1 && unit.words[0] === word)
    const unitScored = unitIdx >= 0
      ? scored.filter(item => item.unit === unitIdx)
      : []
    const [first] = vocabIndex.resolve(word, unitScored, 1)
    if (first)
      replacements.set(word, first[0])
  }
  if (replacements.size === 0)
    return { extraUnits: [], scales: [], inject: [] }
  const repaired = words.map(word => replacements.get(word) ?? word)
  return {
    extraUnits: [
      {
        words: repaired,
        from: words.join(' '),
        expanded: true,
      },
    ],
    scales: [0.96],
    inject: [],
  }
}

/** Plan a second-pass expansion for out-of-vocabulary typos, prefixes, and inflections */
export function buildExpansion(
  words: string[],
  units: QueryUnit[],
  scored: ScoredWord[],
  vocabIndex: VocabularyIndex,
): ExpansionPlan {
  if (words.length === 1 && !vocabIndex.has(words[0]!))
    return buildSingleWordExpansion(words[0]!, scored, vocabIndex)
  if (words.length >= 2)
    return buildMultiWordExpansion(words, units, scored, vocabIndex)
  return { extraUnits: [], scales: [], inject: [] }
}

/** Shift unit indices and apply expansion scales and resolved-word scores */
export function applyExpansion(baseUnits: number, extraScored: ScoredWord[], plan: ExpansionPlan): ScoredWord[] {
  const maxByUnit = new Map<number, number>()
  const merged = extraScored.map((item) => {
    const score = item.score * plan.scales[item.unit]!
    maxByUnit.set(item.unit, Math.max(maxByUnit.get(item.unit) ?? 0, score))
    return {
      unit: baseUnits + item.unit,
      word: item.word,
      score,
    }
  })
  for (const item of plan.inject) {
    const floor = (maxByUnit.get(item.unitOffset) ?? 0) + 0.02
    merged.push({
      unit: baseUnits + item.unitOffset,
      word: item.word,
      score: Math.min(0.99, Math.max(item.score, floor)),
    })
  }
  return merged
}

/** Tell if two words differ by at most `limit` single-letter edits or swaps of neighbors */
function isWithinEdits(a: string, b: string, limit: number): boolean {
  if (Math.abs(a.length - b.length) > limit)
    return false
  let previous2: number[] = []
  let previous = Array.from({ length: b.length + 1 }, (_, j) => j)
  for (let i = 1; i <= a.length; i++) {
    const current = [i]
    for (let j = 1; j <= b.length; j++) {
      const cost = a[i - 1] === b[j - 1]
        ? 0
        : 1
      let best = Math.min(previous[j]! + 1, current[j - 1]! + 1, previous[j - 1]! + cost)
      if (i > 1 && j > 1 && a[i - 1] === b[j - 2] && a[i - 2] === b[j - 1])
        best = Math.min(best, previous2[j - 2]! + 1)
      current.push(best)
    }
    previous2 = previous
    previous = current
  }
  return previous[b.length]! <= limit
}

function kindOf(from: string, word: string): PredictionKind {
  if (from.includes(' '))
    return 'related'
  if (word.startsWith(from))
    return 'completion'
  return isWithinEdits(from, word, from.length >= 8
    ? 2
    : 1)
    ? 'correction'
    : 'related'
}

/** A shorter word that is part of a longer word already finds every icon that the longer word finds */
const MIN_PART_LENGTH = 3

function containsOneOf(word: string, parts: Iterable<string>): boolean {
  for (const part of parts) {
    if (part.length >= MIN_PART_LENGTH && word !== part && word.includes(part))
      return true
  }
  return false
}

/**
 * Turn scored words into predictions, best first.
 * A word that the user typed is not a prediction. A word that several units predict counts once.
 * A word that contains a typed word or a better prediction is dropped, because a host
 * that matches substrings finds its icons already. This leaves room for other words.
 */
export function decodePredictions(units: QueryUnit[], scored: ScoredWord[], limit: number, minScore: number): Prediction[] {
  const typed = new Set(units.filter(unit => !unit.expanded).flatMap(unit => unit.words))
  const best = new Map<string, Prediction>()
  for (const { unit, word, score } of scored) {
    if (score < minScore || typed.has(word) || (best.get(word)?.score ?? -1) >= score)
      continue
    const from = units[unit]!.from
    best.set(word, {
      word,
      score: Math.min(1, score),
      from,
      kind: kindOf(from, word),
    })
  }
  const kept: Prediction[] = []
  const words = new Set<string>()
  for (const prediction of [
    ...best.values(),
  ].sort((a, b) => b.score - a.score)) {
    if (kept.length >= limit)
      break
    if (containsOneOf(prediction.word, typed) || containsOneOf(prediction.word, words))
      continue
    kept.push(prediction)
    words.add(prediction.word)
  }
  return kept
}
