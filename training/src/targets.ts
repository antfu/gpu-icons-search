import type { RelatedWord, WordTable } from './table'
import { createHash } from 'node:crypto'
import { existsSync } from 'node:fs'
import { join } from 'node:path'
import process from 'node:process'
import { loadIconSets, splitWords } from './iconify'
import { readVisualSignals } from './lookalike'
import { cacheDir, dataDir, readJSON, readJSONL, writeJSON } from './paths'
import { buildWordTable, collectWordGroups } from './table'
import { HELD_OUT_PREFIX, readTrainingTags } from './tags'
import { embed, nearest } from './teacher'

/** The teacher model that the comparison in `bench/teachers.ts` selected */
export const TEACHER = 'Xenova/bge-small-en-v1.5'

/** Words that name a drawing style. They say nothing about the meaning of an icon. */
export const STYLE_WORDS = new Set([
  'outline',
  'outlined',
  'fill',
  'filled',
  'solid',
  'line',
  'linear',
  'bold',
  'thin',
  'light',
  'regular',
  'duotone',
  'twotone',
  'sharp',
  'round',
  'rounded',
  'broken',
  'bulk',
  'duocolor',
  'tone',
  'alt',
  'variant',
])

/** Pure English function words that never name an icon concept */
const STOP_TARGETS = new Set([
  'for',
  'the',
  'and',
  'of',
  'with',
  'to',
  'from',
  'by',
  'at',
  'an',
  'is',
  'as',
  'be',
  'or',
  'it',
  'this',
  'are',
  'was',
  'have',
  'but',
  'into',
  'than',
  'then',
  'very',
  'your',
  'our',
])

const HELD_OUT_PREFIXES = new Set(Object.values(HELD_OUT_PREFIX))

const TABLE_NEIGHBORS = 32
const TEACHER_NEIGHBORS = 12
const TARGETS_PER_QUERY = 32

export interface TargetOptions {
  /** Weight of the symmetric tag co-occurrence table */
  symTagWeight: number
  /** Weight of the directed length-normalized tag table */
  dirTagWeight: number
  /** Weight of the best teacher neighbor, relative to the best neighbor from the tags */
  teacherWeight: number
  /** Exponent on the relative tag score. A smaller value lifts weaker neighbors. */
  tagPower: number
  /** Weight of the neighbors of neighbors, relative to direct neighbors. 0 turns them off. */
  secondHopWeight: number
  /** Weight of a pair that Claude wrote, relative to the best neighbor from the tags. 0 turns stage 2 off. */
  claudeWeight: number
  /** Weight of visual word synonyms from `sketch-svg-match`. 0 turns stage 3 off. */
  visualWeight: number
  /** Weight of visual phrase-to-word pairs from `sketch-svg-match`. 0 turns them off. */
  visualPhraseWeight: number
  /** Weight of Iconify category-to-icon-word co-occurrence from non-held-out sets */
  categoryWeight: number
  /** Weight of morphological base inheritance for inflected words (plurals, -ing, -ed) */
  morphWeight: number
  /** Weight of direct-neighbor propagation onto multi-word phrase targets */
  phraseHopWeight: number
}

export const DEFAULT_TARGET_OPTIONS: TargetOptions = {
  symTagWeight: 0.3,
  dirTagWeight: 1.1,
  teacherWeight: 0.25,
  tagPower: 0.5,
  secondHopWeight: 0.03,
  claudeWeight: 1,
  visualWeight: 1,
  visualPhraseWeight: 0.2,
  categoryWeight: 0.35,
  morphWeight: 0.8,
  phraseHopWeight: 0.12,
}

export interface TrainingQuery {
  /** One word, or a phrase of several words */
  text: string
  /** How often training samples this query, before normalization */
  weight: number
  /** Rows of the vocabulary with their target weights, best first */
  targets: [index: number, weight: number][]
  /** Rows of the vocabulary that are explicit opposites of this query */
  opposites?: number[]
}

export interface TrainingData {
  vocabulary: string[]
  queries: TrainingQuery[]
}

function addWeight(weights: Map<string, number>, word: string, weight: number): void {
  if (!STYLE_WORDS.has(word) && !STOP_TARGETS.has(word))
    weights.set(word, (weights.get(word) ?? 0) + weight)
}

function cleanConceptWords(text: string): string[] {
  return [
    ...new Set(splitWords(text).filter(word => /[a-z]/.test(word) && !STYLE_WORDS.has(word) && !STOP_TARGETS.has(word))),
  ]
}

interface DirectedAccum {
  wordWt: Map<string, number>
  groupCount: Map<string, number>
  pairWt: Map<string, Map<string, number>>
}

function recordPair(accum: DirectedAccum, a: string, b: string, wt: number, vocabulary: Set<string>): void {
  if (a === b || !vocabulary.has(b))
    return
  let row = accum.pairWt.get(a)
  if (!row)
    accum.pairWt.set(a, row = new Map())
  row.set(b, (row.get(b) ?? 0) + wt)
}

function recordWordWeight(accum: DirectedAccum, word: string, weight: number): void {
  accum.wordWt.set(word, (accum.wordWt.get(word) ?? 0) + weight)
  accum.groupCount.set(word, (accum.groupCount.get(word) ?? 0) + 1)
}

function accumulateOneTaggedIcon(accum: DirectedAccum, iconName: string, iconTags: string[], vocabulary: Set<string>): void {
  const nameWords = cleanConceptWords(iconName)
  const nameSet = new Set(nameWords)
  const tagWords = [
    ...new Set(iconTags.flatMap(cleanConceptWords)),
  ].filter(word => !nameSet.has(word))
  const all = [
    ...nameWords,
    ...tagWords,
  ]
  if (all.length < 2)
    return
  const norm = 1 / Math.sqrt(all.length)
  for (const word of all)
    recordWordWeight(accum, word, norm)
  for (const a of all) {
    const aIsTag = !nameSet.has(a)
    for (const b of all) {
      const mult = aIsTag
        ? (nameSet.has(b)
            ? 2.5
            : 0.5)
        : 1
      recordPair(accum, a, b, norm * mult, vocabulary)
    }
  }
}

function accumulateTrainingTags(accum: DirectedAccum, vocabulary: Set<string>): void {
  for (const icon of readTrainingTags())
    accumulateOneTaggedIcon(accum, icon.name, icon.tags, vocabulary)
}

function accumulateAliasPair(accum: DirectedAccum, alias: string, parent: string, vocabulary: Set<string>): void {
  const aliasWords = cleanConceptWords(alias)
  const parentWords = cleanConceptWords(parent)
  const aliasOnly = aliasWords.filter(word => !parentWords.includes(word))
  const parentOnly = parentWords.filter(word => !aliasWords.includes(word))
  if (aliasOnly.length === 0 || parentOnly.length === 0 || aliasOnly.length > 2 || parentOnly.length > 2)
    return
  const wt = 2.5 / Math.sqrt(aliasOnly.length * parentOnly.length)
  for (const word of [
    ...aliasOnly,
    ...parentOnly,
  ])
    recordWordWeight(accum, word, wt)
  for (const a of aliasOnly) {
    for (const p of parentOnly) {
      recordPair(accum, a, p, wt, vocabulary)
      recordPair(accum, p, a, wt, vocabulary)
    }
  }
}

function accumulateDiffedAliases(accum: DirectedAccum, vocabulary: Set<string>): void {
  for (const set of loadIconSets()) {
    for (const [alias, parent] of Object.entries(set.aliases))
      accumulateAliasPair(accum, alias, parent, vocabulary)
  }
}

/**
 * Build a directed, length-normalized tag and alias table.
 * Direct `tag -> icon name` pairs receive higher weight than `tag -> tag` pairs,
 * large tag lists are normalized by `1 / sqrt(k)`, and Iconify aliases are diffed
 * so shared container words do not pollute synonym edges.
 */
function buildDirectedTagTable(vocabulary: Set<string>, limit = TABLE_NEIGHBORS): { table: WordTable, groupCount: Map<string, number> } {
  const accum: DirectedAccum = {
    wordWt: new Map(),
    groupCount: new Map(),
    pairWt: new Map(),
  }
  accumulateTrainingTags(accum, vocabulary)
  accumulateDiffedAliases(accum, vocabulary)
  const table: WordTable = new Map()
  for (const [a, row] of accum.pairWt) {
    const wa = accum.wordWt.get(a) ?? 1
    const related = [
      ...row.entries(),
    ]
      .filter(([, wt]) => wt >= 0.4)
      .map(([b, wt]) => ({ word: b, score: wt / Math.sqrt((wa + 1) * ((accum.wordWt.get(b) ?? 1) + 1)) }))
      .sort((x, y) => y.score - x.score)
      .slice(0, limit)
    if (related.length > 0)
      table.set(a, related)
  }
  return { table, groupCount: accum.groupCount }
}

interface CategoryAccum {
  catCounts: Map<string, number>
  wordCatCounts: Map<string, number>
  catWordPairs: Map<string, Map<string, number>>
}

function accumulateCategoryIcons(accum: CategoryAccum, catName: string, icons: string[], vocabulary: Set<string>): void {
  const catWords = cleanConceptWords(catName).filter(word => word.length >= 3)
  if (catWords.length === 0 || icons.length < 3 || icons.length > 2500)
    return
  const iconWordFreq = new Map<string, number>()
  for (const icon of icons) {
    for (const word of cleanConceptWords(icon)) {
      if (vocabulary.has(word))
        iconWordFreq.set(word, (iconWordFreq.get(word) ?? 0) + 1)
    }
  }
  for (const cw of catWords) {
    accum.catCounts.set(cw, (accum.catCounts.get(cw) ?? 0) + icons.length)
    let row = accum.catWordPairs.get(cw)
    if (!row)
      accum.catWordPairs.set(cw, row = new Map())
    for (const [iw, freq] of iconWordFreq) {
      if (iw === cw)
        continue
      row.set(iw, (row.get(iw) ?? 0) + freq)
      accum.wordCatCounts.set(iw, (accum.wordCatCounts.get(iw) ?? 0) + freq)
    }
  }
}

/** Asymmetric category-word to icon-name-word signal from non-held-out Iconify sets */
function buildCategoryTable(vocabulary: Set<string>): Map<string, [string, number][]> {
  const accum: CategoryAccum = {
    catCounts: new Map(),
    wordCatCounts: new Map(),
    catWordPairs: new Map(),
  }
  for (const set of loadIconSets()) {
    if (HELD_OUT_PREFIXES.has(set.prefix))
      continue
    for (const [catName, icons] of Object.entries(set.categories))
      accumulateCategoryIcons(accum, catName, icons, vocabulary)
  }
  const result = new Map<string, [string, number][]>()
  for (const [cw, row] of accum.catWordPairs) {
    const cc = accum.catCounts.get(cw)!
    const list = [
      ...row.entries(),
    ]
      .filter(([, count]) => count >= 3)
      .map(([iw, count]): [string, number] => [iw, count / Math.sqrt((cc + 20) * ((accum.wordCatCounts.get(iw) ?? 1) + 20))])
      .sort((a, b) => b[1] - a[1])
      .slice(0, 24)
    if (list.length > 0) {
      const best = list[0]![1]
      result.set(cw, list.map(([iw, score]) => [iw, score / best]))
    }
  }
  return result
}

function addIngMorphStems(stem: string, out: string[]): void {
  out.push(stem, `${stem}e`)
  if (stem.length >= 3 && stem.at(-1) === stem.at(-2))
    out.push(stem.slice(0, -1))
}

function addEdMorphStems(word: string, out: string[]): void {
  out.push(word.slice(0, -2), word.slice(0, -1))
  if (word.endsWith('ied'))
    out.push(`${word.slice(0, -3)}y`)
}

/** Find a clean vocabulary base word for a regular English inflection (plurals, -ing, -ed) */
function morphologicalBase(word: string, vocabulary: Set<string>): string | undefined {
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
    addIngMorphStems(word.slice(0, -3), candidates)
  if (word.endsWith('ed') && word.length >= 5)
    addEdMorphStems(word, candidates)
  return candidates.find(candidate => candidate !== word && vocabulary.has(candidate))
}

/** Scale the scores of a neighbor list so that the best one is 1 */
function relative(neighbors: RelatedWord[]): RelatedWord[] {
  const best = neighbors[0]?.score ?? 1
  return neighbors.map(({ word, score }) => ({ word, score: score / best }))
}

/** For each word, its closest words of the vocabulary by teacher embedding. The result is kept in the cache folder. */
async function teacherTable(words: string[], vocabulary: string[]): Promise<WordTable> {
  const file = join(cacheDir, 'train', 'teacher-table.json')
  const key = createHash('sha256').update(JSON.stringify([
    TEACHER,
    TEACHER_NEIGHBORS,
    words,
    vocabulary,
  ])).digest('hex')
  if (existsSync(file)) {
    const cached = readJSON<{ key: string, table: [string, RelatedWord[]][] }>(file)
    if (cached.key === key)
      return new Map(cached.table)
  }
  const targets = await embed(TEACHER, vocabulary, 'vocabulary')
  const queries = await embed(TEACHER, words, 'queries')
  const table: WordTable = new Map()
  words.forEach((word, row) => {
    const neighbors = nearest(queries, row, targets, TEACHER_NEIGHBORS + 1)
      .filter(neighbor => vocabulary[neighbor.index] !== word)
      .slice(0, TEACHER_NEIGHBORS)
    // Similarities of single words sit in a narrow band. The rank spreads them out.
    table.set(word, neighbors.map((neighbor, rank) => ({ word: vocabulary[neighbor.index]!, score: 1 - rank / TEACHER_NEIGHBORS })))
  })
  writeJSON(file, {
    key,
    table: [...table],
  })
  return table
}

/** Count how often each phrase tag occurs with each word of an icon name */
function phraseTargets(vocabulary: Set<string>): Map<string, Map<string, number>> {
  const phrases = new Map<string, Map<string, number>>()
  for (const icon of readTrainingTags()) {
    const nameWords = splitWords(icon.name).filter(word => vocabulary.has(word))
    for (const tag of icon.tags) {
      const words = splitWords(tag)
      if (words.length < 2 || words.length > 5)
        continue
      const phrase = words.join(' ')
      let weights = phrases.get(phrase)
      if (!weights)
        phrases.set(phrase, weights = new Map())
      for (const word of nameWords)
        addWeight(weights, word, 1)
    }
  }
  return phrases
}

/** One line of `data/claude/pairs.jsonl`: what users type for an icon word */
interface WrittenEntry {
  word: string
  queries: string[]
  descriptions: string[]
  opposites: string[]
}

interface WrittenPairs {
  /** For a single query word, the words that it must find */
  words: Map<string, Map<string, number>>
  /** For a phrase or a description, the words that it must find */
  phrases: Map<string, Map<string, number>>
  /** Pairs of words that must not find each other, as `first second` in both orders */
  opposites: Set<string>
}

function addPair(pairs: Map<string, Map<string, number>>, query: string, target: string, weight: number): void {
  let targets = pairs.get(query)
  if (!targets)
    pairs.set(query, targets = new Map())
  targets.set(target, (targets.get(target) ?? 0) + weight)
}

function addWrittenTexts(pairs: WrittenPairs, word: string, texts: string[], vocabulary: Set<string>): void {
  for (const text of texts) {
    const words = splitWords(text).filter(part => part !== word)
    if (words.length === 1) {
      addPair(pairs.words, words[0]!, word, 1)
      if (vocabulary.has(words[0]!))
        addPair(pairs.words, word, words[0]!, 1)
    }
    else if (words.length > 1 && words.length <= 12) {
      addPair(pairs.phrases, splitWords(text).join(' '), word, 2)
    }
  }
}

/** Read the stage 2 pairs that the Claude script wrote. The result is empty if the file does not exist. */
function loadWrittenPairs(vocabulary: Set<string>): WrittenPairs {
  const pairs: WrittenPairs = {
    words: new Map(),
    phrases: new Map(),
    opposites: new Set(),
  }
  const file = join(dataDir, 'claude', 'pairs.jsonl')
  const entries = existsSync(file)
    ? readJSONL<WrittenEntry>(file)
    : []
  const directedOpposites = new Set<string>()
  for (const { word, queries, descriptions, opposites } of entries.filter(entry => vocabulary.has(entry.word))) {
    addWrittenTexts(pairs, word, [
      ...queries,
      ...descriptions,
    ], vocabulary)
    for (const raw of opposites) {
      const parts = splitWords(raw)
      if (parts.length === 1 && parts[0] !== word)
        directedOpposites.add(`${word} ${parts[0]}`)
    }
  }
  // Keep only mutual single-word antonyms so multi-word or one-sided contrasts do not sever synonyms
  for (const pair of directedOpposites) {
    const [a, b] = pair.split(' ')
    if (a && b && directedOpposites.has(`${b} ${a}`))
      pairs.opposites.add(pair)
  }
  return pairs
}

function toTargets(weights: Map<string, number>, index: Map<string, number>): TrainingQuery['targets'] {
  return [
    ...weights.entries(),
  ]
    .sort((a, b) => b[1] - a[1])
    .slice(0, TARGETS_PER_QUERY)
    .map(([word, weight]) => [
      index.get(word)!,
      Number(weight.toFixed(4)),
    ])
}

interface NeighborSources {
  symTagTable: WordTable
  dirTagTable: WordTable
  teacher: WordTable
  written: WrittenPairs
  visualWords: Map<string, [string, number][]>
  categoryTable: Map<string, [string, number][]>
}

function addRelativeTags(weights: Map<string, number>, neighbors: RelatedWord[] | undefined, scale: number, power: number): void {
  if (scale <= 0 || !neighbors)
    return
  for (const { word, score } of relative(neighbors))
    addWeight(weights, word, scale * (score ** power))
}

function directWeightsForWord(word: string, sources: NeighborSources, options: TargetOptions): Map<string, number> {
  const weights = new Map<string, number>()
  addRelativeTags(weights, sources.symTagTable.get(word), options.symTagWeight, options.tagPower)
  addRelativeTags(weights, sources.dirTagTable.get(word), options.dirTagWeight, options.tagPower)
  for (const { word: related, score } of sources.teacher.get(word) ?? [])
    addWeight(weights, related, options.teacherWeight * score)
  if (options.visualWeight > 0) {
    for (const [related, score] of sources.visualWords.get(word) ?? [])
      addWeight(weights, related, options.visualWeight * Math.tanh(score * 1.1))
  }
  if (options.categoryWeight > 0) {
    for (const [related, score] of sources.categoryTable.get(word) ?? [])
      addWeight(weights, related, options.categoryWeight * score)
  }
  if (options.claudeWeight > 0) {
    for (const [related, weight] of sources.written.words.get(word) ?? [])
      addWeight(weights, related, options.claudeWeight * Math.min(weight, 2))
    for (const related of [
      ...weights.keys(),
    ].filter(related => sources.written.opposites.has(`${word} ${related}`)))
      weights.delete(related)
  }
  return weights
}

function applyMorphInheritance(
  words: string[],
  direct: Map<string, Map<string, number>>,
  written: WrittenPairs,
  inVocabulary: Set<string>,
  options: TargetOptions,
): void {
  if (options.morphWeight <= 0)
    return
  for (const word of words) {
    const base = morphologicalBase(word, inVocabulary)
    if (!base)
      continue
    const weights = direct.get(word)!
    addWeight(weights, base, 1.5 * options.morphWeight)
    const baseWeights = direct.get(base)
    if (!baseWeights || baseWeights.size === 0)
      continue
    const bestBase = Math.max(1, ...baseWeights.values())
    for (const [related, wt] of baseWeights) {
      if (related !== word && !(options.claudeWeight > 0 && written.opposites.has(`${word} ${related}`)))
        addWeight(weights, related, options.morphWeight * (wt / bestBase))
    }
  }
}

function buildDirectNeighbors(
  words: string[],
  sources: NeighborSources,
  inVocabulary: Set<string>,
  options: TargetOptions,
): Map<string, Map<string, number>> {
  const direct = new Map(words.map(word => [
    word,
    directWeightsForWord(word, sources, options),
  ]))
  applyMorphInheritance(words, direct, sources.written, inVocabulary, options)
  return direct
}

function expandSecondHop(
  word: string,
  direct: Map<string, Map<string, number>>,
  weights: Map<string, number>,
  written: WrittenPairs,
  options: TargetOptions,
): void {
  if (options.secondHopWeight <= 0)
    return
  for (const [middle, first] of direct.get(word)!) {
    for (const [related, second] of direct.get(middle) ?? []) {
      if (related !== word && !(options.claudeWeight > 0 && written.opposites.has(`${word} ${related}`)))
        addWeight(weights, related, options.secondHopWeight * first * second)
    }
  }
}

function mergeVisualPhrases(
  phrases: Map<string, Map<string, number>>,
  visual: ReturnType<typeof readVisualSignals>,
  weight: number,
): void {
  if (weight <= 0 || !visual)
    return
  for (const [phrase, targets] of Object.entries(visual.phrases)) {
    const best = targets[0]?.[1] ?? 1
    for (const [target, score] of targets)
      addPair(phrases, phrase, target, weight * Math.tanh(score * 0.25) * (score / best))
  }
}

function propagatePhraseNeighbors(
  scaled: Map<string, number>,
  direct: Map<string, Map<string, number>>,
  written: WrittenPairs,
  options: TargetOptions,
): void {
  if (options.phraseHopWeight <= 0)
    return
  for (const [seed, seedWeight] of [
    ...scaled.entries(),
  ]) {
    const neighbors = direct.get(seed)
    if (!neighbors || neighbors.size === 0)
      continue
    const bestN = Math.max(1, ...neighbors.values())
    for (const [related, nWeight] of neighbors) {
      if (related !== seed && !(options.claudeWeight > 0 && written.opposites.has(`${seed} ${related}`)))
        addWeight(scaled, related, options.phraseHopWeight * seedWeight * (nWeight / bestN))
    }
  }
}

function buildPhraseQueries(
  inVocabulary: Set<string>,
  index: Map<string, number>,
  written: WrittenPairs,
  visual: ReturnType<typeof readVisualSignals>,
  direct: Map<string, Map<string, number>>,
  options: TargetOptions,
): TrainingQuery[] {
  const phrases = phraseTargets(inVocabulary)
  if (options.claudeWeight > 0) {
    for (const [phrase, targets] of written.phrases) {
      for (const [target, weight] of targets)
        addPair(phrases, phrase, target, options.claudeWeight * weight)
    }
  }
  mergeVisualPhrases(phrases, visual, options.visualPhraseWeight)
  const result: TrainingQuery[] = []
  for (const [phrase, weights] of phrases) {
    const best = Math.max(...weights.values())
    const scaled = new Map<string, number>()
    for (const [word, weight] of weights)
      addWeight(scaled, word, weight / best)
    propagatePhraseNeighbors(scaled, direct, written, options)
    if (scaled.size > 0) {
      result.push({
        text: phrase,
        weight: Math.sqrt(best),
        targets: toTargets(scaled, index),
      })
    }
  }
  return result
}

function collectOppositeIndices(opposites: Set<string>, index: Map<string, number>): Map<string, number[]> {
  const byWord = new Map<string, Set<number>>()
  for (const pair of opposites) {
    const [a, b] = pair.split(' ')
    if (!a || !b || a === b)
      continue
    const bIdx = index.get(b)
    if (bIdx === undefined)
      continue
    let set = byWord.get(a)
    if (!set)
      byWord.set(a, set = new Set())
    set.add(bIdx)
  }
  return new Map([...byWord].map(([word, set]) => [
    word,
    [...set],
  ]))
}

/**
 * Build the training targets.
 * A single word points to itself, to the words that share icons with it, to its teacher neighbors,
 * to the words of the stage 2 pairs, to visual synonyms from stage 3, and to category neighbors.
 * A phrase points to the name words of the icons that carry it as a tag, visually matching icons,
 * or the word that Claude wrote it for, with soft propagation to direct synonyms.
 */
export async function buildTrainingData(options: TargetOptions = DEFAULT_TARGET_OPTIONS): Promise<TrainingData> {
  const vocabulary = readJSON<string[]>(join(cacheDir, 'vocabulary.json'))
  const inVocabulary = new Set(vocabulary)
  const index = new Map(vocabulary.map((word, i) => [word, i]))
  const symTagTable = options.symTagWeight > 0
    ? buildWordTable(collectWordGroups(readTrainingTags()), inVocabulary, TABLE_NEIGHBORS)
    : new Map()
  const { table: dirTagTable, groupCount } = buildDirectedTagTable(inVocabulary, TABLE_NEIGHBORS)
  const categoryTable = options.categoryWeight > 0
    ? buildCategoryTable(inVocabulary)
    : new Map<string, [string, number][]>()
  const written = loadWrittenPairs(inVocabulary)
  const visual = options.visualWeight > 0 || options.visualPhraseWeight > 0
    ? readVisualSignals()
    : undefined
  const visualWords = new Map(Object.entries(visual?.words ?? {}))
  const words = [
    ...new Set([
      ...vocabulary,
      ...symTagTable.keys(),
      ...dirTagTable.keys(),
      ...categoryTable.keys(),
      ...(options.claudeWeight > 0
        ? written.words.keys()
        : []),
      ...(options.visualWeight > 0
        ? visualWords.keys()
        : []),
    ]),
  ]
  const teacher = await teacherTable(words, vocabulary)
  const direct = buildDirectNeighbors(words, {
    symTagTable,
    dirTagTable,
    teacher,
    written,
    visualWords,
    categoryTable,
  }, inVocabulary, options)
  const oppositesByWord = options.claudeWeight > 0
    ? collectOppositeIndices(written.opposites, index)
    : new Map<string, number[]>()

  const queries: TrainingQuery[] = words.map((word) => {
    const weights = new Map(direct.get(word))
    expandSecondHop(word, direct, weights, written, options)
    if (inVocabulary.has(word))
      weights.set(word, Math.max(1, ...weights.values()))
    const opp = oppositesByWord.get(word)
    return {
      text: word,
      weight: Math.sqrt(1 + (groupCount.get(word) ?? 0) + (visualWords.get(word)?.length ?? 0)),
      targets: toTargets(weights, index),
      ...(opp && opp.length > 0
        ? { opposites: opp }
        : {}),
    }
  })
  queries.push(...buildPhraseQueries(inVocabulary, index, written, visual, direct, options))
  return {
    vocabulary,
    queries: queries.filter(query => query.targets.length > 0),
  }
}

async function main(): Promise<void> {
  const data = await buildTrainingData()
  writeJSON(join(cacheDir, 'train', 'targets.json'), data)
  const phrases = data.queries.filter(query => query.text.includes(' ')).length
  console.log(`${data.queries.length - phrases} words and ${phrases} phrases point to ${data.vocabulary.length} target words`)
}

if (import.meta.main) {
  main().catch((error) => {
    console.error(error)
    process.exitCode = 1
  })
}
