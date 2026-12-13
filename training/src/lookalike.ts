import type { SketchIndex } from 'sketch-svg-match'
import { existsSync } from 'node:fs'
import { join } from 'node:path'
import process from 'node:process'
import { createIndex, mergeIndexes } from 'sketch-svg-match'
import { createRandom } from './bench/cases'
import { loadCollections, splitWords } from './iconify'
import { cacheDir, dataDir, packageDir, readJSON, readJSONL, writeJSON } from './paths'
import { STYLE_WORDS } from './targets'

/** Extra style/variant tokens that appear in icon names across Iconify sets */
const EXTRA_STYLE_WORDS = new Set([
  'baseline',
  'blueprint',
  'color',
  'colored',
  'duo',
  'engrave',
  'flat',
  'gloss',
  'mono',
  'monotone',
  'sketch',
  'stroke',
  'two',
])

/**
 * Categories where monochrome shape matching is dominated by unrelated items:
 * - `Flags`: tricolor flags share identical stripes once color is removed.
 * - `Logos` and `Apps`: unrelated brand marks share letters or geometric frames.
 */
const SKIP_CATEGORIES = new Set([
  'Flags',
  'Logos',
  'Apps',
])

/** Brand/app/token collections listed under non-Logo categories */
const SKIP_PREFIXES = new Set([
  'arcticons',
  'cryptocurrency',
  'cryptocurrency-color',
  'selfhst',
  'thesvg',
  'thesvg-color',
  'token',
  'token-branded',
])

/** Programming icon sets are matched only within Programming to avoid brand-to-UI noise */
const PROGRAMMING_CATEGORY = 'Programming'

/** Generic spatial/container words excluded when adding reverse phrase-to-word links */
const STOP_REVERSE_WORDS = new Set([
  'add',
  'all',
  'alt',
  'and',
  'bar',
  'big',
  'box',
  'button',
  'can',
  'circle',
  'close',
  'dot',
  'down',
  'end',
  'for',
  'from',
  'full',
  'get',
  'half',
  'icon',
  'left',
  'line',
  'mark',
  'new',
  'off',
  'old',
  'one',
  'open',
  'out',
  'right',
  'round',
  'set',
  'sign',
  'small',
  'square',
  'sub',
  'symbol',
  'the',
  'three',
  'top',
  'two',
  'with',
])

/** Prefix-to-family rules so style forks from the same icon library count as one family */
const FAMILY_PREFIXES: [prefix: string, family: string][] = [
  ['withicons', 'withicons'],
  ['uix', 'uix'],
  ['streamline', 'streamline'],
  ['fa-', 'fontawesome'],
  ['fa6-', 'fontawesome'],
  ['fa7-', 'fontawesome'],
  ['material-symbols', 'material-google'],
  ['icon-park', 'icon-park'],
  ['heroicons', 'heroicons'],
  ['fluent-emoji', 'fluent-emoji'],
  ['fluent', 'fluent'],
  ['pepicons', 'pepicons'],
  ['lucide', 'lucide'],
  ['devicon', 'devicon'],
  ['emojione', 'emojione'],
  ['noto', 'noto'],
  ['glyphs', 'glyphs'],
]

const EXACT_FAMILY: Record<string, string> = {
  'bx': 'boxicons',
  'bxl': 'boxicons',
  'bxs': 'boxicons',
  'boxicons': 'boxicons',
  'cib': 'coreui',
  'cif': 'coreui',
  'cil': 'coreui',
  'fa': 'fontawesome',
  'famicons': 'ionicons',
  'ic': 'material-google',
  'ion': 'ionicons',
  'la': 'fontawesome',
  'mdi': 'mdi',
  'mdi-light': 'mdi',
  'uil': 'unicons',
  'uim': 'unicons',
  'uis': 'unicons',
  'uit': 'unicons',
}

const PREFERRED_PREFIXES = new Set([
  'boxicons',
  'fa6-solid',
  'fa7-solid',
  'fluent',
  'heroicons',
  'icon-park-outline',
  'ion',
  'lucide',
  'material-symbols',
  'mdi',
  'uil',
  'uix',
  'withicons',
])

/** IVF clustering settings for fast approximate nearest neighbors over 170k+ icons */
const IVF_CLUSTERS = 1024
const IVF_SAMPLE = 32768
const IVF_ITERS = 6
const IVF_PROBES = 16

/** Top cross-prefix visual neighbors kept per icon */
const TOP_K = 24

/** Cosine similarity floor on unit-normalized `sketch-svg-match` hybrid vectors */
const MIN_COSINE = 0.82

/** Minimum distinct icon-family pairs agreeing on a synonym */
const MIN_FAMILY_PAIRS = 2

/** Minimum distinct family pairs and shared contexts for context-only synonym pairs */
const MIN_CONTEXT_FAMILY_PAIRS = 3
const MIN_CONTEXT_DISTINCT = 2

/** Minimum smoothed Ochiai specificity for context-only pairs, to reject badge-on-container noise */
const MIN_CONTEXT_OCHIAI = 0.06

/** Laplace smoothing constants for Ochiai denominators so rare-word coincidences do not dominate */
const SOLO_SMOOTH = 3
const CONTEXT_SMOOTH = 8

/** Words appearing as standalone icons in at least this many families must also match standalone */
const COMMON_STANDALONE_FAMILIES = 6

/** Minimum visual edge score kept */
const MIN_EDGE_SCORE = 0.02

/** Minimum distinct family pairs for high-consensus visual phrases */
const MIN_PHRASE_BEST_FAMILIES = 3
const MIN_PHRASE_TARGET_FAMILIES = 3

/** Maximum neighbors stored per query word and per phrase */
const MAX_WORD_NEIGHBORS = 24
const MAX_PHRASE_TARGETS = 8

export interface VisualSignals {
  /** Directed word-to-word visual synonym weights, best first */
  words: Record<string, [word: string, score: number][]>
  /** Multi-word icon names mapped to visually matching single-word icon names */
  phrases: Record<string, [word: string, score: number][]>
  stats: {
    collections: number
    families: number
    canonicalIcons: number
    wordQueries: number
    wordEdges: number
    phrases: number
  }
}

interface RawIconSet {
  prefix: string
  width?: number
  height?: number
  left?: number
  top?: number
  icons: Record<string, { body: string, width?: number, height?: number, left?: number, top?: number, hidden?: boolean }>
}

interface IconMeta {
  id: string
  prefix: string
  family: string
  domain: 'general' | 'programming'
  words: string[]
  uniqueWords: string[]
}

interface VisualIndexResult {
  index: SketchIndex
  meta: IconMeta[]
  collections: number
  families: number
}

interface NeighborResult {
  topIdx: Int32Array
  topCos: Float32Array
  r16: Float32Array
}

interface PairAccumulators {
  soloFams: Map<string, Map<string, number>>
  ctxFams: Map<string, Map<string, number>>
  ctxContexts: Map<string, Set<string>>
  phraseFams: Map<string, Map<string, number>>
}

/** Group prefixes from the same icon library into one family so style forks do not inflate consensus */
function setFamily(prefix: string): string {
  const exact = EXACT_FAMILY[prefix]
  if (exact)
    return exact
  for (const [startsWith, family] of FAMILY_PREFIXES) {
    if (prefix.startsWith(startsWith))
      return family
  }
  return prefix
}

function prefixPriority(prefix: string): number {
  if (PREFERRED_PREFIXES.has(prefix))
    return 0
  if (prefix.includes('color') || prefix.includes('twotone') || prefix.includes('light'))
    return 2
  return 1
}

function meaningWords(name: string): string[] {
  return splitWords(name).filter(word => /[a-z]/.test(word) && !STYLE_WORDS.has(word) && !EXTRA_STYLE_WORDS.has(word))
}

function variantPriority(name: string): number {
  const words = splitWords(name)
  let score = words.length * 2
  if (words.includes('24'))
    score -= 3
  if (words.includes('20'))
    score -= 1
  if (words.includes('16') || words.includes('12') || words.includes('48'))
    score += 4
  if (words.includes('regular') || words.includes('outline') || words.includes('line') || words.includes('linear'))
    score -= 2
  if (words.includes('duotone') || words.includes('twotone') || words.includes('broken') || words.includes('bulk'))
    score += 3
  return score
}

/** Load Claude opposites so visually similar antonyms (e.g. lock/unlock, eye/eye-off) are excluded */
function loadOpposites(): Set<string> {
  const opposites = new Set<string>()
  const file = join(dataDir, 'claude', 'pairs.jsonl')
  if (!existsSync(file))
    return opposites
  for (const row of readJSONL<{ word: string, opposites?: string[] }>(file)) {
    for (const opp of (row.opposites ?? []).flatMap(splitWords)) {
      opposites.add(`${row.word} ${opp}`)
      opposites.add(`${opp} ${row.word}`)
    }
  }
  return opposites
}

function selectCanonicalIcons(
  raw: RawIconSet,
  seenKeys: Set<string>,
): { icons: RawIconSet['icons'], wordsByName: Map<string, string[]> } {
  const bestByKey = new Map<string, { name: string, prio: number, icon: RawIconSet['icons'][string], words: string[] }>()
  for (const [name, icon] of Object.entries(raw.icons)) {
    if (icon.hidden)
      continue
    const words = meaningWords(name)
    if (words.length === 0 || words.length > 4)
      continue
    const key = words.join('-')
    if (seenKeys.has(key))
      continue
    const prio = variantPriority(name)
    const prev = bestByKey.get(key)
    if (!prev || prio < prev.prio)
      bestByKey.set(key, { name, prio, icon, words })
  }
  const icons: RawIconSet['icons'] = {}
  const wordsByName = new Map<string, string[]>()
  for (const [key, { name, icon, words }] of bestByKey) {
    seenKeys.add(key)
    icons[name] = icon
    wordsByName.set(`${raw.prefix}:${name}`, words)
  }
  return { icons, wordsByName }
}

function groupEligibleCollections(only?: string[]): { byFamily: Map<string, { prefix: string, category: string, raw: RawIconSet }[]>, collections: number } {
  const root = packageDir('@iconify/json')
  const byFamily = new Map<string, { prefix: string, category: string, raw: RawIconSet }[]>()
  let collections = 0

  for (const [prefix, info] of Object.entries(loadCollections())) {
    const category = info.category ?? 'Other'
    if (info.hidden || SKIP_CATEGORIES.has(category) || SKIP_PREFIXES.has(prefix))
      continue
    if (only && !only.includes(prefix))
      continue
    collections++
    const family = setFamily(prefix)
    const list = byFamily.get(family) ?? []
    list.push({
      prefix,
      category,
      raw: readJSON<RawIconSet>(join(root, 'json', `${prefix}.json`)),
    })
    byFamily.set(family, list)
  }
  return { byFamily, collections }
}

/** Build a deduplicated `sketch-svg-match` hybrid index across all eligible Iconify collections */
function buildVisualIndex(only?: string[]): VisualIndexResult {
  const { byFamily, collections } = groupEligibleCollections(only)
  const indexes: SketchIndex[] = []
  const meta: IconMeta[] = []

  for (const [family, entries] of byFamily) {
    entries.sort((a, b) => prefixPriority(a.prefix) - prefixPriority(b.prefix))
    const seenKeys = new Set<string>()
    for (const { prefix, category, raw } of entries) {
      const { icons, wordsByName } = selectCanonicalIcons(raw, seenKeys)
      if (wordsByName.size === 0)
        continue
      const idx = createIndex({ ...raw, icons }, { algorithm: 'hybrid', includePrefix: true })
      if (idx.ids.length === 0)
        continue
      indexes.push(idx)
      const domain: IconMeta['domain'] = category === PROGRAMMING_CATEGORY
        ? 'programming'
        : 'general'
      for (const id of idx.ids) {
        const words = wordsByName.get(id)!
        meta.push({
          id,
          prefix,
          family,
          domain,
          words,
          uniqueWords: [
            ...new Set(words),
          ],
        })
      }
    }
  }

  return {
    index: mergeIndexes(indexes),
    meta,
    collections,
    families: byFamily.size,
  }
}

function dotInt8Float(vecs: Int8Array, offset: number, query: Float32Array, qOffset: number, dims: number): number {
  let sum = 0
  const d4 = dims & ~3
  let i = 0
  for (; i < d4; i += 4) {
    sum += vecs[offset + i]! * query[qOffset + i]!
      + vecs[offset + i + 1]! * query[qOffset + i + 1]!
      + vecs[offset + i + 2]! * query[qOffset + i + 2]!
      + vecs[offset + i + 3]! * query[qOffset + i + 3]!
  }
  for (; i < dims; i++)
    sum += vecs[offset + i]! * query[qOffset + i]!
  return sum
}

function dotInt8(vecs: Int8Array, a: number, b: number, dims: number): number {
  let sum = 0
  const d4 = dims & ~3
  let i = 0
  for (; i < d4; i += 4) {
    sum += vecs[a + i]! * vecs[b + i]!
      + vecs[a + i + 1]! * vecs[b + i + 1]!
      + vecs[a + i + 2]! * vecs[b + i + 2]!
      + vecs[a + i + 3]! * vecs[b + i + 3]!
  }
  for (; i < dims; i++)
    sum += vecs[a + i]! * vecs[b + i]!
  return sum
}

function nearestCentroid(vecs: Int8Array, off: number, centroids: Float32Array, clusters: number, dims: number): number {
  let bestC = 0
  let bestDot = -Infinity
  for (let c = 0; c < clusters; c++) {
    const dot = dotInt8Float(vecs, off, centroids, c * dims, dims)
    if (dot > bestDot) {
      bestDot = dot
      bestC = c
    }
  }
  return bestC
}

function trainCentroids(
  vecs: Int8Array,
  invNorms: Float32Array,
  validIndices: number[],
  clusters: number,
  dims: number,
): Float32Array {
  const random = createRandom(42)
  const centroids = new Float32Array(clusters * dims)
  for (let c = 0; c < clusters; c++) {
    const pick = validIndices[Math.floor(random() * validIndices.length)]!
    const inv = invNorms[pick]!
    const src = pick * dims
    const dst = c * dims
    for (let d = 0; d < dims; d++)
      centroids[dst + d] = vecs[src + d]! * inv
  }

  const sampleCount = Math.min(IVF_SAMPLE, validIndices.length)
  const sampleIdx = Int32Array.from({ length: sampleCount }, () => validIndices[Math.floor(random() * validIndices.length)]!)
  const nextCentroids = new Float32Array(clusters * dims)
  const counts = new Int32Array(clusters)

  for (let iter = 0; iter < IVF_ITERS; iter++) {
    nextCentroids.fill(0)
    counts.fill(0)
    for (let s = 0; s < sampleCount; s++) {
      const idx = sampleIdx[s]!
      const off = idx * dims
      const inv = invNorms[idx]!
      const bestC = nearestCentroid(vecs, off, centroids, clusters, dims)
      counts[bestC] = counts[bestC]! + 1
      const dst = bestC * dims
      for (let d = 0; d < dims; d++)
        nextCentroids[dst + d] = nextCentroids[dst + d]! + vecs[off + d]! * inv
    }
    normalizeCentroids(centroids, nextCentroids, counts, clusters, dims)
  }
  return centroids
}

function normalizeCentroids(
  centroids: Float32Array,
  nextCentroids: Float32Array,
  counts: Int32Array,
  clusters: number,
  dims: number,
): void {
  for (let c = 0; c < clusters; c++) {
    if (counts[c]! === 0)
      continue
    const off = c * dims
    let normSq = 0
    for (let d = 0; d < dims; d++) {
      const v = nextCentroids[off + d]!
      normSq += v * v
    }
    const inv = normSq > 1e-12
      ? 1 / Math.sqrt(normSq)
      : 0
    for (let d = 0; d < dims; d++)
      centroids[off + d] = nextCentroids[off + d]! * inv
  }
}

function selectTopProbes(
  probeScores: Float32Array,
  probeIds: Int32Array,
  probeVals: Float32Array,
  clusters: number,
  probes: number,
): void {
  probeVals.fill(-Infinity)
  probeIds.fill(-1)
  for (let c = 0; c < clusters; c++) {
    const sc = probeScores[c]!
    if (sc <= probeVals[probes - 1]!)
      continue
    let pos = probes - 1
    while (pos > 0 && sc > probeVals[pos - 1]!) {
      probeVals[pos] = probeVals[pos - 1]!
      probeIds[pos] = probeIds[pos - 1]!
      pos--
    }
    probeVals[pos] = sc
    probeIds[pos] = c
  }
}

function insertNeighbor(topIdx: Int32Array, topCos: Float32Array, base: number, filled: number, j: number, cos: number): number {
  let pos = filled < TOP_K
    ? filled++
    : TOP_K - 1
  while (pos > 0 && cos > topCos[base + pos - 1]!) {
    topCos[base + pos] = topCos[base + pos - 1]!
    topIdx[base + pos] = topIdx[base + pos - 1]!
    pos--
  }
  topCos[base + pos] = cos
  topIdx[base + pos] = j
  return filled
}

/**
 * Find approximate top-K cross-prefix neighbors per icon using spherical IVF clustering
 * over the `sketch-svg-match` Int8 descriptor vectors.
 */
function findNeighbors(
  vecs: Int8Array,
  norms: Float32Array,
  dims: number,
  meta: IconMeta[],
): NeighborResult {
  const n = meta.length
  const invNorms = new Float32Array(n)
  const validIndices: number[] = []
  const prefixIds = new Map<string, number>()
  const prefixArr = new Int32Array(n)
  const domArr = new Uint8Array(n)

  for (let i = 0; i < n; i++) {
    if (norms[i]! > 1e-6) {
      invNorms[i] = 1 / norms[i]!
      validIndices.push(i)
    }
    const p = meta[i]!.prefix
    let pid = prefixIds.get(p)
    if (pid === undefined) {
      pid = prefixIds.size
      prefixIds.set(p, pid)
    }
    prefixArr[i] = pid
    domArr[i] = meta[i]!.domain === 'programming'
      ? 1
      : 0
  }

  const clusters = Math.min(IVF_CLUSTERS, Math.max(1, Math.floor(validIndices.length / 32)))
  const centroids = trainCentroids(vecs, invNorms, validIndices, clusters, dims)
  const lists: number[][] = Array.from({ length: clusters }, () => [])
  for (const idx of validIndices)
    lists[nearestCentroid(vecs, idx * dims, centroids, clusters, dims)]!.push(idx)

  const topIdx = new Int32Array(n * TOP_K).fill(-1)
  const topCos = new Float32Array(n * TOP_K).fill(-2)
  const r16 = new Float32Array(n)
  const probes = Math.min(IVF_PROBES, clusters)
  const probeScores = new Float32Array(clusters)
  const probeIds = new Int32Array(IVF_PROBES)
  const probeVals = new Float32Array(IVF_PROBES)

  for (const i of validIndices) {
    const offI = i * dims
    for (let c = 0; c < clusters; c++)
      probeScores[c] = dotInt8Float(vecs, offI, centroids, c * dims, dims)
    selectTopProbes(probeScores, probeIds, probeVals, clusters, probes)
    const filled = scanBuckets(i, vecs, invNorms, prefixArr, domArr, dims, lists, probeIds, probes, topIdx, topCos)
    r16[i] = meanTop(topCos, i * TOP_K, Math.min(16, filled))
  }

  return { topIdx, topCos, r16 }
}

function scanBuckets(
  i: number,
  vecs: Int8Array,
  invNorms: Float32Array,
  prefixArr: Int32Array,
  domArr: Uint8Array,
  dims: number,
  lists: number[][],
  probeIds: Int32Array,
  probes: number,
  topIdx: Int32Array,
  topCos: Float32Array,
): number {
  const offI = i * dims
  const invI = invNorms[i]!
  const prefixI = prefixArr[i]!
  const domI = domArr[i]!
  const base = i * TOP_K
  let minVal = -2
  let filled = 0

  for (let p = 0; p < probes; p++) {
    const bucket = lists[probeIds[p]!]!
    for (const j of bucket) {
      if (prefixArr[j] === prefixI || domArr[j] !== domI)
        continue
      const cos = dotInt8(vecs, offI, j * dims, dims) * invI * invNorms[j]!
      if (filled === TOP_K && cos <= minVal)
        continue
      filled = insertNeighbor(topIdx, topCos, base, filled, j, cos)
      if (filled === TOP_K)
        minVal = topCos[base + TOP_K - 1]!
    }
  }
  return filled
}

function meanTop(topCos: Float32Array, base: number, count: number): number {
  if (count === 0)
    return 0
  let sum = 0
  for (let k = 0; k < count; k++)
    sum += topCos[base + k]!
  return sum / count
}

function recordMax(table: Map<string, Map<string, number>>, key: string, fp: string, weight: number): void {
  let byFp = table.get(key)
  if (!byFp)
    table.set(key, byFp = new Map())
  if (weight > (byFp.get(fp) ?? 0))
    byFp.set(fp, weight)
}

function recordOneToOneDiff(
  acc: PairAccumulators,
  mi: IconMeta,
  mj: IconMeta,
  wsj: Set<string>,
  wa: string,
  wb: string,
  fp: string,
  weight: number,
  opposites: Set<string>,
): void {
  if (opposites.has(`${wa} ${wb}`))
    return
  const key = wa < wb
    ? `${wa} ${wb}`
    : `${wb} ${wa}`
  if (mi.uniqueWords.length === 1 && mj.uniqueWords.length === 1) {
    recordMax(acc.soloFams, key, fp, weight)
    return
  }
  recordMax(acc.ctxFams, key, fp, weight)
  const shared = mi.uniqueWords.filter(w => wsj.has(w)).sort().join('-')
  let contexts = acc.ctxContexts.get(key)
  if (!contexts)
    acc.ctxContexts.set(key, contexts = new Set())
  contexts.add(shared)
}

function recordVisualMatch(
  acc: PairAccumulators,
  mi: IconMeta,
  mj: IconMeta,
  weight: number,
  opposites: Set<string>,
): void {
  const wsi = new Set(mi.uniqueWords)
  const wsj = new Set(mj.uniqueWords)
  const diffI = mi.uniqueWords.filter(w => !wsj.has(w))
  const diffJ = mj.uniqueWords.filter(w => !wsi.has(w))
  if (diffI.length === 0 && diffJ.length === 0)
    return

  const fp = mi.family < mj.family
    ? `${mi.family}|${mj.family}`
    : `${mj.family}|${mi.family}`

  if (diffI.length === 1 && diffJ.length === 1) {
    recordOneToOneDiff(acc, mi, mj, wsj, diffI[0]!, diffJ[0]!, fp, weight, opposites)
    return
  }

  if (mi.uniqueWords.length === 1 && mj.uniqueWords.length >= 2 && mj.uniqueWords.length <= 3 && diffI.length === 1)
    recordMax(acc.phraseFams, `${mj.words.join(' ')}\t${mi.uniqueWords[0]!}`, fp, weight)
  else if (mj.uniqueWords.length === 1 && mi.uniqueWords.length >= 2 && mi.uniqueWords.length <= 3 && diffJ.length === 1)
    recordMax(acc.phraseFams, `${mi.words.join(' ')}\t${mj.uniqueWords[0]!}`, fp, weight)
}

function collectMutualPairs(
  meta: IconMeta[],
  topIdx: Int32Array,
  topCos: Float32Array,
  r16: Float32Array,
  opposites: Set<string>,
): PairAccumulators {
  const n = meta.length
  const neighborSets: Set<number>[] = Array.from({ length: n }, (_, i) => {
    const set = new Set<number>()
    const base = i * TOP_K
    for (let k = 0; k < TOP_K; k++) {
      const j = topIdx[base + k]!
      if (j < 0 || topCos[base + k]! < MIN_COSINE)
        break
      set.add(j)
    }
    return set
  })

  const acc: PairAccumulators = {
    soloFams: new Map(),
    ctxFams: new Map(),
    ctxContexts: new Map(),
    phraseFams: new Map(),
  }

  for (let i = 0; i < n; i++) {
    const base = i * TOP_K
    for (let k = 0; k < TOP_K; k++) {
      const cos = topCos[base + k]!
      if (cos < MIN_COSINE)
        break
      const j = topIdx[base + k]!
      if (j <= i || !neighborSets[j]!.has(i))
        continue
      const csls = 2 * cos - r16[i]! - r16[j]!
      const weight = Math.max(0.1, (cos - MIN_COSINE + 0.04) / (1 - MIN_COSINE + 0.04))
        * Math.max(0.3, Math.min(2, 1 + 4 * csls))
      recordVisualMatch(acc, meta[i]!, meta[j]!, weight, opposites)
    }
  }
  return acc
}

function sumDegrees(table: Map<string, Map<string, number>>): { sums: Map<string, number>, deg: Map<string, number> } {
  const sums = new Map<string, number>()
  const deg = new Map<string, number>()
  for (const [key, fps] of table) {
    let total = 0
    for (const v of fps.values())
      total += v
    sums.set(key, total)
    const [a, b] = key.split(' ') as [string, string]
    deg.set(a, (deg.get(a) ?? 0) + total)
    deg.set(b, (deg.get(b) ?? 0) + total)
  }
  return { sums, deg }
}

function scorePair(
  key: string,
  acc: PairAccumulators,
  solo: { sums: Map<string, number>, deg: Map<string, number> },
  ctx: { sums: Map<string, number>, deg: Map<string, number> },
  standaloneFams: Map<string, Set<string>>,
): number {
  const [a, b] = key.split(' ') as [string, string]
  const sCnt = acc.soloFams.get(key)?.size ?? 0
  const cCnt = acc.ctxFams.get(key)?.size ?? 0
  const nCtx = acc.ctxContexts.get(key)?.size ?? 0
  const bothCommonSolo = (standaloneFams.get(a)?.size ?? 0) >= COMMON_STANDALONE_FAMILIES
    && (standaloneFams.get(b)?.size ?? 0) >= COMMON_STANDALONE_FAMILIES
  if (bothCommonSolo && sCnt === 0)
    return 0

  const sVal = solo.sums.get(key) ?? 0
  const cVal = ctx.sums.get(key) ?? 0
  const sScore = sVal > 0
    ? sVal / Math.sqrt(((solo.deg.get(a) ?? 0) + SOLO_SMOOTH) * ((solo.deg.get(b) ?? 0) + SOLO_SMOOTH))
    : 0
  const cScore = cVal > 0
    ? cVal / Math.sqrt(((ctx.deg.get(a) ?? 0) + CONTEXT_SMOOTH) * ((ctx.deg.get(b) ?? 0) + CONTEXT_SMOOTH))
    : 0

  if (sCnt === 0) {
    return cCnt >= MIN_CONTEXT_FAMILY_PAIRS && nCtx >= MIN_CONTEXT_DISTINCT && cScore >= MIN_CONTEXT_OCHIAI
      ? cScore * Math.log1p(cVal)
      : 0
  }
  if (sCnt + cCnt < MIN_FAMILY_PAIRS)
    return 0
  const ctxBonus = nCtx >= MIN_CONTEXT_DISTINCT || sCnt >= 2
    ? 0.35 * cScore * Math.log1p(cVal)
    : 0
  return sScore * Math.log1p(sVal) + ctxBonus
}

function buildVisualPhrases(
  phraseFams: Map<string, Map<string, number>>,
  vocabulary: Set<string>,
  opposites: Set<string>,
  wordIconFreq: Map<string, number>,
  addEdge: (from: string, to: string, score: number) => void,
): VisualSignals['phrases'] {
  const phraseByText = new Map<string, { cnt: number, total: number, word: string }[]>()
  for (const [key, fps] of phraseFams) {
    if (fps.size < MIN_PHRASE_TARGET_FAMILIES)
      continue
    const [phrase, word] = key.split('\t') as [string, string]
    if (!vocabulary.has(word))
      continue
    let total = 0
    for (const v of fps.values())
      total += v
    let list = phraseByText.get(phrase)
    if (!list)
      phraseByText.set(phrase, list = [])
    list.push({ cnt: fps.size, total, word })
  }

  const phrasesOut: VisualSignals['phrases'] = {}
  for (const [phrase, items] of phraseByText) {
    items.sort((a, b) => b.cnt - a.cnt || b.total - a.total)
    const best = items[0]!
    if (best.cnt < MIN_PHRASE_BEST_FAMILIES)
      continue
    const kept: [string, number][] = items
      .filter(item => item.total >= 0.2 * best.total && item.cnt >= MIN_PHRASE_TARGET_FAMILIES)
      .slice(0, MAX_PHRASE_TARGETS)
      .map(item => [
        item.word,
        Number(item.total.toFixed(4)),
      ])
    if (kept.length > 0)
      phrasesOut[phrase] = kept
    addReversePhraseLinks(phrase, items, best.total, vocabulary, opposites, wordIconFreq, addEdge)
  }
  return phrasesOut
}

function addReversePhraseLinks(
  phrase: string,
  items: { cnt: number, total: number, word: string }[],
  bestTotal: number,
  vocabulary: Set<string>,
  opposites: Set<string>,
  wordIconFreq: Map<string, number>,
  addEdge: (from: string, to: string, score: number) => void,
): void {
  for (const item of items.slice(0, 2)) {
    if (item.cnt < MIN_PHRASE_BEST_FAMILIES || item.total < 0.35 * bestTotal)
      continue
    const candidates = phrase.split(' ')
      .filter(pw => vocabulary.has(pw) && pw !== item.word && pw.length >= 3 && !STOP_REVERSE_WORDS.has(pw) && !opposites.has(`${item.word} ${pw}`))
      .sort((a, b) => (wordIconFreq.get(a) ?? 0) - (wordIconFreq.get(b) ?? 0))
    const pw = candidates[0]
    if (!pw)
      continue
    const freq = wordIconFreq.get(pw) ?? 1
    const revScore = Math.min(0.5, 0.14 * Math.log1p(item.cnt) * Math.min(1, 200 / (freq + 100)))
    if (revScore >= 0.05) {
      addEdge(item.word, pw, revScore)
      addEdge(pw, item.word, revScore)
    }
  }
}

/** Extract clean word-to-word and phrase-to-word naming pairs from mutual visual neighbors */
function extractVisualSignals(
  meta: IconMeta[],
  topIdx: Int32Array,
  topCos: Float32Array,
  r16: Float32Array,
  vocabulary: Set<string>,
  opposites: Set<string>,
  collections: number,
  families: number,
): VisualSignals {
  const standaloneFams = new Map<string, Set<string>>()
  const wordIconFreq = new Map<string, number>()

  for (const item of meta) {
    for (const w of item.uniqueWords)
      wordIconFreq.set(w, (wordIconFreq.get(w) ?? 0) + 1)
    if (item.uniqueWords.length === 1) {
      const w = item.uniqueWords[0]!
      let set = standaloneFams.get(w)
      if (!set)
        standaloneFams.set(w, set = new Set())
      set.add(item.family)
    }
  }

  const acc = collectMutualPairs(meta, topIdx, topCos, r16, opposites)
  const solo = sumDegrees(acc.soloFams)
  const ctx = sumDegrees(acc.ctxFams)

  const wordEdges = new Map<string, Map<string, number>>()
  function addEdge(from: string, to: string, score: number): void {
    if (from === to || !vocabulary.has(to) || opposites.has(`${from} ${to}`))
      return
    let row = wordEdges.get(from)
    if (!row)
      wordEdges.set(from, row = new Map())
    if (score > (row.get(to) ?? 0))
      row.set(to, score)
  }

  const allKeys = new Set([
    ...acc.soloFams.keys(),
    ...acc.ctxFams.keys(),
  ])
  for (const key of allKeys) {
    const score = scorePair(key, acc, solo, ctx, standaloneFams)
    if (score < MIN_EDGE_SCORE)
      continue
    const [a, b] = key.split(' ') as [string, string]
    addEdge(a, b, score)
    addEdge(b, a, score)
  }

  const phrasesOut = buildVisualPhrases(acc.phraseFams, vocabulary, opposites, wordIconFreq, addEdge)

  const wordsOut: VisualSignals['words'] = {}
  let totalEdges = 0
  for (const [word, targets] of wordEdges) {
    const list: [string, number][] = [
      ...targets.entries(),
    ]
      .sort((a, b) => b[1] - a[1])
      .slice(0, MAX_WORD_NEIGHBORS)
      .map(([target, score]) => [
        target,
        Number(score.toFixed(5)),
      ])
    if (list.length > 0) {
      wordsOut[word] = list
      totalEdges += list.length
    }
  }

  return {
    words: wordsOut,
    phrases: phrasesOut,
    stats: {
      collections,
      families,
      canonicalIcons: meta.length,
      wordQueries: Object.keys(wordsOut).length,
      wordEdges: totalEdges,
      phrases: Object.keys(phrasesOut).length,
    },
  }
}

export function visualSignalsFile(): string {
  return join(cacheDir, 'lookalike', 'visual.json')
}

export function readVisualSignals(): VisualSignals | undefined {
  const file = visualSignalsFile()
  return existsSync(file)
    ? readJSON<VisualSignals>(file)
    : undefined
}

function main(): void {
  const started = performance.now()
  const only = process.argv.find(argument => argument.startsWith('--sets='))?.slice(7).split(',')
  const vocabulary = new Set(readJSON<string[]>(join(cacheDir, 'vocabulary.json')))
  const opposites = loadOpposites()

  const { index, meta, collections, families } = buildVisualIndex(only)
  const indexedSec = (performance.now() - started) / 1000
  console.log(`indexed ${meta.length} canonical icons across ${collections} sets (${families} families) in ${indexedSec.toFixed(1)} s`)

  const { topIdx, topCos, r16 } = findNeighbors(index.vectors as Int8Array, index.norms!, index.dims, meta)
  const searchedSec = (performance.now() - started) / 1000
  console.log(`searched top-${TOP_K} cross-prefix visual neighbors in ${(searchedSec - indexedSec).toFixed(1)} s`)

  const signals = extractVisualSignals(meta, topIdx, topCos, r16, vocabulary, opposites, collections, families)
  writeJSON(visualSignalsFile(), signals)
  const totalSec = (performance.now() - started) / 1000
  console.log(`${signals.stats.wordQueries} query words (${signals.stats.wordEdges} edges) and ${signals.stats.phrases} phrases in ${totalSec.toFixed(1)} s`)
}

if (import.meta.main) {
  try {
    main()
  }
  catch (error) {
    console.error(error)
    process.exitCode = 1
  }
}
