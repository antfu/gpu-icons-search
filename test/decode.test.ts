import { describe, expect, it } from 'vitest'
import { applyExpansion, buildExpansion, decodePredictions, predictUnits, queryUnits, scaleUnitScores, VocabularyIndex } from '../src/decode'

describe('queryUnits', () => {
  it('returns one unit for one word', () => {
    expect(queryUnits(['hom'])).toEqual([
      {
        words: ['hom'],
        from: 'hom',
      },
    ])
  })

  it('adds one unit per distinct word for a longer query', () => {
    expect(queryUnits(['user', 'settings', 'user'])).toEqual([
      {
        words: ['user', 'settings', 'user'],
        from: 'user settings user',
      },
      {
        words: ['user'],
        from: 'user',
      },
      {
        words: ['settings'],
        from: 'settings',
      },
    ])
  })

  it('returns nothing for an empty query', () => {
    expect(queryUnits([])).toEqual([])
  })
})

describe('decodePredictions', () => {
  it('labels completions, corrections and related words', () => {
    const units = queryUnits(['hoem'])
    const scored = [
      { unit: 0, word: 'home', score: 0.9 },
      { unit: 0, word: 'house', score: 0.7 },
    ]
    expect(decodePredictions(units, scored, 8, 0.3)).toEqual([
      {
        word: 'home',
        score: 0.9,
        from: 'hoem',
        kind: 'correction',
      },
      {
        word: 'house',
        score: 0.7,
        from: 'hoem',
        kind: 'related',
      },
    ])
    const completion = decodePredictions(queryUnits(['ho']), [
      { unit: 0, word: 'home', score: 0.9 },
    ], 8, 0.3)
    expect(completion[0]!.kind).toBe('completion')
  })

  it('drops words that contain a typed word or a better prediction', () => {
    const scored = [
      { unit: 0, word: 'homepage', score: 0.9 },
      { unit: 0, word: 'house', score: 0.8 },
      { unit: 0, word: 'houses', score: 0.7 },
      { unit: 0, word: 'building', score: 0.6 },
    ]
    const words = decodePredictions(queryUnits(['home']), scored, 8, 0.3).map(prediction => prediction.word)
    expect(words).toEqual(['house', 'building'])
  })

  it('drops typed words, weak words and duplicates', () => {
    const units = queryUnits(['user', 'settings'])
    const scored = [
      { unit: 0, word: 'settings', score: 0.9 },
      { unit: 0, word: 'profile', score: 0.6 },
      { unit: 1, word: 'account', score: 0.8 },
      { unit: 2, word: 'cog', score: 0.7 },
      { unit: 2, word: 'account', score: 0.4 },
      { unit: 1, word: 'weak', score: 0.1 },
    ]
    expect(decodePredictions(units, scored, 2, 0.3)).toEqual([
      {
        word: 'account',
        score: 0.8,
        from: 'user',
        kind: 'related',
      },
      {
        word: 'cog',
        score: 0.7,
        from: 'settings',
        kind: 'related',
      },
    ])
  })

  it('keeps only the whole unit for 3+ word descriptions and downweights 2-word single units', () => {
    expect(predictUnits(['icon', 'for', 'removing', 'items'])).toEqual([
      {
        words: ['icon', 'for', 'removing', 'items'],
        from: 'icon for removing items',
      },
    ])
    const scaled = scaleUnitScores(['cursor', 'favorite'], [
      { unit: 0, word: 'pointer', score: 0.8 },
      { unit: 1, word: 'star', score: 0.8 },
    ])
    expect(scaled[0]!.score).toBe(0.8)
    expect(scaled[1]!.score).toBeCloseTo(0.6, 5)
  })

  it('resolves OOV typos, prefixes and inflections and preserves expanded corrections', () => {
    const vocab = new VocabularyIndex([
      'calendar',
      'marker',
      'winter',
      'date',
      'pin',
      'snow',
    ])
    expect(vocab.resolve('markers', [], 2).map(([word]) => word)).toContain('marker')
    expect(vocab.resolve('calandar', [], 2).map(([word]) => word)).toContain('calendar')
    expect(vocab.resolve('wint', [], 2).map(([word]) => word)).toContain('winter')

    const units = predictUnits(['calandar'])
    const initial = [
      { unit: 0, word: 'calendar', score: 0.6 },
    ]
    const plan = buildExpansion(['calandar'], units, initial, vocab)
    expect(plan.extraUnits[0]).toEqual({
      words: ['calendar'],
      from: 'calandar',
      expanded: true,
    })
    const extra = applyExpansion(units.length, [
      { unit: 0, word: 'date', score: 0.8 },
    ], plan)
    const predictions = decodePredictions([
      ...units,
      ...plan.extraUnits,
    ], [
      ...initial,
      ...extra,
    ], 8, 0.3)
    expect(predictions[0]).toMatchObject({ word: 'calendar', kind: 'correction', from: 'calandar' })
    expect(predictions[1]).toMatchObject({ word: 'date', kind: 'related', from: 'calandar' })
  })
})
