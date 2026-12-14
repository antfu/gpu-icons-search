import type { ModelWeights } from '../../src/weights'
import type { Predictor } from './search'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { CpuModel } from '../../src/cpu'
import { applyExpansion, buildExpansion, decodePredictions, predictUnits, scaleUnitScores, VocabularyIndex } from '../../src/decode'
import { splitQuery } from '../../src/features'
import { parseWeights } from '../../src/weights'

/** Load a weight file that `torch/train.py` exported */
export function loadModel(dir: string): ModelWeights {
  const bytes = readFileSync(join(dir, 'model.bin'))
  return parseWeights(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength))
}

export interface PredictOptions {
  /** Most predictions per query */
  limit?: number
  /** Lowest cosine that counts as a prediction */
  minScore?: number
}

/**
 * Use the CPU runtime of the package as a synchronous predictor, for offline scripts.
 * It is the reference implementation: the WGSL runtime must give the same numbers.
 */
export function referencePredictor(model: ModelWeights, { limit = 8, minScore = 0.3 }: PredictOptions = {}): Predictor {
  const cpu = new CpuModel(model)
  const vocabIndex = new VocabularyIndex(model.vocabulary)
  return (query) => {
    const words = splitQuery(query)
    const units = predictUnits(words)
    if (units.length === 0)
      return []
    const scored = scaleUnitScores(words, cpu.run(units))
    const plan = buildExpansion(words, units, scored, vocabIndex)
    if (plan.extraUnits.length === 0)
      return decodePredictions(units, scored, limit, minScore)
    const extra = applyExpansion(units.length, cpu.run(plan.extraUnits), plan)
    return decodePredictions([
      ...units,
      ...plan.extraUnits,
    ], [
      ...scored,
      ...extra,
    ], limit, minScore)
  }
}
