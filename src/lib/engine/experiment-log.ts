import type { SummaryRow } from "./experiment"
import { finalizeTrace, type TraceDraft } from "./trace"

export type ExperimentRun = {
  model: string
  summary: SummaryRow[]
  trace: TraceDraft
}

export type ExperimentRecord = {
  id: string
  runs: ExperimentRun[]
}

export function newExperimentId() {
  const bytes = globalThis.crypto.randomUUID().replaceAll("-", "").slice(0, 8)
  return `exp-${bytes}`
}

export function appendExperimentRun(experiments: ExperimentRecord[], id: string, run: ExperimentRun) {
  if (!experiments.some((item) => item.id === id)) return [...experiments, { id, runs: [run] }]
  return experiments.map((item) => (item.id === id ? { ...item, runs: [...item.runs, run] } : item))
}

export function experimentDocument(experiment: ExperimentRecord) {
  return {
    experimentId: experiment.id,
    runs: experiment.runs.map((run) => finalizeTrace({ ...run.trace, model: run.model })),
  }
}
