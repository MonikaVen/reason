import type { StepView } from "./experiment"

export type TraceEpisode = {
  index: number
  dataset: string
  technique: string
  taskId: string
  prompt: string
  startedAt: string
  finishedAt: string | null
  elapsedSeconds: number
  inputTokens: number
  outputTokens: number
  answer: string | null
  correct: boolean | null
  status: string | null
  steps: StepView[]
}

export type TraceDraft = {
  model: string
  startedAt: string
  finishedAt: string | null
  episodes: TraceEpisode[]
}

export type TraceDocument = TraceDraft & {
  totalSeconds: number
  totalTokens: number
  totalInputTokens: number
  totalOutputTokens: number
}

export function emptyTrace(model: string): TraceDraft {
  return { model, startedAt: new Date().toISOString(), finishedAt: null, episodes: [] }
}

export function finalizeTrace(draft: TraceDraft): TraceDocument {
  const totalInputTokens = draft.episodes.reduce((sum, episode) => sum + episode.inputTokens, 0)
  const totalOutputTokens = draft.episodes.reduce((sum, episode) => sum + episode.outputTokens, 0)
  const episodeSeconds = draft.episodes.reduce((sum, episode) => sum + episode.elapsedSeconds, 0)
  const started = Date.parse(draft.startedAt)
  const finished = Date.parse(draft.finishedAt ?? "")
  const wall = Number.isFinite(started) && Number.isFinite(finished) ? Math.max(0, (finished - started) / 1000) : episodeSeconds
  return {
    ...draft,
    totalSeconds: round(Math.max(wall, episodeSeconds)),
    totalTokens: totalInputTokens + totalOutputTokens,
    totalInputTokens,
    totalOutputTokens,
  }
}

function round(value: number) {
  return Math.round(value * 1000) / 1000
}
