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

export type TraceDatasetUse = {
  dataset: string
  datapoints: number
  techniques: string[]
}

export type TraceDocument = Omit<TraceDraft, "episodes"> & {
  episodes: (TraceEpisode & { datapoints: number })[]
  datasets: TraceDatasetUse[]
  totalSeconds: number
  totalTokens: number
  totalInputTokens: number
  totalOutputTokens: number
}

export function emptyTrace(model: string): TraceDraft {
  return { model, startedAt: new Date().toISOString(), finishedAt: null, episodes: [] }
}

export function datasetUsage(episodes: TraceEpisode[]): TraceDatasetUse[] {
  const groups = new Map<string, { tasks: Set<string>; techniques: string[] }>()
  for (const episode of episodes) {
    const group = groups.get(episode.dataset) ?? { tasks: new Set<string>(), techniques: [] }
    if (episode.taskId) group.tasks.add(episode.taskId)
    if (episode.technique && !group.techniques.includes(episode.technique)) group.techniques.push(episode.technique)
    groups.set(episode.dataset, group)
  }
  return [...groups.entries()].map(([dataset, group]) => ({
    dataset,
    datapoints: group.tasks.size,
    techniques: group.techniques,
  }))
}

export function finalizeTrace(draft: TraceDraft): TraceDocument {
  const totalInputTokens = draft.episodes.reduce((sum, episode) => sum + episode.inputTokens, 0)
  const totalOutputTokens = draft.episodes.reduce((sum, episode) => sum + episode.outputTokens, 0)
  const episodeSeconds = draft.episodes.reduce((sum, episode) => sum + episode.elapsedSeconds, 0)
  const started = Date.parse(draft.startedAt)
  const finished = Date.parse(draft.finishedAt ?? "")
  const wall = Number.isFinite(started) && Number.isFinite(finished) ? Math.max(0, (finished - started) / 1000) : episodeSeconds
  const datasets = datasetUsage(draft.episodes)
  const counts = new Map(datasets.map((item) => [item.dataset, item.datapoints]))
  return {
    ...draft,
    episodes: draft.episodes.map((episode) => ({ ...episode, datapoints: counts.get(episode.dataset) ?? 0 })),
    datasets,
    totalSeconds: round(Math.max(wall, episodeSeconds)),
    totalTokens: totalInputTokens + totalOutputTokens,
    totalInputTokens,
    totalOutputTokens,
  }
}

function round(value: number) {
  return Math.round(value * 1000) / 1000
}
