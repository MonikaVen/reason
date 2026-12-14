import { DEFAULT_BUDGET, type Budget, type LanguageModel, type TraceEvent } from "./core"
import { DATASETS, type Example } from "./datasets"
import { gradeExample, type Grade } from "./grade"
import { CurriculumScheduler } from "./planning"
import { mulberry32 } from "./search"
import { buildTechnique, type Params } from "./techniques"
import { toolsForTask } from "./tools"

export type TechniqueSelection = { id: string; params?: Params }

export type ExperimentConfig = {
  datasets: { id: string; limit: number }[]
  techniques: TechniqueSelection[]
  seed: number
  budget?: Partial<Budget>
  curriculum?: boolean
  stepDelayMs?: number
}

export type EpisodeRow = {
  index: number
  dataset: string
  datasetLabel: string
  technique: string
  techniqueLabel: string
  taskId: string
  prompt: string
  answer: string | null
  reference: string
  correct: boolean | null
  method: string
  status: string
  terminationReason: string
  inputTokens: number
  outputTokens: number
  llmCalls: number
  toolCalls: number
  iterations: number
  elapsedSeconds: number
}

export type SummaryRow = {
  dataset: string
  technique: string
  techniqueLabel: string
  episodes: number
  correct: number
  accuracy: number
  ciLow: number
  ciHigh: number
  completionRate: number
  meanTokens: number
  meanCalls: number
  statuses: Record<string, number>
}

export type Tick = { technique: string; techniqueLabel: string; tokens: number; calls: number }

export type RunEvent =
  | { type: "started"; planned: number; skipped: { dataset: string; technique: string; reason: string }[] }
  | { type: "episode_started"; index: number; dataset: string; technique: string; taskId: string; prompt: string }
  | { type: "step"; index: number; step: { id: number; kind: string; title: string; body: string } }
  | { type: "tick"; ticks: Tick[] }
  | { type: "episode"; row: EpisodeRow }
  | { type: "summary"; rows: SummaryRow[] }
  | { type: "done"; heldBack: number }
  | { type: "error"; message: string }

const LABELS: Record<string, string> = {
  direct: "Direct",
  chain_of_thought: "Chain of thought",
  tree_of_thought: "Tree of thoughts",
  self_consistency: "Self-consistency",
  react: "ReAct",
  reflexion: "Reflexion",
  verification: "Verification",
  plan_execute: "Plan and execute",
  debate: "Debate",
  hypothesis_tree: "Hypothesis tree",
  bayesian: "Bayesian update",
  astar: "A*",
  mcts: "MCTS",
  htn: "HTN",
  replanning: "Replanning",
  memory: "Memory",
  tabular_q: "Tabular Q",
  cot_then_verify: "CoT then verify",
}

export function techniqueLabel(id: string) {
  return LABELS[id] ?? id
}

class Channel<T> {
  private items: T[] = []
  private waiters: ((value: T | null) => void)[] = []
  private closed = false
  push(item: T) {
    const waiter = this.waiters.shift()
    if (waiter) waiter(item)
    else this.items.push(item)
  }
  close() {
    this.closed = true
    while (this.waiters.length) this.waiters.shift()?.(null)
  }
  async next(): Promise<T | null> {
    if (this.items.length) return this.items.shift() ?? null
    if (this.closed) return null
    return new Promise((resolve) => this.waiters.push(resolve))
  }
}

export async function* runExperiment(
  config: ExperimentConfig,
  model: LanguageModel,
  shouldStop: () => boolean = () => false,
): AsyncGenerator<RunEvent> {
  const channel = new Channel<RunEvent>()
  const done = drive(config, model, shouldStop, channel).finally(() => channel.close())
  try {
    for (;;) {
      const event = await channel.next()
      if (!event) break
      yield event
    }
  } finally {
    await done
  }
}

async function drive(
  config: ExperimentConfig,
  model: LanguageModel,
  shouldStop: () => boolean,
  channel: Channel<RunEvent>,
) {
  try {
    await driveInner(config, model, shouldStop, channel)
  } catch (error) {
    channel.push({ type: "error", message: error instanceof Error ? error.message : "The run failed." })
  }
}

async function driveInner(
  config: ExperimentConfig,
  model: LanguageModel,
  shouldStop: () => boolean,
  channel: Channel<RunEvent>,
) {
  const { executeEpisode } = await import("./core")
  const budget: Budget = { ...DEFAULT_BUDGET, ...config.budget }
  const skipped: { dataset: string; technique: string; reason: string }[] = []
  const pairs: { datasetLabel: string; example: Example; techniqueId: string; params: Params }[] = []
  for (const requested of config.datasets) {
    const dataset = DATASETS.find((item) => item.id === requested.id)
    if (!dataset) continue
    const examples = sample(dataset.examples, requested.limit, config.seed)
    for (const selection of config.techniques) {
      let compatible = 0
      for (const example of examples) {
        const technique = buildTechnique(selection.id, selection.params ?? {})
        if (!technique.required.every((capability) => example.task.capabilities.includes(capability))) continue
        compatible += 1
        pairs.push({ datasetLabel: dataset.label, example, techniqueId: selection.id, params: selection.params ?? {} })
      }
      if (compatible === 0) {
        skipped.push({
          dataset: dataset.label,
          technique: techniqueLabel(selection.id),
          reason: "needs capabilities this dataset does not provide",
        })
      }
    }
  }
  channel.push({ type: "started", planned: pairs.length, skipped: dedupeSkips(skipped) })
  if (pairs.length === 0) {
    channel.push({ type: "error", message: "No technique can run on the selected datasets." })
    return
  }
  const rows: EpisodeRow[] = []
  const totals = new Map<string, Tick>()
  let heldBack = 0
  const schedulers = new Map<string, CurriculumScheduler>()
  let index = 0
  for (const pair of pairs) {
    if (shouldStop()) break
    const label = techniqueLabel(pair.techniqueId)
    const difficulty = Number(pair.example.task.metadata.difficulty ?? 1)
    const schedulerKey = `${pair.example.task.datasetName}:${pair.techniqueId}`
    if (config.curriculum) {
      const scheduler =
        schedulers.get(schedulerKey) ??
        new CurriculumScheduler(
          [
            { name: "easy", threshold: 0.5 },
            { name: "hard", threshold: 0.5 },
          ],
          1,
        )
      schedulers.set(schedulerKey, scheduler)
      if (difficulty > scheduler.stage + 1) {
        heldBack += 1
        continue
      }
    }
    channel.push({
      type: "episode_started",
      index,
      dataset: pair.datasetLabel,
      technique: label,
      taskId: pair.example.task.taskId,
      prompt: pair.example.task.prompt,
    })
    let stepId = 0
    const technique = buildTechnique(pair.techniqueId, pair.params)
    const result = await executeEpisode(
      pair.example.task,
      technique,
      model,
      budget,
      config.seed,
      toolsForTask(pair.example.task.metadata),
      {
        stepDelayMs: config.stepDelayMs ?? 0,
        shouldStop,
        onEvent: (event) => {
          const step = presentEvent(event, stepId)
          if (step) {
            stepId += 1
            channel.push({ type: "step", index, step })
          }
          if (event.type === "model_call" || event.type === "tool_call") {
            const tick = totals.get(label) ?? { technique: pair.techniqueId, techniqueLabel: label, tokens: 0, calls: 0 }
            tick.calls += 1
            tick.tokens += Number(event.inputTokens ?? 0) + Number(event.outputTokens ?? 0)
            totals.set(label, tick)
            channel.push({ type: "tick", ticks: [...totals.values()] })
          }
        },
      },
    )
    const grade: Grade = gradeExample(pair.example, result.finalAnswer)
    const row: EpisodeRow = {
      index,
      dataset: pair.datasetLabel,
      datasetLabel: pair.datasetLabel,
      technique: pair.techniqueId,
      techniqueLabel: label,
      taskId: pair.example.task.taskId,
      prompt: pair.example.task.prompt,
      answer: result.finalAnswer,
      reference: pair.example.gradingReference,
      correct: grade.correct,
      method: grade.method,
      status: result.status,
      terminationReason: result.terminationReason,
      inputTokens: result.usage.inputTokens,
      outputTokens: result.usage.outputTokens,
      llmCalls: result.usage.llmCalls,
      toolCalls: result.usage.toolCalls,
      iterations: result.iterations,
      elapsedSeconds: result.elapsedSeconds,
    }
    rows.push(row)
    if (config.curriculum) schedulers.get(schedulerKey)?.record(grade.correct === true)
    channel.push({ type: "episode", row })
    channel.push({ type: "summary", rows: summarize(rows) })
    index += 1
  }
  channel.push({ type: "done", heldBack })
}

function dedupeSkips(skipped: { dataset: string; technique: string; reason: string }[]) {
  const seen = new Set<string>()
  return skipped.filter((item) => {
    const key = `${item.dataset}:${item.technique}:${item.reason}`
    if (seen.has(key)) return false
    seen.add(key)
    return true
  })
}

function presentEvent(event: TraceEvent, id: number) {
  if (event.type === "model_call") {
    if (event.purpose === "tot_evaluate" || event.purpose === "cot_step") return null
    return {
      id,
      kind: "thought",
      title: titleFor(String(event.purpose ?? "model")),
      body: clip(String(event.response ?? "")),
    }
  }
  if (event.type === "tool_call") {
    return {
      id,
      kind: "tool",
      title: `Tool · ${String(event.tool ?? "")}`,
      body: clip(String(event.observation ?? "")),
    }
  }
  if (event.type === "tot_prune") return { id, kind: "prune", title: "Pruned", body: `Node ${event.node} · ${event.reason}` }
  if (event.type === "tot_evaluate") {
    return { id, kind: "judge", title: "Judge", body: `${event.thought ?? ""}\nscore ${event.score} · valid ${event.valid}` }
  }
  if (event.type === "search_expand" || event.type === "mcts_visit") {
    return { id, kind: "search", title: event.type === "mcts_visit" ? "MCTS" : "A* expand", body: clip(`${event.note ?? event.action ?? ""} ${event.state ?? ""}`.trim()) }
  }
  if (event.type === "cot_step") return { id, kind: "thought", title: "Reasoning step", body: clip(String(event.thought ?? "")) }
  if (event.type === "reflexion") return { id, kind: "note", title: "Reflection", body: clip(String(event.reflection ?? "")) }
  if (event.type === "bayes_update") return { id, kind: "note", title: "Posterior", body: `prior ${event.prior} → ${event.posterior}` }
  if (event.type === "memory_retrieve") return { id, kind: "note", title: "Retrieved", body: JSON.stringify(event.retrieved) }
  if (event.type === "q_learn") return { id, kind: "note", title: "Q-learning", body: `actions ${JSON.stringify(event.actions)}` }
  if (event.type === "replan") return { id, kind: "note", title: "Replan", body: `blocked ${JSON.stringify(event.blocked)} → ${JSON.stringify(event.alternative)}` }
  if (event.type === "htn") return { id, kind: "note", title: "Decomposition", body: JSON.stringify(event.plan) }
  if (event.type === "hypothesis") return { id, kind: "judge", title: "Hypothesis", body: `${event.text} · score ${event.score}` }
  if (event.type === "verification") return { id, kind: "judge", title: "Verification", body: `supported ${event.supported} · revised ${event.revised ?? "—"}` }
  if (event.type === "self_consistency") return { id, kind: "note", title: "Votes", body: JSON.stringify(event.votes) }
  if (event.type === "debate") return { id, kind: "note", title: "Arbitration", body: `judge ${event.judge} · vote ${event.vote}` }
  if (event.type === "plan") return { id, kind: "note", title: "Plan", body: JSON.stringify(event.steps) }
  return null
}

function titleFor(purpose: string) {
  const names: Record<string, string> = {
    direct_answer: "Direct answer",
    cot_single: "Chain of thought",
    cot_step: "Reasoning step",
    tot_expand: "Branch proposals",
    tot_evaluate: "Judge",
    self_consistency: "Sample",
    react_step: "ReAct",
    reflexion_attempt: "Attempt",
    reflexion_critique: "Critique",
    verify_candidate: "Candidate",
    verify_check: "Evidence check",
    plan: "Plan",
    debate_open: "Opening statement",
    debate_rebuttal: "Rebuttal",
    debate_judge: "Judge",
    hypothesis_propose: "Hypotheses",
    hypothesis_score: "Evidence",
  }
  return names[purpose] ?? purpose
}

function clip(text: string) {
  const clean = text.replace(/\s+/g, " ").trim()
  return clean.length > 420 ? `${clean.slice(0, 420)}…` : clean
}

function sample<T>(items: T[], limit: number, seed: number) {
  const copy = [...items]
  const rng = mulberry32(seed)
  for (let i = copy.length - 1; i > 0; i -= 1) {
    const j = Math.floor(rng() * (i + 1))
    ;[copy[i], copy[j]] = [copy[j], copy[i]]
  }
  return copy.slice(0, Math.max(1, Math.min(limit, copy.length)))
}

export function summarize(rows: EpisodeRow[]): SummaryRow[] {
  const groups = new Map<string, EpisodeRow[]>()
  for (const row of rows) {
    const key = `${row.dataset}::${row.technique}`
    groups.set(key, [...(groups.get(key) ?? []), row])
  }
  return [...groups.entries()].map(([, group]) => {
    const correct = group.filter((row) => row.correct === true).length
    const statuses: Record<string, number> = {}
    for (const row of group) statuses[row.status] = (statuses[row.status] ?? 0) + 1
    const byTask = new Map<string, number[]>()
    for (const row of group) {
      const list = byTask.get(row.taskId) ?? []
      list.push(row.correct === true ? 1 : 0)
      byTask.set(row.taskId, list)
    }
    const means = [...byTask.values()].map((values) => values.reduce((sum, value) => sum + value, 0) / values.length)
    const [ciLow, ciHigh] = bootstrap(means)
    return {
      dataset: group[0].dataset,
      technique: group[0].technique,
      techniqueLabel: group[0].techniqueLabel,
      episodes: group.length,
      correct,
      accuracy: group.length ? correct / group.length : 0,
      ciLow,
      ciHigh,
      completionRate: group.filter((row) => row.status === "completed").length / group.length,
      meanTokens: mean(group.map((row) => row.inputTokens + row.outputTokens)),
      meanCalls: mean(group.map((row) => row.llmCalls + row.toolCalls)),
      statuses,
    }
  })
}

function mean(values: number[]) {
  if (values.length === 0) return 0
  return values.reduce((sum, value) => sum + value, 0) / values.length
}

function bootstrap(means: number[]): [number, number] {
  if (means.length === 0) return [0, 0]
  if (means.length === 1) return [means[0], means[0]]
  const rng = mulberry32(42)
  const draws: number[] = []
  for (let draw = 0; draw < 200; draw += 1) {
    let sum = 0
    for (let i = 0; i < means.length; i += 1) sum += means[Math.floor(rng() * means.length)]
    draws.push(sum / means.length)
  }
  draws.sort((a, b) => a - b)
  return [draws[4], draws[194]]
}
