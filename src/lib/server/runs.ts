import { randomUUID } from "node:crypto"
import { DEFAULT_BUDGET, type Budget } from "../engine/core"
import { DATASET_CATALOG, TECHNIQUE_CATALOG } from "../engine/catalog"
import { DemoModel, OllamaModel, VllmModel } from "../engine/demo-model"
import { runExperiment, type ExperimentConfig, type RunEvent, type TechniqueSelection } from "../engine/experiment"

export type PublicRunEvent = RunEvent

type RunRecord = {
  id: string
  status: "running" | "done" | "error"
  events: PublicRunEvent[]
  listeners: Set<(event: PublicRunEvent) => void>
  stop: () => void
  started: number
}

const store = globalThis as unknown as { __reasonRuns?: Map<string, RunRecord> }
const runs = (store.__reasonRuns ??= new Map<string, RunRecord>())

const MAX_DATASETS = 2
const MAX_TECHNIQUES = 4
const MAX_LIMIT = 4
const MAX_EPISODES = 32

export type RunRequest = {
  datasets: { id: string; limit: number }[]
  techniques: TechniqueSelection[]
  seed: number
  budget: Partial<Budget>
  curriculum: boolean
  model: "demo" | "ollama" | "vllm"
  modelName?: string
}

export function remoteAvailability() {
  return {
    demo: true,
    ollama: Boolean(process.env.OLLAMA_BASE_URL),
    vllm: Boolean(process.env.VLLM_BASE_URL),
  }
}

export function parseRunRequest(body: unknown): RunRequest {
  if (!body || typeof body !== "object" || Array.isArray(body)) throw new Error("Expected a configuration object.")
  const record = body as Record<string, unknown>
  if ("baseUrl" in record || "url" in record || "apiKey" in record) {
    throw new Error("Model endpoints are configured on the server.")
  }
  const datasets = Array.isArray(record.datasets) ? record.datasets : []
  const techniques = Array.isArray(record.techniques) ? record.techniques : []
  if (datasets.length < 1 || datasets.length > MAX_DATASETS) throw new Error("Choose one or two datasets.")
  if (techniques.length < 1 || techniques.length > MAX_TECHNIQUES) throw new Error("Choose one to four techniques.")
  const datasetIds = new Set(DATASET_CATALOG.map((item) => item.id))
  const techniqueIds = new Map(TECHNIQUE_CATALOG.map((item) => [item.id, item]))
  const parsedDatasets = datasets.map((item) => {
    if (!item || typeof item !== "object") throw new Error("Invalid dataset.")
    const id = String((item as { id?: unknown }).id ?? "")
    if (!datasetIds.has(id)) throw new Error("Unknown dataset.")
    const limit = clamp(Number((item as { limit?: unknown }).limit ?? 4), 1, MAX_LIMIT)
    return { id, limit }
  })
  const parsedTechniques: TechniqueSelection[] = techniques.map((item) => {
    if (!item || typeof item !== "object") throw new Error("Invalid technique.")
    const id = String((item as { id?: unknown }).id ?? "")
    const meta = techniqueIds.get(id)
    if (!meta) throw new Error("Unknown technique.")
    const raw = (item as { params?: unknown }).params
    const params: Record<string, string | number | boolean> = {}
    if (raw && typeof raw === "object" && !Array.isArray(raw)) {
      for (const field of meta.params) {
        const value = (raw as Record<string, unknown>)[field.key]
        if (field.kind === "select" && typeof value === "string" && field.options?.includes(value)) params[field.key] = value
        if (field.kind === "number" && typeof value === "number" && Number.isFinite(value)) {
          params[field.key] = clamp(value, field.min ?? 0, field.max ?? 100)
        }
      }
    }
    return { id, params }
  })
  const episodes = parsedDatasets.reduce((sum, dataset) => sum + dataset.limit, 0) * parsedTechniques.length
  if (episodes > MAX_EPISODES) throw new Error("That selection is above 32 episodes. Lower the sample or turn a technique off.")
  const model = record.model === "ollama" || record.model === "vllm" ? record.model : "demo"
  const availability = remoteAvailability()
  if (model === "ollama" && !availability.ollama) throw new Error("Ollama is not configured. The sample solver is available.")
  if (model === "vllm" && !availability.vllm) throw new Error("vLLM is not configured. The sample solver is available.")
  const modelName = typeof record.modelName === "string" && /^[A-Za-z0-9_.:/-]{1,80}$/.test(record.modelName) ? record.modelName : undefined
  const seed = clamp(Number(record.seed ?? 7), 1, 99999)
  const budgetInput = record.budget && typeof record.budget === "object" ? (record.budget as Record<string, unknown>) : {}
  const budget: Partial<Budget> = {
    maxLlmCalls: clamp(Number(budgetInput.maxLlmCalls ?? DEFAULT_BUDGET.maxLlmCalls), 1, 24),
    maxToolCalls: clamp(Number(budgetInput.maxToolCalls ?? DEFAULT_BUDGET.maxToolCalls), 1, 12),
    maxIterations: clamp(Number(budgetInput.maxIterations ?? DEFAULT_BUDGET.maxIterations), 1, 24),
    maxTotalTokens: clamp(Number(budgetInput.maxTotalTokens ?? DEFAULT_BUDGET.maxTotalTokens), 200, 20000),
    maxOutputTokens: clamp(Number(budgetInput.maxOutputTokens ?? DEFAULT_BUDGET.maxOutputTokens), 100, 4000),
    maxSeconds: 25,
  }
  return {
    datasets: parsedDatasets,
    techniques: parsedTechniques,
    seed,
    budget,
    curriculum: record.curriculum === true,
    model,
    modelName,
  }
}

function clamp(value: number, min: number, max: number) {
  if (!Number.isFinite(value)) return min
  return Math.min(max, Math.max(min, Math.round(value)))
}

function modelFor(request: RunRequest) {
  if (request.model === "ollama") {
    return new OllamaModel(process.env.OLLAMA_BASE_URL!, request.modelName || process.env.OLLAMA_MODEL || "llama3.1:8b")
  }
  if (request.model === "vllm") {
    return new VllmModel(
      process.env.VLLM_BASE_URL!,
      request.modelName || process.env.VLLM_MODEL || "Qwen/Qwen2.5-7B-Instruct",
      process.env.VLLM_API_KEY,
    )
  }
  return new DemoModel()
}

export function startRun(request: RunRequest) {
  prune()
  if ([...runs.values()].filter((run) => run.status === "running").length >= 2) {
    throw new Error("Two runs are already in progress.")
  }
  const id = randomUUID()
  let stopped = false
  const record: RunRecord = {
    id,
    status: "running",
    events: [],
    listeners: new Set(),
    stop: () => {
      stopped = true
    },
    started: Date.now(),
  }
  runs.set(id, record)
  const config: ExperimentConfig = {
    datasets: request.datasets,
    techniques: request.techniques,
    seed: request.seed,
    budget: request.budget,
    curriculum: request.curriculum,
    stepDelayMs: request.model === "demo" ? 180 : 0,
  }
  void (async () => {
    try {
      for await (const event of runExperiment(config, modelFor(request), () => stopped)) {
        publish(record, event)
        if (event.type === "error") record.status = "error"
        if (event.type === "done") record.status = "done"
      }
      if (record.status === "running") record.status = "done"
    } catch {
      record.status = "error"
      publish(record, { type: "error", message: "The run failed before it could finish." })
    }
  })()
  return id
}

function publish(record: RunRecord, event: PublicRunEvent) {
  record.events.push(event)
  for (const listener of record.listeners) listener(event)
}

export function getRun(id: string) {
  return runs.get(id) ?? null
}

function prune() {
  const cutoff = Date.now() - 15 * 60 * 1000
  for (const [id, run] of runs) {
    if (run.started < cutoff && run.status !== "running") runs.delete(id)
  }
}
