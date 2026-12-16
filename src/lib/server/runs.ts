import { randomUUID } from "node:crypto"
import { connection } from "next/server"
import { DEFAULT_BUDGET, type Budget } from "../engine/core"
import { DATASET_CATALOG, OPENAI_MODELS, TECHNIQUE_CATALOG } from "../engine/catalog"
import { HuggingFaceModel, OpenAIModel, VllmModel, isHuggingFaceModelId, isOpenAIModelId } from "../engine/demo-model"
import { runExperiment, type ExperimentConfig, type RunEvent, type TechniqueSelection } from "../engine/experiment"
import { discoverVllmModels, isServedModelId } from "./vllm"

export type PublicRunEvent = RunEvent

type RunRecord = {
  id: string
  owner: string
  status: "running" | "done" | "error"
  events: PublicRunEvent[]
  listeners: Set<(event: PublicRunEvent) => void>
  stop: () => void
  started: number
}

const store = globalThis as unknown as {
  __reasonRuns?: Map<string, RunRecord>
  __reasonStarts?: { owner: string; at: number }[]
  __reasonTokens?: Map<string, string>
  __reasonOpenAITokens?: Map<string, string>
}
const runs = (store.__reasonRuns ??= new Map<string, RunRecord>())
const starts = (store.__reasonStarts ??= [])
const viewerTokens = (store.__reasonTokens ??= new Map<string, string>())
const openaiTokens = (store.__reasonOpenAITokens ??= new Map<string, string>())

const MAX_STARTS_PER_HOUR = 30
const MAX_STARTS_PER_DAY = 100

const MAX_DATASETS = DATASET_CATALOG.length
const MAX_TECHNIQUES = TECHNIQUE_CATALOG.length
const MAX_LIMIT = 4
const MAX_EPISODES = MAX_DATASETS * MAX_TECHNIQUES * MAX_LIMIT

export type RunRequest = {
  datasets: { id: string; limit: number }[]
  techniques: TechniqueSelection[]
  seed: number
  budget: Partial<Budget>
  curriculum: boolean
  model: "huggingface" | "openai" | "vllm"
  huggingfaceModel?: string
  openaiModel?: string
  vllmModel?: string
}

export const LOCAL_VLLM_URL = "http://127.0.0.1:8000/v1"

export async function localVllmStatus() {
  await connection()
  const models = await discoverVllmModels()
  return { up: models.length > 0, model: models[0]?.id ?? null, models: models.map((item) => item.id) }
}

export function parseRunRequest(body: unknown): RunRequest {
  if (!body || typeof body !== "object" || Array.isArray(body)) throw new Error("Expected a configuration object.")
  const record = body as Record<string, unknown>
  if ("baseUrl" in record || "url" in record || "apiKey" in record || "modelName" in record || "host" in record || "token" in record || "hfToken" in record || "openaiKey" in record) {
    throw new Error("The model endpoint and token stay on the server.")
  }
  const datasets = Array.isArray(record.datasets) ? record.datasets : []
  const techniques = Array.isArray(record.techniques) ? record.techniques : []
  if (datasets.length < 1 || datasets.length > MAX_DATASETS) throw new Error("Choose at least one dataset.")
  if (techniques.length < 1 || techniques.length > MAX_TECHNIQUES) throw new Error("Choose at least one technique.")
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
  if (episodes > MAX_EPISODES) throw new Error(`That selection is above ${MAX_EPISODES} episodes. Lower the sample or turn a technique off.`)
  if (record.model !== "huggingface" && record.model !== "openai" && record.model !== "vllm") {
    throw new Error("Choose Hugging Face, OpenAI, or local vLLM.")
  }
  const model = record.model
  const huggingfaceModel = typeof record.huggingfaceModel === "string" ? record.huggingfaceModel.trim() : ""
  const openaiModel = typeof record.openaiModel === "string" ? record.openaiModel.trim() : ""
  const vllmModel = typeof record.vllmModel === "string" ? record.vllmModel.trim() : ""
  const openaiIds = new Set(OPENAI_MODELS.map((item) => item.id))
  if (model === "huggingface" && !isHuggingFaceModelId(huggingfaceModel)) {
    throw new Error("Choose a Hugging Face model id such as Qwen/Qwen2.5-7B-Instruct.")
  }
  if (model === "openai" && (!isOpenAIModelId(openaiModel) || !openaiIds.has(openaiModel))) {
    throw new Error("Choose an OpenAI model such as gpt-6-luna.")
  }
  if (model === "vllm" && vllmModel && !isServedModelId(vllmModel)) {
    throw new Error("Choose a model the vLLM server is serving.")
  }
  const seed = clamp(Number(record.seed ?? 7), 1, 99999)
  const budgetInput = record.budget && typeof record.budget === "object" ? (record.budget as Record<string, unknown>) : {}
  const budget: Partial<Budget> = {
    maxLlmCalls: clamp(Number(budgetInput.maxLlmCalls ?? DEFAULT_BUDGET.maxLlmCalls), 1, 24),
    maxToolCalls: clamp(Number(budgetInput.maxToolCalls ?? DEFAULT_BUDGET.maxToolCalls), 1, 12),
    maxIterations: clamp(Number(budgetInput.maxIterations ?? DEFAULT_BUDGET.maxIterations), 1, 24),
    maxTotalTokens: clamp(Number(budgetInput.maxTotalTokens ?? DEFAULT_BUDGET.maxTotalTokens), 200, 20000),
    maxOutputTokens: clamp(Number(budgetInput.maxOutputTokens ?? DEFAULT_BUDGET.maxOutputTokens), 100, 4000),
    maxSeconds: 300,
  }
  return {
    datasets: parsedDatasets,
    techniques: parsedTechniques,
    seed,
    budget,
    curriculum: record.curriculum === true,
    model,
    huggingfaceModel: model === "huggingface" ? huggingfaceModel : undefined,
    openaiModel: model === "openai" ? openaiModel : undefined,
    vllmModel: model === "vllm" && vllmModel ? vllmModel : undefined,
  }
}

function clamp(value: number, min: number, max: number) {
  if (!Number.isFinite(value)) return min
  return Math.min(max, Math.max(min, Math.round(value)))
}

export function rememberHuggingFaceToken(owner: string, token: string) {
  if (token) viewerTokens.set(owner, token)
  else viewerTokens.delete(owner)
}

export function rememberOpenAIToken(owner: string, token: string) {
  if (token) openaiTokens.set(owner, token)
  else openaiTokens.delete(owner)
}

export async function huggingFaceAccess(owner: string): Promise<{ ready: boolean; source: "settings" | "app" | "none" }> {
  await connection()
  if (viewerTokens.has(owner)) return { ready: true, source: "settings" }
  if (process.env.HF_TOKEN) return { ready: true, source: "app" }
  return { ready: false, source: "none" }
}

export async function openAIAccess(owner: string): Promise<{ ready: boolean; source: "settings" | "app" | "none" }> {
  await connection()
  if (openaiTokens.has(owner)) return { ready: true, source: "settings" }
  if (process.env.OPENAI_API_KEY) return { ready: true, source: "app" }
  return { ready: false, source: "none" }
}

export async function startRun(request: RunRequest, owner: string) {
  await connection()
  const huggingFaceToken = viewerTokens.get(owner) || process.env.HF_TOKEN || ""
  const openAIToken = openaiTokens.get(owner) || process.env.OPENAI_API_KEY || ""
  const served = request.model === "vllm" ? await discoverVllmModels() : []
  const servedModel = request.vllmModel
    ? served.find((item) => item.id === request.vllmModel)
    : served.length === 1
      ? served[0]
      : undefined
  if (request.model === "vllm" && served.length === 0) {
    throw new Error("Local vLLM is not running. Select models in models.txt and run npm run startup.")
  }
  if (request.model === "vllm" && !servedModel) {
    throw new Error("Choose one of the models vLLM is serving.")
  }
  if (request.model === "huggingface" && !huggingFaceToken) {
    throw new Error("Hugging Face is not configured. Save a token under API key, or set HF_TOKEN for the app.")
  }
  if (request.model === "huggingface" && !request.huggingfaceModel) {
    throw new Error("Choose a Hugging Face model id such as Qwen/Qwen2.5-7B-Instruct.")
  }
  if (request.model === "openai" && !openAIToken) {
    throw new Error("OpenAI is not configured. Save a key under OpenAI API key, or set OPENAI_API_KEY for the app.")
  }
  if (request.model === "openai" && !request.openaiModel) {
    throw new Error("Choose an OpenAI model such as gpt-6-luna.")
  }
  prune()
  const running = [...runs.values()].filter((run) => run.owner === owner && run.status === "running").length
  if (running >= 2) {
    throw new Error("Two runs are already in progress.")
  }
  if (request.model === "huggingface" || request.model === "openai") reserveStart(owner)
  const id = randomUUID()
  let stopped = false
  const record: RunRecord = {
    id,
    owner,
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
    stepDelayMs: 0,
  }
  void (async () => {
    try {
      const languageModel =
        request.model === "vllm"
          ? new VllmModel(servedModel!.baseUrl, servedModel!.id, fetch, process.env.VLLM_API_KEY)
          : request.model === "openai"
            ? new OpenAIModel(request.openaiModel!, openAIToken)
            : new HuggingFaceModel(request.huggingfaceModel!, huggingFaceToken)
      for await (const event of runExperiment(config, languageModel, () => stopped)) {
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

export function getRun(id: string, owner: string) {
  const run = runs.get(id)
  if (!run || run.owner !== owner) return null
  return run
}

function reserveStart(owner: string) {
  const now = Date.now()
  const day = 24 * 60 * 60 * 1000
  for (let index = starts.length - 1; index >= 0; index -= 1) {
    if (now - starts[index].at >= day) starts.splice(index, 1)
  }
  const mine = starts.filter((mark) => mark.owner === owner)
  const hour = mine.filter((mark) => now - mark.at < 60 * 60 * 1000).length
  if (hour >= MAX_STARTS_PER_HOUR) throw new Error("Too many comparisons this hour. Wait and try again.")
  if (mine.length >= MAX_STARTS_PER_DAY) throw new Error("Too many comparisons today. Wait and try again.")
  starts.push({ owner, at: now })
}

function prune() {
  const cutoff = Date.now() - 15 * 60 * 1000
  for (const [id, run] of runs) {
    if (run.started < cutoff && run.status !== "running") runs.delete(id)
  }
}
