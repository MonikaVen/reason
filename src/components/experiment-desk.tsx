"use client"

import { useEffect, useMemo, useRef, useState, type ReactNode } from "react"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Label } from "@/components/ui/label"
import { Slider } from "@/components/ui/slider"
import { Switch } from "@/components/ui/switch"
import { DATASET_CATALOG, HUGGINGFACE_MODELS, OPENAI_MODELS, PRESETS, TECHNIQUE_CATALOG, type TechniqueMeta } from "@/lib/engine/catalog"
import type { EpisodeRow, StepView, SummaryRow, Tick } from "@/lib/engine/experiment"
import { accuracyPoints, layoutAccuracyPlot, type AccuracyPoint } from "@/lib/engine/plots"
import { appendExperimentRun, experimentDocument, newExperimentId, type ExperimentRecord } from "@/lib/engine/experiment-log"
import { emptyTrace, type TraceDraft } from "@/lib/engine/trace"
import { trainPolicy, type TrainerResult, type TrainRow } from "@/lib/engine/trainer"

type Live = {
  index: number
  dataset: string
  technique: string
  taskId: string
  prompt: string
  steps: StepView[]
  grade?: { correct: boolean | null; answer: string | null; reference: string; status: string }
}
type Skipped = { dataset: string; technique: string; reason: string }
type TokenSource = "settings" | "app" | "none"
type Solver = "huggingface" | "openai" | "vllm"
type Availability = {
  huggingface: boolean
  openai: boolean
  vllm: boolean
  servedModel: string | null
  servedModels: string[]
  tokenSource: TokenSource
  openaiSource: TokenSource
}
type Mark = "up" | "down"
type RunEvent =
  | { type: "started"; planned: number; skipped: Skipped[]; at?: string }
  | { type: "episode_started"; index: number; dataset: string; technique: string; taskId: string; prompt: string; at?: string }
  | { type: "step"; index: number; step: StepView }
  | { type: "tick"; ticks: Tick[] }
  | { type: "episode"; row: EpisodeRow }
  | { type: "summary"; rows: SummaryRow[] }
  | { type: "done"; heldBack: number; at?: string }
  | { type: "error"; message: string }

const defaultParams = Object.fromEntries(
  TECHNIQUE_CATALOG.map((technique) => [
    technique.id,
    Object.fromEntries(technique.params.map((field) => [field.key, field.default])),
  ]),
)

function readAvailability(models: Partial<Availability>): Availability {
  return {
    huggingface: Boolean(models.huggingface),
    openai: Boolean(models.openai),
    vllm: Boolean(models.vllm),
    servedModel: models.servedModel ?? null,
    servedModels: Array.isArray(models.servedModels)
      ? models.servedModels.filter((id): id is string => typeof id === "string" && id.length > 0)
      : models.servedModel
        ? [models.servedModel]
        : [],
    tokenSource: models.tokenSource ?? "none",
    openaiSource: models.openaiSource ?? "none",
  }
}

function solverReady(model: Solver, available: Availability) {
  if (model === "huggingface") return available.huggingface
  if (model === "openai") return available.openai
  return available.vllm
}

function keepSolver(current: Solver, available: Availability): Solver {
  if (solverReady(current, available)) return current
  if (available.huggingface) return "huggingface"
  if (available.openai) return "openai"
  if (available.vllm) return "vllm"
  return "huggingface"
}

export function ExperimentDesk() {
  const [datasets, setDatasets] = useState<string[]>(["words"])
  const [techniques, setTechniques] = useState<string[]>(["direct", "chain_of_thought", "self_consistency", "reflexion"])
  const [params, setParams] = useState(defaultParams)
  const [limit, setLimit] = useState(4)
  const [seed, setSeed] = useState(7)
  const [calls, setCalls] = useState(16)
  const [tokenWeight, setTokenWeight] = useState(0.5)
  const [curriculum, setCurriculum] = useState(false)
  const [model, setModel] = useState<Solver>("huggingface")
  const [hfModel, setHfModel] = useState("meta-llama/Llama-3.1-8B-Instruct")
  const [openaiModel, setOpenaiModel] = useState(OPENAI_MODELS[0].id)
  const [available, setAvailable] = useState<Availability>({ huggingface: false, openai: false, vllm: false, servedModel: null, servedModels: [], tokenSource: "none", openaiSource: "none" })
  const [vllmModel, setVllmModel] = useState("")
  const [tokenDraft, setTokenDraft] = useState("")
  const [tokenNote, setTokenNote] = useState<string | null>(null)
  const [openaiDraft, setOpenaiDraft] = useState("")
  const [openaiNote, setOpenaiNote] = useState<string | null>(null)
  const [episodes, setEpisodes] = useState<EpisodeRow[]>([])
  const [marks, setMarks] = useState<Record<number, Mark>>({})
  const [experiments, setExperiments] = useState<ExperimentRecord[]>([])
  const [experimentId, setExperimentId] = useState("")
  const [trace, setTrace] = useState<TraceDraft>({ model: "", startedAt: "", finishedAt: null, episodes: [] })
  const [phase, setPhase] = useState<"idle" | "running" | "done" | "error">("idle")
  const [planned, setPlanned] = useState(0)
  const [doneCount, setDoneCount] = useState(0)
  const [skipped, setSkipped] = useState<Skipped[]>([])
  const [heldBack, setHeldBack] = useState(0)
  const [live, setLive] = useState<Live | null>(null)
  const [summary, setSummary] = useState<SummaryRow[]>([])
  const [ticks, setTicks] = useState<Tick[]>([])
  const [error, setError] = useState<string | null>(null)
  const source = useRef<EventSource | null>(null)
  const runId = useRef<string | null>(null)
  const summaryRef = useRef<SummaryRow[]>([])
  const modelRef = useRef("")
  const savedRun = useRef(false)
  const traceRef = useRef<TraceDraft>({ model: "", startedAt: "", finishedAt: null, episodes: [] })
  const experimentIdRef = useRef("")
  const endRef = useRef<HTMLDivElement | null>(null)

  useEffect(() => {
    let cancelled = false
    async function loadCatalog() {
      try {
        const response = await fetch("/api/catalog")
        const body = (await response.json()) as { models: Partial<Availability> }
        if (cancelled) return
        const next = readAvailability(body.models)
        setAvailable(next)
        setModel((current) => keepSolver(current, next))
      } catch {
        if (!cancelled) setAvailable(readAvailability({}))
      }
    }
    void loadCatalog()
    const timer = window.setInterval(() => void loadCatalog(), 4000)
    return () => {
      cancelled = true
      window.clearInterval(timer)
      source.current?.close()
    }
  }, [])

  useEffect(() => {
    endRef.current?.scrollIntoView({ block: "nearest" })
  }, [live?.steps.length, live?.grade?.status])

  useEffect(() => {
    setExperimentId((current) => current || newExperimentId())
  }, [])

  useEffect(() => {
    if (!experimentId) return
    experimentIdRef.current = experimentId
    setExperiments((current) => (current.some((item) => item.id === experimentId) ? current : [...current, { id: experimentId, runs: [] }]))
  }, [experimentId])

  const running = phase === "running"
  useEffect(() => {
    if (running) return
    setVllmModel((current) => (available.servedModels.includes(current) ? current : (available.servedModels[0] ?? "")))
  }, [available.servedModels, running])
  const activeRuns = experiments.find((item) => item.id === experimentId)?.runs ?? []
  const points = useMemo(() => {
    const saved = activeRuns.map((run) => ({ model: run.model, rows: run.summary }))
    const liveRun = phase === "running" && summary.length > 0 ? [{ model: modelRef.current, rows: summary }] : []
    return accuracyPoints([...saved, ...liveRun])
  }, [activeRuns, phase, summary])
  const trainRows = gradedTrainRows(activeRuns, trace, phase)
  const trained = trainPolicy(trainRows, { lambda: tokenWeight, seed })
  const markedCorrect = episodes.filter((row) => marks[row.index] === "up").length
  const markedIncorrect = episodes.filter((row) => marks[row.index] === "down").length

  function solverLabel() {
    if (model === "openai") return OPENAI_MODELS.find((item) => item.id === openaiModel)?.label ?? openaiModel
    if (model === "vllm") return vllmModel || available.servedModels[0] || "Local vLLM"
    return HUGGINGFACE_MODELS.find((item) => item.id === hfModel)?.label ?? hfModel
  }

  function writeTrace(update: (current: TraceDraft) => TraceDraft) {
    const next = update(traceRef.current)
    traceRef.current = next
    setTrace(next)
  }

  function commitComparison() {
    if (savedRun.current || summaryRef.current.length === 0) return
    savedRun.current = true
    const run = { model: modelRef.current, summary: summaryRef.current, trace: traceRef.current }
    const id = experimentIdRef.current
    setExperiments((current) => appendExperimentRun(current, id, run))
  }

  function clearView() {
    const blank: TraceDraft = { model: "", startedAt: "", finishedAt: null, episodes: [] }
    traceRef.current = blank
    setTrace(blank)
    setSummary([])
    setTicks([])
    setEpisodes([])
    setLive(null)
    setMarks({})
    setDoneCount(0)
    setPlanned(0)
    setSkipped([])
    setHeldBack(0)
    setError(null)
    setPhase("idle")
  }

  function openExperiment(id: string) {
    if (running || id === experimentId) return
    setExperimentId(id)
    const last = experiments.find((item) => item.id === id)?.runs.at(-1)
    if (!last) {
      clearView()
      return
    }
    traceRef.current = last.trace
    setTrace(last.trace)
    setSummary(last.summary)
    setTicks(ticksFor(last.trace))
    setEpisodes(rowsFor(last.trace))
    setLive(liveFor(last.trace))
    setMarks({})
    setDoneCount(last.trace.episodes.length)
    setPlanned(last.trace.episodes.length)
    setSkipped([])
    setHeldBack(0)
    setError(null)
    setPhase("done")
  }

  function startExperiment() {
    if (running) return
    const id = newExperimentId()
    setExperiments((current) => (current.some((item) => item.id === id) ? current : [...current, { id, runs: [] }]))
    setExperimentId(id)
    clearView()
  }

  function markAnswer(index: number, value: Mark) {
    setMarks((current) => {
      const next = { ...current }
      if (next[index] === value) delete next[index]
      else next[index] = value
      return next
    })
  }

  async function saveToken(provider: "huggingface" | "openai", next: string) {
    if (provider === "openai") setOpenaiNote(null)
    else setTokenNote(null)
    const response = await fetch("/api/token", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ provider, token: next }),
    })
    const body = (await response.json()) as { saved?: boolean; error?: string }
    const note = !response.ok ? (body.error ?? "The key was not saved.") : body.saved ? "Saved on the server. It is not shown again." : "Cleared the key saved in this desk."
    if (provider === "openai") {
      if (response.ok) setOpenaiDraft("")
      setOpenaiNote(note)
    } else {
      if (response.ok) setTokenDraft("")
      setTokenNote(note)
    }
    if (!response.ok) return
    const catalog = await fetch("/api/catalog")
    if (catalog.ok) {
      const payload = (await catalog.json()) as { models: Partial<Availability> }
      const nextAvailability = readAvailability(payload.models)
      setAvailable(nextAvailability)
      setModel((current) => keepSolver(current, nextAvailability))
    }
  }
  const episodeLabel = planned ? `${Math.min(doneCount + (running && live ? 1 : 0), planned)} / ${planned}` : "Not started"

  function applyPreset(id: string) {
    const preset = PRESETS.find((item) => item.id === id)
    if (!preset || running) return
    setDatasets([preset.dataset])
    setTechniques(preset.techniques)
  }

  function toggleDataset(id: string) {
    setDatasets((current) => (current.includes(id) ? current.filter((item) => item !== id) : [...current, id]))
  }

  function toggleTechnique(id: string) {
    setTechniques((current) => (current.includes(id) ? current.filter((item) => item !== id) : [...current, id]))
  }

  async function run() {
    setError(null)
    setSummary([])
    setTicks([])
    setLive(null)
    setSkipped([])
    setDoneCount(0)
    setHeldBack(0)
    setPlanned(0)
    setEpisodes([])
    setMarks({})
    savedRun.current = false
    summaryRef.current = []
    modelRef.current = solverLabel()
    const draft = emptyTrace(modelRef.current)
    traceRef.current = draft
    setTrace(draft)
    setPhase("running")
    const response = await fetch("/api/experiments", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        datasets: datasets.map((id) => ({ id, limit })),
        techniques: techniques.map((id) => ({ id, params: params[id] })),
        seed,
        curriculum,
        model,
        huggingfaceModel: model === "huggingface" ? hfModel : undefined,
        openaiModel: model === "openai" ? openaiModel : undefined,
        vllmModel: model === "vllm" ? vllmModel || available.servedModels[0] : undefined,
        budget: { maxLlmCalls: calls, maxIterations: calls },
      }),
    })
    const body = (await response.json()) as { id?: string; error?: string }
    if (!response.ok || !body.id) {
      setPhase("error")
      setError(body.error ?? "The run did not start.")
      return
    }
    runId.current = body.id
    const events = new EventSource(`/api/experiments/${body.id}/stream`)
    source.current = events
    events.onmessage = (message) => {
      const event = JSON.parse(message.data) as RunEvent
      if (event.type === "started") {
        setPlanned(event.planned)
        setSkipped(event.skipped)
        if (event.at) writeTrace((current) => ({ ...current, startedAt: event.at ?? current.startedAt }))
      } else if (event.type === "episode_started") {
        setLive({ ...event, steps: [] })
        writeTrace((current) => ({
          ...current,
          episodes: [
            ...current.episodes.filter((episode) => episode.index !== event.index),
            {
              index: event.index,
              dataset: event.dataset,
              technique: event.technique,
              taskId: event.taskId,
              prompt: event.prompt,
              startedAt: event.at ?? new Date().toISOString(),
              finishedAt: null,
              elapsedSeconds: 0,
              inputTokens: 0,
              outputTokens: 0,
              answer: null,
              correct: null,
              status: null,
              steps: [],
            },
          ],
        }))
      } else if (event.type === "step") {
        setLive((current) => (current && current.index === event.index ? { ...current, steps: [...current.steps, event.step] } : current))
        writeTrace((current) => ({
          ...current,
          episodes: current.episodes.map((episode) =>
            episode.index === event.index ? { ...episode, steps: [...episode.steps, event.step] } : episode,
          ),
        }))
      } else if (event.type === "tick") {
        setTicks(event.ticks)
      } else if (event.type === "episode") {
        setEpisodes((current) => [...current.filter((row) => row.index !== event.row.index), event.row])
        writeTrace((current) => ({
          ...current,
          episodes: current.episodes.map((episode) =>
            episode.index === event.row.index
              ? {
                  ...episode,
                  finishedAt: new Date().toISOString(),
                  elapsedSeconds: event.row.elapsedSeconds,
                  inputTokens: event.row.inputTokens,
                  outputTokens: event.row.outputTokens,
                  answer: event.row.answer,
                  correct: event.row.correct,
                  status: event.row.status,
                }
              : episode,
          ),
        }))
        setDoneCount((count) => count + 1)
        setLive((current) =>
          current && current.index === event.row.index
            ? {
                ...current,
                grade: {
                  correct: event.row.correct,
                  answer: event.row.answer,
                  reference: event.row.reference,
                  status: event.row.status,
                },
              }
            : current,
        )
      } else if (event.type === "summary") {
        summaryRef.current = event.rows
        setSummary(event.rows)
      } else if (event.type === "done") {
        setHeldBack(event.heldBack)
        writeTrace((current) => ({ ...current, finishedAt: event.at ?? new Date().toISOString() }))
        commitComparison()
        setPhase("done")
        source.current = null
        events.close()
      } else if (event.type === "error") {
        setError(event.message)
        writeTrace((current) => ({ ...current, finishedAt: current.finishedAt ?? new Date().toISOString() }))
        commitComparison()
        setPhase("error")
        source.current = null
        events.close()
      }
    }
    events.onerror = () => {
      if (source.current === events) {
        setPhase((current) => (current === "running" ? "error" : current))
        setError((current) => current ?? "The stream closed before the run finished.")
        events.close()
      }
    }
  }

  async function cancel() {
    if (!runId.current) return
    await fetch(`/api/experiments/${runId.current}/cancel`, { method: "POST" })
    source.current?.close()
    setPhase("done")
  }

  return (
    <main className="mx-auto flex min-h-full max-w-[1400px] flex-col gap-4 px-4 py-5 md:px-6">
      <header className="flex flex-wrap items-end justify-between gap-3 border-b border-border pb-4">
        <div>
          <p className="font-mono text-[11px] tracking-[0.22em] text-[#8a5a32] uppercase">Experiment desk</p>
          <h1 className="font-[family-name:var(--font-fraunces)] text-4xl leading-none text-[#1e3f5a]">REASON-CTRL</h1>
          <p className="mt-2 max-w-2xl text-sm text-muted-foreground">
            Same questions, different procedures. The transcript grows with every model call, tool result, and search decision. Accuracy and token charts redraw when an episode is graded.
          </p>
        </div>
        <div className="text-right">
          <p className="font-mono text-xs text-muted-foreground">Episode</p>
          <p className="font-[family-name:var(--font-fraunces)] text-3xl text-[#c45c26]">{episodeLabel}</p>
        </div>
      </header>

      <p className="rounded-md border border-[#e2c7a4] bg-[#f8ecdc] px-3 py-2 text-sm text-[#5c4030]">
        {model === "vllm"
          ? `Local vLLM model ${vllmModel || available.servedModels[0] || "not detected"}. The desk reads the models the server is serving. Scores are that model’s answers on the bundled tasks. The grading reference is withheld from the solver and shown here only after the episode.`
          : model === "openai"
            ? `OpenAI model ${openaiModel}. Scores are that model’s answers on the bundled tasks. The grading reference is withheld from the solver and shown here only after the episode.`
            : `Hugging Face model ${hfModel}. Scores are that model’s answers on the bundled tasks. The grading reference is withheld from the solver and shown here only after the episode.`}
      </p>

      <div className="grid items-start gap-4 lg:grid-cols-[320px_minmax(0,1fr)_300px]">
        <section className="flex max-h-none flex-col gap-4 overflow-y-auto rounded-lg border border-border bg-card p-4 lg:sticky lg:top-4 lg:max-h-[calc(100dvh-2rem)]">
          <div>
            <h2 className="font-medium">Presets</h2>
            <div className="mt-2 flex flex-wrap gap-1.5">
              {PRESETS.map((preset) => (
                <Button key={preset.id} type="button" variant="outline" size="sm" disabled={running} onClick={() => applyPreset(preset.id)}>
                  {preset.label}
                </Button>
              ))}
            </div>
          </div>
          <div>
            <Label htmlFor="experiment">Experiment</Label>
            <div className="mt-2 flex flex-wrap items-center gap-2">
              <select
                id="experiment"
                className="min-w-0 flex-1 rounded-md border border-border bg-background px-2 py-1 font-mono text-xs"
                disabled={running || experiments.length === 0}
                value={experimentId}
                onChange={(event) => openExperiment(event.target.value)}
              >
                {experiments.map((item) => (
                  <option key={item.id} value={item.id}>
                    {item.id} · {item.runs.length} {item.runs.length === 1 ? "model" : "models"}
                  </option>
                ))}
              </select>
              <Button type="button" variant="outline" size="sm" disabled={running} onClick={startExperiment}>
                New experiment
              </Button>
            </div>
            <p className="mt-1 text-xs text-muted-foreground">Models run under this id share one accuracy graph. The trace for each experiment stays with that id.</p>
          </div>
          <div className="space-y-3">
            <div>
              <Label>Sample per dataset: {limit}</Label>
              <Slider min={1} max={4} value={[limit]} disabled={running} onValueChange={(value) => setLimit(sliderValue(value, 1))} />
            </div>
            <div>
              <Label>Call budget: {calls}</Label>
              <Slider min={2} max={24} value={[calls]} disabled={running} onValueChange={(value) => setCalls(sliderValue(value, 2))} />
            </div>
            <div className="flex items-center gap-2">
              <Label htmlFor="seed">Seed</Label>
              <Input id="seed" className="w-24" type="number" min={1} max={99999} value={seed} disabled={running} onChange={(event) => setSeed(Number(event.target.value))} />
            </div>
            <label className="flex items-center justify-between gap-3 text-sm">
              <span>Hold harder items until the easy ones clear 50%</span>
              <Switch checked={curriculum} disabled={running} onCheckedChange={(checked) => setCurriculum(checked)} />
            </label>
          </div>
          <div className="space-y-2">
            <Label>Solver</Label>
            <div className="flex flex-col gap-2 text-sm">
              <label className="flex items-start gap-2">
                <input type="radio" name="model" className="mt-1" checked={model === "huggingface"} disabled={!available.huggingface || running} onChange={() => setModel("huggingface")} />
                <span>
                  Hugging Face
                  <span className="block text-xs text-muted-foreground">
                    {available.tokenSource === "settings"
                      ? "Using the token saved in API key."
                      : available.tokenSource === "app"
                        ? "Using the token saved for this app."
                        : "Not configured. Save a token under API key."}
                  </span>
                </span>
              </label>
              {model === "huggingface" ? (
                <label className="ml-6 text-xs">
                  Model
                  <select
                    className="mt-1 block w-full rounded-md border border-border bg-background px-2 py-1"
                    disabled={running || !available.huggingface}
                    value={hfModel}
                    onChange={(event) => setHfModel(event.target.value)}
                  >
                    {HUGGINGFACE_MODELS.map((item) => (
                      <option key={item.id} value={item.id}>
                        {item.label}
                      </option>
                    ))}
                  </select>
                </label>
              ) : null}
              <div className="space-y-2 rounded-md border border-border px-3 py-2">
                <Label htmlFor="hf-token">Hugging Face token</Label>
                <p className="text-xs text-muted-foreground">
                  Hugging Face access token. It is sent once to this desk and kept on the server until restart. It is not shown again. A token that should stay is{" "}
                  <a className="underline" href="https://cursor.com/dashboard/apps/security/secrets" target="_blank" rel="noreferrer">
                    HF_TOKEN in App Secrets
                  </a>
                  , created at{" "}
                  <a className="underline" href="https://huggingface.co/settings/tokens" target="_blank" rel="noreferrer">
                    Hugging Face
                  </a>
                  .
                </p>
                <Input
                  id="hf-token"
                  type="password"
                  autoComplete="off"
                  spellCheck={false}
                  placeholder="hf_..."
                  value={tokenDraft}
                  disabled={running}
                  onChange={(event) => setTokenDraft(event.target.value)}
                />
                <div className="flex gap-2">
                  <Button type="button" size="sm" disabled={running || tokenDraft.trim().length === 0} onClick={() => void saveToken("huggingface", tokenDraft.trim())}>
                    Save key
                  </Button>
                  <Button type="button" size="sm" variant="outline" disabled={running || available.tokenSource !== "settings"} onClick={() => void saveToken("huggingface", "")}>
                    Clear saved key
                  </Button>
                </div>
                {tokenNote ? <p className="text-xs text-muted-foreground">{tokenNote}</p> : null}
              </div>
              <label className="flex items-start gap-2">
                <input type="radio" name="model" className="mt-1" checked={model === "openai"} disabled={!available.openai || running} onChange={() => setModel("openai")} />
                <span>
                  OpenAI
                  <span className="block text-xs text-muted-foreground">
                    {available.openaiSource === "settings"
                      ? "Using the key saved below."
                      : available.openaiSource === "app"
                        ? "Using the key saved for this app."
                        : "Not configured. Save an OpenAI API key."}
                  </span>
                </span>
              </label>
              {model === "openai" ? (
                <label className="ml-6 text-xs">
                  Model
                  <select
                    className="mt-1 block w-full rounded-md border border-border bg-background px-2 py-1"
                    disabled={running || !available.openai}
                    value={openaiModel}
                    onChange={(event) => setOpenaiModel(event.target.value)}
                  >
                    {OPENAI_MODELS.map((item) => (
                      <option key={item.id} value={item.id}>
                        {item.label}
                      </option>
                    ))}
                  </select>
                </label>
              ) : null}
              <div className="space-y-2 rounded-md border border-border px-3 py-2">
                <Label htmlFor="openai-key">OpenAI API key</Label>
                <p className="text-xs text-muted-foreground">
                  Sent once to this desk and kept on the server until restart. It is not shown again. A key that should stay is{" "}
                  <a className="underline" href="https://cursor.com/dashboard/apps/security/secrets" target="_blank" rel="noreferrer">
                    OPENAI_API_KEY in App Secrets
                  </a>
                  , created at{" "}
                  <a className="underline" href="https://platform.openai.com/api-keys" target="_blank" rel="noreferrer">
                    OpenAI
                  </a>
                  .
                </p>
                <Input
                  id="openai-key"
                  type="password"
                  autoComplete="off"
                  spellCheck={false}
                  placeholder="sk-..."
                  value={openaiDraft}
                  disabled={running}
                  onChange={(event) => setOpenaiDraft(event.target.value)}
                />
                <div className="flex gap-2">
                  <Button type="button" size="sm" disabled={running || openaiDraft.trim().length === 0} onClick={() => void saveToken("openai", openaiDraft.trim())}>
                    Save key
                  </Button>
                  <Button type="button" size="sm" variant="outline" disabled={running || available.openaiSource !== "settings"} onClick={() => void saveToken("openai", "")}>
                    Clear saved key
                  </Button>
                </div>
                {openaiNote ? <p className="text-xs text-muted-foreground">{openaiNote}</p> : null}
              </div>
              <label className="flex items-start gap-2">
                <input type="radio" name="model" className="mt-1" checked={model === "vllm"} disabled={!available.vllm || running} onChange={() => setModel("vllm")} />
                <span>
                  Local vLLM
                  <span className="block text-xs text-muted-foreground">
                    {available.vllm
                      ? available.servedModels.length === 1
                        ? "One model detected on this machine."
                        : `${available.servedModels.length} models detected on this machine.`
                      : "Not running. List models in models.txt, then npm run startup. They load one at a time on this machine."}
                  </span>
                </span>
              </label>
              {model === "vllm" && available.servedModels.length > 0 ? (
                <label className="ml-6 text-xs">
                  Served model
                  <select
                    className="mt-1 block w-full rounded-md border border-border bg-background px-2 py-1"
                    disabled={running}
                    value={vllmModel || available.servedModels[0]}
                    onChange={(event) => setVllmModel(event.target.value)}
                  >
                    {available.servedModels.map((id) => (
                      <option key={id} value={id}>
                        {id}
                      </option>
                    ))}
                  </select>
                </label>
              ) : null}
            </div>
          </div>
          <div className="flex gap-2">
            <Button
              type="button"
              className="flex-1"
              disabled={running || datasets.length === 0 || techniques.length === 0 || !solverReady(model, available)}
              onClick={run}
            >
              {running ? "Running" : "Run comparison"}
            </Button>
            {running ? (
              <Button type="button" variant="outline" onClick={cancel}>
                Stop
              </Button>
            ) : null}
          </div>
          {error ? <p className="text-sm text-destructive">{error}</p> : null}
          {skipped.length > 0 ? (
            <ul className="space-y-1 text-xs text-muted-foreground">
              {skipped.map((item) => (
                <li key={`${item.dataset}-${item.technique}`}>
                  {item.technique} skipped on {item.dataset}: {item.reason}
                </li>
              ))}
            </ul>
          ) : null}
          {heldBack > 0 ? <p className="text-xs text-muted-foreground">{heldBack} harder items stayed locked.</p> : null}
          <div className="space-y-4">
            <fieldset className="space-y-2" disabled={running}>
              <legend className="text-sm font-medium">Datasets</legend>
              <label className="flex items-center gap-2 text-sm">
                <input
                  type="checkbox"
                  className="accent-[#1e3f5a]"
                  checked={datasets.length === DATASET_CATALOG.length}
                  onChange={() => setDatasets(datasets.length === DATASET_CATALOG.length ? [] : DATASET_CATALOG.map((dataset) => dataset.id))}
                />
                <span className="font-medium">All datasets</span>
              </label>
              {DATASET_CATALOG.map((dataset) => (
                <label key={dataset.id} className="flex items-start gap-2 text-sm">
                  <input
                    type="checkbox"
                    className="mt-1 accent-[#1e3f5a]"
                    checked={datasets.includes(dataset.id)}
                    onChange={() => toggleDataset(dataset.id)}
                  />
                  <span>
                    <span className="font-medium">{dataset.label}</span>
                    <span className="block text-xs text-muted-foreground">
                      {dataset.blurb} {dataset.count} items.
                    </span>
                  </span>
                </label>
              ))}
            </fieldset>
            <fieldset className="space-y-2" disabled={running}>
              <legend className="text-sm font-medium">Techniques</legend>
              <label className="flex items-center gap-2 text-sm">
                <input
                  type="checkbox"
                  className="accent-[#c45c26]"
                  checked={techniques.length === TECHNIQUE_CATALOG.length}
                  onChange={() => setTechniques(techniques.length === TECHNIQUE_CATALOG.length ? [] : TECHNIQUE_CATALOG.map((technique) => technique.id))}
                />
                <span className="font-medium">All techniques</span>
              </label>
              {TECHNIQUE_CATALOG.map((technique) => (
                <TechniqueRow
                  key={technique.id}
                  technique={technique}
                  checked={techniques.includes(technique.id)}
                  disabled={running}
                  params={params[technique.id] ?? {}}
                  onToggle={() => toggleTechnique(technique.id)}
                  onParam={(key, value) =>
                    setParams((current) => ({ ...current, [technique.id]: { ...current[technique.id], [key]: value } }))
                  }
                />
              ))}
            </fieldset>
          </div>
        </section>

        <section className="flex min-h-[420px] flex-col overflow-hidden rounded-lg border border-border bg-card p-4 lg:sticky lg:top-4 lg:max-h-[calc(100dvh-2rem)]">
          <div className="mb-3 flex items-baseline justify-between gap-2">
            <h2 className="font-[family-name:var(--font-fraunces)] text-2xl">Trace</h2>
            {live ? (
              <p className="font-mono text-xs text-muted-foreground">
                {live.technique} · {live.dataset}
              </p>
            ) : null}
          </div>
          {!live ? (
            <p className="text-sm text-muted-foreground">
              Pick a preset and run. Each thought, calculator result, archive lookup, judge score, and search expansion lands here before the next one starts.
            </p>
          ) : (
            <div className="min-h-0 flex-1 space-y-3 overflow-y-auto">
              <p className="text-sm leading-relaxed">{live.prompt}</p>
              <ol className="space-y-2 border-l border-[#e2c7a4] pl-3">
                {live.steps.map((step) => (
                  <li key={step.id} className="trace-step">
                    <p className="font-mono text-[11px] tracking-wide text-[#8a5a32] uppercase">{step.title}</p>
                    <p className={`text-sm whitespace-pre-wrap ${step.kind === "prune" ? "text-muted-foreground line-through" : ""}`}>{step.body}</p>
                  </li>
                ))}
              </ol>
              {live.grade ? (
                <GradeStamp grade={live.grade} mark={marks[live.index] ?? null} onMark={(value) => markAnswer(live.index, value)} />
              ) : running ? (
                <p className="font-mono text-xs text-[#c45c26]">Waiting for the next step…</p>
              ) : null}
              <div ref={endRef} />
            </div>
          )}
          {episodes.length > 0 ? (
            <div className="mt-4 space-y-2 border-t border-border pt-3">
              <div className="flex items-baseline justify-between gap-2">
                <h3 className="text-sm font-medium">Your labels</h3>
                <p className="text-xs text-muted-foreground">
                  {markedCorrect} correct, {markedIncorrect} incorrect
                </p>
              </div>
              <ul className="max-h-48 space-y-2 overflow-y-auto">
                {episodes.map((row) => (
                  <li key={row.index} className="rounded-md bg-[#f8ecdc] px-3 py-2 text-sm">
                    <p className="font-medium">
                      {row.techniqueLabel} · {row.taskId}
                    </p>
                    <p>Answer: {row.answer ?? "—"}</p>
                    <p className="text-xs text-muted-foreground">Automatic grade: {row.correct ? "correct" : row.correct === false ? "incorrect" : "ungraded"}</p>
                    <AnswerThumbs mark={marks[row.index] ?? null} onMark={(value) => markAnswer(row.index, value)} />
                  </li>
                ))}
              </ul>
            </div>
          ) : null}
        </section>

        <div className="flex flex-col gap-4 lg:sticky lg:top-4 lg:max-h-[calc(100dvh-2rem)] lg:overflow-y-auto">
          <Plots
            summary={summary}
            ticks={ticks}
            points={points}
            experimentId={experimentId}
            traceReady={activeRuns.some((run) => run.trace.episodes.length > 0) || trace.episodes.length > 0}
            onExportTrace={() => {
              const saved = experiments.find((item) => item.id === experimentId)?.runs ?? []
              const runs = phase === "running" && trace.episodes.length > 0 ? [...saved, { model: modelRef.current || trace.model, summary, trace }] : saved
              downloadFile(`reason-ctrl-${experimentId || "experiment"}.json`, JSON.stringify(experimentDocument({ id: experimentId, runs }), null, 2), "application/json")
            }}
            onClearModels={() => setExperiments((current) => current.map((item) => (item.id === experimentId ? { ...item, runs: [] } : item)))}
          />
          <PolicyTrainer tokenWeight={tokenWeight} onTokenWeight={setTokenWeight} result={trained} disabled={running} />
        </div>
      </div>
    </main>
  )
}

function TechniqueRow({
  technique,
  checked,
  disabled,
  params,
  onToggle,
  onParam,
}: {
  technique: TechniqueMeta
  checked: boolean
  disabled: boolean
  params: Record<string, string | number>
  onToggle: () => void
  onParam: (key: string, value: string | number) => void
}) {
  return (
    <div className="rounded-md border border-transparent px-1 py-1 has-checked:border-border has-checked:bg-[#f8ecdc]">
      <label className="flex items-start gap-2 text-sm">
        <input type="checkbox" className="mt-1 accent-[#c45c26]" checked={checked} disabled={disabled} onChange={onToggle} />
        <span>
          <span className="font-medium">{technique.label}</span>
          <span className="block text-xs text-muted-foreground">{technique.blurb}</span>
        </span>
      </label>
      <p className="mt-1 ml-6 flex flex-wrap gap-x-2 text-xs">
        {technique.papers.map((paper) => (
          <a key={paper.href} className="underline" href={paper.href} target="_blank" rel="noreferrer">
            {paper.citation}
          </a>
        ))}
      </p>
      {checked && technique.params.length > 0 ? (
        <div className="mt-2 ml-6 flex flex-wrap gap-2">
          {technique.params.map((field) =>
            field.kind === "select" ? (
              <label key={field.key} className="text-xs">
                {field.label}
                <select
                  className="mt-1 block rounded-md border border-border bg-background px-2 py-1"
                  disabled={disabled}
                  value={String(params[field.key] ?? field.default)}
                  onChange={(event) => onParam(field.key, event.target.value)}
                >
                  {field.options?.map((option) => (
                    <option key={option}>{option}</option>
                  ))}
                </select>
              </label>
            ) : (
              <label key={field.key} className="text-xs">
                {field.label}
                <Input
                  className="mt-1 w-20"
                  type="number"
                  disabled={disabled}
                  min={field.min}
                  max={field.max}
                  value={Number(params[field.key] ?? field.default)}
                  onChange={(event) => onParam(field.key, Number(event.target.value))}
                />
              </label>
            ),
          )}
        </div>
      ) : null}
    </div>
  )
}

function GradeStamp({ grade, mark, onMark }: { grade: NonNullable<Live["grade"]>; mark: Mark | null; onMark: (value: Mark) => void }) {
  const tone = grade.correct ? "text-[#2f6b45]" : grade.correct === false ? "text-[#8f3a2a]" : "text-muted-foreground"
  const label = grade.correct ? "Correct" : grade.correct === false ? "Incorrect" : "Ungraded"
  return (
    <div className="rounded-md bg-[#f8ecdc] px-3 py-2 text-sm" aria-live="polite">
      <p className={`font-medium ${tone}`}>
        {label} · {grade.status}
      </p>
      <p>Answer: {grade.answer ?? "—"}</p>
      {grade.reference ? <p className="text-muted-foreground">Reference, not sent to the solver: {grade.reference}</p> : null}
      <AnswerThumbs mark={mark} onMark={onMark} />
    </div>
  )
}

function AnswerThumbs({ mark, onMark }: { mark: Mark | null; onMark: (value: Mark) => void }) {
  return (
    <div className="mt-2 flex items-center gap-2">
      <Button type="button" size="sm" variant={mark === "up" ? "default" : "outline"} aria-pressed={mark === "up"} aria-label="Mark answer correct" onClick={() => onMark("up")}>
        👍 Correct
      </Button>
      <Button type="button" size="sm" variant={mark === "down" ? "default" : "outline"} aria-pressed={mark === "down"} aria-label="Mark answer incorrect" onClick={() => onMark("down")}>
        👎 Incorrect
      </Button>
    </div>
  )
}

function ticksFor(trace: TraceDraft): Tick[] {
  const groups = new Map<string, Tick>()
  for (const episode of trace.episodes) {
    const tick = groups.get(episode.technique) ?? { technique: episode.technique, techniqueLabel: episode.technique, tokens: 0, calls: 0 }
    tick.tokens += episode.inputTokens + episode.outputTokens
    tick.calls += 1
    groups.set(episode.technique, tick)
  }
  return [...groups.values()]
}

function rowsFor(trace: TraceDraft): EpisodeRow[] {
  return trace.episodes.map((episode) => ({
    index: episode.index,
    dataset: episode.dataset,
    datasetLabel: episode.dataset,
    technique: episode.technique,
    techniqueLabel: episode.technique,
    taskId: episode.taskId,
    prompt: episode.prompt,
    answer: episode.answer,
    reference: "",
    correct: episode.correct,
    method: "",
    status: episode.status ?? "",
    terminationReason: "",
    inputTokens: episode.inputTokens,
    outputTokens: episode.outputTokens,
    llmCalls: 0,
    toolCalls: 0,
    iterations: 0,
    elapsedSeconds: episode.elapsedSeconds,
  }))
}

function liveFor(trace: TraceDraft): Live | null {
  const episode = trace.episodes.at(-1)
  if (!episode) return null
  return {
    index: episode.index,
    dataset: episode.dataset,
    technique: episode.technique,
    taskId: episode.taskId,
    prompt: episode.prompt,
    steps: episode.steps,
    grade: episode.status
      ? { correct: episode.correct, answer: episode.answer, reference: "", status: episode.status }
      : undefined,
  }
}

async function downloadPlots(summary: SummaryRow[], ticks: Tick[], points: AccuracyPoint[], experimentId: string) {
  const response = await fetch("/api/plots", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ summary, ticks, points, experimentId }),
  })
  if (!response.ok) {
    const body = (await response.json().catch(() => null)) as { error?: string } | null
    throw new Error(body?.error ?? "Could not draw the plot.")
  }
  const blob = await response.blob()
  const url = URL.createObjectURL(blob)
  const link = document.createElement("a")
  link.href = url
  link.download = "reason-ctrl-plots.png"
  link.click()
  URL.revokeObjectURL(url)
}

function gradedTrainRows(runs: { trace: TraceDraft }[], live: TraceDraft, phase: string): TrainRow[] {
  const traces = runs.map((run) => run.trace)
  if (phase === "running") traces.push(live)
  const rows: TrainRow[] = []
  for (const item of traces) {
    for (const episode of item.episodes) {
      if (typeof episode.correct !== "boolean") continue
      rows.push({
        dataset: episode.dataset,
        technique: episode.technique,
        taskId: episode.taskId || String(episode.index),
        correct: episode.correct,
        tokens: Math.max(0, episode.inputTokens + episode.outputTokens),
      })
    }
  }
  return rows
}

function PolicyTrainer({
  tokenWeight,
  onTokenWeight,
  result,
  disabled,
}: {
  tokenWeight: number
  onTokenWeight: (value: number) => void
  result: TrainerResult
  disabled: boolean
}) {
  return (
    <section className="flex flex-col gap-3 rounded-lg border border-border bg-card p-4">
      <div>
        <h2 className="font-[family-name:var(--font-fraunces)] text-2xl">Trainer</h2>
        <p className="text-xs text-muted-foreground">
          Q-learning picks a technique per dataset. A correct answer scores 1. Tokens pull that score down by the weight below.
        </p>
      </div>
      <label className="text-sm">
        Token weight {tokenWeight.toFixed(1)}
        <Slider
          min={0}
          max={20}
          value={[Math.round(tokenWeight * 10)]}
          disabled={disabled}
          onValueChange={(value) => onTokenWeight(sliderValue(value, 5) / 10)}
        />
      </label>
      <p className="text-xs text-muted-foreground">{result.note}</p>
      {result.choices.length === 0 ? null : (
        <>
          <ul className="space-y-1 text-xs">
            <ScoreLine label="Learned" score={result.learned} />
            <ScoreLine label="Accuracy first" score={result.accuracyFirst} />
            <ScoreLine label="Fewer tokens" score={result.tokensFirst} />
          </ul>
          <ul className="space-y-2">
            {result.choices.map((choice) => (
              <li key={choice.dataset} className="rounded-md bg-[#f8ecdc] px-3 py-2 text-sm">
                <p className="font-medium">{choice.dataset}</p>
                <p>{choice.technique}</p>
                <p className="text-xs text-muted-foreground">
                  {Math.round(choice.accuracy * 100)}% on {choice.episodes} training episodes, {Math.round(choice.meanTokens)} tokens
                </p>
              </li>
            ))}
          </ul>
        </>
      )}
    </section>
  )
}

function ScoreLine({ label, score }: { label: string; score: TrainerResult["learned"] }) {
  return (
    <li>
      <span className="text-foreground">{label}</span> {Math.round(score.accuracy * 100)}% · {Math.round(score.meanTokens)} tokens · reward {score.meanReward.toFixed(2)}
    </li>
  )
}

function downloadFile(filename: string, contents: string, type: string) {
  const blob = new Blob([contents], { type })
  const url = URL.createObjectURL(blob)
  const link = document.createElement("a")
  link.href = url
  link.download = filename
  link.click()
  URL.revokeObjectURL(url)
}

function Plots({
  summary,
  ticks,
  points,
  experimentId,
  traceReady,
  onExportTrace,
  onClearModels,
}: {
  summary: SummaryRow[]
  ticks: Tick[]
  points: AccuracyPoint[]
  experimentId: string
  traceReady: boolean
  onExportTrace: () => void
  onClearModels: () => void
}) {
  const maxTokens = Math.max(1, ...ticks.map((tick) => tick.tokens))
  const flash = useMemo(() => summary.reduce((sum, row) => sum + row.episodes, 0), [summary])
  const [exportNote, setExportNote] = useState<string | null>(null)
  const [exporting, setExporting] = useState(false)
  return (
    <aside className="flex flex-col gap-4 rounded-lg border border-border bg-card p-4">
      <div className="flex items-start justify-between gap-2">
        <div>
          <h2 className="font-[family-name:var(--font-fraunces)] text-2xl">Plots</h2>
          <p className="text-xs text-muted-foreground">Bars ease to the new accuracy after each graded episode. Token totals move on every call.</p>
        </div>
        <div className="flex flex-col gap-1">
          <Button
            type="button"
            variant="outline"
            size="sm"
            disabled={exporting || (summary.length === 0 && ticks.length === 0 && points.length === 0)}
            onClick={() => {
              setExporting(true)
              setExportNote(null)
              void downloadPlots(summary, ticks, points, experimentId)
                .catch((error: unknown) => setExportNote(error instanceof Error ? error.message : "Could not draw the plot."))
                .finally(() => setExporting(false))
            }}
          >
            {exporting ? "Drawing" : "Export plots"}
          </Button>
          <Button type="button" variant="outline" size="sm" disabled={!traceReady} onClick={onExportTrace}>
            Export trace
          </Button>
        </div>
      </div>
      {exportNote ? <p className="text-xs text-destructive">{exportNote}</p> : null}
      {summary.length === 0 && ticks.length === 0 ? (
        <p className="rounded-md border border-dashed border-border px-3 py-6 text-sm text-muted-foreground">
          Accuracy, tokens, and outcome mix appear here once the first calculation returns.
        </p>
      ) : null}
      <Chart title="Accuracy" note={flash ? `${flash} graded` : ""}>
        {summary.map((row) => (
          <Bar
            key={`${row.dataset}-${row.technique}`}
            label={`${row.techniqueLabel}`}
            detail={`${row.dataset} · ${row.correct}/${row.episodes}`}
            value={row.accuracy}
            display={`${Math.round(row.accuracy * 100)}%`}
            color="#c45c26"
          />
        ))}
      </Chart>
      <Chart title="Tokens so far">
        {ticks.map((tick) => (
          <Bar
            key={tick.techniqueLabel}
            label={tick.techniqueLabel}
            detail={`${tick.calls} calls`}
            value={tick.tokens / maxTokens}
            display={String(tick.tokens)}
            color="#1e3f5a"
          />
        ))}
      </Chart>
      <Chart title="Outcomes">
        {summary.map((row) => (
          <p key={`${row.dataset}-${row.technique}-status`} className="text-xs text-muted-foreground">
            <span className="text-foreground">{row.techniqueLabel}</span> {formatStatuses(row.statuses)}
          </p>
        ))}
      </Chart>
      <ModelAccuracyChart points={points} experimentId={experimentId} onClear={onClearModels} />
    </aside>
  )
}

function ModelAccuracyChart({ points, experimentId, onClear }: { points: AccuracyPoint[]; experimentId: string; onClear: () => void }) {
  const plot = layoutAccuracyPlot(points)
  return (
    <div>
      <div className="mb-2 flex items-baseline justify-between gap-2">
        <h3 className="text-sm font-medium">Accuracy by model</h3>
        {points.length > 0 ? (
          <button type="button" className="text-xs text-muted-foreground underline" onClick={onClear}>
            Clear models
          </button>
        ) : null}
      </div>
      <p className="mb-2 text-xs text-muted-foreground">
        Experiment {experimentId || "…"}. Technique on the horizontal axis, accuracy on the vertical axis. Each model in this experiment has its own color.
      </p>
      {points.length === 0 ? (
        <p className="rounded-md border border-dashed border-border px-3 py-6 text-sm text-muted-foreground">This chart fills in after the first graded episode. Later runs keep their color.</p>
      ) : (
        <svg viewBox={`0 0 ${plot.width} ${plot.height}`} className="w-full" role="img" aria-label="Accuracy by technique and model">
          <line x1={plot.left} y1={plot.top} x2={plot.left} y2={plot.top + plot.plotH} stroke="#6b5a48" />
          <line x1={plot.left} y1={plot.top + plot.plotH} x2={plot.left + plot.plotW} y2={plot.top + plot.plotH} stroke="#6b5a48" />
          {[0, 0.5, 1].map((mark) => {
            const y = plot.top + plot.plotH - mark * plot.plotH
            return (
              <g key={mark}>
                <line x1={plot.left} y1={y} x2={plot.left + plot.plotW} y2={y} stroke="#e6dcc8" />
                <text x={plot.left - 4} y={y + 3} textAnchor="end" fontSize="10" fill="#6b5a48">
                  {mark * 100}%
                </text>
              </g>
            )
          })}
          {plot.marks.map((mark) => (
            <circle key={`${mark.model}-${mark.technique}`} cx={mark.x} cy={mark.y} r="6" fill={mark.color}>
              <title>{`${mark.model} · ${mark.technique} · ${Math.round(mark.accuracy * 100)}%`}</title>
            </circle>
          ))}
          {plot.techniques.map((technique, index) => {
            const slot = plot.plotW / Math.max(1, plot.techniques.length)
            const x = plot.left + slot * index + slot / 2
            return (
              <text key={technique} x={x} y={plot.top + plot.plotH + 16} textAnchor="middle" fontSize="10" fill="#1e3f5a">
                {technique}
              </text>
            )
          })}
        </svg>
      )}
      {plot.legend.length > 0 ? (
        <ul className="mt-2 flex flex-wrap gap-x-3 gap-y-1">
          {plot.legend.map((item) => (
            <li key={item.model} className="flex items-center gap-1 text-xs">
              <span className="inline-block size-2.5 rounded-full" style={{ background: item.color }} />
              {item.model}
            </li>
          ))}
        </ul>
      ) : null}
    </div>
  )
}

function Chart({ title, note, children }: { title: string; note?: string; children: ReactNode }) {
  return (
    <div>
      <div className="mb-2 flex items-baseline justify-between">
        <h3 className="text-sm font-medium">{title}</h3>
        {note ? <span className="font-mono text-[11px] text-[#c45c26]">{note}</span> : null}
      </div>
      <div className="space-y-2">{children}</div>
    </div>
  )
}

function Bar({
  label,
  detail,
  value,
  display,
  color,
}: {
  label: string
  detail: string
  value: number
  display: string
  color: string
}) {
  return (
    <div>
      <div className="flex justify-between gap-2 text-xs">
        <span>{label}</span>
        <span className="font-mono">{display}</span>
      </div>
      <div className="mt-1 h-2 overflow-hidden rounded-full bg-[#e6dcc8]">
        <div className="h-full rounded-full transition-all duration-500" style={{ width: `${Math.max(2, Math.min(100, value * 100))}%`, background: color }} />
      </div>
      <p className="text-[11px] text-muted-foreground">{detail}</p>
    </div>
  )
}

function sliderValue(value: number | readonly number[], fallback: number) {
  return typeof value === "number" ? value : (value[0] ?? fallback)
}

function formatStatuses(statuses: Record<string, number>) {
  return Object.entries(statuses)
    .map(([status, count]) => `${count} ${status.replaceAll("_", " ")}`)
    .join(", ")
}
