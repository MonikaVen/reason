import { spawn } from "node:child_process"
import { join } from "node:path"
import { requireIdentity } from "../../../../cursor/identity"
import { readLimitedJson, refusesCrossSite } from "@/lib/http"
import { plotCaption, type AccuracyPoint } from "@/lib/engine/plots"
import type { SummaryRow, Tick } from "@/lib/engine/experiment"

const MAX_BODY = 80_000
const MAX_ROWS = 200

export async function POST(request: Request) {
  if (refusesCrossSite(request)) return Response.json({ error: "Cross-site request refused." }, { status: 403 })
  const identity = await requireIdentity(request)
  if (identity instanceof Response) return identity
  const parsed = await readLimitedJson(request, MAX_BODY)
  if (parsed.error) return parsed.error
  const plot = readPlot(parsed.body)
  if (!plot) return Response.json({ error: "The plot data is not valid." }, { status: 400, headers: { "cache-control": "private, no-store" } })
  try {
    const png = await renderPlot({ ...plot, caption: plotCaption(plot.summary, plot.points, plot.experimentId) || "No graded episodes yet." })
    return new Response(new Uint8Array(png), {
      headers: { "content-type": "image/png", "cache-control": "private, no-store" },
    })
  } catch (error) {
    const message = error instanceof Error && error.message.includes("matplotlib") ? "Matplotlib is not installed on this desk." : "Could not draw the plot."
    return Response.json({ error: message }, { status: 500, headers: { "cache-control": "private, no-store" } })
  }
}

function renderPlot(payload: unknown) {
  const script = join(process.cwd(), "scripts", "export_plots.py")
  return new Promise<Buffer>((resolve, reject) => {
    const child = spawn("python3", [script], { stdio: ["pipe", "pipe", "pipe"] })
    const out: Buffer[] = []
    const err: Buffer[] = []
    let size = 0
    const timer = setTimeout(() => {
      child.kill("SIGKILL")
      reject(new Error("matplotlib timed out"))
    }, 20_000)
    child.stdout.on("data", (chunk: Buffer) => {
      size += chunk.length
      if (size > 8_000_000) {
        child.kill("SIGKILL")
        return
      }
      out.push(chunk)
    })
    child.stderr.on("data", (chunk: Buffer) => {
      if (Buffer.concat(err).length < 4_000) err.push(chunk)
    })
    child.on("error", (error) => {
      clearTimeout(timer)
      reject(error)
    })
    child.on("close", (code) => {
      clearTimeout(timer)
      const png = Buffer.concat(out)
      if (code === 0 && png.subarray(0, 4).equals(Buffer.from([0x89, 0x50, 0x4e, 0x47]))) {
        resolve(png)
        return
      }
      const detail = Buffer.concat(err).toString("utf8")
      reject(new Error(detail.includes("matplotlib") ? "matplotlib missing" : "matplotlib failed"))
    })
    child.stdin.write(JSON.stringify(payload))
    child.stdin.end()
  })
}

function readPlot(body: unknown) {
  if (!body || typeof body !== "object" || Array.isArray(body)) return null
  const record = body as { summary?: unknown; ticks?: unknown; points?: unknown; experimentId?: unknown }
  const summary = readRows(record.summary, readSummary)
  const ticks = readRows(record.ticks, readTick)
  const points = readRows(record.points, readPoint)
  if (!summary || !ticks || !points) return null
  const experimentId = clip(record.experimentId, 24)
  if (experimentId && !/^exp-[a-z0-9]+$/.test(experimentId)) return null
  return { summary, ticks, points, experimentId }
}

function readRows<T>(value: unknown, read: (item: unknown) => T | null) {
  if (!Array.isArray(value) || value.length > MAX_ROWS) return null
  const rows: T[] = []
  for (const item of value) {
    const row = read(item)
    if (!row) return null
    rows.push(row)
  }
  return rows
}

function readSummary(item: unknown): SummaryRow | null {
  if (!item || typeof item !== "object") return null
  const row = item as Record<string, unknown>
  const statuses: Record<string, number> = {}
  if (row.statuses && typeof row.statuses === "object" && !Array.isArray(row.statuses)) {
    for (const [key, value] of Object.entries(row.statuses).slice(0, 12)) {
      if (typeof value === "number" && Number.isFinite(value)) statuses[clip(key, 40)] = value
    }
  }
  const dataset = clip(row.dataset, 80)
  const technique = clip(row.technique, 80)
  const techniqueLabel = clip(row.techniqueLabel, 80)
  if (!dataset || !technique || !techniqueLabel) return null
  return {
    dataset,
    technique,
    techniqueLabel,
    episodes: count(row.episodes),
    correct: count(row.correct),
    accuracy: unit(row.accuracy),
    ciLow: unit(row.ciLow),
    ciHigh: unit(row.ciHigh),
    completionRate: unit(row.completionRate),
    meanTokens: count(row.meanTokens),
    meanCalls: count(row.meanCalls),
    statuses,
  }
}

function readTick(item: unknown): Tick | null {
  if (!item || typeof item !== "object") return null
  const row = item as Record<string, unknown>
  const technique = clip(row.technique, 80)
  const techniqueLabel = clip(row.techniqueLabel, 80)
  if (!technique || !techniqueLabel) return null
  return { technique, techniqueLabel, tokens: count(row.tokens), calls: count(row.calls) }
}

function readPoint(item: unknown): AccuracyPoint | null {
  if (!item || typeof item !== "object") return null
  const row = item as Record<string, unknown>
  const model = clip(row.model, 80)
  const technique = clip(row.technique, 80)
  if (!model || !technique) return null
  return { model, technique, accuracy: unit(row.accuracy) }
}

function clip(value: unknown, max: number) {
  if (typeof value !== "string") return ""
  return value.replace(/[\u0000-\u001f]/g, " ").trim().slice(0, max)
}

function count(value: unknown) {
  const number = typeof value === "number" && Number.isFinite(value) ? value : 0
  return Math.max(0, Math.min(100_000, Math.round(number)))
}

function unit(value: unknown) {
  const number = typeof value === "number" && Number.isFinite(value) ? value : 0
  return Math.max(0, Math.min(1, number))
}
