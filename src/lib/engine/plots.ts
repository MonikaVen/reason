import type { SummaryRow, Tick } from "./experiment"

export type AccuracyPoint = { model: string; technique: string; accuracy: number }

export const MODEL_COLORS = ["#c45c26", "#1e3f5a", "#2f6b45", "#6b3fa0", "#8a5a32", "#1f6f8a", "#8f3a2a"]

export function accuracyPoints(runs: { model: string; rows: SummaryRow[] }[]): AccuracyPoint[] {
  const groups = new Map<string, { model: string; technique: string; correct: number; episodes: number }>()
  for (const run of runs) {
    for (const row of run.rows) {
      const key = `${run.model}::${row.techniqueLabel}`
      const group = groups.get(key) ?? { model: run.model, technique: row.techniqueLabel, correct: 0, episodes: 0 }
      group.correct += row.correct
      group.episodes += row.episodes
      groups.set(key, group)
    }
  }
  return [...groups.values()]
    .filter((group) => group.episodes > 0)
    .map((group) => ({ model: group.model, technique: group.technique, accuracy: group.correct / group.episodes }))
}

export function layoutAccuracyPlot(points: AccuracyPoint[]) {
  const techniques = [...new Set(points.map((point) => point.technique))]
  const models = [...new Set(points.map((point) => point.model))]
  const width = 640
  const height = 280
  const left = 40
  const right = 16
  const top = 16
  const bottom = 72
  const plotW = width - left - right
  const plotH = height - top - bottom
  const marks = points.map((point) => {
    const techniqueIndex = Math.max(0, techniques.indexOf(point.technique))
    const modelIndex = Math.max(0, models.indexOf(point.model))
    const slot = plotW / Math.max(1, techniques.length)
    const jitter = (modelIndex - (models.length - 1) / 2) * 12
    return {
      ...point,
      x: left + slot * techniqueIndex + slot / 2 + jitter,
      y: top + plotH - clamp01(point.accuracy) * plotH,
      color: MODEL_COLORS[modelIndex % MODEL_COLORS.length],
    }
  })
  return {
    width,
    height,
    left,
    right,
    top,
    bottom,
    plotW,
    plotH,
    techniques,
    models,
    marks,
    legend: models.map((model, index) => ({ model, color: MODEL_COLORS[index % MODEL_COLORS.length] })),
  }
}

type SvgRow = { label: string; detail: string; value: number; display: string; color: string }

const WIDTH = 720
const PAD = 24
const LABEL_W = 210
const BAR_H = 10
const ROW_H = 42

export function plotCaption(summary: SummaryRow[], points: AccuracyPoint[] = [], experimentId = "") {
  const groups = new Map<string, { datapoints: number; techniques: string[] }>()
  for (const row of summary) {
    const group = groups.get(row.dataset) ?? { datapoints: 0, techniques: [] }
    group.datapoints = Math.max(group.datapoints, row.episodes)
    if (!group.techniques.includes(row.techniqueLabel)) group.techniques.push(row.techniqueLabel)
    groups.set(row.dataset, group)
  }
  const lines = [...groups.entries()].map(([dataset, group]) => {
    const noun = group.datapoints === 1 ? "datapoint" : "datapoints"
    return `${dataset}, ${group.datapoints} ${noun}, techniques ${group.techniques.join(", ")}`
  })
  const models = [...new Set(points.map((point) => point.model))]
  if (models.length > 0) lines.push(`Models ${models.join(", ")}`)
  if (experimentId) lines.unshift(`Experiment ${experimentId}`)
  return lines.join(". ")
}

export function plotsSvg(summary: SummaryRow[], ticks: Tick[], points: AccuracyPoint[] = [], caption = "") {
  const maxTokens = Math.max(1, ...ticks.map((tick) => tick.tokens))
  const sections: { title: string; rows: SvgRow[]; note?: string }[] = [
    {
      title: "Accuracy",
      note: summary.length ? `${summary.reduce((sum, row) => sum + row.episodes, 0)} graded` : "No graded episodes yet",
      rows: summary.map((row) => ({
        label: row.techniqueLabel,
        detail: `${row.dataset} · ${row.correct}/${row.episodes}`,
        value: clamp01(row.accuracy),
        display: `${Math.round(row.accuracy * 100)}%`,
        color: "#c45c26",
      })),
    },
    {
      title: "Tokens",
      rows: ticks.map((tick) => ({
        label: tick.techniqueLabel,
        detail: `${tick.calls} calls`,
        value: clamp01(tick.tokens / maxTokens),
        display: String(tick.tokens),
        color: "#1e3f5a",
      })),
    },
    {
      title: "Outcomes",
      rows: summary.map((row) => ({
        label: row.techniqueLabel,
        detail: formatStatuses(row.statuses) || "none",
        value: 0,
        display: "",
        color: "#1e3f5a",
      })),
    },
  ]
  const accuracy = layoutAccuracyPlot(points)
  const captionLines = wrapCaption(caption)
  const captionBlock = captionLines.length ? captionLines.length * 16 + 12 : 0
  const height = PAD + 36 + sections.reduce((sum, section) => sum + 28 + Math.max(1, section.rows.length) * ROW_H + 16, 0) + accuracy.height + 36 + captionBlock
  const parts = [
    `<?xml version="1.0" encoding="UTF-8"?>`,
    `<svg xmlns="http://www.w3.org/2000/svg" width="${WIDTH}" height="${height}" viewBox="0 0 ${WIDTH} ${height}">`,
    `<rect width="100%" height="100%" fill="#f7f1e6"/>`,
    text(PAD, PAD + 18, "REASON-CTRL", 18, "#1e3f5a", true),
  ]
  let y = PAD + 44
  for (const section of sections) {
    parts.push(text(PAD, y, section.title, 14, "#1e3f5a", true))
    if (section.note) parts.push(text(WIDTH - PAD, y, section.note, 11, "#c45c26", false, "end"))
    y += 16
    const rows = section.rows.length ? section.rows : [{ label: "—", detail: "Waiting for the first calculation", value: 0, display: "", color: "#1e3f5a" }]
    for (const row of rows) {
      parts.push(text(PAD, y + 14, row.label, 12, "#1e3f5a"))
      if (section.title !== "Outcomes") {
        const barX = PAD + LABEL_W
        const barW = WIDTH - PAD - barX - 64
        const fill = Math.max(2, row.value * barW)
        parts.push(`<rect x="${barX}" y="${y + 4}" width="${barW}" height="${BAR_H}" rx="5" fill="#e6dcc8"/>`)
        parts.push(`<rect x="${barX}" y="${y + 4}" width="${fill}" height="${BAR_H}" rx="5" fill="${row.color}"/>`)
        if (row.display) parts.push(text(WIDTH - PAD, y + 14, row.display, 12, "#1e3f5a", false, "end"))
      }
      parts.push(text(PAD, y + 30, row.detail, 11, "#6b5a48"))
      y += ROW_H
    }
    y += 12
  }
  parts.push(text(PAD, y, "Accuracy by model", 14, "#1e3f5a", true))
  y += 8
  parts.push(`<g transform="translate(${PAD} ${y})">`)
  parts.push(`<line x1="${accuracy.left}" y1="${accuracy.top}" x2="${accuracy.left}" y2="${accuracy.top + accuracy.plotH}" stroke="#6b5a48"/>`)
  parts.push(`<line x1="${accuracy.left}" y1="${accuracy.top + accuracy.plotH}" x2="${accuracy.left + accuracy.plotW}" y2="${accuracy.top + accuracy.plotH}" stroke="#6b5a48"/>`)
  for (const mark of [0, 0.5, 1]) {
    const yTick = accuracy.top + accuracy.plotH - mark * accuracy.plotH
    parts.push(`<line x1="${accuracy.left}" y1="${yTick}" x2="${accuracy.left + accuracy.plotW}" y2="${yTick}" stroke="#e6dcc8"/>`)
    parts.push(text(accuracy.left - 6, yTick + 4, `${mark * 100}%`, 10, "#6b5a48", false, "end"))
  }
  if (accuracy.marks.length === 0) {
    parts.push(text(accuracy.left + 8, accuracy.top + 24, "Waiting for a graded comparison", 12, "#6b5a48"))
  }
  for (const mark of accuracy.marks) {
    parts.push(`<circle cx="${mark.x.toFixed(1)}" cy="${mark.y.toFixed(1)}" r="6" fill="${mark.color}"/>`)
  }
  accuracy.techniques.forEach((technique, index) => {
    const slot = accuracy.plotW / Math.max(1, accuracy.techniques.length)
    const x = accuracy.left + slot * index + slot / 2
    parts.push(text(x, accuracy.top + accuracy.plotH + 18, technique, 10, "#1e3f5a", false, "middle"))
  })
  accuracy.legend.forEach((item, index) => {
    const x = accuracy.left + (index % 3) * 190
    const legendY = accuracy.top + accuracy.plotH + 40 + Math.floor(index / 3) * 16
    parts.push(`<rect x="${x}" y="${legendY - 9}" width="10" height="10" fill="${item.color}"/>`)
    parts.push(text(x + 14, legendY, item.model, 11, "#1e3f5a"))
  })
  parts.push(`</g>`)
  captionLines.forEach((line, index) => {
    parts.push(text(PAD, y + accuracy.height + 20 + index * 16, line, 11, "#5c4030"))
  })
  parts.push(`</svg>`)
  return parts.join("\n")
}

function wrapCaption(caption: string) {
  const words = caption.replace(/\s+/g, " ").trim().split(" ").filter(Boolean)
  const lines: string[] = []
  let line = ""
  for (const word of words) {
    const next = line ? `${line} ${word}` : word
    if (next.length > 96 && line) {
      lines.push(line)
      line = word
    } else line = next
  }
  if (line) lines.push(line)
  return lines.slice(0, 6)
}

function clamp01(value: number) {
  if (!Number.isFinite(value)) return 0
  return Math.min(1, Math.max(0, value))
}

function formatStatuses(statuses: Record<string, number>) {
  return Object.entries(statuses)
    .map(([status, count]) => `${count} ${status.replaceAll("_", " ")}`)
    .join(", ")
}

function text(x: number, y: number, value: string, size: number, fill: string, heading = false, anchor: "start" | "middle" | "end" = "start") {
  const weight = heading ? ` font-weight="600"` : ""
  return `<text x="${x}" y="${y}" fill="${fill}" font-size="${size}" font-family="ui-sans-serif, sans-serif"${weight} text-anchor="${anchor}">${escapeXml(value)}</text>`
}

function escapeXml(value: string) {
  return value.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;").replaceAll('"', "&quot;")
}
