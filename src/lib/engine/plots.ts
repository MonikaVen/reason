import type { SummaryRow, Tick } from "./experiment"

type SvgRow = { label: string; detail: string; value: number; display: string; color: string }

const WIDTH = 720
const PAD = 24
const LABEL_W = 210
const BAR_H = 10
const ROW_H = 42

export function plotsSvg(summary: SummaryRow[], ticks: Tick[]) {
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
  const height = PAD + 36 + sections.reduce((sum, section) => sum + 28 + Math.max(1, section.rows.length) * ROW_H + 16, 0)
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
  parts.push(`</svg>`)
  return parts.join("\n")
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

function text(x: number, y: number, value: string, size: number, fill: string, heading = false, anchor: "start" | "end" = "start") {
  const weight = heading ? ` font-weight="600"` : ""
  return `<text x="${x}" y="${y}" fill="${fill}" font-size="${size}" font-family="ui-sans-serif, sans-serif"${weight} text-anchor="${anchor}">${escapeXml(value)}</text>`
}

function escapeXml(value: string) {
  return value.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;").replaceAll('"', "&quot;")
}
