import type { Tool } from "./core"
import { evalExpr } from "./math"
import { overlapScore } from "./planning"

export function calculatorTool(): Tool {
  return {
    name: "calculator",
    description: "Evaluate an arithmetic expression using + - * / and parentheses.",
    async execute(args) {
      const expression = String(args.expression ?? "").replace(/\s+/g, "")
      const value = evalExpr(expression)
      if (!value) return { ok: false, output: "Could not evaluate that expression." }
      return { ok: true, output: value.toString() }
    },
  }
}

function passageScore(query: string, text: string) {
  const phrase = query.toLowerCase().trim()
  const body = text.toLowerCase()
  let score = overlapScore(query, text)
  const at = phrase ? body.indexOf(phrase) : -1
  if (at >= 0) score += 6 - Math.min(5, at / 8)
  return score
}

export function lookupTool(passages: { text: string }[]): Tool {
  return {
    name: "lookup",
    description: "Search the bundled archive and return the closest passage.",
    async execute(args) {
      const query = String(args.query ?? "")
      let best: { text: string } | null = null
      let bestScore = 0
      for (const passage of passages) {
        const score = passageScore(query, passage.text)
        if (score > bestScore) {
          best = passage
          bestScore = score
        }
      }
      if (!best || bestScore === 0) return { ok: false, output: "No matching passage." }
      return { ok: true, output: best.text }
    },
  }
}

export function toolsForTask(metadata: Record<string, unknown>): Tool[] {
  const tools = [calculatorTool()]
  const corpus = metadata.corpus
  if (Array.isArray(corpus)) {
    const passages = corpus.filter(
      (item): item is { text: string } =>
        Boolean(item) && typeof item === "object" && typeof (item as { text?: unknown }).text === "string",
    )
    tools.push(lookupTool(passages))
  }
  return tools
}
