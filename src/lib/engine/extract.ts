import { parseNumber } from "./math"

export function boxed(text: string): string | null {
  const matches = [...text.matchAll(/\\boxed\s*\{/g)]
  for (let m = matches.length - 1; m >= 0; m -= 1) {
    const start = matches[m].index! + matches[m][0].length
    let depth = 1
    for (let i = start; i < text.length; i += 1) {
      if (text[i] === "{" && text[i - 1] !== "\\") depth += 1
      else if (text[i] === "}" && text[i - 1] !== "\\") depth -= 1
      if (depth === 0) return text.slice(start, i).trim()
    }
  }
  return null
}

export function extractAnswer(text: string): string | null {
  const stripped = text.replace(/<think>[\s\S]*?<\/think>/g, "").trim()
  if (stripped.includes("<think>")) return null
  const matches = [
    ...stripped.matchAll(/^\s*(?:\*\*)?(?:FINAL ANSWER|ANSWER)\s*:\s*(?:\*\*)?\s*(.+?)\s*$/gim),
  ]
  if (matches.length) {
    const value = matches[matches.length - 1][1].trim().replace(/\*+$/g, "").trim()
    return boxed(value) || value || null
  }
  const fromBox = boxed(stripped)
  if (fromBox) return fromBox
  if (!stripped.includes("\n") && stripped.length > 0 && stripped.length <= 180) return stripped
  return null
}

export function jsonObject(text: string): Record<string, unknown> {
  let body = text.trim()
  if (body.startsWith("```")) {
    body = body.replace(/^```(?:json)?\s*/i, "").replace(/\s*```$/, "")
  }
  let value: unknown
  try {
    value = JSON.parse(body)
  } catch {
    throw new Error("Invalid JSON response")
  }
  if (!value || typeof value !== "object" || Array.isArray(value)) {
    throw new Error("Expected JSON object")
  }
  return value as Record<string, unknown>
}

export function normalizeText(text: string) {
  const inner = boxed(text) ?? text
  return inner
    .replace(/\$/g, "")
    .replace(/\\left|\\right/g, "")
    .replace(/\s+/g, "")
    .replace(/\.+$/g, "")
    .toLowerCase()
}

export function answersMatch(taskType: string, reference: string, answer: string | null): boolean | null {
  if (answer == null || !answer.trim()) return false
  if (taskType === "numeric" || taskType === "path_cost" || taskType === "probabilistic") {
    const left = parseNumber(reference)
    const right = parseNumber(answer)
    if (!left || !right) return false
    return left.eq(right)
  }
  if (taskType === "logic" || taskType === "span" || taskType === "label") {
    return normalizeText(reference) === normalizeText(answer)
  }
  return normalizeText(reference) === normalizeText(answer)
}

export function canonicalAnswer(answer: string) {
  const parsed = parseNumber(answer)
  if (parsed?.ok) return parsed.toString()
  return normalizeText(answer)
}
